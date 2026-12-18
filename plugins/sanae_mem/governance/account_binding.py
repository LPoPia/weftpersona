"""Maintainer account bindings: one person, several platform accounts, one owner anchor.

A binding is a *declared* account inside the platform fact the adapter actually stated:
``(profile, platform, scope, account)``. Nothing here reads a display name, a chat id or
message prose: an account only joins a person when an operator wrote it into
``maintainer_account_bindings`` (or into the same trusted config list).

Confirmed bindings are persisted so the same declaration can be replayed and the
association survives without re-reading the config on every turn.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import os
import sqlite3
from collections.abc import Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from ..infra import host_bridge
from ..infra.chat_scope import ChatScope, current_chat_scope
from ..infra.contracts import ViveMindError, freeze_mapping
from ..storage.database import supported_schema_version

# The first batch of platforms with a clear account namespace. Unknown platforms are ignored
# rather than guessed: a new platform needs its own stable scope fact before it can bind.
SUPPORTED_PLATFORMS = frozenset({"slack", "discord", "qq", "qqbot"})
# A platform whose account IDs are only unique inside a stated scope must state that scope.
SCOPED_PLATFORMS = frozenset({"slack", "qq", "qqbot"})
DEFAULT_PROFILE = "default"

BindingKey = Tuple[str, str, str, str]  # profile, platform, account_id, scope_id
logger = logging.getLogger(__name__)


class AccountBindingConflict(ViveMindError, RuntimeError):
    """An account is already confirmed for another owner; nothing in this batch is applied."""


@dataclass(frozen=True)
class MemoryIdentity:
    platform: str
    user_id: str
    user_id_alt: str
    scope_id: str

    @property
    def owner_key(self) -> str:
        from ..infra.chat_scope import _owner_key

        platform = self.platform.lower()
        if not platform:
            return ""
        return _owner_key(
            platform,
            user_id=self.user_id,
            user_id_alt=self.user_id_alt,
            scope_id=self.scope_id if platform == "slack" else "",
        )


def read_memory_identity(
    config: Mapping[str, object] | None,
    environ: Mapping[str, str],
) -> MemoryIdentity:
    raw = (config or {}).get("memory_identity")
    if not isinstance(raw, dict):
        return MemoryIdentity("", "", "", "")
    platform = str(raw.get("platform") or "").strip()
    user_id = str(raw.get("user_id") or "").strip()
    user_id_alt = str(raw.get("user_id_alt") or "").strip()
    env_name = str(raw.get("user_id_env") or "").strip()
    if env_name:
        user_id = str(environ.get(env_name, "") or "").strip()
    scope_id = str(raw.get("scope_id") or raw.get("app_id") or "").strip()
    return MemoryIdentity(platform, user_id, user_id_alt, scope_id)


def daily_memory_identity(config: Mapping[str, object] | None) -> tuple[str, str, str]:
    identity = read_memory_identity(config, os.environ)
    return identity.platform, identity.user_id, identity.user_id_alt


def normalize_profile(value: Any) -> str:
    """A missing profile is the trusted active/default profile, never a wildcard."""
    return str(value or "").strip() or DEFAULT_PROFILE


def account_scope(platform: Any, scope_id: Any) -> Optional[str]:
    """The platform fact an account ID lives inside, or ``None`` when a required one is absent.

    Discord user snowflakes are global and deliberately do not split by guild; Slack team IDs and
    QQ Bot app IDs are part of the account identity.
    """
    name = str(platform or "").strip().lower()
    scope = str(scope_id or "").strip()
    if name in SCOPED_PLATFORMS:
        return scope or None
    return ""


def _account_key(platform: str, user_id: str, user_id_alt: str = "") -> str:
    """The platform's own unscoped account key, or ``""`` when it states no account."""
    from ..infra.textutil import _owner_key

    return _owner_key(platform, user_id=user_id, user_id_alt=user_id_alt)


def person_key(owner_key: Any) -> str:
    """Stable person label for an owner anchor; a separate namespace from the storage owner."""
    value = str(owner_key or "").strip()
    if not value:
        return ""
    return (
        "person:"
        + hashlib.sha256(("sanae-person:" + value).encode("utf-8")).hexdigest()[:16]
    )


def current_profile(
    hermes_home: str | Path | None = None, scope: ChatScope | None = None
) -> str:
    """Resolve the active profile name from scope, hermes_home path, or default."""
    if scope is None:
        scope = current_chat_scope()
    scoped = str(scope.profile or "").strip()
    if scoped:
        return normalize_profile(scoped)
    if hermes_home is not None:
        home = Path(hermes_home)
    else:
        home = host_bridge.get_hermes_home()
    if home.parent.name == "profiles" and home.name:
        return normalize_profile(home.name)
    return DEFAULT_PROFILE


def _binding_keys(raw: Any) -> List[BindingKey]:
    if not isinstance(raw, dict):
        return []
    platform = str(raw.get("platform") or "").strip().lower()
    primary = str(raw.get("user_id") or "").strip()
    alternate = str(raw.get("user_id_alt") or "").strip()
    scope_id = str(raw.get("scope_id") or raw.get("app_id") or "").strip()
    if platform not in SUPPORTED_PLATFORMS or not (primary or alternate):
        return []
    scope = account_scope(platform, scope_id)
    if scope is None:
        # The same ID exists in every workspace/app: without the stated scope this is not an account.
        return []
    profile = normalize_profile(raw.get("profile"))
    # Both spellings are explicit stable facts for the same adapter. Either name is usable, but
    # nothing is inferred when the operator supplied only one of them.
    return [
        (profile, platform, account_id, scope)
        for account_id in sorted({primary, alternate} - {""})
    ]


def configured_bindings(
    config: Any, *, profile: Optional[str] = None
) -> List[BindingKey]:
    """Declared account keys; duplicates collapse to one deterministic entry.

    A malformed or unsupported entry is dropped instead of guessed: it grants nothing.
    """
    raw = (config or {}).get("maintainer_account_bindings")
    if not isinstance(raw, (list, tuple)):
        return []
    keys = {key for item in raw for key in _binding_keys(item)}
    if profile is not None:
        keys = {key for key in keys if key[0] == normalize_profile(profile)}
    return sorted(keys)


def database_path(config: Any = None) -> Path:
    """The same profile's ``sanae.db``: an explicit ``data_dir`` override, else the Home default."""
    configured = str((config or {}).get("data_dir") or "").strip()
    if configured:
        return Path(configured).expanduser() / "sanae.db"
    return host_bridge.get_hermes_home() / "sanae-mem" / "sanae.db"


def _warn_binding_read_failure(reason: str) -> None:
    logger.warning(
        "Cannot verify maintainer account bindings: %s; maintainer access and tools withheld",
        reason,
    )


def stored_bindings(
    connection: Optional[sqlite3.Connection],
    *,
    profile: Optional[str] = None,
) -> Optional[Dict[BindingKey, str]]:
    """Confirmed rows and their anchors; ``None`` means the read failed, not "no bindings".

    An uninitialized database has no application tables. A populated schema without the
    binding table cannot establish ownership.
    """
    if connection is None:
        return {}
    try:
        version = supported_schema_version(connection)
        if version == 0:
            return {}
        if (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='maintainer_account_bindings'"
            ).fetchone()
            is None
        ):
            _warn_binding_read_failure("maintainer_account_bindings table missing")
            return None
        rows = connection.execute(
            "SELECT profile, platform, account_id, scope_id, person_owner_key "
            "FROM maintainer_account_bindings"
        ).fetchall()
    except sqlite3.Error as exc:
        _warn_binding_read_failure(
            f"query failed ({vars(exc).get('sqlite_errorname', type(exc).__name__)})"
        )
        return None
    except RuntimeError as exc:
        _warn_binding_read_failure(f"unsupported schema ({exc})")
        return None
    found = {
        (str(row[0]), str(row[1]), str(row[2]), str(row[3])): str(row[4])
        for row in rows
    }
    if profile is not None:
        wanted = normalize_profile(profile)
        found = {key: owner for key, owner in found.items() if key[0] == wanted}
    return found


@dataclass(frozen=True, init=False)
class BindingMap:
    """One read of the effective mapping: confirmed rows plus the same profile's declarations."""

    confirmed: Mapping[BindingKey, str]
    declared: frozenset[BindingKey]

    def __init__(
        self,
        confirmed: Mapping[BindingKey, str],
        declared: Iterable[BindingKey],
    ) -> None:
        object.__setattr__(self, "confirmed", freeze_mapping(confirmed))
        object.__setattr__(self, "declared", frozenset(declared))


def read_mapping(
    config: Any = None,
    *,
    connection: Optional[sqlite3.Connection] = None,
    profile: Optional[str] = None,
) -> Optional[BindingMap]:
    """The mapping every ownership branch decides from; ``None`` when the stored side is unreadable.

    Without a provider connection the same profile's database is opened read-only. A file that does
    not exist yet holds no confirmed row; a failing query is reported as such, never as empty.
    """
    declared = frozenset(configured_bindings(config, profile=profile))
    if connection is not None:
        confirmed = stored_bindings(connection, profile=profile)
        return None if confirmed is None else BindingMap(confirmed, declared)
    path = database_path(config)
    try:
        path.stat()
        own = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    except FileNotFoundError:
        return BindingMap({}, declared)
    except (OSError, sqlite3.Error) as exc:
        reason = (
            exc.errno
            if isinstance(exc, OSError)
            else vars(exc).get("sqlite_errorname", type(exc).__name__)
        )
        _warn_binding_read_failure(f"open failed ({reason})")
        return None
    with closing(own):
        confirmed = stored_bindings(own, profile=profile)
    return None if confirmed is None else BindingMap(confirmed, declared)


class OwnerDecision(NamedTuple):
    owner: str = ""
    blocked: bool = False
    fixed: bool = False


DECLINED = OwnerDecision()
BLOCKED = OwnerDecision(blocked=True)


def owner_decision(
    profile: Any,
    platform: Any,
    actor: Any,
    actor_alt: Any = "",
    scope_id: Any = "",
    *,
    config: Any = None,
    connection: Optional[sqlite3.Connection] = None,
    anchor: Any = "",
    load_mapping: Callable[[], BindingMap | None] | None = None,
) -> OwnerDecision:
    """Resolve a scoped account against one mapping and the fixed operator identity."""
    owner = str(anchor or "").strip()
    platform = str(platform or "").strip().lower()
    primary, alternate = (str(value or "").strip() for value in (actor, actor_alt))
    actors = {primary, alternate} - {""}
    if not owner or not platform or not actors:
        return DECLINED

    legacy = OwnerDecision(owner, fixed=True)
    if platform not in SUPPORTED_PLATFORMS:
        return (
            legacy if _account_key(platform, primary, alternate) == owner else DECLINED
        )

    profile = normalize_profile(profile)
    scope = account_scope(platform, scope_id)
    identity = read_memory_identity(config, os.environ)
    fixed_scope = identity.scope_id
    fixed_account = platform == identity.platform.lower() and bool(
        actors & {identity.user_id, identity.user_id_alt}
    )
    if scope is None and (platform == "slack" or not fixed_account):
        return DECLINED

    mapping = (
        load_mapping()
        if load_mapping is not None
        else read_mapping(config, connection=connection, profile=profile)
    )
    if mapping is None:
        return BLOCKED

    matching = {
        key: claimed
        for key, claimed in mapping.confirmed.items()
        if key[:2] == (profile, platform) and key[2] in actors
    }
    conflicts = {key[3] for key, claimed in matching.items() if claimed != owner}
    granted = {key[3] for key, claimed in matching.items() if claimed == owner}
    granted.update(
        key[3]
        for key in mapping.declared
        if key[:2] == (profile, platform) and key[2] in actors
    )

    if scope is None:
        return BLOCKED if matching or granted or fixed_scope else legacy
    if scope in conflicts:
        return BLOCKED
    if scope in granted:
        fixed = fixed_account
        if platform == "slack" or (platform in {"qq", "qqbot"} and fixed_scope):
            fixed = fixed and scope == fixed_scope
        return OwnerDecision(owner, fixed=fixed)

    if not fixed_account:
        return DECLINED
    if platform == "slack" or (platform in {"qq", "qqbot"} and fixed_scope):
        return legacy if scope == fixed_scope else DECLINED
    if platform in {"qq", "qqbot"} and any(granted | conflicts):
        return DECLINED
    return legacy


def read_owners(
    anchor: str,
    *,
    config: Any = None,
    connection: Optional[sqlite3.Connection] = None,
    profile: Optional[str] = None,
) -> Tuple[str, ...]:
    """Every historical owner key of this person's clearly bound accounts.

    Old rows keep their own ``owner_key``: the read side may look at them, but nothing is
    rewritten. A declaration that conflicts with an already-confirmed row is not merged, and an
    unreadable mapping adds nothing beyond the anchor itself.
    """
    owner = str(anchor or "").strip()
    if not owner:
        return ()
    profile = normalize_profile(profile) if profile is not None else None
    return historical_owners(
        owner,
        maintainer_anchor(config) if config is not None else "",
        read_mapping(config, connection=connection, profile=profile),
    )


def historical_owners(
    owner: str, anchor: str, mapping: BindingMap | None
) -> Tuple[str, ...]:
    keys = {owner}
    if mapping is None:
        return (owner,)
    declared = set(mapping.declared) if anchor and owner == anchor else set()
    for key, stored_owner in mapping.confirmed.items():
        if stored_owner == owner:
            declared.add(key)
    declared = {
        key
        for key in declared
        if not mapping.confirmed.get(key) or mapping.confirmed.get(key) == owner
    }
    from ..infra.textutil import _owner_key

    for _profile, platform, account_id, scope_id in declared:
        legacy = _owner_key(platform, user_id=account_id, scope_id=scope_id)
        if legacy:
            keys.add(legacy)
        if (
            platform in {"qq", "qqbot"}
            and scope_id
            and not any(
                key[:3] == (_profile, platform, account_id) and stored_owner != owner
                for key, stored_owner in mapping.confirmed.items()
            )
        ):
            unscoped = _owner_key(platform, user_id=account_id)
            if unscoped:
                keys.add(unscoped)
    return tuple(sorted(keys))


def confirm_bindings(
    connection: sqlite3.Connection,
    config: Any,
    *,
    now: Optional[str] = None,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist the declared bindings in one transaction; a conflicting owner rolls all back.

    Replaying the same declaration is stable (0 new rows). A row that already belongs to another
    owner raises :class:`AccountBindingConflict` *before* anything is committed, so every live
    binding stays intact.
    """
    anchor = maintainer_anchor(config)
    active_profile = (
        normalize_profile(profile) if profile is not None else current_profile()
    )
    entries = configured_bindings(config, profile=active_profile)
    result: Dict[str, Any] = {
        "anchor": anchor,
        "confirmed": 0,
        "existing": 0,
        "ignored": 0,
    }
    if not anchor or not entries:
        result["ignored"] = len(entries)
        return result
    stamp = str(
        now or datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    )
    owns_transaction = not connection.in_transaction
    if owns_transaction:
        connection.execute("BEGIN IMMEDIATE")
    try:
        stored = stored_bindings(connection, profile=active_profile)
        if stored is None:
            raise RuntimeError("failed to read confirmed account bindings")
        for key in entries:
            if key in stored and stored[key] != anchor:
                raise AccountBindingConflict(
                    f"{key[1]} account is already bound to another owner; "
                    "no binding was changed"
                )
        new = [key for key in entries if key not in stored]
        connection.executemany(
            "INSERT INTO maintainer_account_bindings"
            "(profile, platform, account_id, scope_id, person_owner_key, created_at)"
            " VALUES(?,?,?,?,?,?)",
            [(*key, anchor, stamp) for key in new],
        )
        result["existing"] = len(entries) - len(new)
        result["confirmed"] = len(new)
        if owns_transaction:
            connection.commit()
    except BaseException:
        if owns_transaction and connection.in_transaction:
            connection.rollback()
        raise
    return result


def maintainer_anchor(config: Any) -> str:
    """The existing ``memory_identity`` owner anchor; empty means no private person is configured."""
    return read_memory_identity(config, os.environ).owner_key
