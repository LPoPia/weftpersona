"""Public source material intake and its scoped persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Literal,
    Mapping,
    NamedTuple,
    Protocol,
    cast,
    runtime_checkable,
)

from sanae_mem.governance.runtime_registry import (
    resolve_active_provider,
    resolve_home_runtime_llm,
)

from .governance.source_context import current_chat_scope, self_attribution
from .governance.turn_authority import source_intake_owner
from .infra.contracts import EMPTY_MAPPING, empty_mapping, freeze_mapping, thaw_json
from .infra.event_fields import SELF_SUBJECT
from .infra.host_bridge import (
    current_chat_fields,
    get_hermes_home,
    hermes_home_scope,
    is_test_isolated_turn,
    load_plugin_config,
)
from .infra.source_descriptors import web_locator
from .infra.status_store import write_component_status
from .infra.textutil import _bool
from .storage.database import SOURCE_MATERIAL_CID_SQL

if TYPE_CHECKING:
    from .runtime.provider import Runtime

logger = logging.getLogger(__name__)


VALID_MATERIAL_KINDS = frozenset({"raw", "processed"})
VALID_PRIVACY_SCOPES = frozenset({"private", "restricted", "public"})
MaterialKind = Literal["raw", "processed"]
PrivacyScope = Literal["private", "restricted", "public"]


class CredibilityDecision(NamedTuple):
    credibility: str
    user_md_eligible: bool
    verbatim_eligible: bool


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_timestamp_str(value: Any) -> str | None:
    return None if isinstance(value, bool) else _optional_str(value)


@dataclass(frozen=True)
class SourceMaterial:
    source_plugin: str
    platform: str
    material_kind: MaterialKind
    content: str
    privacy_scope: PrivacyScope = "public"
    source_object_id: str = ""
    author: str | None = None
    occurred_at: str | float | None = None
    collected_at: str | float | None = None
    processing_type: str | None = None
    processing_version: str | None = None
    raw_locator: str | None = None
    title: str = ""
    extra_metadata: Mapping[str, Any] = field(default_factory=empty_mapping)
    store_kind: str = "material"
    segment_id: str = ""

    def __post_init__(self) -> None:
        values = {
            "segment_id": str(
                self.segment_id or self.extra_metadata.get("cid") or ""
            ).strip(),
            "source_plugin": str(self.source_plugin or "").strip(),
            "source_object_id": str(self.source_object_id or "").strip(),
            "title": str(self.title or "").strip(),
            "platform": str(self.platform or "").strip().lower(),
            "content": self.content.strip()
            if isinstance(self.content, str)
            else self.content,
            "author": _optional_str(self.author),
            "processing_type": _optional_str(self.processing_type),
            "processing_version": _optional_str(self.processing_version),
            "raw_locator": _optional_str(self.raw_locator),
            "occurred_at": _optional_timestamp_str(self.occurred_at),
            "collected_at": _optional_timestamp_str(self.collected_at),
            "extra_metadata": freeze_mapping(self.extra_metadata),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "SourceMaterial":
        if not isinstance(payload, Mapping):
            raise TypeError("SourceMaterial payload must be a mapping")
        extra_raw = payload.get("extra_metadata")
        if extra_raw is not None and not isinstance(extra_raw, Mapping):
            raise TypeError("SourceMaterial extra_metadata must be a mapping")
        return cls(
            store_kind=payload.get("store_kind", "material"),
            segment_id=payload.get("segment_id") or "",
            source_plugin=payload.get("source_plugin") or "",
            platform=payload.get("platform") or "",
            material_kind=cast(
                MaterialKind, str(payload.get("material_kind") or "").strip().lower()
            ),
            content=str(payload.get("content") or ""),
            privacy_scope=cast(
                PrivacyScope,
                str(payload.get("privacy_scope") or "public").strip().lower(),
            ),
            source_object_id=payload.get("source_object_id") or "",
            author=payload.get("author"),
            occurred_at=payload.get("occurred_at"),
            collected_at=payload.get("collected_at"),
            processing_type=payload.get("processing_type"),
            processing_version=payload.get("processing_version"),
            raw_locator=payload.get("raw_locator"),
            title=payload.get("title") or "",
            extra_metadata=extra_raw if extra_raw is not None else EMPTY_MAPPING,
        )

    def to_dict(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(SourceMaterial)}

    def validate(self) -> tuple[bool, str]:
        if self.store_kind not in ("material", "video"):
            return False, "invalid_store_kind"
        if not self.source_plugin:
            return False, "missing_source_plugin"
        if not self.platform:
            return False, "missing_platform"
        if self.material_kind not in VALID_MATERIAL_KINDS:
            return False, "invalid_material_kind"
        if self.privacy_scope not in VALID_PRIVACY_SCOPES:
            return False, "invalid_privacy_scope"
        if not isinstance(self.content, str) or not self.content:
            return False, "empty_content"
        if self.material_kind == "processed" and not self.processing_type:
            return False, "processed_requires_processing_type"
        return True, ""


@runtime_checkable
class SourceMaterialPacket(Protocol):
    """Wire form shared by independently loaded copies of the plugin."""

    def to_dict(self) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class SourceIntakeVerdict:
    ok: bool
    reason: str = ""
    material_id: int | None = None
    deduplicated: bool = False
    credibility: str = ""
    user_md_eligible: bool = False
    verbatim_eligible: bool = False
    linked_event_id: int | None = None
    curiosity: str = ""
    store_kind: str = "material"
    target_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if not self.curiosity:
            del result["curiosity"]
        return result


def classify_material_credibility(material: SourceMaterial) -> CredibilityDecision:
    """Return ``(credibility, user_md_eligible, verbatim_eligible)``.

    External source materials NEVER qualify for ``USER.md`` (which requires 2-3
    verified maintainer interactive DM raw utterances). Preliminary ``processed``
    summaries / subtitle slices / digests are also NEVER eligible as verbatim quotes.
    """
    if material.material_kind == "processed":
        return CredibilityDecision("derived_processed", False, False)
    if material.privacy_scope == "public" or material.source_object_id:
        return CredibilityDecision("verified_raw", False, True)
    return CredibilityDecision("unverified_external", False, False)


def _term_supported(material: SourceMaterial) -> bool:
    meta = material.extra_metadata
    occurrence = str(meta.get("occurrence_quote") or "")
    definition = str(meta.get("verification_quote") or "")
    locator = str(meta.get("verification_url") or "").strip()
    return bool(
        str(meta.get("meaning") or "").strip()
        and material.title in occurrence
        and occurrence in material.content
        and web_locator(locator)
        and locator != material.raw_locator
        and material.title in definition
        and material.title != definition.strip()
        and len(definition) <= 240
        and definition in str(meta.get("verification_text") or "")
        and not str(meta.get("uncertainty") or "").strip()
    )


class SourceRevoked(Exception):
    """Raised inside the transaction to roll back a revoked plugin's writes."""


@dataclass(frozen=True)
class ConfirmedRead:
    receipt: str
    channel: str
    shared_object_id: str
    public_excerpt: str
    turn_id: str


def build_material_source_context(
    material: SourceMaterial, *, credibility: str = ""
) -> dict[str, str]:
    """Project ``SourceMaterial`` into ViveMind's canonical ``events.source_context`` dict.

    Preserves empty strings when optional fields are absent — never fabricates timestamps,
    authors, or refs.
    """
    if not credibility:
        credibility = classify_material_credibility(material).credibility
    certainty = (
        "derived_processed"
        if material.material_kind == "processed"
        else ("verified_raw" if credibility == "verified_raw" else "unverified")
    )
    visibility = "public" if material.privacy_scope == "public" else "private"
    return {
        "kind": f"external_{material.material_kind}",
        "author_id": material.author or "",
        "platform": material.platform,
        "ref": material.raw_locator or material.source_object_id,
        "time": str(material.occurred_at or ""),
        "certainty": certainty,
        "visibility": visibility,
        "source_plugin": material.source_plugin,
        "source_object_id": material.source_object_id,
        "material_kind": material.material_kind,
        "processing_type": material.processing_type or "",
        "processing_version": material.processing_version or "",
    }


def ingest_source_material(
    provider: Runtime | None,
    material: SourceMaterialPacket | Mapping[str, Any],
    *,
    create_memory_event: bool = False,
    importance: float | None = None,
    authorized_source_plugin: str | None = None,
    trusted_background_plugin: str | None = None,
    allow_unbound_session: bool = False,
    allow_private_wake_archive: bool = False,
    allow_public_browse_archive: bool = False,
    owner_key: str | None = None,
    is_active: Callable[[], bool] | None = None,
    read: ConfirmedRead | None = None,
) -> SourceIntakeVerdict:
    """Validate, govern, and persist one ``SourceMaterial`` inside ``provider``."""
    if not isinstance(material, SourceMaterial):
        try:
            if not isinstance(material, Mapping):
                if not isinstance(material, SourceMaterialPacket):
                    return SourceIntakeVerdict(False, reason="invalid_material_type")
                material = material.to_dict()
            material = SourceMaterial.from_mapping(material)
        except (TypeError, ValueError) as exc:
            return SourceIntakeVerdict(
                False, reason=f"invalid_payload:{type(exc).__name__}"
            )

    valid, err = material.validate()
    if not valid:
        return SourceIntakeVerdict(False, reason=err)

    session_id = provider.session_id if provider is not None else ""
    if is_test_isolated_turn(session_id):
        return SourceIntakeVerdict(False, reason="test_session_isolated")
    if provider is None or not provider.sqlite.is_open:
        return SourceIntakeVerdict(False, reason="provider_unavailable")
    if provider.shadow_enabled():
        return SourceIntakeVerdict(False, reason="provider_shadow_mode")

    bound = (
        authorized_source_plugin is not None or trusted_background_plugin is not None
    )
    if bound and (not is_active or not is_active()):
        return SourceIntakeVerdict(False, reason="untrusted_intake_route")
    if read and (
        authorized_source_plugin is None or owner_key is None or create_memory_event
    ):
        return SourceIntakeVerdict(False, reason="untrusted_intake_route")
    if material.store_kind == "video" and not read:
        return SourceIntakeVerdict(False, reason="unconfirmed_read")
    if (allow_private_wake_archive or allow_public_browse_archive) and (
        create_memory_event
        or authorized_source_plugin is None
        or trusted_background_plugin is not None
        or (allow_public_browse_archive and material.privacy_scope != "public")
    ):
        return SourceIntakeVerdict(False, reason="untrusted_intake_route")
    if trusted_background_plugin is not None:
        clean_plugin = trusted_background_plugin.strip()
        if (
            not clean_plugin
            or material.source_plugin != clean_plugin
            or create_memory_event
        ):
            return SourceIntakeVerdict(False, reason="untrusted_intake_route")

    if authorized_source_plugin is not None and (
        not authorized_source_plugin
        or material.source_plugin != authorized_source_plugin
    ):
        return SourceIntakeVerdict(False, reason="untrusted_intake_route")

    actions: list[Callable[[], None]] = []
    observed_at = datetime.now().astimezone().isoformat()
    with provider.sqlite.locked():
        try:
            with provider.sqlite.transaction() as conn:
                owner = source_intake_owner(
                    provider,
                    conn,
                    background_plugin=trusted_background_plugin,
                    allow_unbound_session=allow_unbound_session,
                    allow_private_wake_archive=allow_private_wake_archive,
                    allow_public_browse_archive=allow_public_browse_archive,
                    read_owner=owner_key if read else None,
                )
                if (
                    owner is None
                    or (
                        not owner
                        and (
                            material.privacy_scope != "public"
                            or (not read and not allow_public_browse_archive)
                        )
                    )
                    or (owner_key is not None and owner_key != owner)
                    or (is_active and not is_active())
                ):
                    return SourceIntakeVerdict(False, reason="untrusted_intake_route")
                identity: tuple[str, ...] = ()
                if read:
                    scope = self_attribution(owner)[3]
                    if material.store_kind == "video":
                        scope = json.dumps(
                            {"kind": "self"}
                            if material.privacy_scope == "public"
                            else {"kind": "owner", "owner": owner},
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    identity = (
                        material.store_kind,
                        material.source_plugin,
                        material.platform,
                        material.source_object_id,
                        material.segment_id,
                        owner,
                        scope,
                        read.receipt,
                    )
                    prior = conn.execute(
                        """SELECT target_id,cid,owner_key,read_scope FROM source_experiences
                           WHERE store_kind=? AND source_plugin=? AND platform=? AND source_object_id=?
                             AND receipt=?""",
                        (
                            material.store_kind,
                            material.source_plugin,
                            material.platform,
                            material.source_object_id,
                            read.receipt,
                        ),
                    ).fetchone()
                    if prior:
                        if tuple(prior[1:]) != (material.segment_id, owner, scope):
                            return SourceIntakeVerdict(
                                False, reason="receipt_scope_mismatch"
                            )
                        return SourceIntakeVerdict(
                            True,
                            reason="replayed",
                            deduplicated=True,
                            store_kind=material.store_kind,
                            target_id=prior[0],
                            material_id=prior[0]
                            if material.store_kind == "material"
                            else None,
                        )
                if material.store_kind == "video":
                    assert read is not None
                    result = provider.video_memory.store_material(
                        material,
                        owner_key=owner,
                        public_excerpt=read.public_excerpt,
                        observed_at=observed_at,
                        post_commit=actions,
                    )
                else:
                    result = _store_material(
                        provider,
                        conn,
                        material,
                        owner_key=owner,
                        create_memory_event=create_memory_event,
                        importance=importance,
                        registered=authorized_source_plugin is not None,
                        post_commit_actions=actions,
                        ingested_at=observed_at,
                    )
                if not result.ok:
                    return result
                if read:
                    conn.execute(
                        """INSERT INTO source_experiences
                           (store_kind,source_plugin,platform,source_object_id,cid,owner_key,
                            read_scope,receipt,observed_at,channel,actor,recommended_by,author,target_id,
                            session_id,turn_id)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            *identity,
                            observed_at,
                            read.channel,
                            SELF_SUBJECT,
                            owner
                            if read.channel == "private_chat"
                            and read.shared_object_id == material.source_object_id
                            else "",
                            material.author or "",
                            result.target_id,
                            session_id,
                            read.turn_id,
                        ),
                    )
                if is_active and not is_active():
                    raise SourceRevoked
        except SourceRevoked:
            return SourceIntakeVerdict(False, reason="untrusted_intake_route")
        for action in actions:
            action()

        curiosity_hint = str(
            material.extra_metadata.get("curiosity_candidate") or ""
        ).strip()
        curiosity_profile = (
            provider.daily_profile_key
            if curiosity_hint
            and not read
            and not result.deduplicated
            and owner == provider.daily_owner_key
            and trusted_background_plugin is None
            and not allow_private_wake_archive
            and not allow_public_browse_archive
            else ""
        )
        if curiosity_profile:
            try:
                from .infra.clock import sleep_day_iso
                from .infra.event_fields import KIND_THREAD

                slot_seed = material.source_object_id or str(result.target_id)
                entry_id = provider.daily_context.open_daily_entry(
                    owner_key=owner,
                    profile_key=curiosity_profile,
                    kind=KIND_THREAD,
                    slot=f"intake:{material.platform}:{slot_seed[:24]}",
                    text=curiosity_hint[:120],
                    opened_on=sleep_day_iso(),
                    now=observed_at,
                )
            except (OSError, sqlite3.Error) as exc:
                curiosity = "failed"
                logger.warning(
                    "sanae_mem: source curiosity write failed (%s)", type(exc).__name__
                )
                if (db_path := provider.sqlite.db_path) is not None:
                    write_component_status(
                        db_path.parent,
                        "source_curiosity",
                        ok=False,
                        stage="write",
                        error=type(exc).__name__,
                        session_id=session_id,
                    )
            else:
                curiosity = "stored" if entry_id is not None else "skipped"

            return replace(result, curiosity=curiosity)
    return result


def _store_material(
    provider: Runtime,
    conn: sqlite3.Connection,
    material: SourceMaterial,
    *,
    owner_key: str,
    create_memory_event: bool,
    importance: float | None,
    registered: bool,
    post_commit_actions: list[Callable[[], None]],
    ingested_at: str,
) -> SourceIntakeVerdict:
    session_id = provider.session_id
    term = (
        "occurrence_quote" in material.extra_metadata
        and "meaning" in material.extra_metadata
    )
    if term and (
        not registered
        or material.material_kind != "processed"
        or material.privacy_scope != "public"
        or not material.title
        or not material.source_object_id
        or not web_locator(material.raw_locator or "")
    ):
        return SourceIntakeVerdict(False, reason="untrusted_term_evidence")
    confirmed_meme = term and _term_supported(material)
    credibility, _, verbatim_eligible = classify_material_credibility(material)

    extras = thaw_json(material.extra_metadata)
    identity = material.content
    if material.segment_id:
        extras["cid"] = material.segment_id
    if term:
        create_memory_event = False
        extras["evidence_status"] = "confirmed" if confirmed_meme else "uncertain"
        identity = json.dumps(
            [material.title, material.content, extras],
            ensure_ascii=False,
            sort_keys=True,
        )
    content_sha = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    extra_json = json.dumps(extras, ensure_ascii=False, sort_keys=True)

    linked_event_id: int | None = None
    existing_sql = f"""SELECT id, linked_event_id FROM source_materials
               WHERE owner_key = :owner_key
                 AND source_plugin = :source_plugin
                 AND platform = :platform
                 AND source_object_id = :source_object_id
                 AND material_kind = :material_kind
                 AND COALESCE(processing_type, '') = :match_processing_type
                 AND privacy_scope = :privacy_scope
                 AND COALESCE(processing_version, '') = COALESCE(:processing_version, '')
                 AND {SOURCE_MATERIAL_CID_SQL} = COALESCE(CAST(json_extract(:extra_metadata, '$.cid') AS TEXT), '')
                 AND content_sha256 = :content_sha256"""
    columns = material.to_dict()
    columns.update(
        session_id=session_id,
        credibility=credibility,
        verbatim_eligible=int(verbatim_eligible),
        content_sha256=content_sha,
        extra_metadata=extra_json,
        ingested_at=ingested_at,
        match_processing_type=material.processing_type or "",
    )

    columns["owner_key"] = owner_key
    existing_row = conn.execute(existing_sql, columns).fetchone()
    if existing_row is not None:
        return SourceIntakeVerdict(
            ok=True,
            reason="already_ingested",
            material_id=int(existing_row[0]),
            target_id=int(existing_row[0]),
            deduplicated=True,
            credibility=credibility,
            user_md_eligible=False,
            verbatim_eligible=verbatim_eligible,
            linked_event_id=int(existing_row[1])
            if existing_row[1] is not None
            else None,
        )

    if create_memory_event:
        src_ctx = build_material_source_context(material, credibility=credibility)
        fact_subject = f"external:{material.platform}"
        exp_subj, fact_subj, involved, read_scope = self_attribution(
            owner_key,
            fact_subject=fact_subject,
        )
        prefix = (
            f"[初步加工·{material.processing_type}] "
            if material.material_kind == "processed"
            else f"[原始材料·{material.platform}] "
        )
        title_head = f"《{material.title}》：" if material.title else ""
        event_body = f"{prefix}{title_head}{material.content}"[:600]
        linked_event_id = provider.ingest.write_event(
            event_body,
            session_id or "source_intake",
            importance=importance if importance is not None else 0.55,
            owner_key=owner_key,
            source="explicit",
            source_context=src_ctx,
            experience_subject=exp_subj,
            fact_subject=fact_subj,
            involved_owner_keys=involved,
            read_scope=read_scope,
            defer_post_commit=post_commit_actions,
        )

    columns["linked_event_id"] = linked_event_id
    cursor = conn.execute(
        """INSERT INTO source_materials (
            owner_key, session_id, source_plugin, platform, source_object_id,
            material_kind, author, occurred_at, collected_at, privacy_scope,
            processing_type, processing_version, raw_locator, credibility,
            user_md_eligible, verbatim_eligible, title, content, content_sha256,
            extra_metadata, linked_event_id, ingested_at
        ) VALUES (
            :owner_key, :session_id, :source_plugin, :platform, :source_object_id,
            :material_kind, :author, :occurred_at, :collected_at, :privacy_scope,
            :processing_type, :processing_version, :raw_locator, :credibility,
            0, :verbatim_eligible, :title, :content, :content_sha256,
            :extra_metadata, :linked_event_id, :ingested_at
        )""",
        columns,
    )
    assert cursor.lastrowid is not None
    material_id = int(cursor.lastrowid)
    if confirmed_meme:
        meaning = str(extras.get("meaning") or "").strip()
        conn.execute(
            """INSERT INTO meme_records (
                 title, meaning, aliases, source, source_ref, source_time,
                 created_at, updated_at, owner_key, session_id, tier,
                 visibility_scope, evidence_status, source_material_id
               ) SELECT :title, :meaning, '[]', :source_plugin, :source_ref, :source_time,
                        :ingested_at, :ingested_at, :owner_key, :session_id,
                        'eye_familiar', 'public', 'confirmed', :material_id
                 WHERE NOT EXISTS (
                     SELECT 1 FROM meme_records WHERE title=:title AND meaning=:meaning
                       AND tier='eye_familiar' AND visibility_scope='public'
                 )""",
            {
                **columns,
                "meaning": meaning,
                "source_ref": material.raw_locator or "",
                "source_time": material.occurred_at or "",
                "material_id": material_id,
            },
        )
    return SourceIntakeVerdict(
        ok=True,
        reason="stored",
        material_id=material_id,
        deduplicated=False,
        credibility=credibility,
        user_md_eligible=False,
        verbatim_eligible=verbatim_eligible,
        linked_event_id=linked_event_id,
        target_id=material_id,
    )


def submit_source_material(
    material: SourceMaterialPacket | Mapping[str, Any],
    *,
    session_id: str = "",
    create_memory_event: bool = False,
    importance: float | None = None,
    hermes_home_path: Path | str | None = None,
) -> dict[str, Any]:
    """Public entrypoint for external source plugins.

    If ViveMind is active for the current profile/session, routes into ViveMind's
    unified intake pipeline. If ViveMind is not installed or inactive, returns a
    clean ``{"ok": False, "reason": "vivemind_unavailable"}`` dict without raising.
    """
    return _submit(
        material,
        home=Path(hermes_home_path or get_hermes_home()).resolve(),
        session_id=session_id,
        create_memory_event=create_memory_event,
        importance=importance,
    )


def ingest_trusted_plugin_material(
    material: SourceMaterialPacket | Mapping[str, Any],
    *,
    plugin_id: str,
    hermes_home_path: Path,
    is_active: Callable[[], bool],
) -> dict[str, Any]:
    """Archive-only source intake for a host-registered background plugin handle."""
    plugin = plugin_id.strip()
    if not plugin:
        return SourceIntakeVerdict(False, reason="untrusted_intake_route").to_dict()
    return _submit(
        material,
        home=hermes_home_path.resolve(),
        background_plugin=plugin,
        is_active=is_active,
    )


def _submit(
    material: SourceMaterialPacket | Mapping[str, Any],
    *,
    home: Path,
    session_id: str = "",
    create_memory_event: bool = False,
    importance: float | None = None,
    background_plugin: str | None = None,
    is_active: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if is_test_isolated_turn(session_id or None):
        return SourceIntakeVerdict(False, reason="test_session_isolated").to_dict()

    with hermes_home_scope(home):
        fields = current_chat_fields()
        if fields and fields.restricted_audience:
            # Only a session-bound source can obtain the wake's independent writer.
            return SourceIntakeVerdict(False, reason="untrusted_intake_route").to_dict()
        chat = current_chat_scope()
        session = str(session_id or chat.session_id).strip()
        if session and background_plugin is None:
            provider = resolve_active_provider(home, session)
            if provider is not None:
                return ingest_source_material(
                    provider,
                    material,
                    create_memory_event=create_memory_event,
                    importance=importance,
                ).to_dict()

        config = load_plugin_config()
        if not config:
            return SourceIntakeVerdict(False, reason="vivemind_unavailable").to_dict()
        if _bool(config.get("shadow"), False):
            return SourceIntakeVerdict(False, reason="provider_shadow_mode").to_dict()

        if background_plugin is not None:
            session = f"plugin-intake:{background_plugin}"
            platform, context = "background", "background"
        else:
            platform = chat.platform or "cron"
            context = "primary" if chat.owner else "cron"
        from .runtime.provider import open_runtime

        with open_runtime(
            home,
            config,
            resolve_home_runtime_llm(home),
            session_id=session or "source-intake",
            platform=platform,
            agent_context=context,
            read_only=False,
        ) as runtime:
            return ingest_source_material(
                runtime,
                material,
                create_memory_event=create_memory_event,
                importance=importance,
                trusted_background_plugin=background_plugin,
                is_active=is_active,
                allow_unbound_session=not session,
            ).to_dict()
