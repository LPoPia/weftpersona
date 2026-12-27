"""Pre-reply cross-domain recall, using only authorized owner views."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

from sanae_mem.infra import auxiliary
from sanae_mem.infra.decision_client import (
    ChoiceQuestion,
    DecisionEngine,
    DecisionError,
)

from ...domains.video_memory import read_public_video_watches
from ...infra.clock import shanghai_datetime, sleep_day_iso
from ...storage.database import SqliteFacade
from ..daily_context import KIND_PRIVATE_SHARE
from .contracts import TurnScope, TurnStateSnapshot
from .flash import StateFlashModel

_MAX_CANDIDATES = 25
_BRIDGE_TIMEOUT_SECONDS = 1.5
_FLASH_FALLBACK_MIN_TIMEOUT_SECONDS = 0.25
_THRESHOLD_BASE = 0.75
_THRESHOLD_CEILING = 0.92
_THRESHOLD_HALF_LIFE_DAYS = 30.0
_BRIDGE_INSTRUCTIONS = (
    "只判断当前原话的处境结构、角色关系或面对的选择，是否与候选经历形成具体的跨主题相似。"
    "题材词面相同不算；没有清楚对应就选 none。只选一项，不补写或推断材料里没有的细节。"
)
_BRIDGE_FLASH_SYSTEM = (
    _BRIDGE_INSTRUCTIONS
    + '仅输出一行 JSON：{"candidate_id":"<候选编号或none>","confidence":0.0}，其中 confidence 为 0 到 1 的把握度。'
)


@dataclass(frozen=True)
class BridgeRecallCandidate:
    """One authorized, summarized memory selected for the current private turn."""

    candidate_id: str
    text: str
    created_at: float


def time_decayed_threshold(age_days: float) -> float:
    """Raise the required match probability as a memory gets older."""
    if age_days < 0:
        raise ValueError("age_days must not be negative")
    return _THRESHOLD_BASE + (_THRESHOLD_CEILING - _THRESHOLD_BASE) * (
        1.0 - 0.5 ** (age_days / _THRESHOLD_HALF_LIFE_DAYS)
    )


def _accept_candidate(
    candidate: BridgeRecallCandidate,
    probability: float,
    *,
    now: float,
) -> BridgeRecallCandidate | None:
    age_days = max(0.0, (now - candidate.created_at) / 86400.0)
    if probability < time_decayed_threshold(age_days):
        return None
    return candidate


def _timestamp(value: object) -> float | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return shanghai_datetime(parsed).timestamp()


def _private_label(source: str, title: object) -> str:
    if not (name := str(title or "").strip()):
        return ""
    return f"看过《{name}》：" if source == "video" else f"私梗「{name}」："


class BridgeRecall:
    """Read a bounded, private-owner pool and ask one choice question."""

    def __init__(
        self,
        sqlite: SqliteFacade,
        decision_engine: DecisionEngine | None,
        *,
        current_model: Callable[[], StateFlashModel | None] | None = None,
    ) -> None:
        self._sqlite = sqlite
        self._decision_engine = decision_engine
        self._current_model = current_model

    def collect(
        self,
        scope: TurnScope,
        snapshot: TurnStateSnapshot,
        authored_user_text: str | None,
        *,
        now: float,
    ) -> BridgeRecallCandidate | None:
        if (
            self._decision_engine is None
            or scope.scene not in {"private_maintainer", "private_external"}
            or scope.is_delegated_child
            or not scope.profile_key
            or not scope.write_owner_key
            or snapshot.mood is None
            or authored_user_text is None
        ):
            return None
        text = authored_user_text.strip()
        if len("".join(text.split())) < 3:
            return None

        if not snapshot.mood.axes.private_recall_open:
            return None

        candidates = self._candidate_pool(scope, now)
        if not candidates:
            return None

        by_id = {item.candidate_id: item for item in candidates}
        criteria = tuple((key, f"选择编号 {key} 对应的候选") for key in by_id) + (
            ("none", "没有符合条件的候选"),
        )
        question = ChoiceQuestion(
            name="bridge_candidate",
            instructions=_BRIDGE_INSTRUCTIONS,
            criteria=criteria,
        )
        request = (
            "当前私聊原话：\n" + text + "\n\n"
            "仅供比较的已授权记忆摘要：\n"
            + "\n".join(f"[{item.candidate_id}] {item.text}" for item in candidates)
        )
        started = time.monotonic()
        try:
            answer = auxiliary.decide(
                self._decision_engine,
                request,
                (question,),
                data_dir=scope.data_dir,
                timeout_seconds=_BRIDGE_TIMEOUT_SECONDS,
            ).answer("bridge_candidate")
        except DecisionError:
            remaining = _BRIDGE_TIMEOUT_SECONDS - (time.monotonic() - started)
            return self._fallback_with_flash(
                request, by_id, remaining=remaining, now=now
            )

        if answer.kind != "choice" or answer.choice in (None, "none"):
            return None
        candidate = by_id.get(answer.choice)
        if candidate is None:
            raise ValueError("decision engine selected an unknown bridge candidate")
        probability = dict(answer.probabilities).get(candidate.candidate_id)
        if probability is None:
            raise ValueError(
                "decision engine omitted the selected candidate probability"
            )
        return _accept_candidate(candidate, probability, now=now)

    def _fallback_with_flash(
        self,
        request: str,
        candidates: dict[str, BridgeRecallCandidate],
        *,
        remaining: float,
        now: float,
    ) -> BridgeRecallCandidate | None:
        if (
            self._current_model is None
            or remaining < _FLASH_FALLBACK_MIN_TIMEOUT_SECONDS
        ):
            return None
        llm = self._current_model()
        if llm is None:
            return None
        response = auxiliary.complete_simple(
            llm,
            [
                {"role": "system", "content": _BRIDGE_FLASH_SYSTEM},
                {"role": "user", "content": request},
            ],
            temperature=0.0,
            max_tokens=64,
            timeout=remaining,
            failure_message="bridge recall flash fallback failed",
            purpose="bridge_recall_fallback",
        )
        if not isinstance(response, auxiliary.TextReply) or not response.text:
            return None
        decoded = auxiliary.try_load_braced_json(response.text)
        if decoded is None:
            return None
        choice = decoded.get("candidate_id")
        confidence = decoded.get("confidence")
        if (
            not isinstance(choice, str)
            or choice in ("", "none")
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not isfinite(confidence)
            or not 0.0 <= float(confidence) <= 1.0
        ):
            return None
        candidate = candidates.get(choice)
        if candidate is None:
            return None
        return _accept_candidate(candidate, float(confidence), now=now)

    def _candidate_pool(
        self, scope: TurnScope, now: float
    ) -> tuple[BridgeRecallCandidate, ...]:
        owner = scope.write_owner_key
        owners = tuple(sorted({owner, *(key for key in scope.read_owner_keys if key)}))
        owner_slots = ",".join("?" for _ in owners)
        owner_views = (
            "read_scope='' OR (json_valid(read_scope) AND ("
            "(json_extract(read_scope,'$.kind')='owner' AND "
            f"json_extract(read_scope,'$.owner') IN ({owner_slots})) OR "
            "(json_extract(read_scope,'$.kind')='self' AND json_valid(source_context) "
            "AND json_extract(source_context,'$.certainty')='observed' "
            "AND json_extract(source_context,'$.visibility')='public')))"
        )
        meme_owners = owners + (("",) if scope.is_maintainer else ())
        meme_slots = ",".join("?" for _ in meme_owners)
        private_rows = self._sqlite.fetchall(
            f"""WITH
                recent_events AS (
                    SELECT 'event' AS source, id AS key, summary AS text, created_at AS stamp, '' AS title
                    FROM events
                    WHERE owner_key IN ({owner_slots}) AND ({owner_views})
                      AND tier='short' AND blacklist=0 AND superseded_by IS NULL AND asked=0 AND COALESCE(a_conflict,0)<2
                      AND expired_at IS NULL AND COALESCE(summary,'')<>''
                      AND (ttl_expire IS NULL OR julianday(?)<CASE WHEN ttl_expire=curve_ttl THEN
                        MAX(julianday(ttl_expire),julianday(COALESCE(NULLIF(last_active_at,''),
                        NULLIF(updated_at,''),created_at))+half_life_days*log2(MAX(0.15,importance)/0.15))
                        ELSE julianday(ttl_expire) END)
                    ORDER BY COALESCE(last_active_at,created_at) DESC, id DESC LIMIT 25
                ),
                authorized_videos AS (
                    SELECT source_plugin, COALESCE(platform,'') || ':' ||
                           COALESCE(NULLIF(source_object_id,''),bvid,'') AS object_key,
                           summary, watched_at, title
                    FROM video_watches
                    WHERE owner_key IN ({owner_slots}) AND ({owner_views}) AND COALESCE(summary,'')<>''
                    ORDER BY COALESCE(julianday(watched_at),0) DESC, id DESC LIMIT 25
                ),
                recent_videos AS (
                    -- Keep the original decision key unless two authorized sources share it.
                    SELECT 'video', CASE WHEN v.source_plugin<>'' AND EXISTS (
                               SELECT 1 FROM authorized_videos AS other
                                WHERE other.object_key=v.object_key AND other.source_plugin<>v.source_plugin
                           ) THEN v.source_plugin || ':' || v.object_key ELSE v.object_key END,
                           v.summary, v.watched_at, v.title
                      FROM authorized_videos AS v
                ),
                recent_findings AS (
                    SELECT 'daily', entry_id, text, created_at, ''
                    FROM daily_context
                    WHERE owner_key=? AND profile_key=? AND kind=? AND status IN ('active','closed')
                      AND expires_on>=? AND source_turn<>'' AND source_quote<>'' AND source_ref<>''
                    ORDER BY julianday(created_at) DESC, entry_id DESC LIMIT 25
                ),
                recent_memes AS (
                    SELECT 'meme', id, meaning, created_at, title
                    FROM meme_records
                    WHERE visibility_scope='private' AND tier='common' AND owner_key IN ({meme_slots})
                      AND COALESCE(meaning,'')<>''
                    ORDER BY COALESCE(julianday(created_at),0) DESC, id DESC LIMIT 25
                )
                SELECT * FROM recent_events UNION ALL SELECT * FROM recent_videos
                UNION ALL SELECT * FROM recent_findings UNION ALL SELECT * FROM recent_memes
            """,
            (
                *owners,
                *owners,
                shanghai_datetime(now).isoformat(),
                *owners,
                *owners,
                owner,
                scope.profile_key,
                KIND_PRIVATE_SHARE,
                sleep_day_iso(now),
                *meme_owners,
            ),
        )
        public_videos = self._sqlite.read(
            lambda conn: read_public_video_watches(
                conn,
                owners=(owner,),
                since=0.0,
                through=now,
                ownerless_only=True,
                limit=20,
                newest_first=True,
            )
        )
        result = []
        for source, key, text, stamp, label in (
            *(
                (
                    row["source"],
                    row["key"],
                    row["text"],
                    row["stamp"],
                    _private_label(row["source"], row["title"]),
                )
                for row in private_rows
                if row["source"] != "video" or not row["key"].endswith(":")
            ),
            *(
                (
                    "video",
                    f"{row.origin.platform}:{row.origin.object_id}",
                    row.public_excerpt,
                    row.watched_at,
                    f"自主看过的公开视频《{title}》："
                    if (title := row.title.strip())
                    else "",
                )
                for row in public_videos
            ),
        ):
            when = _timestamp(stamp)
            if when is not None and when <= now and (body := str(text or "").strip()):
                result.append(
                    BridgeRecallCandidate(
                        f"{source}:{key}",
                        label + body[: 300 if source == "meme" else 400],
                        when,
                    )
                )
        result.sort(key=lambda item: (item.created_at, item.candidate_id), reverse=True)
        deduplicated: dict[str, BridgeRecallCandidate] = {}
        for item in result:
            deduplicated.setdefault(item.candidate_id, item)
        return tuple(list(deduplicated.values())[:_MAX_CANDIDATES])
