"""Pre-reply cross-domain recall, using only authorized owner views."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

from ...domains.video_memory import read_public_video_watches
from ...infra.clock import sleep_day_iso
from ...infra.mood_axes import live_axes
from ...storage.sqlite_facade import SqliteFacade
from sanae_mem.infra import auxiliary
from sanae_mem.infra.decision_client import ChoiceQuestion, DecisionEngine, DecisionError
from ..daily_state import KIND_PRIVATE_SHARE
from .contracts import TurnScope, TurnStateSnapshot

_SHANGHAI = ZoneInfo("Asia/Shanghai")
_MAX_CANDIDATES = 25
_BRIDGE_TIMEOUT_SECONDS = 1.5
_THRESHOLD_BASE = 0.75
_THRESHOLD_CEILING = 0.92
_THRESHOLD_HALF_LIFE_DAYS = 30.0


@dataclass(frozen=True)
class BridgeRecallCandidate:
    """One authorized, summarized memory selected for the current private turn."""

    candidate_id: str
    source: Literal["event", "video", "meme", "daily"]
    text: str
    created_at: float


class DeepSeaRecallSelector(Protocol):
    """Optional first-priority source; this batch intentionally leaves it unset."""

    def select(
        self, scope: TurnScope, snapshot: TurnStateSnapshot,
        authored_user_text: str | None, *, now: float,
    ) -> BridgeRecallCandidate | None: ...


def time_decayed_threshold(age_days: float) -> float:
    """Raise the required match probability as a memory gets older."""
    if age_days < 0:
        raise ValueError("age_days must not be negative")
    return _THRESHOLD_BASE + (_THRESHOLD_CEILING - _THRESHOLD_BASE) * (
        1.0 - 0.5 ** (age_days / _THRESHOLD_HALF_LIFE_DAYS)
    )


def _timestamp(value: object) -> float | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_SHANGHAI)
    return parsed.timestamp()


class BridgeRecall:
    """Read a bounded, private-owner pool and ask one choice question."""

    def __init__(
        self, sqlite: SqliteFacade, decision_engine: DecisionEngine | None,
        deep_sea_selector: DeepSeaRecallSelector | None = None,
    ) -> None:
        self._sqlite = sqlite
        self._decision_engine = decision_engine
        self._deep_sea_selector = deep_sea_selector

    def reconfigure_decision_engine(self, engine: DecisionEngine | None) -> None:
        self._decision_engine = engine

    def collect_deep_sea(
        self, scope: TurnScope, snapshot: TurnStateSnapshot,
        authored_user_text: str | None, *, now: float,
    ) -> BridgeRecallCandidate | None:
        if self._deep_sea_selector is None:
            return None
        return self._deep_sea_selector.select(
            scope, snapshot, authored_user_text, now=now,
        )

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

        mood = snapshot.mood.axes
        axes = live_axes(mood.head, mood.private, now)
        if not axes.private_recall_open:
            return None

        candidates = self._candidate_pool(scope, now)
        if not candidates:
            return None

        criteria = tuple(
            (item.candidate_id, f"选择编号 {item.candidate_id} 对应的候选")
            for item in candidates
        ) + (("none", "没有符合条件的候选"),)
        question = ChoiceQuestion(
            name="bridge_candidate",
            instructions=(
                "只判断当前原话的处境结构、角色关系或面对的选择，是否与候选经历形成具体的跨主题相似。"
                "题材词面相同不算；没有清楚对应就选 none。只选一项，不补写或推断材料里没有的细节。"
            ),
            criteria=criteria,
        )
        request = (
            "当前私聊原话：\n" + text + "\n\n"
            "仅供比较的已授权记忆摘要：\n"
            + "\n".join(f"[{item.candidate_id}] {item.text}" for item in candidates)
        )
        try:
            answer = auxiliary.decide(
                self._decision_engine, request, (question,), data_dir=scope.data_dir,
                timeout_seconds=_BRIDGE_TIMEOUT_SECONDS,
            ).answer("bridge_candidate")
        except DecisionError:
            return None

        if answer.kind != "choice" or answer.choice in (None, "none"):
            return None
        candidate = next((item for item in candidates if item.candidate_id == answer.choice), None)
        if candidate is None:
            raise ValueError("decision engine selected an unknown bridge candidate")
        probability = dict(answer.probabilities).get(candidate.candidate_id)
        if probability is None:
            raise ValueError("decision engine omitted the selected candidate probability")
        age_days = max(0.0, (now - candidate.created_at) / 86400.0)
        if probability < time_decayed_threshold(age_days):
            return None
        return candidate

    def _candidate_pool(self, scope: TurnScope, now: float) -> tuple[BridgeRecallCandidate, ...]:
        owner = scope.write_owner_key
        owners = tuple(sorted({owner, *(key for key in scope.read_owner_keys if key)}))
        if not owners:
            return ()
        owner_slots = ",".join("?" for _ in owners)
        now_text = datetime.fromtimestamp(now, _SHANGHAI).isoformat()
        events = self._sqlite.fetchall(
            "SELECT id, summary, created_at FROM events "
            f"WHERE owner_key IN ({owner_slots}) AND tier='short' AND blacklist=0 AND asked=0 "
            "AND COALESCE(a_conflict,0)<2 AND expired_at IS NULL "
            "AND (ttl_expire IS NULL OR julianday(?)<CASE WHEN ttl_expire=curve_ttl THEN "
            "MAX(julianday(ttl_expire),julianday(COALESCE(NULLIF(last_active_at,''),"
            "NULLIF(updated_at,''),created_at))+half_life_days*log2(MAX(0.15,importance)/0.15)) "
            "ELSE julianday(ttl_expire) END) "
            "AND (read_scope='' OR (json_valid(read_scope) AND ("
            "(json_extract(read_scope,'$.kind')='owner' AND json_extract(read_scope,'$.owner') IN (" + owner_slots + ")) OR "
            "(json_extract(read_scope,'$.kind')='self' AND json_valid(source_context) "
            "AND json_extract(source_context,'$.certainty')='observed' "
            "AND json_extract(source_context,'$.visibility')='public')))) "
            "AND COALESCE(summary,'')<>'' "
            "ORDER BY COALESCE(last_active_at,created_at) DESC, id DESC LIMIT 25",
            (*owners, now_text, *owners),
        )
        videos = self._sqlite.fetchall(
            "SELECT id, bvid, title, summary, watched_at, platform, source_object_id, cid FROM video_watches "
            f"WHERE owner_key IN ({owner_slots}) AND (read_scope='' OR (json_valid(read_scope) AND ("
            "(json_extract(read_scope,'$.kind')='owner' AND json_extract(read_scope,'$.owner') IN (" + owner_slots + ")) OR "
            "(json_extract(read_scope,'$.kind')='self' AND json_valid(source_context) "
            "AND json_extract(source_context,'$.certainty')='observed' "
            "AND json_extract(source_context,'$.visibility')='public')))) "
            "AND COALESCE(summary,'')<>'' "
            "ORDER BY COALESCE(julianday(watched_at),0) DESC, id DESC LIMIT 25",
            (*owners, *owners),
        )
        personal_findings = self._sqlite.fetchall(
            "SELECT entry_id, text, created_at FROM daily_context "
            "WHERE owner_key=? AND profile_key=? AND kind=? AND status IN ('active','closed') "
            "AND expires_on>=? AND source_turn<>'' AND source_quote<>'' AND source_ref<>'' "
            "ORDER BY julianday(created_at) DESC, entry_id DESC LIMIT 25",
            (owner, scope.profile_key, KIND_PRIVATE_SHARE, sleep_day_iso(now)),
        )
        meme_owners = owners + (("",) if scope.is_maintainer else ())
        meme_slots = ",".join("?" for _ in meme_owners)
        memes = self._sqlite.fetchall(
            "SELECT id, title, meaning, created_at FROM meme_records "
            f"WHERE visibility_scope='private' AND tier='common' AND owner_key IN ({meme_slots}) "
            "AND COALESCE(meaning,'')<>'' "
            "ORDER BY COALESCE(julianday(created_at),0) DESC, id DESC LIMIT 25",
            meme_owners,
        )
        public_videos = self._sqlite.read(
            lambda conn: read_public_video_watches(
                conn, owners=(owner,), since=0.0, through=now,
                ownerless_only=True, limit=20, newest_first=True,
            )
        )

        result: list[BridgeRecallCandidate] = []
        for row in events:
            stamp = _timestamp(row["created_at"])
            summary = str(row["summary"] or "").strip()
            if stamp is not None and stamp <= now and summary:
                result.append(BridgeRecallCandidate(f"event:{int(row['id'])}", "event", summary[:400], stamp))
        for row in videos:
            stamp = _timestamp(row["watched_at"])
            title = str(row["title"] or "").strip()
            summary = str(row["summary"] or "").strip()
            if stamp is not None and stamp <= now and summary:
                identity = ":".join((str(row["platform"] or ""),
                                     str(row["source_object_id"] or row["bvid"] or "")))
                if identity.endswith(":"):
                    continue
                rendered = f"看过《{title}》：{summary[:400]}" if title else summary[:400]
                result.append(BridgeRecallCandidate(f"video:{identity}", "video", rendered, stamp))
        for row in personal_findings:
            stamp = _timestamp(row["created_at"])
            text = str(row["text"] or "").strip()
            if stamp is not None and stamp <= now and text:
                result.append(BridgeRecallCandidate(
                    f"daily:{int(row['entry_id'])}", "daily", text[:400], stamp,
                ))
        for row in memes:
            stamp = _timestamp(row["created_at"])
            title = str(row["title"] or "").strip()
            meaning = str(row["meaning"] or "").strip()
            if stamp is not None and stamp <= now and meaning:
                rendered = f"私梗「{title}」：{meaning[:300]}" if title else meaning[:300]
                result.append(BridgeRecallCandidate(f"meme:{int(row['id'])}", "meme", rendered, stamp))
        for row in public_videos:
            stamp = _timestamp(row.watched_at)
            excerpt = row.public_excerpt.strip()
            title = row.title.strip()
            if stamp is not None and stamp <= now and excerpt:
                rendered = f"自主看过的公开视频《{title}》：{excerpt[:400]}" if title else excerpt[:400]
                result.append(BridgeRecallCandidate(
                    f"video:{row.origin.platform}:{row.origin.object_id}", "video", rendered, stamp,
                ))

        result.sort(key=lambda item: (item.created_at, item.candidate_id), reverse=True)
        deduplicated: dict[str, BridgeRecallCandidate] = {}
        for item in result:
            deduplicated.setdefault(item.candidate_id, item)
        return tuple(list(deduplicated.values())[:_MAX_CANDIDATES])
