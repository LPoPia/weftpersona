# WeftPersona System Architecture & Core Mechanisms

> 🌐 **Language**: [**简体中文**](../architecture.md) | **English**

This document details the component contracts, Schema `v16` data division, single-turn execution flow, and the three `v0.3` core subsystems of **WeftPersona (`sanae_mem`)**: the unified memory staging buffer, orthogonal circadian sleep clock, and unified-base detached wakes. For the underlying cognitive design principles, see [`how-to-simulate-a-living-person.md`](how-to-simulate-a-living-person.md).

---

## 1. Core Components & Host Contracts

| Component / Module | Entry Files | Exposed Tools | Responsibilities |
|---|---|---|---|
| **Main Entry & Policy Routing** | [`plugins/sanae_mem/__init__.py`](../../plugins/sanae_mem/__init__.py), [`runtime/provider.py`](../../plugins/sanae_mem/runtime/provider.py) | `sanae_mem_*`, `sanae_meme_*`, `sanae_inner_state`, `sanae_impression` | Registers the provider and turn hooks, assembles the three-tier context, and settles from verified delivery receipts. Handles DM merging, controlled-file write gates, cross-platform identity and group isolation |
| **Unified Staging Buffer** | [`runtime/staging_window.py`](../../plugins/sanae_mem/runtime/staging_window.py), [`governance/staging_review.py`](../../plugins/sanae_mem/governance/staging_review.py) | Softly wraps host `memory` tool | Routes foreground resident writes into `memory_staging` with a 30-min / 10-turn verified user utterance window (with cold-restart `state.db` recovery); background decision slot runs 5-way triage and `sanae_extract` verifies verbatim quotes before writing |
| **Circadian Clock & Real Sleep** | [`infra/sleep_rhythm.py`](../../plugins/sanae_mem/infra/sleep_rhythm.py), [`runtime/sleep_policy.py`](../../plugins/sanae_mem/runtime/sleep_policy.py) | Internal clock & inbound gate | Independent physiological energy & sleep-debt ledger (`00:00–08:00 ± 45min` baseline), 3-tier daytime rest (1-message wake), overnight persistent unread hold + maintainer burst-wake, and personal cron sleep gate |
| **Unified-Base Detached Wakes** | [`runtime/internal_wake.py`](../../plugins/sanae_mem/runtime/internal_wake.py), [`runtime/sleep_policy.py`](../../plugins/sanae_mem/runtime/sleep_policy.py) | Managed `private_wake` / `public_browse` | Shares `build_sanae_wake_base` across `private_owner`, `public_clean`, and `no_outbound`; supports 1-shot recheck on parent watermark advance, async background drawing, public isolation, and overnight reflection + next-day scheduling |
| **6-Axis Mood & Impressions** | [`cognitive/turn.py`](../../plugins/sanae_mem/cognitive/turn.py), [`cognitive/inner_state.py`](../../plugins/sanae_mem/cognitive/inner_state.py), [`cognitive/impression.py`](../../plugins/sanae_mem/cognitive/impression.py) | `sanae_inner_state`, `sanae_impression` | Collects the current mood and impressions for each turn. Confirmed delivery triggers six-axis grading and the first-person inner voice. Includes four wake sensations and keeps recall available when energy is low |
| **Forgetting Curve & Resident Demotion** | [`storage/event_store.py`](../../plugins/sanae_mem/storage/event_store.py), [`governance/resident.py`](../../plugins/sanae_mem/governance/resident.py) | Nightly maintenance & `sanae_mem_compact` | Cross-day (`≥ 12h`) spaced reactivation extends half-life via power law; ordinary episodes collapse `Vivid → gist_faded → dormant`; resident entries untouched for 45 days archive and demote to long-term episodic store |
| **Commitments, Videos & Memes** | [`domains/commitments.py`](../../plugins/sanae_mem/domains/commitments.py), [`domains/video_memory.py`](../../plugins/sanae_mem/domains/video_memory.py), [`domains/memes.py`](../../plugins/sanae_mem/domains/memes.py) | `sanae_meme_*`; video details use the source API on demand | Commitments archive before closing (stalled one-off tasks auto-archive after 20 days); videos & memes (incl. text-only private memes and SHA-256 instant sticker recognition) do not decay |

---

## 2. Source-of-Truth Data Division (Schema `v16`, Relative to `$HERMES_HOME`)

| Data Layer | Default Path | Role & Lifecycle |
|---|---|---|
| **Primary Database** | `sanae-mem/sanae.db` | Schema `v16` stores events and cognitive state. General source records live in `source_materials`; permanent video records live separately in `video_watches`. These stores never copy or reference each other's content. `source_experiences` points to exactly one owning record with `(store_kind, target_id)`. New databases initialize at `v16`; existing `v8–v15` databases migrate on first writable open. First read-only access to supported older layouts exposes compatibility views in that connection without changing the database file. |
| **Embedding model** | `sanae-mem/models/bge-small-zh-v1.5/` | Retrieval scores authorized SQLite `events.vec` values in batches. For shared events from other users, only the authorized `shared_view` is encoded. |
| **Resident Memory Files** | `memories/MEMORY.md`, `memories/USER.md` | Session-level snapshot injection; updated via offline `memory_staging` verification, with 45-day untouched entries archived and demoted to episodic storage. |
| **Policy & Subjectivity** | `BEHAVIOR.md`, `SOUL.md` | [`BEHAVIOR.md`](../../prompts/BEHAVIOR.md) sits in the front stable prefix; [`SOUL.md`](../../prompts/SOUL.md) and persona anchor the recency tail. |
| **Cold Archive** | `memory-archive/` | Append-only archive written before any event compression, resident demotion, or commitment closure (`commitments-archived.jsonl`); deletion aborts on archive failure. |

Shared foundations: `infra/atomic_io.py` owns atomic writes and file locks; `infra/clock.py` defines the `04:00` sleep day; `infra/auxiliary.py` unifies the 3-slot routing (`sanae_extract` falls back to the main model by default; `sanae_daily_flash` locks `no_main_fallback: true`); `infra/status_store.py` tracks component health and recovery clearing.

---

### Common source contract

Any installed and bound source plugin uses the same operations: `ingest_source_material(payload, *, create_memory_event=False, importance=None)` submits a record; `record_source_read(payload, *, receipt, turn_id, channel, shared_object_id='', public_excerpt='', verification=None)` records an actual read with a trusted receipt; `lookup_source_material(platform, source_object_id, *, store_kind='material', segment_id=None)` finds a reusable record; and `get_source_detail(store_kind, target_id)` fetches details on demand. Archiving in the background does not count as reading. Plugin binding supplies trusted identity and authorization; the adapter supplies the public receipt and actual evidence, with no platform-specific core branch. Verification for public raw material must use the same `raw_locator` and an exact, continuous quote present in the submitted content; a processed summary is not verbatim evidence.

General material remains in `source_materials`; permanent video records remain in the separate `video_watches` store. The stores do not copy or reference each other's content. `source_experiences` points to one record using `(store_kind, target_id)`; equal numeric IDs across stores are unrelated. Video content is never copied into the general store. See the [plugin API reference](../../plugins/sanae_mem/README.md#5-external-source-contract).

## 3. Single-Turn Flow & Three Core Subsystems

### 1. Single-Turn Execution Flow
1. **Inbound Sleep Gate & Burst Merging**: Checks `sleep_rhythm_state` first—daytime naps wake on 1 message; overnight sleep holds unread messages on disk without waking the main model until natural wake or a maintainer burst releases them atomically in order. Awake DMs merge rapid consecutive short messages and match known stickers by SHA-256 without vision calls.
2. **Pre-Turn Assembly (`pre_llm_call`)**: `Tier 0` stable prefix (tools → resident files → `BEHAVIOR.md` → `SOUL.md` + persona) stays cache-friendly; optional pre-turn associative recall runs via the decision slot; `[The World in My Eyes]` (latest impression, recent self-activities, in-flight drawing progress) and `[In My Heart Right Now]` (inner voice + objective physical feeling + morning afterglow) are attached transiently on the wire (`ephemeral=True`), never persisted into chat history.
3. **Post-Delivery 5-Step Settlement (`private_delivery_settler.py`)**: Only after a confirmed `DeliveryReceipt` does the background settle episodes (purely private episodes stay owner-only; only reusable public topics project a privacy-stripped `shared_view`) → maintainer `daily_context` → resident touches → commitments → re-mentions, 6-axis mood, first-person inner voice, impressions, and physiology energy. Failed or stale drafts write nothing.

### 2. Unified Memory Staging Buffer (`memory_staging`)
- **Why stage instead of hard-blocking**: Foreground rejections interrupt conversation flow and freeze `USER.md` when utterances land after replies.
- **How it works**: Foreground `memory(target="user"|"memory")` writes enter `memory_staging` bundled with the last 30 minutes (up to 10 turns, with cold-restart `state.db` recovery) of verified maintainer utterances. Offline, the decision slot runs 5-way triage and `sanae_extract` (falling back to the main model if unconfigured) verifies verbatim quotes with CAS protection before writing `USER.md`, `MEMORY.md`, `long` events (including sleep-reviewed self experiences), or memes (allowing text-only private memes)—silently blocking venting, speculation, and self-criticism.

### 3. Circadian Clock, 3-Tier Daytime Rest & 4 Wake Phrasings
- **Physiology Orthogonal to Mood**: Night baseline is `00:00–08:00 ± 45min` (UTC+8). Bedtime persists dynamic `sleep_need_hours` (`7.0–10.0h`), and overnight wake settles energy once via `clamp(80 + (actual_hours - need) * 10, 20, 100)` while clearing `sleep_debt_hours`. Chat costs stay low while drawing, full video watches, and deep work charge by completed event / focus block with a daily soft cap; at `energy == 0`, overflow work accelerates `sleep_debt_hours`.
- **3-Tier Daytime Rest (Never Locks 8-Hour Sleep in Daytime)**: (1) **Quiet rest** (slows drain to `~1.0/h`, no regen, no debt reduction); (2) **30–60 min short nap** (`nap`, max 2/day, 14-point daily regen cap, blocked in evening); (3) **3-hour deep catch-up nap** (`deep_nap`, max 1/day when deeply fatigued and still early, post-wake energy capped at `<= 45`). Both naps wake on **1 single message** and never trigger overnight reflection.
- **Sleep Entry & 4 Objective Wake Phrasings**: Night sleep triggers only after 15 min silence post-goodnight (canceled if chat resumes) or 60 min silence in the night window; midnight disturbances still allow drifting back to sleep after 18 min silence while accumulating sleep hours. Wake feelings render 4 strictly factual descriptions (no scripted grumpiness)—overnight natural wake, short-nap wake, 3h deep-nap interrupted wake (2-turn fade, clearing on turn 3), and midnight burst-disturbed wake (2-turn fade, clearing on turn 3)—coexisting with inner monologue.

### 4. Unified-Base Detached Wakes & Async Background Drawing
- **Shared Persona Base (`build_sanae_wake_base`)**: Cold-start `private_owner`, `public_clean`, and `no_outbound` wakes all carry the active persona prompt, `SOUL.md`, `BEHAVIOR.md`, `MEMORY.md`, `USER.md`, `[The World in My Eyes]`, and `[In My Heart Right Now]`—never stripping the character into a hollow shell.
- **Three Isolation Modes**:
  - **`private_owner`** (free-think, proactive check-ins, bedtime goodnight, drawing callbacks): carries recent DM context and uses delegated delivery; if maintainer messages advance the parent watermark mid-generation, performs at most 1 lightweight recheck to follow up naturally or drop silently (logging failures to `status.json`).
  - **`public_clean`** (public browsing): isolates only private DM transcripts and outsiders' memories, opens read-only `sanae_mem_search` / `sanae_meme_search` with zero private bindings or drawing tools, and decouples public video aftertaste from group privacy regexes.
  - **`no_outbound`** (overnight reflection): triggers 15 min into quiet overnight sleep (or `03:30` fallback; never on daytime naps), physically zero-outbound with bounded (4-step) read-only memory search and Chinese energy bands; separates objective `journal` (routed through `memory_staging` without re-ingesting recalled old memories) from an optional `afterglow` (carried gently into morning wake), and installs next-day free-think, public-browse, and bedtime-goodnight jobs with isolated error handling.
- **Async Background Drawing**: Chat and free-think drawing requests move immediately to background execution (deferring sleep while running), surface a 1-line transient status in `[The World in My Eyes]`, and deliver reliably on completion (5/day fuse for autonomous free-think).
