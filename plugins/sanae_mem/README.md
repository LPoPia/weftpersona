# `sanae_mem` Plugin Reference

`sanae_mem` is the user-level Hermes `MemoryProvider` powering **WeftPersona**. SQLite (`sanae.db`, Schema `v12`) is the authoritative store; Chroma is an optional semantic index that fails open to SQLite vectors if unavailable.

## 1. Storage Layout (`$HERMES_HOME/sanae-mem/`)

| Path | Role |
|---|---|
| `sanae.db` | Authoritative SQLite store (Schema `v12`: `events`, `inner_state_revisions`, `inner_state_shared`, `impression_revisions`, `daily_context`, `commitments`, `video_watches`, `meme_records`/`meme_assets`, `memory_staging`, `sleep_rhythm_state`, `sleep_wake_claims`, `maintainer_account_bindings`, FTS tables). New DBs initialize at `v12`; existing `v8–v11` DBs migrate idempotently on first writable open. |
| `chroma/` | Optional Chroma vector index (`bge-small-zh-v1.5`), rebuildable from SQLite. |
| `memes/` | Original meme/sticker image bytes (`memes/chat/` holds sent thumbnails). |
| `status.json` | Component health, maintenance stages, and daily counters (locked read-modify-write). |
| `venv/` | Optional isolated Python venv for Chroma (`chromadb==1.5.9` + matching OpenTelemetry pins). |
| `$HERMES_HOME/memory-archive/` | Append-only cold archive written before any event compression, resident demotion, or commitment closure (`commitments-archived.jsonl`). |

## 2. Configuration (`$HERMES_HOME/config.yaml`)

Full key schema lives in [`config_schema.py`](config_schema.py). Disable Hermes built-in memory stores when running `sanae_mem` across DMs and groups:

```yaml
memory:
  provider: sanae_mem
  memory_enabled: false
  user_profile_enabled: false

plugins:
  enabled: [sanae_mem]
  sanae_mem:
    shadow: false                # Manual operator switch; never enabled automatically
    nightly_journal: false       # Enable overnight reflection & next-day scheduling
    free_think: false            # Enable private free-think & bedtime goodnight wakes
    read_gate: explicit          # explicit | scheduled
    semantic_backend: chroma     # chroma | sqlite
    data_dir: ""                 # Default: <HERMES_HOME>/sanae-mem
    persona_name: "早苗"
    partner_name: ""
    partner_role: "对话伙伴"
    partner_pronoun: "他"
    memory_identity:
      platform: qqbot
      user_id: ""
      user_id_alt: ""
      user_id_env: "MAINTAINER_USER_ID"
    decision:                    # Optional lightweight decision slot
      enabled: false
      provider: gemini-decisions
      model: gemini-decision-1
      api_key_env: SANAE_DECISION_API_KEY
      timeout_seconds: 3.0
      confidence_floor: 0.55
    maintainer_account_bindings: # Optional cross-platform maintainer DM unification
      - profile: default
        platform: slack
        scope_id: T_EXAMPLE
        user_id: U_EXAMPLE
    group_context:               # All 3 group switches default to false
      defaults:
        short_term_shared: false
        long_term_memory: false
        allow_unmentioned_reply: false
        unmentioned_interval_seconds: 30
      overrides:
        "default/slack/T_EXAMPLE/C_EXAMPLE":
          long_term_memory: true

auxiliary:
  # Required fast slot (must disable thinking: reasoning_effort: none; never falls back to main)
  sanae_daily_flash:
    provider: deepseek
    model: deepseek-flash
    base_url: https://api.deepseek.com/v1
    api_mode: chat_completions
    reasoning_effort: none
  # Optional offline deep review slot (omitting it falls back to the main model automatically;
  # set no_main_fallback: true to prevent falling back to the main model)
  # sanae_extract:
  #   provider: deepseek
  #   model: deepseek-v4-pro
  #   reasoning_effort: low
  #   no_main_fallback: true
```

## 3. Auxiliary Slots & Fallback Rules

- **`sanae_daily_flash` (required)**: High-frequency inner monologue, short daily extraction, and mood-grading fallback. Registered with `no_main_fallback: true` and `reasoning_effort: none`.
- **`sanae_extract` (optional)**: Low-frequency offline deep review (`memory_staging` verbatim verification, nightly distillation, 45-day resident demotion). Registered without `no_main_fallback`, so when unconfigured it falls back to the main model automatically.
- **`decision` (optional)**: Pre-turn associative recall, 6-axis mood grading, and 5-way staging triage. When disabled or missing its API key, degrades to Flash mood grading + `spark`.

## 4. Registered Tools

| Group | Tools | Notes |
|---|---|---|
| Memory | `sanae_mem_add`, `sanae_mem_search`, `sanae_mem_forget`, `sanae_mem_compact`, `sanae_mem_marked_promoted`, `sanae_mem_distill`, `sanae_mem_review`, `sanae_mem_report_false_trigger` | Cross-person reads strictly match `shared_view`; foreground `memory(target="user"|"memory")` routes through `memory_staging`. |
| Memes | `sanae_meme_save`, `sanae_meme_search`, `sanae_meme_update`, `sanae_meme_delete` | SHA-256 instant image hit (zero vision cost) and text-only private memes. |
| Video | `sanae_video_detail` | On-demand full analysis/subtitles from `video_watches`. |
| State | `sanae_inner_state`, `sanae_impression` | Hand-written mood/impression takes CAS priority over background updates. |

## 5. Module Responsibilities

- **`plugin_entry.py` & `runtime/`**: Host `MemoryProvider` wiring, post-delivery 5-step settler (`private_delivery_settler.py`), unified staging buffer (`staging_window.py`, `staging_settlement.py`), sleep gate (`sleep_policy.py`), and unified-base detached wakes (`internal_wake.py`, `night_wake.py`, `night_intent.py`).
- **`cognitive/`**: 6-axis mood & physical feeling (`state/mood_slot.py`), slow impressions (`impression.py`), pre-turn associative recall (`state/bridge_recall.py`), daily context & curiosity threads (`daily_semantics.py`), and public/group aftertaste (`public_aftertaste.py`).
- **`governance/`**: Read/write gates (`read_gate.py`, `memory_guard.py`, `llm_guard.py`), staging review (`staging_review.py`), 45-day resident demotion (`resident.py`), account binding (`account_binding.py`), and group isolation (`group_scope.py`).
- **`infra/`**: Circadian rhythm & 3-tier daytime rest ledger (`sleep_rhythm.py`), auxiliary & decision clients (`auxiliary.py`, `decision_client.py`), explicit host contract bridge (`host_bridge.py`), status store (`status_store.py`), and 04:00 sleep-day clock (`clock.py`).
- **`storage/` & `domains/`**: Schema `v12` & migrations (`database.py`), forgetting curve & 3-stage collapse (`curve.py`), SQLite/Chroma retrieval (`retrieval.py`), commitments (`domains/commitments.py`), memes (`domains/memes.py`), and videos (`domains/video_memory.py`).
