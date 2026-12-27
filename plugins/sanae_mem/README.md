# `sanae_mem` Plugin Reference

`sanae_mem` is the user-level Hermes `MemoryProvider` powering **WeftPersona**. SQLite (`sanae.db`, Schema `v16`) stores memory and source records. Event retrieval scores authorized SQLite vectors directly. If encoding is unavailable, search falls back to lexical matching.

## 1. Storage Layout (`$HERMES_HOME/sanae-mem/`)

| Path | Role |
|---|---|
| `sanae.db` | SQLite store (Schema `v16`) for events, general material records, and other cognitive state. `source_materials` and the permanent video store `video_watches` remain separate; experiences refer to one record using `(store_kind, target_id)`. New databases initialize at `v16`; existing `v8–v15` databases migrate on first writable open. First read-only access to older supported layouts exposes compatibility views in that connection without changing the database file. |
| `models/bge-base-zh-v1.5/` | Local embedding model files `model.onnx` and `tokenizer.json` (prefers `models/bge-base-zh-v1.5/`, falls back to `models/bge-small-zh-v1.5/`; run `storage/reencode_events.py` to re-encode existing events offline after switching models). |
| `memes/` | Original meme/sticker image bytes (`memes/chat/` holds sent thumbnails). |
| `status.json` | Component health, maintenance stages, and daily counters (locked read-modify-write). |
| `venv/` | Optional Python environment for `numpy`, `onnxruntime` and `tokenizers`. Match the Python version used by Hermes. |
| `$HERMES_HOME/memory-archive/` | Append-only cold archive written before any event compression, resident demotion, or commitment closure (`commitments-archived.jsonl`). |

## 2. Configuration (`$HERMES_HOME/config.yaml`)

Automatic event ingestion uses contextual model judgment to identify information type and lasting value; Python keyword lists do not decide semantic admission. Event records retain claim subject, kind, certainty, and source wording, and distinguish changed facts from corrected misunderstandings. Source material can be reused while each verified reading or viewing experience keeps its own receipt and access scope. Reading or analyzing material alone does not establish that it was read or watched.
Older configurations using `semantic_backend: chroma` now use SQLite. Keep `chroma_site_packages` if it points to the site-packages directory containing your embedding dependencies. Chroma is no longer required. Any existing `chroma/` directory remains untouched and may contain private text.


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
    semantic_backend: sqlite
    data_dir: ""                 # Default: <HERMES_HOME>/sanae-mem
    persona_name: "早苗"         # Source default: "AI伙伴"
    partner_name: ""
    partner_role: "对话伙伴"
    partner_pronoun: "他"
    memory_identity:
      platform: qqbot
      user_id: ""
      user_id_alt: ""
      user_id_env: "MAINTAINER_USER_ID"
      # scope_id: ""             # Optional workspace / adapter scope ID
    decision:                    # Optional lightweight decision slot
      enabled: false
      provider: gemini-decisions
      model: gemini-decision-1
      # base_url: ""             # Optional provider endpoint override
      api_key_env: SANAE_DECISION_API_KEY
      timeout_seconds: 3.0
      confidence_floor: 0.55
    maintainer_account_bindings: # Optional cross-platform maintainer DM unification
      - profile: default
        platform: slack
        scope_id: T_EXAMPLE
        user_id: U_EXAMPLE
        # user_id_alt: ""        # Optional alternate user ID
        # app_id: ""             # Optional QQ/QQBot adapter App ID alias for scope_id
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
| Source access | Plugin-bound API: `ingest_source_material`, `record_source_read`, `lookup_source_material`, `get_source_detail` | Common contract for registered plugins; authorized details are fetched on demand. |
| State | `sanae_inner_state`, `sanae_impression` | Hand-written mood/impression takes CAS priority over background updates. |

> Note: Outside the `MemoryProvider` tool table, scenario-scoped helpers are also registered where applicable: `sanae_free_think_diary` and the private detached read-only tool `sanae_notebook_read`.

## 5. External Source Contract

A registered, bound source plugin uses four operations:

- `ingest_source_material(payload, *, create_memory_event=False, importance=None)` validates and stores general materials (`store_kind='material'`) in `source_materials`. The common payload includes `source_plugin`, `platform`, `source_object_id`, `material_kind`, `privacy_scope`, `content`, and optional author, locator, processing metadata, and `segment_id`. It does not accept unconfirmed video writes (passing `store_kind='video'` returns `unconfirmed_read`).
- `record_source_read(payload, *, receipt, turn_id, channel, shared_object_id='', public_excerpt='', verification=None)` records an actual, trusted completed read and its receipt; video watches must be written through this interface into the permanent `video_watches` store and are never copied into `source_materials`. A background archive cannot be presented as a read. For public raw material, a checked original quote can be supplied as `verification={'locator': ..., 'quote': ...}`; the locator must match `raw_locator` and the exact quote must occur in `content`. Processed summaries do not qualify as verbatim evidence.
- `lookup_source_material(platform, source_object_id, *, store_kind='material', segment_id=None)` finds an authorized record by source locator and optional segment.
- `get_source_detail(store_kind, target_id)` fetches authorized details on demand. Always pass the category with the ID; equal numeric IDs in the two stores identify unrelated records.

The binding supplies plugin identity, owner, and active-authorization state; payload fields cannot claim these. Any third-party source can use the contract when installed and bound. Platform parsing and evidence collection stay in the adapter; the common layer applies the same authorization and evidence rules to every source. Lookup returns an authorized record or `None` when there is no accessible result.

Successful lookups return `store_kind`, `target_id`, `platform`, `source_object_id`, `segment_id`, `material_kind`, `processing_type`, `processing_version`, `title`, `author`, `raw_locator`, `content`, `privacy_scope`, `observed_at`, and `extra_metadata`. `ingest_source_material` and `record_source_read` return verdict dictionaries with `ok` and, on failure, a `reason`.

## 6. Module Responsibilities

- **`runtime/`**: Host `MemoryProvider` wiring, post-delivery 5-step settler (`private_delivery_settler.py`), unified staging buffer (`staging_window.py`), sleep gate (`sleep_policy.py`), and unified-base detached wakes (`internal_wake.py`, `sleep_policy.py`).
- **`cognitive/`**: 6-axis mood & physical feeling (`turn.py`), slow impressions (`state/impressions.py`), pre-turn associative recall (`state/bridge_recall.py`), daily context (`daily_context.py`) & curiosity threads (`state/curiosity.py`), and public/group aftertaste (`public_aftertaste.py`).
- **`governance/`**: Read/write gates (`read_gate.py`, `memory_guard.py`), staging review (`staging_review.py`), resident review and 45-day demotion (`resident.py`), account binding (`account_binding.py`), and group isolation (`group_scope.py`).
- **`infra/`**: Circadian rhythm & 3-tier daytime rest ledger (`sleep_rhythm.py`), auxiliary & decision clients (`auxiliary.py`, `decision_client.py`), explicit host contract bridge (`host_bridge.py`), status store (`status_store.py`), and 04:00 sleep-day clock (`clock.py`).
- **`storage/` & `domains/`**: Schema `v16` & migrations (`database.py`), forgetting curve & 3-stage collapse (`event_store.py`), SQLite retrieval (`event_recall.py`), commitments (`domains/commitments.py`), memes (`domains/memes.py`), and videos (`domains/video_memory.py`).
