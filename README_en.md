<div align="center">

# WeftPersona

**A Unified Memory Metabolism, Circadian Rhythm & Inner-State Continuity Framework for Long-Lived Virtual Personas**  
Move past customer-service tone and brittle rule-books so virtual characters retain real sleep-wake rhythms, organically decaying memories, and natural emotional continuity over months of interaction.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](plugins/sanae_mem)
[![Host: Hermes Agent](https://img.shields.io/badge/Host-Hermes%20Agent-6E56CF.svg)](NOTICE)

🌐 [**简体中文**](README.md) | **English**

[**Architecture**](#overview) · [**Quick Start**](#getting-started) · [**Empirical Takeaways**](#benchmarks) · [**Docs & Source**](#documentation) · [**License**](#license)

</div>

---

> [!NOTE]
> **Origin of the Name & `sanae_*` Prefix**: *Weft* is the thread woven across the static warp—a living persona is woven turn by turn through lived episodes, lingering mood, and circadian rhythm rather than one giant static prompt. The `sanae_mem` / `sanae_*` prefix honors the first long-running reference instance (Sanae Kochiya) and preserves host-hook compatibility; persona name, partner title, role, and pronouns are fully parameterized for any custom character.

> [!WARNING]
> - **Operational Note**: Forgetting curves, staged verification, and nightly metabolism greatly reduce upkeep, but **cannot replace periodic human audits**. Back up and periodically inspect `MEMORY.md`, `USER.md`, commitments, and the SQLite database.
> - **Known Limitations (Commercial Model & Prompt Boundaries)**: This framework operates purely at inference time through context assembly and external memory without modifying model weights. Built-in deference/explanation reflexes and autoregressive repetition patterns in closed commercial models cannot be fully eliminated by prompting alone. Meanwhile, persona specs, subjectivity prompts, behavior rules, resident memories, and per-turn dynamic state all share one context window and take effect together, introducing inherent multi-prompt coupling and attention dilution—piling on more rules typically yields diminishing returns and can pull responses toward cautious, analytical phrasing.

---

<a name="overview"></a>

## 1. How It Works at a Glance

```mermaid
flowchart TB
    subgraph Prompt["1. Three-Tier Prefix-Tree Assembly"]
        P0["Tier 0 Stable Prefix (Cache-Friendly)<br/>Tools → MEMORY/USER → BEHAVIOR.md → SOUL + Persona Tail"]
        P1["Tier 1 Session Branch<br/>Wall-Clock Anchor → Carryover → Chat History"]
        P2["Tier 2 Per-Turn Ephemeral Tail (Never Persisted)<br/>Gated Recall → [The World in My Eyes] → [In My Heart Right Now]"]
        P0 --> P1 --> P2
    end

    subgraph Async["2. Post-Delivery Asynchronous Metabolism (Schema v16)"]
        A1["6-Axis Mood × First-Person Inner Voice<br/>Global Continuity · Per-Person Isolation"]
        A2["Unified Staging Buffer (memory_staging)<br/>30m/10-Turn Evidence → Fast Route → Offline Deep Review"]
        A3["Orthogonal Circadian Clock (sleep_rhythm_state)<br/>00:00–08:00 Baseline · 3-Tier Daytime Rest · Held Unreads"]
        A4["Unified-Base Detached Wakes (internal_wake / sleep_policy)<br/>Free-Think · Async Drawing · Public Isolation · Sleep Reflection"]
    end

    Prompt -->|"Platform Delivery Confirmed (DeliveryReceipt)"| Async
    Async -.->|"Carried into Next Turn"| Prompt
```

### A Day in Her Life (Morning to Night)
1. **Waking up**: Overnight sleep settles her energy in one shot, optionally carrying a soft lingering mood from last night; any messages you sent while she was asleep are handed to her in order once she wakes.
2. **Chatting during the day**:
   - Rapid short messages merge naturally, and familiar stickers are recognized on sight;
   - Right before replying, she only receives what matters right now—recent context and how she feels—which clears after the turn instead of bloating history; occasionally a spontaneous spark connects back to an old memory, or she follows up on an unfinished promise from days ago;
   - Only after your reply is confirmed delivered does the background digest it: logging episodes, continuing her inner thoughts, gently updating her impression of you, and tracking energy; unfamiliar topics become curiosity threads to look up later, and facts she jots down mid-chat wait in a holding tray to be checked against your actual words before becoming permanent memory;
   - Long chats and heavy tasks gradually tire her out; if exhausted, she can take a short nap or a daytime catch-up nap (always waking on a single message), and drawing runs in the background so your chat never freezes.
3. **Her own time between chats**: During quiet windows she follows her own schedule—looking up curiosity threads, flipping through notes, watching public videos, or sketching a picture; genuinely interesting finds stay ready to share casually later, while quiet outings end silently without spamming you. Even if a public or group exchange ruffles her feathers, the mood carries back without misdirecting defensiveness at you.
4. **Falling asleep & overnight metabolism**: She never shuts off on a rigid clock—she drifts off naturally after a quiet spell following goodnight (or sustained late-night silence). While asleep, incoming messages wait quietly unless you send a quick burst to wake her (and she can still drift back to sleep if you stop chatting). Once soundly asleep, she quietly reflects on the day and picks tomorrow's free windows, while the background metabolizes memory—fading trivia into gists, strengthening cross-day memories, demoting 45-day untouched resident notes, and archiving stalled one-off tasks.

### Four Core Building Blocks

1. **Three-Tier Prefix Assembly & Post-Delivery Settlement**: Engineering schemas and facts stay front-loaded for KV-cache reuse while `SOUL.md` + Persona anchor the recency tail. Per-turn world view and inner state are attached transiently on the wire (`ephemeral=True`) and never written into chat history. Memory and mood settle only after a confirmed `DeliveryReceipt`—failed or stale drafts never pollute state.
2. **Low-Friction Staging Buffer & Memory Lifecycle**: Foreground writes to resident memory (`USER.md` / `MEMORY.md`) never hard-block chat; they enter `memory_staging` bundled with the last 30 minutes (up to 10 turns, with cold-restart `state.db` recovery) of verified user utterances, then pass through offline fast routing and verbatim-quote deep review—filtering out self-critique, venting, and speculation. Normal memories metabolize cleanly without silent loss:

| Memory Class | Lifecycle & Demotion Rule | Silent Loss? |
|---|---|---|
| **Casual / Ordinary Episodes** | Vivid verbatim → Gist (`gist_faded`) → Deep Dormancy (`dormant`) or cold archive | No (archived to `memory-archive/` before compression) |
| **Significant / Cross-Day Episodes** | Spaced cross-day recall extends half-life via power law; nightly review promotes to `long` | No (dormant entries remain revocable on explicit recall) |
| **Resident Files (`MEMORY.md` / `USER.md`)** | Entries untouched for 45 days archive and demote to long-term episodic store (`USER.md` core identity protected) | No (demoted to long-term store + archived) |
| **Commitments / Videos / Memes** | Completed/canceled archived on close; stalled one-off tasks archive after 20 days; videos & memes (incl. text-only private memes) do not decay | No (archived before removal) |

3. **Orthogonal Circadian Clock & Real Sleep**: Energy and sleep run independently of psychological mood on a `00:00–08:00 ± 45min` baseline, persisting dynamic target sleep need at bedtime and settling energy once on overnight wake. Daytime low energy never locks an 8-hour overnight gate—instead it separates into **quiet rest**, **30–60 min short naps**, and a **3-hour deep catch-up nap**, with both naps waking on a single message and never triggering overnight reflection. Overnight sleep persists unread messages on disk with a maintainer burst-wake threshold, renders four objective wake phrasings without scripting grumpiness, and never cuts off associative recall when tired.
4. **Unified Persona Base Across Detached Wakes & Async Drawing**: Private free-think (`private_owner`), public browsing (`public_clean`), and overnight reflection (`no_outbound`) all share `build_sanae_wake_base`. `private_owner` and `no_outbound` keep resident files (`MEMORY.md` / `USER.md`) and live mood/context views, whereas `public_clean` keeps the active persona, `SOUL.md`, `BEHAVIOR.md`, and read-only public memory search without loading `USER.md`, `MEMORY.md`, or private mood/daily context views. Drawing runs asynchronously in the background with a single-line transient progress indicator; overnight reflection is physically zero-outbound with bounded read-only memory search, separating objective `journal` entries from an optional subjective `afterglow` carried gently into next morning's wake.

---

<a name="getting-started"></a>

## 2. Quick Start (Only One Extra No-Thinking Flash Model Required)

### 1. Host Runtime Boundary
Built on the `MemoryProvider` interface of [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent):
- **Stock Upstream Hermes**: SQLite storage, forgetting curves, search, meme tools, and the unified external-source contract run out of the box (video detail tools are provided by external source plugins through the contract).
- **Extended Host Contracts (`hermes_host_contracts.py`)**: Post-delivery settlement, 3-tier `ephemeral` wire isolation, persistent inbound sleep hold & mechanical wake, detached background turns, async image generation, pre-write mutation gating, and group reply controls require host-side contracts and degrade gracefully when absent (see [Host Extensions Guide](docs/en/host-extensions.md)).

### 2. Model Slots & Automatic Fallbacks (Minimum 2 Models)

| Slot | Config Key | Required? | Role | Automatic Fallback When Omitted |
|---|---|---|---|---|
| **Main Model** | `model` | **Required** | Primary chat & overnight reflection | — |
| **Fast Flash** | `auxiliary.sanae_daily_flash` | **Required (thinking off)** | Per-turn inner voice, short extraction, commitment tracking (must finish within 1–3s so the next turn never stalls) | Never falls back to main (`no_main_fallback: true`) to protect main quota |
| **Offline Deep Review** | `auxiliary.sanae_extract` | Optional | Staging verbatim verification, nightly distillation, 45-day demotion | **Automatically falls back to Main Model** (set `no_main_fallback: true` to opt out) |
| **Lightweight Decision** | `plugins.sanae_mem.decision` | Optional | Pre-turn associative recall, 6-axis mood grading, 5-way staging triage | Falls back to Flash mood grading + `spark` |

### 3. Installation & Minimal `config.yaml`
1. Copy or symlink [`plugins/sanae_mem`](plugins/sanae_mem) to `$HERMES_HOME/plugins/sanae_mem` (new databases initialize at Schema `v16`; existing `v8–v15` databases migrate on first writable open);
2. Place [`prompts/SOUL.md`](prompts/SOUL.md) and [`prompts/BEHAVIOR.md`](prompts/BEHAVIOR.md) in `$HERMES_HOME/`;
3. Add the minimal configuration (full options, group switches, and multi-platform bindings in [Plugin Reference](plugins/sanae_mem/README.md)):

```yaml
memory:
  provider: sanae_mem
  memory_enabled: false
  user_profile_enabled: false

plugins:
  enabled: [sanae_mem]
  sanae_mem:
    shadow: false
    read_gate: explicit
    semantic_backend: sqlite
    persona_name: "早苗"        # Your custom character name
    partner_name: ""            # Optional partner display name in background prompts
    partner_role: "对话伙伴"    # Relationship role
    partner_pronoun: "他"       # First-person inner voice pronoun
    memory_identity:
      platform: "qqbot"
      user_id_env: "MAINTAINER_USER_ID"

auxiliary:
  # Only required auxiliary slot: pick a fast model with thinking disabled (reasoning_effort: none)
  sanae_daily_flash:
    provider: deepseek
    model: deepseek-flash
    base_url: https://api.deepseek.com/v1
    api_mode: chat_completions
    reasoning_effort: none
  # sanae_extract and decision are optional: when omitted, sanae_extract falls back to the main model
```

External sources use one platform-independent, plugin-bound contract: general materials stay in `source_materials`, while videos remain permanently in the separate `video_watches` store. The stores do not copy or reference each other; experiences point to their record by `(store_kind, target_id)`. Background archiving is not a completed read; only a trusted receipt confirms a reading experience. Third-party source plugins can submit, confirm, query, and fetch details through the same contract. See the [plugin reference](plugins/sanae_mem/README.md).

Automatic event ingestion uses contextual model judgment to identify information type and lasting value; Python keyword lists do not decide semantic admission. Event records retain claim subject, kind, certainty, and source wording, and distinguish changed facts from corrected misunderstandings. Source material can be reused while each verified reading or viewing experience keeps its own receipt and access scope. Reading or analyzing material alone does not establish that it was read or watched.

Legacy `semantic_backend: chroma` configurations use SQLite. The existing `chroma_site_packages` setting still locates local embedding dependencies. See the [plugin reference](plugins/sanae_mem/README.md) for model and dependency paths.

---

<a name="benchmarks"></a>

## 3. Cross-Model Benchmarks & Key Engineering Takeaways

Across six-stage prompt ablations and controlled stress tests on DeepSeek V4 Pro, Kimi K3.1 Pro, GPT 6.1 Sol, and Gemini 4 Argon (full tables and raw transcripts in [Live Benchmark Samples](docs/en/benchmark-samples.md) and [Research Directions & Laws](docs/en/research-directions-and-laws.md)):

1. **Zero Concrete Emotion Words & Low-Frequency Trigger Sanitization**: Leaving even one concrete emotion word in `BEHAVIOR.md` drove 90%–100% verbatim cloning across models; sanitizing low-frequency disclaimers and therapy jargon from resident files eliminates conflict-time recitation.
2. **Front-Loaded Engineering, Tail-Anchored Soul & Single-Path Appraisal**: Replacing parallel IF-ELSE rules with sequential single-path appraisal reduced symmetric "half-apologize / half-defend" courtroom accounting to `0%`. Code enforces physical and privacy boundaries; prompts govern appraisal and tone.
3. **Control Reasoning Effort & Isolate Ticket Workflows**: Raising reasoning effort to `high` induces harmful overthinking and emergency-triage templates; `low` effort with ticket-routing instructions stripped from casual chat keeps responses grounded and natural.

---

<a name="documentation"></a>

## 4. Documentation & Source Navigation

- **[Live Benchmark Samples](docs/en/benchmark-samples.md)** — 2026-12 live-run conversation excerpts, six-axis write-side logs, and four-model known limitations
- **[How to Simulate a Living Person with LLMs](docs/en/how-to-simulate-a-living-person.md)** — Memory layering, affective dynamics, context gating, and anti-customer-service design
- **[Research Directions & Five Empirical Laws](docs/en/research-directions-and-laws.md)** — Theoretical grounding and cross-model engineering laws
- **[System Architecture](docs/en/architecture.md)** · **[Host Extensions Guide](docs/en/host-extensions.md)** · **[Plugin Reference](plugins/sanae_mem/README.md)**
- **[`prompts/SOUL.md`](prompts/SOUL.md)** · **[`prompts/BEHAVIOR.md`](prompts/BEHAVIOR.md)** · **[Persona Example](prompts/examples/persona_sanae.example.md)** · **[Host Patches](patches/hermes-agent/README_en.md)**

---

<a name="license"></a>

## 5. License & Acknowledgements

- Licensed under the [MIT License](LICENSE); host runtime interfaces build upon [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) (MIT License, see [NOTICE](NOTICE)).
- Reference character **Sanae Kochiya** originates from Team Shanghai Alice's (ZUN) *Touhou Project* and follows its derivative works guidelines.
