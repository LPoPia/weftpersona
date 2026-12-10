# Hermes host patches

[简体中文](README.md) | **English**

## Honor the task's requested output format

[`delegate-output-format.patch`](delegate-output-format.patch) resolves conflicting completion instructions: when a task requests JSON or another strict format, the child returns only that format. Tasks without a requested format retain the concise completion report. Result parsing, permissions, scoring thresholds, and model-call counts are unchanged.

This patch targets Hermes checkouts containing `tools/delegate_tool_progress.py` and `_COMPLETION_INSTRUCTIONS`. Run from the **Hermes repository root**, replacing the patch path with your checkout of this repository:

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/delegate-output-format.patch
git apply /path/to/WeftPersona/patches/hermes-agent/delegate-output-format.patch
```

Restart the running Hermes process after applying the patch so new children load the updated instructions. A host with equivalent behavior needs no patch; inspect host differences if the application check fails.

The patch was checked against the pre-fix host source and reproduces the version validated with real worker replays and an independent review. See [NOTICE](../../NOTICE) for upstream attribution and licensing.

## Shared Atomic Persistence

Copy [`host/hermes_atomic.py`](../../host/hermes_atomic.py) into the Hermes source root, then apply [`atomic-file-io.patch`](atomic-file-io.patch) there:

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/atomic-file-io.patch
git apply /path/to/WeftPersona/patches/hermes-agent/atomic-file-io.patch
```

The existing public `utils` interfaces re-export the same implementation, including the primitives used by host YAML writers. Permissions, symlinks, syncing and replacement behavior remain intact. Standalone scripts can load the lightweight module without model dependencies. If the check fails, inspect the host version instead of replacing its entire `utils.py`. Skip installation when the host already provides the same module and re-exports.

## Authored text in turn hooks and delivery receipts

[`authored-user-message.patch`](authored-user-message.patch) adds an optional `authored_user_message` field to the gateway's `pre_llm_call` hook and delivery receipts. It contains the speaker's text and any available transcription of their voice, excluding quoted material and attachment descriptions. Existing `user_message` values and legacy callback signatures keep their existing contract. An empty string means the message contained no authored text, while `None` means separate authored input is unavailable. After a native admission runs from its saved input, the adapter receipt uses the session, turn and authored text from that execution.

The patch targets Hermes `48a537f1f`. Run the following commands from the **Hermes repository root** with the actual patch path, then restart Hermes. If the check fails, inspect your host version before applying.

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/authored-user-message.patch
git apply /path/to/WeftPersona/patches/hermes-agent/authored-user-message.patch
```

## Policy receipt for memory mutations

[`memory-mutation-handled.patch`](memory-mutation-handled.patch) lets a mutation policy take ownership of writes made through the built-in `memory` tool. A successful takeover returns `success: true` and `handled: true` and records successful tool metrics. Single and batch calls share this contract. Denial and approval still take precedence.

The patch is based on Hermes `b3119fef9`. Check and apply it from the Hermes repository root.

```bash
git apply --check /path/to/WeftPersona/patches/hermes-agent/memory-mutation-handled.patch
git apply /path/to/WeftPersona/patches/hermes-agent/memory-mutation-handled.patch
```

## Public prompt rendering contracts

[`prompt-rendering-contract.patch`](prompt-rendering-contract.patch) exposes the host's canonical mid-turn steering markers and skills guidance. It is based on Hermes `a56a7afef`. From `b3119fef9`, apply the [memory mutation runtime patch](memory-mutation-handled.patch) before checking and applying this patch.

## Durable inbound holds

[`durable-inbound-hold.patch`](durable-inbound-hold.patch) lets a plugin defer native messages after authenticated durable admission. Each message retains its original payload, attachments, arrival time and deduplication key while held. The patch reproduces the source tree at Hermes `b12fcf7a6` from `631204f05`. From the Hermes repository root, run `git apply --check <patch-path>` followed by `git apply <patch-path>`.

## Scheduled work before agent startup

[`personal-cron-pre-agent-gate.patch`](personal-cron-pre-agent-gate.patch) supplies a persisted job's verified execution binding to plugin gates before creating an agent. Script-only jobs follow their existing execution path. The patch reproduces the Hermes `e8f05975d` source tree from `b12fcf7a6`. Apply the durable inbound hold patch first, then check and apply this patch.

## Live gateway profile clock

[`live-profile-clock.patch`](live-profile-clock.patch) forwards wall time and live messaging activity to the active profile's callback through the existing gateway housekeeping tick. It reproduces the Hermes `920b09ca0` source tree from `e8f05975d`.

## Assemble held messages in one request

[`held-ingress-batch-wire.patch`](held-ingress-batch-wire.patch) lets the native Gateway assemble one request from an admitted batch while retaining each message's author, original time, quote and attachments. It reproduces the Hermes `7a33b5fc1` source tree from `920b09ca0`. Check and apply the gateway clock patch first.

## Release held messages together in their conversation

[`held-ingress-batch-storage.patch`](held-ingress-batch-storage.patch) claims eligible native inputs within one durable conversation queue. One execution settles the original admissions, including through the host's recovery path for uncertain completion. It reproduces the Hermes `d7b72b16d` source tree from `7a33b5fc1`. Check and apply the request assembly patch first.

## Test isolation while the primary queue is held

[`held-test-route.patch`](held-test-route.patch) routes authorized `T:` messages to a separate test conversation. The test can read permitted memory and continue across test turns while ordinary unread messages stay pending. Test replies leave the production delivery ledger and memory unchanged. Immediate Gateway command replies such as `/status` still acknowledge the command without settling a conversation turn. The patch reproduces the Hermes `85b2db0f8` source tree from `d7b72b16d`. Apply it after the batch settlement patch.

## Sleeping ingress, receipts and recovery

- [sleep-inbound-event-count.patch](sleep-inbound-event-count.patch) Preserve the original sleeping ingress events and check active personal work across routes. Apply to `85b2db0f8` to reproduce host tree `1de84d053`.

- [held-group-reply-anchor.patch](held-group-reply-anchor.patch) Use the same original author and message for a grouped reply anchor and its receipt. Apply to `1de84d053` to reproduce host tree `73939791d`.

- [held-input-pause-recovery.patch](held-input-pause-recovery.patch) Notify the affected waiters on a held-input failure and retain the result for recovery. Apply to `73939791d` to reproduce host tree `56084df28`.

- [recovered-ingress-sleep-policy.patch](recovered-ingress-sleep-policy.patch) On recovered ingress, check active conversations and personal work when evaluating the sleep policy. Apply to `56084df28` to reproduce host tree `ba0806743`.

- [held-busy-event-count.patch](held-busy-event-count.patch) Retain individual sleeping photo and queue-mode text events on a busy adapter. Apply to `ba0806743` to reproduce host tree `205c48a77`.

- [managed-cron-execution.patch](managed-cron-execution.patch) Pass a verified occurrence and neutral context to the executor registered for its profile. Ordinary jobs retain their existing prompt and delivery. Apply to `205c48a77` to reproduce `57646a0f2`.

- [bound-assistant-delivery.patch](bound-assistant-delivery.patch) Check the bound parent and its current state before sending. Project each confirmed assistant result once. Apply to `57646a0f2` to reproduce `ec7b269b7`.

- [detached-agent-tools.patch](detached-agent-tools.patch) Run explicitly permitted tools in a detached agent with separate instructions and recent reference material. Apply to `ec7b269b7` to reproduce `63f34a8c1`.

- [profile-owned-detached-turn.patch](profile-owned-detached-turn.patch) Launch detached work through its owning Gateway, using a verified parent snapshot or independent context. Apply to `63f34a8c1` to reproduce `fd0a40fa1`.

- [private-wake-context-and-reading.patch](private-wake-context-and-reading.patch) Give an authorized private wake its recent conversation context and scoped reading tools. Apply to `fd0a40fa1` to reproduce `891aabf08`.

- [background-image-generation.patch](background-image-generation.patch) Authorize background image work at the normal tool entry and use the configured image route. Apply to `891aabf08` to reproduce `745147d73`.

- [image-completion-and-delivery.patch](image-completion-and-delivery.patch) Return the checked attachment through its owning Gateway and reconcile its original delivery receipt. Apply to `745147d73` to reproduce `6f08bd53c`.

- [authored-conversation-evidence.patch](authored-conversation-evidence.patch) Read attributable same-day messages from the authorized conversation. Apply to `6f08bd53c` to reproduce `648606709`.

- [cron-execution-agent-started.patch](cron-execution-agent-started.patch) Record a deterministic `agent_started` flag in the cron execution ledger instead of inferring agent startup from elapsed time. Apply to `648606709` to reproduce `f0c157e31`.

- [profile-wake-persona-and-memory-toggle.patch](profile-wake-persona-and-memory-toggle.patch) Expose the read-only profile personality prompt contract and restricted memory provider toggle for detached wakes. Apply to `f0c157e31` to reproduce `5c38a6226`.

- [inbound-turn-now-epoch-timestamp.patch](inbound-turn-now-epoch-timestamp.patch) Pass the current `now_epoch` when formatting timestamps for delayed inbound turns. Apply to `5c38a6226` to reproduce `22e2d1767`.

- [detached-delivery-dedup-and-reasoning.patch](detached-delivery-dedup-and-reasoning.patch) Deduplicate direct background image sends by SHA-256, strip leaked `MEDIA:` tags on detached delivery, preserve `detached_assistant_delivery` in projected `api_content`, and persist detached reasoning. Apply to `22e2d1767` to reproduce `480eb2be2`.

- [background-image-worker-flock.patch](background-image-worker-flock.patch) Guard `resume_background_images` with a POSIX worker `flock` so cron processes do not interrupt active Gateway image generation. Apply to `480eb2be2` to reproduce `1e48474a3`.
