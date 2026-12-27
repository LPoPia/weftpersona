from __future__ import annotations

import json
from typing import Any

DEFAULT_PERSONA_NAME = "AI伙伴"
DEFAULT_PARTNER_ROLE = "对话伙伴"

PROVIDER_CONFIG_SCHEMA: list[dict[str, Any]] = [
    {
        "key": "decision",
        "type": "object",
        "description": "Optional closed-choice endpoint for mood assessment and private recall",
        "default": {},
        "properties": {
            "enabled": {"type": "boolean", "default": False},
            "provider": {
                "type": "string",
                "choices": ["gemini-decisions", "jev", "custom-decisions"],
            },
            "model": {"type": "string"},
            "base_url": {"type": "string", "description": "Provider endpoint override"},
            "api_key_env": {
                "type": "string",
                "description": "Name of the dedicated key environment variable",
            },
            "timeout_seconds": {"type": "number", "default": 3.0},
            "confidence_floor": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "default": 0.55,
            },
        },
    },
    {
        "key": "shadow",
        "description": (
            "Manual operator switch: write memories but suppress recall "
            "(never engaged automatically)"
        ),
        "type": "boolean",
        "default": False,
    },
    {
        "key": "read_gate",
        "description": "Recall gate",
        "default": "explicit",
        "choices": ["explicit", "scheduled"],
    },
    {
        "key": "inject_max_chars",
        "description": "Maximum recalled context characters",
        "type": "integer",
        "default": 400,
        "minimum": 1,
        "maximum": 400,
    },
    {
        "key": "daily_scheduled_asks",
        "description": "Daily scheduled recall limit",
        "type": "integer",
        "default": 2,
        "minimum": 0,
    },
    {
        "key": "gap_continue",
        "description": "Offer one natural continuation cue after a long gap or on a new session",
        "type": "boolean",
        "default": True,
    },
    {
        "key": "gap_threshold_hours",
        "description": "Hours of inactivity before offering a continuation cue",
        "type": "number",
        "default": 2,
        "minimum": 1,
    },
    {
        "key": "emotion_ttl_days",
        "description": "TTL days for emotion/relation auto-captured events",
        "type": "integer",
        "default": 90,
        "minimum": 1,
    },
    {
        "key": "expiry_review_days",
        "description": "Days an expired short event remains available for recognition",
        "type": "integer",
        "default": 30,
        "minimum": 1,
    },
    {
        "key": "expiring_importance_decay",
        "description": "Daily importance multiplier for expired short events",
        "type": "number",
        "default": 0.9,
        "minimum": 0,
        "maximum": 1,
    },
    {
        "key": "expiring_importance_floor",
        "description": "Minimum importance retained while an expired short event awaits recognition",
        "type": "number",
        "default": 0.4,
        "minimum": 0,
        "maximum": 1,
    },
    {
        "key": "distill_threshold",
        "description": "Minimum importance for daily distillation",
        "type": "number",
        "default": 0.6,
        "minimum": 0,
        "maximum": 1,
    },
    {
        "key": "distill_daily_cap",
        "description": "Maximum distilled memories per day",
        "type": "integer",
        "default": 2,
        "minimum": 0,
    },
    {
        "key": "semantic_backend",
        "description": "SQLite semantic storage (legacy chroma selection accepted)",
        "default": "sqlite",
        "choices": ["chroma", "sqlite"],
    },
    {
        "key": "data_dir",
        "description": "Operational override for the default <home>/sanae-mem data directory",
        "type": "string",
        "default": "",
    },
    {
        "key": "memory_identity",
        "description": (
            "Trusted fixed maintainer identity for daily context. Deployment copies the "
            "existing platform/user_id/user_id_alt identity; user_id_env may name an "
            "existing environment variable. Empty means daily context is disabled; "
            "there is no first/current-sender fallback."
        ),
        "type": "object",
        "default": {},
        "properties": {
            "platform": {"type": "string", "default": ""},
            "user_id": {"type": "string", "default": ""},
            "user_id_alt": {"type": "string", "default": ""},
            "user_id_env": {"type": "string", "default": ""},
            "scope_id": {"type": "string", "default": ""},
        },
    },
    {
        "key": "maintainer_account_bindings",
        "description": (
            "Trusted list of the maintainer's own accounts on Slack, Discord, QQ or QQBot. "
            "Each entry needs platform and user_id (or user_id_alt); Slack also needs its "
            "workspace scope_id, and QQ/QQBot needs the adapter's App ID in scope_id (app_id is "
            "accepted too). Discord user IDs are global. profile defaults to the active/default "
            "profile. Bound accounts read and write the same private memory as memory_identity "
            "in a verified one-to-one chat; in a group they only mark the same person. Nicknames "
            "and message text never bind an account."
        ),
        "type": "array",
        "default": [],
        "items": {
            "type": "object",
            "properties": {
                "platform": {"type": "string", "default": ""},
                "user_id": {"type": "string", "default": ""},
                "user_id_alt": {"type": "string", "default": ""},
                "scope_id": {"type": "string", "default": ""},
                "app_id": {"type": "string", "default": ""},
                "profile": {"type": "string", "default": ""},
            },
        },
    },
    {
        "key": "chroma_site_packages",
        "description": "Legacy setting for the local embedding dependency search path",
        "type": "string",
        "default": "",
    },
    {
        "key": "nightly_journal",
        "description": "Write one private MEMORY.md entry at 23:00 Asia/Shanghai (requires memory_identity)",
        "type": "boolean",
        "default": False,
    },
    {
        "key": "free_think",
        "description": (
            "Run private reflections daily at 10:00, 16:00 and 22:00 Asia/Shanghai "
            "with web and memory search and local-only delivery (requires memory_identity)"
        ),
        "type": "boolean",
        "default": False,
    },
    {
        "key": "persona_name",
        "description": "Persona display name used in auxiliary extraction and inner-state prompts",
        "type": "string",
        "default": DEFAULT_PERSONA_NAME,
    },
    {
        "key": "partner_name",
        "description": "Optional display name of the primary partner/user in auxiliary prompts",
        "type": "string",
        "default": "",
    },
    {
        "key": "partner_role",
        "description": "Relationship role of the primary partner/user in auxiliary prompts",
        "type": "string",
        "default": DEFAULT_PARTNER_ROLE,
    },
    {
        "key": "partner_pronoun",
        "description": "Third-person pronoun for the primary partner/user in first-person thoughts",
        "default": "他",
        "choices": ["他", "她"],
    },
    {
        "key": "group_context",
        "description": (
            "Per-group short-term context and memory switches: defaults plus per-group "
            "overrides keyed by profile/platform/scope_id/chat_id. "
            "unmentioned_interval_seconds is the per-group minimum wait between non-addressed "
            "replies (default 30; 0 means no wait); it is independent of the three switches."
        ),
        "type": "object",
        "default": {
            "defaults": {
                "short_term_shared": False,
                "long_term_memory": False,
                "allow_unmentioned_reply": False,
                "unmentioned_interval_seconds": 30,
            },
            "overrides": {},
        },
    },
]
_INLINE_KEYS = frozenset(
    {
        "persona_name",
        "partner_name",
        "partner_role",
        "read_gate",
        "nightly_journal",
        "free_think",
        "shadow",
    }
)


def _build_host_config_schema() -> Any:
    try:
        from plugins.memory.config_schema import (
            KIND_BOOL,
            KIND_JSON,
            KIND_NUMBER,
            KIND_SELECT,
            KIND_TEXT,
            STORAGE_FLAT_JSON,
            ProviderConfigSchema,
            ProviderField,
            ProviderFieldOption,
        )
    except ImportError:
        return None

    fields = []
    for item in PROVIDER_CONFIG_SCHEMA:
        key = str(item["key"])
        label = key.replace("_", " ").title()
        description = str(item.get("description") or "")
        raw_default = item.get("default", "")
        choices = item.get("choices")
        raw_type = str(item.get("type") or "")
        options = ()
        if choices:
            kind = KIND_SELECT
            default = str(raw_default)
            options = tuple(
                ProviderFieldOption(value=str(choice), label=str(choice))
                for choice in choices
            )
        elif raw_type == "boolean":
            kind = KIND_BOOL
            default = "true" if bool(raw_default) else "false"
        elif raw_type in ("integer", "number"):
            kind = KIND_NUMBER
            default = str(raw_default)
        elif raw_type in ("object", "array"):
            kind = KIND_JSON
            default = json.dumps(raw_default, ensure_ascii=False)
        else:
            kind = KIND_TEXT
            default = str(raw_default)
        fields.append(
            ProviderField(
                key=key,
                label=label,
                kind=kind,
                default=default,
                description=description,
                options=options,
                inline=key in _INLINE_KEYS,
            )
        )
    return ProviderConfigSchema(
        name="sanae_mem",
        label="ViveMind (sanae_mem)",
        storage=STORAGE_FLAT_JSON,
        fields=tuple(fields),
    )


CONFIG_SCHEMA = _build_host_config_schema()
