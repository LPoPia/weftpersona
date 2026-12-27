"""Read objective material only through the caller's current source and audience."""

from __future__ import annotations

import json
from typing import Any

from .storage.database import SOURCE_MATERIAL_CID_SQL, table_exists


def _material(
    provider: Any,
    plugin: str,
    owner_key: str,
    *,
    target_id: int | None = None,
    platform: str = "",
    source_object_id: str = "",
    segment_id: str | None = None,
) -> dict[str, Any] | None:
    conditions = ["source_plugin=?", "owner_key=?"]
    params: list[Any] = [plugin, owner_key]
    if not owner_key:
        conditions.append("privacy_scope='public'")
    if target_id is not None:
        conditions.append("id=?")
        params.append(target_id)
    else:
        conditions.append("platform=? AND source_object_id=?")
        params.extend((platform, source_object_id))
        if segment_id is not None:
            conditions.append(f"{SOURCE_MATERIAL_CID_SQL}=?")
            params.append(segment_id)
    with provider.sqlite.read_connection() as conn:
        if conn is None or not table_exists(conn, "source_materials"):
            return None
        row = conn.execute(
            f"""SELECT id AS target_id, 'material' AS store_kind, platform, source_object_id,
                       {SOURCE_MATERIAL_CID_SQL} AS segment_id,material_kind,processing_type,
                       processing_version,title,author,raw_locator,content,privacy_scope,
                       ingested_at AS observed_at,extra_metadata
                  FROM source_materials
                 WHERE {" AND ".join(conditions)}
                 ORDER BY id DESC LIMIT 1""",
            params,
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    try:
        metadata = json.loads(result["extra_metadata"])
    except (TypeError, ValueError):
        metadata = {}
    if isinstance(metadata, dict):
        metadata.pop("cid", None)
    result["extra_metadata"] = metadata if isinstance(metadata, dict) else {}
    return result


def lookup_source_material(
    provider: Any,
    platform: str,
    source_object_id: str,
    *,
    store_kind: str,
    segment_id: str | None,
    plugin: str,
    owner_key: str,
) -> dict[str, Any] | None:
    if not isinstance(platform, str) or not isinstance(source_object_id, str):
        return None
    platform, source_object_id = platform.strip().lower(), source_object_id.strip()
    if not platform or not source_object_id:
        return None
    if store_kind == "video":
        return provider.video_memory.lookup_material(
            platform,
            source_object_id,
            plugin=plugin,
            owner_key=owner_key,
            segment_id=segment_id,
        )
    if store_kind != "material":
        return None
    return _material(
        provider,
        plugin,
        owner_key,
        platform=platform,
        source_object_id=source_object_id,
        segment_id=segment_id,
    )


def get_source_detail(
    provider: Any,
    store_kind: str,
    target_id: int,
    *,
    plugin: str,
    owner_key: str,
) -> dict[str, Any] | None:
    if type(target_id) is not int or target_id < 1:
        return None
    if store_kind == "video":
        return provider.video_memory.material_detail(
            target_id, plugin=plugin, owner_key=owner_key
        )
    if store_kind != "material":
        return None
    return _material(provider, plugin, owner_key, target_id=target_id)
