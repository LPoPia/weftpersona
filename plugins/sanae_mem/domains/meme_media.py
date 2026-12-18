"""Read, validate, store, and prepare image files for meme records."""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import ipaddress
import logging
import os
import shutil
import socket
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Dict
from urllib.parse import urljoin, urlsplit

from ..infra.atomic_io import atomic_output
from ..infra.contracts import ViveMindError

logger = logging.getLogger(__name__)

try:
    Image = import_module("PIL.Image")
    ImageOps = import_module("PIL.ImageOps")
except (ImportError, OSError):
    Image = None
    ImageOps = None

CHAT_STICKER_MAX_EDGE = 300
CHAT_STICKER_COPY_VERSION = "v1"
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
FORMAT_TO_MIME = {
    "PNG": ("image/png", ".png"),
    "JPEG": ("image/jpeg", ".jpg"),
    "GIF": ("image/gif", ".gif"),
    "WEBP": ("image/webp", ".webp"),
    "BMP": ("image/bmp", ".bmp"),
}


class MemeChatCopyError(ViveMindError, RuntimeError):
    """A chat-sticker send copy cannot be prepared without violating fidelity."""


def asset_root(data_dir: str | Path) -> Path:
    return Path(data_dir) / "memes"


def asset_path(data_dir: str | Path, rel: str) -> Path:
    root = asset_root(data_dir).resolve()
    target = (root / str(rel or "")).resolve()
    if target != root and root not in target.parents:
        raise ValueError("meme asset path escapes the meme root")
    return target


MAX_IMAGE_BYTES = 20 * 1024 * 1024


def _fetch_http_image(url: str) -> bytes:
    """Fetch a bounded HTTP image, pinning each connection to validated public IPs."""
    for redirects in range(4):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("image URL must be an unauthenticated HTTP(S) URL")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        addresses = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
        if not addresses:
            raise ValueError("image host has no addresses")
        for _, _, _, _, address in addresses:
            ip = ipaddress.ip_address(address[0])
            ip = getattr(ip, "ipv4_mapped", None) or ip
            if (
                not ip.is_global
                or ip.is_loopback
                or ip.is_private
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_unspecified
                or ip.is_reserved
            ):
                raise ValueError("image URL resolves to a non-public address")

        def connect_validated(
            _address, timeout=15.0, source_address=None, *, addresses=addresses
        ):
            error = None
            for family, socktype, proto, _, address in addresses:
                sock = socket.socket(family, socktype, proto)
                try:
                    sock.settimeout(timeout)
                    if source_address:
                        sock.bind(source_address)
                    sock.connect(address)
                    return sock
                except OSError as exc:
                    error = exc
                    sock.close()
            raise error or OSError("image connection failed")

        class _ValidatedHTTPConnection(http.client.HTTPConnection):
            _create_connection: Callable[..., socket.socket]

        class _ValidatedHTTPSConnection(http.client.HTTPSConnection):
            _create_connection: Callable[..., socket.socket]

        cls = (
            _ValidatedHTTPSConnection
            if parsed.scheme == "https"
            else _ValidatedHTTPConnection
        )
        conn = cls(parsed.hostname, port, timeout=15.0)
        conn._create_connection = connect_validated
        try:
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query
            conn.request(
                "GET", path, headers={"Accept": "image/*", "User-Agent": "ViveMind"}
            )
            response = conn.getresponse()
            if response.status in {301, 302, 303, 307, 308}:
                location = response.getheader("Location")
                if redirects == 3 or not location:
                    raise ValueError("image redirect limit or missing target")
                url = urljoin(url, location)
                continue
            if response.status != 200:
                raise ValueError(f"image HTTP status {response.status}")
            length = response.getheader("Content-Length")
            if length is not None and int(length) > MAX_IMAGE_BYTES:
                raise ValueError("image exceeds maximum size")
            data = response.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise ValueError("image exceeds maximum size")
            return data
        finally:
            conn.close()
    raise ValueError("image redirect limit")


def read_source(src: str) -> bytes:
    text = str(src or "").strip()
    if not text:
        raise ValueError("image source is empty")
    if text.startswith("data:"):
        return decode_data_url(text)
    if text.startswith(("http://", "https://")):
        return _fetch_http_image(text)
    if text.lower().startswith("file://"):
        text = text[7:]
    path = Path(os.path.expanduser(text))
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    return path.read_bytes()


def decode_data_url(value: str) -> bytes:
    header, _, payload = str(value).partition(",")
    if ";base64" not in header:
        raise ValueError("image data URL must be base64-encoded")
    try:
        return base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError(f"invalid image data URL: {exc}") from exc


def validate_image(data: bytes) -> Dict[str, Any]:
    if not data:
        raise ValueError("image is empty")
    if Image is None:
        raise RuntimeError("Pillow is required for meme image storage")
    try:
        with Image.open(io.BytesIO(data)) as image:
            fmt = str(image.format or "").upper()
            if fmt not in FORMAT_TO_MIME:
                raise ValueError(f"unsupported image format: {fmt or 'unknown'}")
            image.load()
            width, height = image.size
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"cannot decode image: {exc}") from exc
    mime, ext = FORMAT_TO_MIME[fmt]
    return {"mime": mime, "ext": ext, "width": int(width), "height": int(height)}


def store_file(root: Path, data: bytes, sha256: str, ext: str) -> tuple[str, bool]:
    rel = f"{sha256[:2]}/{sha256}{ext}"
    target = root / rel
    if target.exists():
        return rel, False
    with atomic_output(target) as prepared:
        prepared.write_bytes(data)
    return rel, True


def _asset_metadata(row: Any) -> dict[str, Any]:
    return {
        "sha256": str(row["sha256"] or ""),
        "mime": str(row["mime"] or ""),
        **{field: int(row[field] or 0) for field in ("bytes", "width", "height")},
    }


def remove_file(data_dir: str | Path, rel: str) -> None:
    try:
        path = asset_path(data_dir, rel)
    except ValueError:
        return
    try:
        path.unlink(missing_ok=True)
        if path.parent != asset_root(data_dir).resolve():
            path.parent.rmdir()
    except OSError:
        logger.debug("sanae_mem: meme asset cleanup skipped for %s", rel)


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as image:
        return hashlib.file_digest(image, "sha256").hexdigest()


def copy_asset(
    data_dir: str | Path,
    archive_root: str | Path,
    record_id: int,
    asset: Any,
) -> Dict[str, Any]:
    source = asset_path(data_dir, str(asset["path"]))
    if not source.is_file():
        raise FileNotFoundError(f"meme asset missing from disk: {source}")
    target_dir = Path(archive_root) / "memes" / str(int(record_id))
    suffix = source.suffix.lower() or ".bin"
    target = target_dir / f"{int(asset['id'])}-{str(asset['sha256'])[:12]}{suffix}"
    with atomic_output(target) as prepared:
        shutil.copy2(source, prepared)
    return {
        "id": int(asset["id"]),
        "path": str(asset["path"] or ""),
        **_asset_metadata(asset),
        "archived_path": str(target),
    }


def chat_size(width: int, height: int) -> tuple[int, int]:
    longest = max(int(width), int(height))
    if longest <= CHAT_STICKER_MAX_EDGE:
        return int(width), int(height)
    scale = CHAT_STICKER_MAX_EDGE / longest
    return max(1, round(int(width) * scale)), max(1, round(int(height) * scale))


def chat_target(data_dir: str | Path, row: Any) -> Path:
    suffix = Path(str(row["path"] or "")).suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        suffix = ".jpg"
    if suffix not in IMAGE_EXTS:
        raise MemeChatCopyError(
            f"unsupported chat copy image type: {suffix or 'unknown'}"
        )
    name = (
        f"{row['sha256']}_{CHAT_STICKER_COPY_VERSION}_{CHAT_STICKER_MAX_EDGE}{suffix}"
    )
    return asset_root(data_dir) / "chat" / name


def remove_chat_copy(data_dir: str | Path, row: Any) -> None:
    try:
        target = chat_target(data_dir, row)
    except (MemeChatCopyError, ValueError, OSError):
        return
    try:
        target.unlink(missing_ok=True)
    except OSError:
        logger.debug("sanae_mem: chat copy cleanup skipped for %s", target)


def _save_gif_copy(
    image: Any, target: Path, size: tuple[int, int], resample: Any
) -> int:
    durations = []
    frames = []
    loop = image.info.get("loop")
    for index in range(int(getattr(image, "n_frames", 1) or 1)):
        image.seek(index)
        durations.append(int(image.info.get("duration", 0) or 0))
        frame = image.convert("RGBA").resize(size, resample)
        frame.putalpha(
            frame.getchannel("A").point(lambda alpha: 255 if alpha >= 128 else 0)
        )
        frames.append(frame)
    if not frames:
        raise MemeChatCopyError("GIF has no decodable frames")
    options = {"loop": loop} if loop is not None else {}
    frames[0].save(
        target,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        disposal=2,
        optimize=False,
        **options,
    )
    return len(frames)


def chat_copy(data_dir: str | Path, row: Any) -> tuple[Path, int, int]:
    if Image is None:
        raise MemeChatCopyError("Pillow is unavailable")
    source = asset_path(data_dir, str(row["path"]))
    if not source.is_file():
        raise MemeChatCopyError(f"chat copy source missing: {source}")
    try:
        opened = Image.open(source)
    except Exception as exc:
        raise MemeChatCopyError(f"chat copy source unreadable: {exc}") from exc

    with opened as source_image:
        try:
            fmt = str(source_image.format or "").upper()
            is_gif = fmt == "GIF" or source.suffix.lower() == ".gif"
            image = (
                ImageOps.exif_transpose(source_image)
                if ImageOps is not None and not is_gif
                else source_image
            )
            width, height = image.size
        except Exception as exc:
            raise MemeChatCopyError(f"chat copy source unreadable: {exc}") from exc
        if max(width, height) <= CHAT_STICKER_MAX_EDGE:
            return source, int(width), int(height)
        target = chat_target(data_dir, row)
        size = chat_size(width, height)
        if target.is_file():
            try:
                with Image.open(target) as cached:
                    if cached.size == size:
                        return target, *size
            except (ValueError, OSError):
                logger.debug(
                    "sanae_mem: regenerating unreadable sticker copy %s", target
                )

        try:
            with atomic_output(target) as prepared:
                frames = None
                if is_gif:
                    frames = _save_gif_copy(
                        image, prepared, size, Image.Resampling.LANCZOS
                    )
                else:
                    if ImageOps is None:
                        raise MemeChatCopyError("Pillow is unavailable")
                    fmt = fmt or source.suffix.lstrip(".").upper()
                    if fmt not in {"PNG", "BMP", "WEBP", "JPEG"}:
                        raise MemeChatCopyError(f"unsupported chat copy format: {fmt}")
                    resized = image.resize(size, Image.Resampling.LANCZOS)
                    options = {"quality": 90} if fmt in {"WEBP", "JPEG"} else {}
                    if fmt == "JPEG":
                        resized = resized.convert("RGB")
                        options["optimize"] = True
                    resized.save(prepared, format=fmt, **options)
                with Image.open(prepared) as check:
                    if frames is not None:
                        if int(getattr(check, "n_frames", 1) or 1) != frames:
                            raise MemeChatCopyError("GIF chat copy lost frames")
                        if max(check.size) > CHAT_STICKER_MAX_EDGE:
                            raise MemeChatCopyError(
                                "GIF chat copy exceeds sticker size limit"
                            )
                    if check.size != size:
                        raise MemeChatCopyError(
                            f"chat copy size mismatch: expected {size}, got {check.size}"
                        )
        except MemeChatCopyError:
            raise
        except Exception as exc:
            raise MemeChatCopyError(f"chat copy write failed: {exc}") from exc
    return target, *size
