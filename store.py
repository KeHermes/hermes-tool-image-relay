"""Pure (stdlib-only) content-addressed data-URL store for hermes-tool-image-relay."""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
import threading
from pathlib import Path

IMAGE_ID_RE = r"^[A-Za-z0-9_-]{1,80}$"
_ID_PATTERN = re.compile(IMAGE_ID_RE)
_DATA_URL_PATTERN = re.compile(r"^data:image/[A-Za-z0-9.+-]+;base64,([A-Za-z0-9+/]+={0,2})$")

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"


def data_url(raw: bytes, mime: str) -> str:
    """Base64 data URL for ``raw`` with ``mime``."""
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def mime_from_magic(raw: bytes) -> str | None:
    """Detect the MIME type from magic bytes; ``None`` when the bytes are not a known image."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        return None
    head = bytes(raw)
    if head.startswith(_PNG_MAGIC):
        return "image/png"
    if head.startswith(_JPEG_MAGIC):
        return "image/jpeg"
    if head.startswith(b"GIF87a") or head.startswith(b"GIF89a"):
        return "image/gif"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return None


def _valid_data_url(text: str) -> bool:
    """True when ``text`` is a well-formed base64 image data URL with a non-empty payload."""
    match = _DATA_URL_PATTERN.fullmatch(text)
    if match is None:
        return False
    try:
        return len(base64.b64decode(match.group(1), validate=True)) > 0
    except (binascii.Error, ValueError):
        return False


class ImageStore:
    """Content-addressed store of image data URLs under ``root``."""

    def __init__(self, root: str | Path, *, max_files: int | None = None) -> None:
        self.root = Path(root)
        self.max_files = max_files

    def put(self, raw: bytes) -> tuple[str, str]:
        """Store ``raw`` and return ``(image_id, data_url)``.

        Idempotent (never rewrites an existing file) and atomic (temp file + rename). After a
        new file is written, the store is pruned to ``max_files`` oldest-first when configured.
        """
        mime = mime_from_magic(raw)
        if mime is None:
            raise ValueError("unsupported image bytes: no PNG/JPEG/GIF/WebP magic header")
        image_id = hashlib.sha256(raw).hexdigest()[:32]
        url = data_url(raw, mime)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{image_id}.dataurl"
        if not path.exists():
            tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
            try:
                tmp.write_text(url, encoding="utf-8")
                os.replace(tmp, path)
            finally:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            self._prune()
        return image_id, url

    def _prune(self) -> None:
        if not self.max_files or self.max_files <= 0:
            return
        try:
            files = list(self.root.glob("*.dataurl"))
        except OSError:
            return
        if len(files) <= self.max_files:
            return

        def key(p: Path) -> tuple[int, str]:
            try:
                return (p.stat().st_mtime_ns, p.name)
            except OSError:
                return (0, p.name)

        files.sort(key=key)
        for old in files[: max(len(files) - self.max_files, 0)]:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass

    def get(self, image_id: str) -> str | None:
        """Stored data URL for ``image_id`` or ``None`` (malformed ids never touch the filesystem)."""
        if not isinstance(image_id, str) or not _ID_PATTERN.fullmatch(image_id):
            return None
        path = self.root / f"{image_id}.dataurl"
        if not path.is_file():
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return None
        return text if _valid_data_url(text) else None
