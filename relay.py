"""Pure (stdlib-only) wire-projection logic for hermes-tool-image-relay.

A tool result may carry an image in two forms:
  * a text marker ``[[hermes-tool-image-relay:<image_id>]]`` resolved through a lookup, or
  * inline ``image_url`` content parts (multimodal tool-result envelope).

``project_messages`` moves either form out of the ``tool`` message and into ONE synthetic
``user`` message appended right after the contiguous run of tool messages. The transformation is
a pure function of the stored history, so every request builds the same prefix bytes.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterable
from typing import Any

MARKER_PREFIX = "[[hermes-tool-image-relay:"
MARKER_SUFFIX = "]]"
SYNTHETIC_USER_TEXT = (
    "Image(s) below were attached automatically from a tool result, not uploaded by the user:"
)
IMAGE_ID_RE = r"^[A-Za-z0-9_-]{1,80}$"

_MARKER_PATTERN = re.compile(
    re.escape(MARKER_PREFIX) + r"([A-Za-z0-9_-]{1,80})" + re.escape(MARKER_SUFFIX)
)
_UNAVAILABLE_TEXT = "[image unavailable]"


def make_marker(image_id: str) -> str:
    """Return the marker token that references ``image_id``."""
    return f"{MARKER_PREFIX}{image_id}{MARKER_SUFFIX}"


def find_markers(text: str) -> list[str]:
    """Every valid marker image id in ``text``, in order of appearance (duplicates kept)."""
    return [match.group(1) for match in _MARKER_PATTERN.finditer(text)]


def clean_tool_text(text: str) -> str:
    """Remove every valid marker from ``text`` and strip the remainder.

    Text with no valid marker is returned untouched (exact original string).
    """
    if not _MARKER_PATTERN.search(text):
        return text
    return _MARKER_PATTERN.sub("", text).strip()


def split_content(content: Any) -> tuple[str, list[dict[str, Any]]]:
    """Split OpenAI-style message content into ``(text, image_parts)``.

    ``str`` -> ``(content, [])``; ``list`` -> text parts joined by newlines plus shallow copies of
    the ``image_url`` parts (other part types ignored); anything else -> ``("", [])``.
    """
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []

    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif kind == "image_url":
            images.append(copy.copy(part))
    return "\n".join(texts), images


def build_image_part(data_url: str) -> dict[str, Any]:
    """One OpenAI chat-completions ``image_url`` content part."""
    return {"type": "image_url", "image_url": {"url": data_url}}


def build_synthetic_user_message(image_parts: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The single synthetic user message that carries tool-result images."""
    parts = list(image_parts)
    if not parts:
        raise ValueError("build_synthetic_user_message requires at least one image part")
    return {
        "role": "user",
        "content": [{"type": "text", "text": SYNTHETIC_USER_TEXT}, *parts],
    }


def has_tool_images(messages: list[dict[str, Any]]) -> bool:
    """True when any ``tool`` message carries a valid marker or an inline image part."""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        text, images = split_content(message.get("content"))
        if images or _MARKER_PATTERN.search(text):
            return True
    return False


def neutralize_tool_markers(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a copy with every valid marker inside ``tool`` messages replaced by text.

    Used when the active route cannot take images: the raw marker token never reaches a model.
    """
    result = copy.deepcopy(messages)
    for message in result:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = _MARKER_PATTERN.sub(_UNAVAILABLE_TEXT, content)
        elif isinstance(content, list):
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") == "text"
                    and isinstance(part.get("text"), str)
                ):
                    part["text"] = _MARKER_PATTERN.sub(_UNAVAILABLE_TEXT, part["text"])
    return result


def has_markers_deep(obj: Any) -> bool:
    """True when any string anywhere inside ``obj`` contains a valid marker token."""
    if isinstance(obj, str):
        return bool(_MARKER_PATTERN.search(obj))
    if isinstance(obj, dict):
        return any(has_markers_deep(value) for value in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(has_markers_deep(value) for value in obj)
    return False


def neutralize_markers_deep(obj: Any) -> Any:
    """Copy of ``obj`` with every valid marker inside any string replaced by plain text.

    Used for wire shapes the relay cannot project into (Anthropic tool_result blocks, Codex
    Responses ``input`` items): the raw marker token never reaches a model.
    """
    if isinstance(obj, str):
        return _MARKER_PATTERN.sub(_UNAVAILABLE_TEXT, obj)
    if isinstance(obj, dict):
        return {key: neutralize_markers_deep(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [neutralize_markers_deep(value) for value in obj]
    return copy.deepcopy(obj)


def _merge_into_user_message(
    message: dict[str, Any], image_parts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Absorb ``image_parts`` into an existing user message (avoids two user rows in a row)."""
    merged = copy.deepcopy(message)
    content = merged.get("content")
    if isinstance(content, str):
        parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
    elif isinstance(content, list):
        parts = copy.deepcopy(content)
    else:
        parts = []
    parts.append({"type": "text", "text": SYNTHETIC_USER_TEXT})
    parts.extend(image_parts)
    merged["content"] = parts
    return merged


def project_messages(
    messages: list[dict[str, Any]], lookup: Callable[[str], str | None]
) -> list[dict[str, Any]]:
    """Project tool-result images into one synthetic user message per contiguous tool run.

    ``messages`` is never mutated. For each contiguous run of ``role == "tool"`` messages that
    contains marker references or inline ``image_url`` parts, the images are removed from the tool
    text and collected; one synthetic user message is appended right after the last message of the
    run. Unresolvable markers become the literal text ``[image unavailable]``.
    """
    result: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    for message in messages:
        if not isinstance(message, dict):
            if pending:
                result.append(build_synthetic_user_message(pending))
                pending = []
            result.append(copy.deepcopy(message))
            continue

        if message.get("role") == "tool":
            text, inline_images = split_content(message.get("content"))
            matches = list(_MARKER_PATTERN.finditer(text))
            if matches or inline_images:
                pieces: list[str] = []
                cursor = 0
                for match in matches:
                    pieces.append(text[cursor : match.start()])
                    data_url = lookup(match.group(1))
                    if data_url:
                        pending.append(build_image_part(data_url))
                        pieces.append("")
                    else:
                        pieces.append(_UNAVAILABLE_TEXT)
                    cursor = match.end()
                pieces.append(text[cursor:])
                projected = copy.deepcopy(message)
                projected["content"] = "".join(pieces).strip()
                pending.extend(inline_images)
                result.append(projected)
            else:
                result.append(copy.deepcopy(message))
            continue

        if pending:
            if message.get("role") == "user":
                result.append(_merge_into_user_message(message, pending))
                pending = []
                continue
            result.append(build_synthetic_user_message(pending))
            pending = []
        result.append(copy.deepcopy(message))

    if pending:
        result.append(build_synthetic_user_message(pending))
    return result


def should_project(
    supports_vision: bool, rejects_tool_images: bool, enabled: bool = True
) -> bool:
    """True only when the active model sees images but its provider rejects them in tool results."""
    return bool(enabled and supports_vision and rejects_tool_images)
