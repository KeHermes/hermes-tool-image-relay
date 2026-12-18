"""hermes-tool-image-relay — plugin glue (the only file importing Hermes).

Two middleware callbacks:

* ``tool_execution``: when the active route is vision-capable but its provider rejects images
  inside tool-result messages, intercept the ``vision_analyze`` call itself: prepare the image
  through Hermes' own vision prep (decode validation + embed-size downscale), keep the bounded
  bytes in the content-addressed store, and return plain text carrying a marker token instead
  of pixels.
* ``llm_request``: rewrite the outgoing provider request. If the route can take images, every
  contiguous run of ``tool`` messages is followed by a synthetic ``user`` message carrying the
  referenced images (merged into a following real user message so two user rows never sit in a
  row). If it cannot, marker tokens are neutralised to plain text instead of leaking raw.

The projection is a pure function of stored history (deterministic prefix bytes). Persisted
history is never touched.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any

from . import relay, store

logger = logging.getLogger(__name__)

PLUGIN_NAME = "hermes-tool-image-relay"
_DEFAULT_MAX_STORED_IMAGES = 512
_CTX: Any = None


def register(ctx: Any) -> None:
    """Hermes plugin entry point."""
    global _CTX
    _CTX = ctx
    ctx.register_middleware("tool_execution", on_tool_execution)
    ctx.register_middleware("llm_request", on_llm_request)


# --- settings / paths -------------------------------------------------------


def _setting(name: str, default: Any) -> Any:
    """One plugin setting (``plugins.entries.<id>.settings.<name>``); falls back to default."""
    try:
        getter = getattr(_CTX, "get_config", None)
        if callable(getter):
            value = getter(name, default)
            if value is not None:
                return value
    except Exception:  # noqa: BLE001 - settings must never break the hook
        logger.debug("%s: could not read setting %s", PLUGIN_NAME, name, exc_info=True)
    return default


def _enabled() -> bool:
    return bool(_setting("enabled", True))


def _store() -> store.ImageStore:
    """Image store in the plugin data dir; raises when Hermes cannot provide one."""
    from plugins.plugin_storage import plugin_data_dir

    try:
        max_files = int(_setting("max_stored_images", _DEFAULT_MAX_STORED_IMAGES))
    except (TypeError, ValueError):
        max_files = _DEFAULT_MAX_STORED_IMAGES
    return store.ImageStore(plugin_data_dir(PLUGIN_NAME) / "images", max_files=max_files)


# --- route decision ---------------------------------------------------------


def _route_flags(
    provider: str | None = None, model: str | None = None
) -> tuple[bool, bool]:
    """Return ``(supports_vision, rejects_tool_images)`` for the active (or given) route."""
    try:
        from agent.auxiliary_client import _read_main_model, _read_main_provider
        from agent.image_routing import _lookup_supports_vision
        from hermes_cli.config import load_config
        from tools import vision_tools

        provider = (provider or _read_main_provider() or "").strip()
        model = (model or _read_main_model() or "").strip()
        if not provider or not model:
            return False, False
        cfg = load_config() or {}
        supports_vision = _lookup_supports_vision(provider, model, cfg) is True
        rejects_tool_images = not vision_tools._accepts_tool_result_images(provider, model, cfg)
        return supports_vision, rejects_tool_images
    except Exception:  # noqa: BLE001 - lookup failure leaves the turn untouched
        logger.warning(
            "%s: route capability lookup failed; not relaying this turn", PLUGIN_NAME, exc_info=True
        )
        return False, False


# --- tool_execution middleware ---------------------------------------------


def _capture_image(src: str, task_id: str | None) -> tuple[bytes, str]:
    """Prepare (decode-validate + embed-size downscale) an image via Hermes' vision helpers.

    Returns ``(raw_bytes, mime)`` of the bounded data the relay will re-send each turn.
    """
    from tools import vision_tools as vt
    from tools.context import run_async

    async def capture() -> str:
        prepared = await vt._prepare_image(src, task_id or None, None, validate_decode=True)
        try:
            data_url = await vt._run_encode_on_cpu_executor(
                vt._image_to_base64_data_url, prepared.path, mime_type=prepared.mime
            )
            target = vt._resolve_embed_target_bytes()
            over_dims = await vt._run_encode_on_cpu_executor(
                vt._image_exceeds_dimension, prepared.path, vt._EMBED_MAX_DIMENSION
            )
            if len(data_url) > target or over_dims:
                data_url = await vt._resize_prepared(
                    prepared,
                    {},
                    max_base64_bytes=target,
                    max_dimension=vt._EMBED_MAX_DIMENSION,
                    force_jpeg=True,
                )
            return data_url
        finally:
            vt._unlink_quietly(prepared.path)

    url = run_async(capture())
    header, _, payload = url.partition(",")
    mime = header[len("data:") :].split(";", 1)[0] if header.startswith("data:") else "image/png"
    return base64.b64decode(payload), mime


def on_tool_execution(
    *,
    tool_name: str = "",
    args: dict[str, Any] | None = None,
    next_call: Any = None,
    task_id: str = "",
    **_kwargs: Any,
) -> Any:
    """Intercept ``vision_analyze`` and return a marker text instead of an aux description."""
    if tool_name != "vision_analyze" or not callable(next_call):
        return next_call()

    args = args if isinstance(args, dict) else {}
    if args.get("region") is not None:
        # Region crops stay on the core path (crop helpers are core internals).
        return next_call()
    image_url = args.get("image_url")
    if not isinstance(image_url, str) or not image_url.strip():
        return next_call()
    if not _enabled():
        return next_call()

    supports_vision, rejects_tool_images = _route_flags()
    if not relay.should_project(supports_vision, rejects_tool_images):
        return next_call()

    try:
        raw, mime = _capture_image(image_url, task_id or None)
        image_id, _data_url = _store().put(raw)
    except Exception:  # noqa: BLE001 - never break the turn; core path still works
        logger.warning(
            "%s: could not capture image for relay; using the normal vision path",
            PLUGIN_NAME,
            exc_info=True,
        )
        return next_call()

    payload = {
        "success": True,
        "image_loaded": True,
        "image_id": image_id,
        "mime": mime,
        "bytes": len(raw),
    }
    # The marker is stripped (and the image attached) by the llm_request middleware.
    return json.dumps(payload, ensure_ascii=False) + "\n" + relay.make_marker(image_id)


# --- llm_request middleware -------------------------------------------------


def on_llm_request(
    *,
    request: dict[str, Any] | None = None,
    provider: str | None = None,
    model: str | None = None,
    **_kwargs: Any,
) -> dict[str, Any] | None:
    """Project tool-result images into a synthetic user message on the wire only."""
    if not isinstance(request, dict) or not _enabled():
        return None
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    if not relay.has_tool_images(messages):
        return None

    supports_vision, _rejects = _route_flags(provider, model)
    if not supports_vision:
        # This route cannot see images: never leak raw marker tokens to the model.
        neutralized = relay.neutralize_tool_markers(messages)
        if neutralized == messages:
            return None
        updated = dict(request)
        updated["messages"] = neutralized
        return {
            "request": updated,
            "source": PLUGIN_NAME,
            "reason": "tool-result image markers neutralised for a non-vision route",
        }

    try:
        image_store = _store()
    except Exception:  # noqa: BLE001 - without a store we can only clean up markers
        logger.warning(
            "%s: image store unavailable; neutralising tool-result markers", PLUGIN_NAME,
            exc_info=True,
        )
        neutralized = relay.neutralize_tool_markers(messages)
        if neutralized == messages:
            return None
        updated = dict(request)
        updated["messages"] = neutralized
        return {
            "request": updated,
            "source": PLUGIN_NAME,
            "reason": "image store unavailable; tool-result markers neutralised",
        }

    projected = relay.project_messages(messages, image_store.get)
    if projected == messages:
        return None

    updated = dict(request)
    updated["messages"] = projected
    return {
        "request": updated,
        "source": PLUGIN_NAME,
        "reason": "tool-result images projected to a synthetic user message",
    }
