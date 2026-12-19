"""hermes-tool-image-relay — plugin glue (the only file importing Hermes).

Two middleware callbacks:

* ``tool_execution``: when the active route is vision-capable, speaks the OpenAI chat-completions
  wire, and its provider rejects images inside tool-result messages, intercept the
  ``vision_analyze`` call itself: prepare the image through Hermes' own vision prep (decode
  validation + embed-size downscale), keep the bounded bytes in the content-addressed store, and
  return plain text carrying a marker token instead of pixels.
* ``llm_request``: rewrite the outgoing provider request. If the wire is chat-completions, every
  contiguous run of ``tool`` messages is followed by a synthetic ``user`` message carrying the
  referenced images (merged into a following real user message so two user rows never sit in a
  row). For any other wire shape (Anthropic tool_result blocks, Codex Responses ``input``) or a
  route that cannot take images, marker tokens are replaced by plain text instead of leaking raw.

The projection is a pure function of stored history (deterministic prefix bytes). Persisted
history is never touched.

Because a ``tool_execution`` callback short-circuits ``next_call()``, vision_analyze calls do not
run later-registered tool_execution middleware / the core executor while interception is active.
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any

from . import relay, store

logger = logging.getLogger(__name__)

PLUGIN_NAME = "hermes-tool-image-relay"
_CHAT_WIRE = "chat_completions"
_DEFAULT_MAX_STORED_IMAGES = 512
_CTX: Any = None
_WARNED: set[str] = set()


def register(ctx: Any) -> None:
    """Hermes plugin entry point."""
    global _CTX
    _CTX = ctx
    ctx.register_middleware("tool_execution", on_tool_execution)
    ctx.register_middleware("llm_request", on_llm_request)


# --- settings / paths -------------------------------------------------------


def _plugin_name() -> str:
    """Manifest name of the installed plugin (falls back to the canonical name)."""
    ctx = _CTX
    if ctx is None:
        return PLUGIN_NAME
    for attr in ("plugin_id", "name"):
        value = getattr(ctx, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    manifest = getattr(ctx, "manifest", None)
    value = getattr(manifest, "name", None) if manifest is not None else None
    if isinstance(value, str) and value.strip():
        return value.strip()
    return PLUGIN_NAME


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
    return store.ImageStore(plugin_data_dir(_plugin_name()) / "images", max_files=max_files)


def _warn_once(key: str, message: str) -> None:
    """Log ``message`` once per process (capability lookups run on every tool call / request)."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    logger.warning("%s: %s", PLUGIN_NAME, message)


# --- route decision ---------------------------------------------------------


def _main_route() -> tuple[str, str]:
    """``(provider, model)`` of the active main route (runtime switch first, then config)."""
    from agent.auxiliary_client import _read_main_model, _read_main_provider

    return (_read_main_provider() or "").strip(), (_read_main_model() or "").strip()


def _route_flags(
    provider: str | None = None, model: str | None = None
) -> tuple[bool, bool]:
    """Return ``(supports_vision, rejects_tool_images)`` for the active (or given) route."""
    try:
        from agent.image_routing import _lookup_supports_vision
        from hermes_cli.config import load_config
        from tools import vision_tools

        if not provider or not model:
            provider, model = _main_route()
        if not provider or not model:
            return False, False
        cfg = load_config() or {}
        supports_vision = _lookup_supports_vision(provider, model, cfg) is True
        rejects_tool_images = not vision_tools._accepts_tool_result_images(provider, model, cfg)
        return supports_vision, rejects_tool_images
    except Exception:  # noqa: BLE001 - lookup failure leaves the turn on the core path
        _warn_once(
            "route-flags",
            "route capability lookup failed; relay disabled for this process (core vision path stays active)",
        )
        return False, False


def _active_api_mode(provider: str | None = None, model: str | None = None) -> str | None:
    """Wire protocol of the active (or given) route, e.g. ``chat_completions``.

    Returns ``None`` when it cannot be resolved (callers must treat that as "do not relay").
    """
    try:
        from hermes_cli.model_switch import model_derived_api_mode
        from hermes_cli.providers import determine_api_mode

        if not provider or not model:
            provider, model = _main_route()
        if not provider or not model:
            return None
        derived = model_derived_api_mode(provider, model)
        if derived:
            return str(derived)
        base_url = ""
        try:
            from agent.auxiliary_client import _read_main_field

            base_url = _read_main_field("base_url", readonly=False) or ""
        except Exception:  # noqa: BLE001 - base_url only feeds the fallback classifier
            base_url = ""
        return str(determine_api_mode(provider, base_url or "", model=model) or _CHAT_WIRE)
    except Exception:  # noqa: BLE001 - unknown wire → stay on the core path
        _warn_once(
            "api-mode",
            "could not resolve the active api_mode; leaving vision_analyze on the core path",
        )
        return None


def _can_relay() -> bool:
    """Interception gate: vision-capable, provider rejects tool images, chat-completions wire."""
    supports_vision, rejects_tool_images = _route_flags()
    if not relay.should_project(supports_vision, rejects_tool_images):
        return False
    return _active_api_mode() == _CHAT_WIRE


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
            hard_limit = getattr(vt, "_MAX_BASE64_BYTES", None)
            if isinstance(hard_limit, int) and hard_limit > 0 and len(data_url) > hard_limit:
                raise ValueError(
                    f"prepared image exceeds Hermes' hard data-URL limit ({len(data_url)} > {hard_limit})"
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
    if not _can_relay():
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


def _scrubbed(request: dict[str, Any], container: Any, key: str) -> dict[str, Any] | None:
    """Neutralise markers in ``container``; returns the updated request or ``None``."""
    scrubbed = relay.neutralize_markers_deep(container)
    if scrubbed == container:
        return None
    updated = dict(request)
    updated[key] = scrubbed
    return updated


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
    is_chat_wire = isinstance(messages, list) and any(
        isinstance(message, dict) and message.get("role") == "tool" for message in messages
    )
    container = messages if isinstance(messages, list) else request.get("input")
    container_key = "messages" if isinstance(messages, list) else "input"
    if container is None or not relay.has_markers_deep(container):
        return None

    if is_chat_wire:
        supports_vision, _rejects = _route_flags(provider, model)
        if supports_vision:
            image_store: store.ImageStore | None = None
            try:
                image_store = _store()
            except Exception:  # noqa: BLE001 - without a store we can only clean up markers
                logger.warning(
                    "%s: image store unavailable; neutralising tool-result markers",
                    PLUGIN_NAME,
                    exc_info=True,
                )
            if image_store is not None:
                projected = relay.project_messages(messages, image_store.get)
                if projected != messages:
                    updated = dict(request)
                    updated["messages"] = projected
                    return {
                        "request": updated,
                        "source": PLUGIN_NAME,
                        "reason": "tool-result images projected to a synthetic user message",
                    }

    # Non-chat wire shape (Anthropic tool_result blocks, Codex Responses input) or a route that
    # cannot see images: never leak raw marker tokens to the model.
    updated = _scrubbed(request, container, container_key)
    if updated is None:
        return None
    return {
        "request": updated,
        "source": PLUGIN_NAME,
        "reason": "tool-result image markers neutralised (wire shape or route not projectable)",
    }
