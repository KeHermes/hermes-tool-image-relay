"""Glue tests for __init__.py (Hermes-importing parts are monkeypatched).

The plugin directory name contains hyphens, so the package is loaded under a valid
temporary name from the repo root.
"""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "hermes_tool_image_relay_under_test"


def _load_plugin():
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = PKG_NAME
    module.__path__ = [str(REPO_ROOT)]
    sys.modules[PKG_NAME] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def plugin():
    mod = _load_plugin()
    yield mod
    mod._CTX = None


class FakeCtx:
    def __init__(self, settings=None):
        self.settings = settings or {}
        self.middleware = {}
        self.config_calls = []

    def register_middleware(self, kind, callback):
        self.middleware[kind] = callback

    def get_config(self, key, default=None):
        self.config_calls.append((key, default))
        return self.settings.get(key, default)


PNG = b"\x89PNG\r\n\x1a\n" + b"glue-png"


def test_register_registers_both_middleware(plugin):
    ctx = FakeCtx()
    plugin.register(ctx)
    assert set(ctx.middleware) == {"tool_execution", "llm_request"}
    assert ctx.middleware["tool_execution"] is plugin.on_tool_execution
    assert ctx.middleware["llm_request"] is plugin.on_llm_request


def test_plugin_name_prefers_ctx_identity(plugin):
    ctx = FakeCtx()
    ctx.plugin_id = "custom-relay"
    plugin.register(ctx)
    assert plugin._plugin_name() == "custom-relay"
    plugin._CTX = None
    assert plugin._plugin_name() == "hermes-tool-image-relay"


def test_enabled_reads_plugin_setting_with_key(plugin):
    ctx = FakeCtx({"enabled": False})
    plugin.register(ctx)
    assert plugin._enabled() is False
    assert ("enabled", True) in ctx.config_calls


def test_enabled_default_true(plugin):
    ctx = FakeCtx()
    plugin.register(ctx)
    assert plugin._enabled() is True


def test_store_raises_without_hermes_plugin_storage(plugin, monkeypatch):
    # Hermes' plugin storage is not importable in a bare test env; _store must raise
    # (never write under the plugin installation directory).
    sys.modules.pop("plugins.plugin_storage", None)
    with pytest.raises(Exception):
        plugin._store()


def test_on_tool_execution_passthrough_for_other_tools(plugin):
    calls = []

    def next_call(*a, **k):
        calls.append(1)
        return "CORE"

    assert plugin.on_tool_execution(tool_name="terminal", args={}, next_call=next_call) == "CORE"
    assert calls == [1]


def test_on_tool_execution_passthrough_when_route_not_blocked(plugin, monkeypatch):
    calls = []
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, False))
    monkeypatch.setattr(plugin, "_active_api_mode", lambda provider=None, model=None: "chat_completions")

    def next_call(*a, **k):
        calls.append(1)
        return "CORE"

    out = plugin.on_tool_execution(
        tool_name="vision_analyze", args={"image_url": "x.png", "question": "q"}, next_call=next_call
    )
    assert out == "CORE"
    assert calls == [1]


def test_on_tool_execution_passthrough_when_wire_not_chat_completions(plugin, monkeypatch):
    """Anthropic / Codex wire modes cannot be projected → stay on the core vision path."""
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))
    calls = []

    def next_call(*a, **k):
        calls.append(1)
        return "CORE"

    for mode in ("anthropic_messages", "codex_responses", None):
        monkeypatch.setattr(plugin, "_active_api_mode", lambda provider=None, model=None, m=mode: m)
        out = plugin.on_tool_execution(
            tool_name="vision_analyze", args={"image_url": "x.png"}, next_call=next_call
        )
        assert out == "CORE", mode
    assert calls == [1, 1, 1]


def test_on_tool_execution_intercepts_and_stores_marker(plugin, monkeypatch, tmp_path):
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))
    monkeypatch.setattr(plugin, "_active_api_mode", lambda provider=None, model=None: "chat_completions")
    monkeypatch.setattr(plugin, "_capture_image", lambda src, task_id: (PNG, "image/png"))
    monkeypatch.setattr(plugin, "_store", lambda: plugin.store.ImageStore(tmp_path / "images"))

    def next_call(*a, **k):
        raise AssertionError("core path must not run")

    out = plugin.on_tool_execution(
        tool_name="vision_analyze",
        args={"image_url": "x.png", "question": "q"},
        next_call=next_call,
        task_id="t1",
    )
    payload_text, _, marker = out.partition("\n")
    payload = json.loads(payload_text)
    assert payload["success"] is True and payload["image_loaded"] is True
    assert marker == plugin.relay.make_marker(payload["image_id"])
    stored = plugin.store.ImageStore(tmp_path / "images").get(payload["image_id"])
    assert stored is not None and stored.startswith("data:image/png;base64,")


def test_on_tool_execution_falls_back_when_capture_fails(plugin, monkeypatch):
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))
    monkeypatch.setattr(plugin, "_active_api_mode", lambda provider=None, model=None: "chat_completions")

    def boom(src, task_id):
        raise RuntimeError("boom")

    monkeypatch.setattr(plugin, "_capture_image", boom)
    calls = []

    def next_call(*a, **k):
        calls.append(1)
        return "FALLBACK"

    out = plugin.on_tool_execution(
        tool_name="vision_analyze", args={"image_url": "x.png"}, next_call=next_call
    )
    assert out == "FALLBACK" and calls == [1]


def _request(messages):
    return {"model": "m", "messages": messages}


def test_on_llm_request_none_when_no_tool_images(plugin, monkeypatch):
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))
    req = _request([{"role": "user", "content": "hi"}, {"role": "tool", "content": "plain"}])
    assert plugin.on_llm_request(request=req, provider="opencode-go", model="m") is None


def test_on_llm_request_projects_when_route_vision_capable(plugin, monkeypatch, tmp_path):
    plugin.register(FakeCtx())
    st = plugin.store.ImageStore(tmp_path / "images")
    image_id, url = st.put(PNG)
    prefix = plugin.relay.MARKER_PREFIX
    marker = f"{prefix}{image_id}]]"
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))
    monkeypatch.setattr(plugin, "_store", lambda: st)

    req = _request([
        {"role": "user", "content": "q"},
        {"role": "tool", "content": '{"image_loaded": true}' + "\n" + marker},
        {"role": "assistant", "content": "a"},
    ])
    out = plugin.on_llm_request(request=req, provider="opencode-go", model="m")
    assert out is not None
    roles = [m["role"] for m in out["request"]["messages"]]
    assert roles == ["user", "tool", "user", "assistant"]
    assert marker not in out["request"]["messages"][1]["content"]
    assert out["request"]["messages"][2]["content"][1]["image_url"]["url"] == url
    # input request dict is not mutated
    assert marker in req["messages"][1]["content"]


def test_on_llm_request_neutralizes_markers_for_non_vision_route(plugin, monkeypatch):
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (False, False))
    marker = plugin.relay.make_marker("abcdef0123456789abcdef0123456789")
    req = _request([
        {"role": "user", "content": "q"},
        {"role": "tool", "content": "text " + marker},
    ])
    out = plugin.on_llm_request(request=req, provider="other", model="m")
    assert out is not None
    assert out["request"]["messages"][1]["content"] == "text [image unavailable]"
    assert marker in req["messages"][1]["content"]


def test_on_llm_request_returns_none_when_disabled(plugin):
    plugin.register(FakeCtx({"enabled": False}))
    marker = plugin.relay.make_marker("a" * 32)
    req = _request([{"role": "tool", "content": marker}])
    assert plugin.on_llm_request(request=req, provider="opencode-go", model="m") is None


def test_on_llm_request_neutralizes_anthropic_tool_result_wire(plugin, monkeypatch):
    """Anthropic-shaped messages (tool_result blocks inside role=user) cannot be projected."""
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))
    marker = plugin.relay.make_marker("b" * 32)
    req = _request([
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x " + marker}]},
    ])
    out = plugin.on_llm_request(request=req, provider="opencode-go", model="m")
    assert out is not None
    block = out["request"]["messages"][0]["content"][0]
    assert block["content"] == "x [image unavailable]"
    assert req["messages"][0]["content"][0]["content"] == "x " + marker


def test_on_llm_request_neutralizes_codex_responses_input_wire(plugin, monkeypatch):
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))
    marker = plugin.relay.make_marker("c" * 32)
    req = {"model": "m", "input": [{"type": "function_call_output", "output": "y " + marker}]}
    out = plugin.on_llm_request(request=req, provider="opencode-go", model="m")
    assert out is not None
    assert out["request"]["input"][0]["output"] == "y [image unavailable]"
    assert "messages" not in out["request"]
    assert req["input"][0]["output"] == "y " + marker


def test_on_llm_request_neutralizes_when_store_unavailable(plugin, monkeypatch):
    plugin.register(FakeCtx())
    marker = plugin.relay.make_marker("d" * 32)
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (True, True))

    def no_store():
        raise RuntimeError("store unavailable")

    monkeypatch.setattr(plugin, "_store", no_store)
    req = _request([
        {"role": "user", "content": "q"},
        {"role": "tool", "content": "text " + marker},
    ])
    out = plugin.on_llm_request(request=req, provider="opencode-go", model="m")
    assert out is not None
    assert [m["role"] for m in out["request"]["messages"]] == ["user", "tool"]
    assert out["request"]["messages"][1]["content"] == "text [image unavailable]"


def test_switch_to_text_only_model_keeps_tool_metadata_and_only_drops_marker(plugin, monkeypatch):
    """Mid-session switch to a text-only model: the persisted payload JSON stays visible to the
    model; only the marker token is rewritten and no image part is attached."""
    plugin.register(FakeCtx())
    monkeypatch.setattr(plugin, "_route_flags", lambda provider=None, model=None: (False, False))
    marker = plugin.relay.make_marker("7602e69101b2bfb8f4968c0db4db661a")
    payload = (
        '{"success": true, "image_loaded": true, "image_id": "7602e69101b2bfb8f4968c0db4db661a", '
        '"mime": "image/png", "bytes": 13278}'
    )
    req = _request(
        [
            {"role": "user", "content": "q"},
            {"role": "tool", "content": payload + "\n" + marker},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "follow up"},
        ]
    )
    out = plugin.on_llm_request(request=req, provider="opencode-go", model="deepseek-v4-pro")
    assert out is not None
    msgs = out["request"]["messages"]
    assert [m["role"] for m in msgs] == ["user", "tool", "assistant", "user"]
    assert msgs[1]["content"] == payload + "\n[image unavailable]"
    assert all(isinstance(m["content"], str) for m in msgs)  # no image part attached
    # persisted input untouched
    assert req["messages"][1]["content"] == payload + "\n" + marker
