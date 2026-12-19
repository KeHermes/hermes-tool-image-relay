# hermes-tool-image-relay — v0.1 contract

## Why

Hermes provider profiles such as `opencode-go` may declare `supports_vision_tool_messages=False`
because the endpoint validates `role: tool` content as a strict string. Hermes core then downgrades
any image a tool returns to a text summary **before it reaches history**, so the model never sees
pixels for `vision_analyze` / screenshots on those routes.

Hermes refuses synthetic user messages written into persisted history (Hermes `agent/AGENTS.md`:
strict role alternation). This plugin does a **wire-only projection** instead:

1. **Tool time** (`tool_execution` middleware, `__init__.py` only): capture the image bytes for
   `vision_analyze`, save them content-addressed in the plugin data dir, and return plain text
   containing a marker token (`[[hermes-tool-image-relay:<id>]]`) — never the bytes. Only active on
   routes that are vision-capable, reject tool-result images, and speak the **chat-completions**
   wire (`api_mode == "chat_completions"`).
2. **Request time** (`llm_request` middleware, `__init__.py` only): for every contiguous run of
   `role == "tool"` messages on a chat-completions request, pull the markers (and any inline image
   parts) out of the tool text and append ONE synthetic `user` message right after the run, carrying
   the image parts. For any other wire shape (Anthropic tool_result blocks, Codex Responses `input`)
   or a non-vision route, marker tokens are replaced by `[image unavailable]` text instead.

The projection is a pure function of the stored history, so consecutive requests send identical
prefix bytes (deterministic → prompt-cache prefix stays stable). History itself is never modified.

## Repo layout (the repo root IS the plugin directory — flat)

```
plugin.yaml      manifest (implementer)
__init__.py      register(ctx) glue; the only file allowed to import Hermes (implementer)
relay.py         PURE stdlib logic: markers, content split, message projection
store.py         PURE stdlib logic: data-URL store + magic-byte mime sniff
tests/           pytest tests (tester)
```

`relay.py` and `store.py` MUST NOT import anything from `hermes`/`tools`/`agent` and MUST use only
the Python standard library.

## relay.py

Constants; all exact:

```python
MARKER_PREFIX = "[[hermes-tool-image-relay:"
MARKER_SUFFIX = "]]"
SYNTHETIC_USER_TEXT = "Image(s) below were attached automatically from a tool result, not uploaded by the user:"
IMAGE_ID_RE = r"^[A-Za-z0-9_-]{1,80}$"
```

Functions:

- `make_marker(image_id: str) -> str` — `MARKER_PREFIX + image_id + MARKER_SUFFIX`.

- `find_markers(text: str) -> list[str]` — every valid marker occurrence in order of appearance;
  ids must match `IMAGE_ID_RE` exactly, malformed markers are ignored; duplicates are kept
  (each occurrence is returned).

- `clean_tool_text(text: str) -> str` — if `text` contains no valid marker, return `text`
  unchanged (exact); otherwise remove every valid marker occurrence and `.strip()`.

- `split_content(content) -> tuple[str, list[dict]]` —
  - `str` → `(content, [])`
  - `list` → `text` = `"\n".join(p["text"] for p in parts if p.get("type") == "text" and isinstance(p.get("text"), str))`;
    `images` = shallow copies of the parts with `p.get("type") == "image_url"` (in list order);
    any other part type is ignored.
  - `None` / anything else → `("", [])`.

- `build_synthetic_user_message(image_parts: list[dict]) -> dict` —
  `{"role": "user", "content": [{"type": "text", "text": SYNTHETIC_USER_TEXT}, *image_parts]}`.
  Raises `ValueError` when `image_parts` is empty.

- `project_messages(messages: list[dict], lookup: Callable[[str], str | None]) -> list[dict]` —
  pure, never mutates `messages` (deep-copy internally). Rules:
  - Iterate messages in order. Keep a `pending` list of image parts for the current contiguous
    run of tool messages.
  - For `role == "tool"`:
    1. split content via `split_content` → `(text, inline_images)`.
    2. find markers in `text`. For each marker id, in order: call `lookup(id)`.
       - truthy data URL → append `{"type": "image_url", "image_url": {"url": <data_url>}}` to `pending`.
       - None/falsy → replace that marker occurrence with the literal text `[image unavailable]`.
    3. If there was at least one marker: the tool message's `content` becomes `clean_tool_text(text)`
       with each unavailable marker rewritten as `[image unavailable]` at its position (then stripped).
    4. Then append all `inline_images` to `pending`.
    5. Only replace a tool message's content when it had markers or inline images; otherwise keep
       its original content untouched (even if it is a list of text parts).
  - For any non-tool message: if `pending` is non-empty, flush it, reset `pending`, then append
    the message. Flushing **merges into a following `user` message** instead of inserting a new
    one: that user message's content becomes `[<original content parts>..., {"type":"text",
    "text": SYNTHETIC_USER_TEXT}, *pending]` (a `str` original becomes one text part first; a
    non-list, non-str original contributes no parts). Otherwise (non-user) flush appends
    `build_synthetic_user_message(pending)` before the message.
  - After the loop, if `pending` is non-empty, append the synthetic message.
  - A contiguous run of N tool messages with images yields exactly ONE synthetic user message
    (or one merged existing user message), placed right after the LAST message of the run.
    Images appear in order: marker images in text order first, then inline images in list order,
    run after run.
  - Deterministic: calling twice with the same inputs returns equal results.

- `has_tool_images(messages) -> bool` — True when any `tool` message has a valid marker in its text
  (str content or list text parts) or an inline `image_url` part.

- `neutralize_tool_markers(messages) -> list[dict]` — deep copy where every valid marker inside
  `tool` messages (str content or list text parts) is replaced by `[image unavailable]`; other
  messages untouched.

- `has_markers_deep(obj) -> bool` — True when any string anywhere inside `obj` (dict values, list /
  tuple items, str leaves) contains a valid marker token.

- `neutralize_markers_deep(obj) -> Any` — copy of `obj` where every valid marker inside any string
  is replaced by `[image unavailable]`; non-str leaves are deep-copied unchanged (dict keys are kept
  as-is, tuples become lists).

- `should_project(supports_vision: bool, rejects_tool_images: bool, enabled: bool = True) -> bool`
  — `bool(enabled and supports_vision and rejects_tool_images)`.

## store.py

- `data_url(raw: bytes, mime: str) -> str` — `f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")`.

- `mime_from_magic(raw: bytes) -> str | None` — PNG `\x89PNG\r\n\x1a\n` → `image/png`;
  JPEG starts `\xff\xd8\xff` → `image/jpeg`; GIF `GIF87a`/`GIF89a` → `image/gif`;
  WEBP = `RIFF` at 0 and `WEBP` at 8 → `image/webp`; anything else / too short → `None`.

- `class ImageStore`:
  - `__init__(self, root: str | Path, *, max_files: int | None = None)` — store dir; created
    lazily by `put`. `max_files` set → oldest `.dataurl` files (by mtime, tie-break by name) are
    pruned after a new file is written so at most `max_files` remain.
  - `put(self, raw: bytes) -> tuple[str, str]` — `mime = mime_from_magic(raw)`; `None` → `ValueError`.
    `image_id = hashlib.sha256(raw).hexdigest()[:32]`.
    File `<root>/<image_id>.dataurl` holds `data_url(raw, mime)` as UTF‑8 text; write only if
    missing (idempotent), atomically (temp file in the same dir + `os.replace`; no temp file left).
    Returns `(image_id, data_url(raw, mime))`.
  - `get(self, image_id: str) -> str | None` — `image_id` not matching `IMAGE_ID_RE` → `None`
    without touching the filesystem; missing file → `None`; a stored value that is not a
    well-formed base64 image data URL (non-empty payload) → `None`; otherwise the stored text.

## Tests (tester)

`tests/conftest.py` puts the repo root on `sys.path` so tests do `import relay` / `import store`.
Run from `tests/` (the repo dir name contains hyphens, so a plain `pytest` at the repo root trips
over the plugin's root `__init__.py`): `cd tests && python -m pytest -q` (pytest is the only test
dependency; `uv run --with pytest pytest -q` works too).
