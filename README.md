# hermes-tool-image-relay

A Hermes Agent plugin for providers that **reject images embedded in tool-result messages** (for
example a provider returning `422 messages.N.tool.content.str`, or a provider profile that declares
`supports_vision_tool_messages=False`). It lets the main model keep seeing **native pixels** from
`vision_analyze` by projecting the image into a synthetic `user` message **at the moment the API
request is sent** — the persisted conversation history is never rewritten.

```
tool phase               what Hermes stores               right before the API request (llm_request middleware)
──────────────────────   ──────────────────────────────   ─────────────────────────────────────────────────────
vision_analyze(args)  →  tool: {"success":true,           tool:    {"success":true,"image_id":"…"}  (marker stripped)
  plugin intercepts          "image_id":"…"}[[marker]]  →  user:    [ {text:"Image(s) below were attached automatically from a tool result, not uploaded by the user:"},
  image saved to store                                      assistant: …  {type:"image_url", image_url:{url:"data:…"}} ]
```

* **Clean history** — the DB/transcript never contains a fake user message, only tool text + a marker token.
* **Stable cache prefix** — `project_messages` is a pure function of history: the same history always
  serialises to the same bytes.
* **Only touches routes that need it** — the main model must be vision-capable, the provider's profile
  must reject images inside tool results, and the active wire must be OpenAI chat-completions
  (`api_mode == "chat_completions"`). Every other route is left completely alone.

## Files

| File | Purpose |
| --- | --- |
| `plugin.yaml` | Hermes manifest (name / version / config_schema) |
| `__init__.py` | plugin glue: `register(ctx)` + two middleware (`tool_execution`, `llm_request`); the only file importing Hermes |
| `relay.py` | pure stdlib: markers, content splitting, `project_messages` projection |
| `store.py` | pure stdlib: content-addressed data-URL store, magic-byte MIME detection |
| `tests/` | pytest suite |
| `SPEC.md` | contract for the pure-logic modules |

## Requirements

* Hermes Agent **1.0.6 or newer** (tested against 1.0.6). The plugin calls several non-public Hermes
  helpers (see [Limitations](#limitations-v01)), so newer or older Hermes releases may disable it
  safely rather than work.
* A vision-capable main model served over the **chat-completions** wire on a provider profile that
  declares `supports_vision_tool_messages=False` (for example `opencode-go`'s chat-completions
  models; that provider's claude-/qwen-/gpt-family models use other wire modes and are not relayed).

## Install

Run these in the environment where Hermes runs (bare host, container, or VM — wherever the Hermes
profile lives). `$HERMES_HOME` is Hermes' home directory; it defaults to `~/.hermes` (named profiles
use their own home, e.g. `<root>/profiles/<name>`).

> **Named profiles:** plugins, config and plugin-data are per-profile (`$HERMES_HOME/...`), so run
> the plugin commands with the same profile your gateway/desktop uses — e.g. `hermes -p main plugins
> install KeHermes/hermes-tool-image-relay --enable`. Installing without `-p <name>` goes to the
> default profile and the gateway on another profile will not see it.

```bash
# Option A — Hermes' own installer (clones from GitHub, then enables)
hermes plugins install KeHermes/hermes-tool-image-relay --enable

# Option B — place the directory yourself
git clone https://github.com/KeHermes/hermes-tool-image-relay "$HERMES_HOME/plugins/hermes-tool-image-relay"
hermes plugins enable hermes-tool-image-relay
```

Optional sanity check before enabling (stages a copy, imports it and calls `register(ctx)`, checks
the manifest):

```bash
hermes plugins doctor "$HERMES_HOME/plugins/hermes-tool-image-relay"
```

Note that `doctor` does **not** exercise the middleware wiring or evaluate `requires_hermes` — passing
it is not proof that the relay works end to end.

### Activation / restart

`hermes plugins enable` activates the plugin in a running gateway / Desktop backend where one
answers, and prints a restart hint otherwise. If the CLI reports that a restart is required (or a
long-running process started before the plugin was installed), restart it — for the gateway
`hermes gateway restart`, for the Desktop app quit and reopen it.

## Verify

In a session whose main model is vision-capable and whose provider rejects tool-result images on the
chat-completions wire:

1. Call `vision_analyze` on an image (or generate one with `terminal` and pass its path).
2. The tool result should be `{"success":true,"image_loaded":true,"image_id":"<sha256[:32]>",…}` followed
   by a line `[[hermes-tool-image-relay:<image_id>]]`. The `llm_request` middleware strips that marker
   before the request leaves and attaches the image to a user message after the tool message.
3. The model should answer from what is actually in the image (e.g. read a random string printed in
   it) instead of paraphrasing a text description of it.
4. The stored image lives at `$HERMES_HOME/plugin-data/hermes-tool-image-relay/images/<image_id>.dataurl`
   (default `~/.hermes/...`); asking about the same image twice reuses the same id. What is stored is
   the **already-downscaled** copy that fits Hermes' embed budget (default 256 KB / 1568 px longest
   side), not the original file.

## Configuration

Settings live under `plugins.entries.hermes-tool-image-relay.settings` (editable with
`hermes plugins config hermes-tool-image-relay`):

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `true` | Set `false` to disable the relay and fall back to Hermes' normal text-summary path. |
| `max_stored_images` | `512` | Maximum stored images; the oldest are pruned first. A marker whose image was pruned projects as `[image unavailable]` text. |

Turning the plugin off entirely: `hermes plugins disable hermes-tool-image-relay`.

## Limitations (v0.1)

* Intercepts only `vision_analyze` (not screenshots from `computer_use`, `browser`, etc.).
* `region` (crop) calls stay on Hermes' core path — crop helpers are core internals.
* Projects only the **chat-completions** wire. Anthropic-messages (tool_result blocks) and Codex
  Responses (`input`) routes are not projected; interception is skipped there and any leftover marker
  tokens are replaced with plain text.
* Depends on non-public Hermes helpers (`agent.image_routing._lookup_supports_vision`,
  `agent.auxiliary_client._read_main_model` / `_read_main_provider` / `_read_main_field`,
  `hermes_cli.model_switch.model_derived_api_mode`, `hermes_cli.providers.determine_api_mode`,
  `tools.vision_tools._accepts_tool_result_images` / `_prepare_image` / `_resize_prepared` /
  `_run_encode_on_cpu_executor` / `_image_to_base64_data_url` / `_resolve_embed_target_bytes` /
  `_image_exceeds_dimension` / `_EMBED_MAX_DIMENSION` / `_MAX_BASE64_BYTES` / `_unlink_quietly`,
  `tools.context.run_async`). If any of them disappears, the relay logs a warning once and leaves
  `vision_analyze` on the core path.
* Because a `tool_execution` callback short-circuits `next_call()`, later-registered
  `tool_execution` middleware and the core executor do not run for intercepted `vision_analyze` calls.
* Any tool message containing a valid `[[hermes-tool-image-relay:<id>]]` token is treated as a marker
  (the id is the first 32 hex chars of the image's sha256, so it is not guessable; but anyone who can
  control tool output and knows an id could pull that stored image into context).
* Images are re-sent as data URLs on every request (same token cost as a native embed); there is no
  `vision.max_calls_per_image`-style repeat cap.
* If the route stops being vision-capable mid-session (e.g. switching to a text-only model), markers
  are replaced with `[image unavailable]` rather than leaking raw tokens.
* The request projection is deterministic for an append-only history — same history gives the same
  bytes, and earlier messages are unchanged as later turns append (the property prompt-cache
  prefixes rely on). Two exceptions can shift a prefix once: pruning a stored image that an earlier
  message still references (that marker becomes `[image unavailable]`), and the rare steer/retry
  case where a real user message lands directly after a tool run whose synthetic image message was
  already sent (the next projection merges into that user message).
* `relay.clean_tool_text()` is an exported helper (tested) that the glue does not call directly; each
  request deep-copies the whole history (CPU cost grows with session length).

## Development

```bash
# pytest is the only test dependency
cd tests && python -m pytest -q
# or with uv:  cd tests && uv run --with pytest pytest -q
```

Run the tests from `tests/` — the repo directory name contains hyphens and the plugin's root
`__init__.py` is a package file, so running plain `pytest` at the repo root confuses collection.

The test suite was written before the implementation (TDD).

## License

MIT — see [LICENSE](LICENSE).
