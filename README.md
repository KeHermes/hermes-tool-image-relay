# hermes-tool-image-relay

Hermes Agent 插件：在 **provider 不接受 tool-result 內嵌圖片**（例如 `opencode-go` / Console Go 的
`messages.N.tool.content.str` 422）時，讓主模型仍然用「原生像素」看圖 —— 做法是在**送出 API 請求的那一刻**
把工具結果裡的圖投影成一條合成的 `user` message，**不改動落盤的對話歷史**。

```
tool 階段                Hermes 存進歷史                 送出請求前（plugin 的 llm_request middleware）
─────────────────────   ─────────────────────────────   ─────────────────────────────────────────────
vision_analyze(args) →  tool: {"success":true,          tool:   {"success":true, "image_id":"…"}   （marker 被清掉）
  plugin 攔截           "image_id":"…"}[[marker]]  →    user:   [ {text:"Attached image(s) from tool result:"},
  圖存進 plugin store                                      {type:"image_url", image_url:{url:"data:image/png;base64,…"}} ]
                                                          assistant: …
```

* **歷史乾淨**：DB/transcript 裡永遠沒有假的 user 訊息，只有工具文字 + marker。
* **cache 前綴穩定**：`project_messages` 是 history 的純函數；同一段 history 每次送出的位元組完全相同。
* **只對需要的路由生效**：模型要有視覺能力、且 provider 的 profile `supports_vision_tool_messages=False`
  （opencode-go 等），其餘 provider 完全不動。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `plugin.yaml` | Hermes manifest（name / version / config_schema `enabled`） |
| `__init__.py` | plugin glue：`register(ctx)` + 兩個 middleware (`tool_execution`, `llm_request`)，唯一 import Hermes 的檔 |
| `relay.py` | 純 stdlib：marker、content 切分、`project_messages` 投影 |
| `store.py` | 純 stdlib：content-addressed 的 data-URL 儲存、magic-byte mime 判斷 |
| `tests/` | pytest（79 test functions → 127 cases） |
| `SPEC.md` | 純邏輯模組的契約 |

## 安裝（host 上，Hermes 跑的那台）

```bash
# 1. 放進 user plugin 目錄（~/.hermes/plugins/<plugin-name>/）
git clone https://github.com/<你之後建的 repo> ~/.hermes/plugins/hermes-tool-image-relay

# 2. 可選：先驗證 manifest / register()
hermes plugins doctor ~/.hermes/plugins/hermes-tool-image-relay

# 3. 啟用
hermes plugins enable hermes-tool-image-relay

# 4. 重啟 gateway / Hermes Desktop（plugin 是 process 啟動時載入）
```

> Desktop 版：`hermes plugins enable` 後重啟 app（desktop backend 每個 process 快取 plugin 清單）。

## 驗證

在 `opencode-go` + 有視覺的主模型（`deepseek-v4.1-flash`）的 session：

1. 用 `vision_analyze` 讀一張圖（或讓 `terminal` 產一張圖再 `vision_analyze` 路徑）。
2. 該 tool result 應是 `{"success":true,"image_loaded":true,"image_id":"<sha256[:32]>",…}` 接一行
   `[[hermes-tool-image-relay:<image_id>]]`（送給模型前的 `llm_request` middleware 會把 marker 清掉、
   並把圖放進後面的 user message）。
3. 下一輪模型直接回答圖中的內容（例如盲測的隨機 6 字），而不是轉述「某人說圖裡有…」。
4. 原圖存在 `~/.hermes/plugin-data/hermes-tool-image-relay/images/<image_id>.dataurl`；重送同一張圖 id 不變。
   存的是**已縮到 Hermes embed 預算（預設 256 KB / 最長邊 1568 px）**的版本，不存原檔。

關掉：`hermes plugins disable hermes-tool-image-relay` 後重啟（回到 Hermes 原本的文字摘要路徑）。
也可在 plugin 設定 `enabled: false`（`plugins.entries.hermes-tool-image-relay.settings.enabled`）。
儲存上限預設 512 張（`max_stored_images`），超過會從最舊的開始刪；被刪掉的舊 marker 之後投影成
`[image unavailable]` 文字（不會壞 session）。

## 目前限制（v0.1）

* 只接 `vision_analyze`（不碰 `computer_use` 截圖、`browser` 等其它工具圖）。
* `region`（裁切）會 fallback 回 Hermes 原本的路徑（crop 是 core 私有 helper）。
* 只處理 chat-completions 的 `messages` wire；`codex_responses`（`input`）沒投影。
* 依賴 Hermes 私有 helper（`agent.image_routing._lookup_supports_vision`、`tools.vision_tools._accepts_tool_result_images`、
  `tools.vision_tools._prepare_image` / `_resize_prepared`、`tools.image_source.resolve_image_source`）；
  Hermes 更新可能讓它靜默失效（失效時回原路徑，不會壞 session）。
* 任何 tool 訊息裡只要出現合法的 `[[hermes-tool-image-relay:<id>]]` 就會被認成 marker（id 是圖 bytes 的
  sha256 前 32 碼，實務上猜不到；但能控制 tool 輸出又知道 id 的人可以把它掛進 context）。
* 圖以 data URL 每輪重送（跟原生 embed 一樣的 token 成本）；不設 `vision.max_calls_per_image` 的次數上限。
* 若 route 不支援視覺（例如中途換成 text-only 模型），`llm_request` 會把 marker 洗成 `[image unavailable]`。
* `relay.clean_tool_text()` 是導出的 helper（有測試），產線目前直接內聯 marker 移除；每次請求會 deepcopy 整段 history（長 session 有 CPU 成本）。

## 開發

```bash
cd tests && uv run --with pytest pytest -q     # 127 passed（repo root 名稱有 hyphen，直接從 root 跑 pytest 會被 root 的 __init__.py 搞混）
```

TDD 流程：`tests/` 是在實作前寫的；紅 → 綠 → 重構依 `test-driven-development`。
