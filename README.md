# 台股突破型態掃描（GitHub Actions + Pages）

每個交易日 18:30（台北）GitHub 自動掃描全市場上市櫃股票，結果發佈成網頁，手機電腦都能看。

## 設定步驟（一次性）
1. GitHub 建新 repo（例如 `tw-breakout`）。免費帳號的 Pages 要用 **Public** repo。
2. 把這個資料夾全部上傳（網頁「Add file → Upload files」直接拖進去，或 git push）。
   `.github` 是隱藏資料夾，用拖曳上傳時要確認有一起傳上去。
3. **Settings → Actions → General → Workflow permissions** 選「Read and write permissions」→ Save。
4. **Settings → Pages**：Source 選「Deploy from a branch」，Branch 選 `main`、資料夾 `/docs` → Save。
5. **Actions** 分頁 → 左邊「Daily breakout scan」→「Run workflow」手動跑第一次（約 5–10 分鐘）。
6. 打開 `https://<你的帳號>.github.io/tw-breakout/`。

## 日常使用
- 改篩選條件：編輯 `config.json` 後 commit，下次排程生效（或手動 Run workflow）。
- 帳戶資金與每筆風險在網頁上輸入，只存在該裝置的瀏覽器，不會上傳。
- 非交易日（最新 K 棒不是今天）自動略過；手動執行預設強制輸出。
- 歷史結果保留 120 天（`keep_history_days`），K 線圖只保留最新一天。

## 選用 Secrets（Settings → Secrets and variables → Actions）
| 名稱 | 用途 |
|---|---|
| `TG_BOT_TOKEN`、`TG_CHAT_ID` | 掃完推播到 Telegram |
| `FINMIND_TOKEN` | 提高 FinMind 清單 API 額度 |

## 注意
- Yahoo 有時會限流 GitHub 的機器。有效資料少於 300 檔時，這次不會覆蓋結果，Actions 會顯示紅色失敗。
- GitHub 排程可能延遲數分鐘到半小時。
- 網頁是公開的：任何拿到網址的人都看得到掃描結果（看不到你的資金設定）。

僅為技術型態篩選工具，非投資建議。
