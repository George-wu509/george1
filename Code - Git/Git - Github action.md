
|     |     |
| --- | --- |
|     |     |
|     |     |
|     |     |
|     |     |
|     |     |


```
我在local剛建立一個新的repo, 然後有按照以下的repo structure都只先建立file name, 而每個檔案內都是空的. 我接著在我的github建立一個空repo, 並把local repo按照流程git init, git commit讓local repo的內容都有在github上. 但這時我接到四封email顯示title: [George-wu509/vision-inspect-platform] Run failed: .github/workflows/pr-agent-gates.yml - main (cb12bb3), 內容[George-wu509/vision-inspect-platform] .github/workflows/pr-agent-gates.yml workflow run, .github/workflows/pr-agent-gates.yml: No jobs were run這是甚麼意思呢?  以下是repo的檔案結構: vision-inspect-platform/
```
這個錯誤訊息的直接意思是：**GitHub Actions 找到了** `**.github/workflows/pr-agent-gates.yml**`**，但裡面沒有任何可執行的 job（或是檔案為空／語法無效），因此直接標記為失敗**。

你收到 4 封類似的信，通常不是因為 4 個 workflow 都壞了，而是這 4 封可能都指向同一個 `pr-agent-gates.yml` 的觸發事件（例如 push / branch 建立 / 狀態回報），或你的信箱/通知規則對同一筆 `cb12bb3` 重複寄送了通知；另外 repo 裡其實還有另外 3 個 workflow（`agent-cross-review.yml`、`scheduled-doc-gardening.yml`、`scheduled-entropy-gc.yml`），等你填入內容後也會遇到同樣問題。

### 為什麼會發生？

- **空檔案導致無 job**：你建立的是「全部空白」的檔案，`.github/workflows/pr-agent-gates.yml` 沒有 `jobs:` 區塊，GitHub Actions 無法排程任何工作。
    
- **常見關聯陷阱**：即使未來補上 YAML，如果 `on:` 觸發條件只寫了 `pull_request` 但沒寫 `push`，首次推上 `main` 時也可能不會跑；若寫了無效的 YAML 結構，同樣會出現 `No jobs were run`。

### 處理步驟

1. 1
    確認 Actions 執行紀錄
    GitHub 網頁端
    
    打開 `George-wu509/vision-inspect-platform` 的 **Actions** 分頁，點開 commit `cb12bb3` 的失敗紀錄，確認是否只有 `pr-agent-gates.yml` 顯示失敗與原因。 _Verification:_ 頁面顯示該 workflow 的 annotation 為 `No jobs were run`，且可核對 4 封信是否對應同一 Run ID。
    
2. 2
    填入最小可行的 pr-agent-gates.yml
    本機編輯後推送
    
    先放入最精簡的 `jobs:` 定義（先讓 CI 通過，之後再接你的 lint/pytest），commit 並 push 到 `main`。 _Verification:_ 推送後 Actions 出現綠燈（或至少有 job 名稱開始執行，不再是 `No jobs were run`）。
    
3. 3
    補齊其餘三個 workflow 骨架
    避免後續推分支或排程失敗
    
    為 `agent-cross-review.yml`、`scheduled-doc-gardening.yml`、`scheduled-entropy-gc.yml` 加上合法的 `on:` 與 `jobs:`，或暫時先不推空檔。 _Verification:_ GitHub Actions 列表不再出現空白/無 job 的 workflow 錯誤。

```
# .github/workflows/pr-agent-gates.yml 最小可用範例
name: PR Agent Gates

on:
  push:
    branches: [main]
  pull_request:

jobs:
  placeholder-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: echo "Repo skeleton ready"
```

### 補充建議

- **初始化骨架時先別推空 workflow**：如果只是要建目錄結構，可以先只放 `README.md` / `AGENTS.md` 等文件，等 `.github/workflows/*.yml` 有內容再一起 push，能避免剛建 repo 就被失敗通知洗版。
    
- **檢查通知設定**：若確認 4 封信是同一次 `cb12bb3`，可到 GitHub **Settings → Notifications** 檢視 Actions 通知與轉寄規則。