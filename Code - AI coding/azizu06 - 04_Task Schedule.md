
|                                                                                 |     |
| ------------------------------------------------------------------------------- | --- |
| [[#### 實作Level4 Multi-Agent CI/CD在04_Task Scheduler]]                           |     |
| [[#### summary利用Codex建立Level 4多代理工程]]                                           |     |
| [[#### 不同的需求或不同的Projects那些檔案可以直接使用]]                                            |     |
| [[#### 哪些檔案屬於skills, agent harness engineering, prompt]]                        |     |
| [[#### 用手錶的各個微觀影像解釋SKILL.md]]                                                   |     |
| [[#### 進階SKILL.md用法指令]]                                                         |     |
| [[#### LLM model輸出輸出去解釋AI Agent]]                                               |     |
| [[#### 解釋LLM控制Agent如何操作工具]]                                                     |     |
| [[#### Codex Native Agent Harness 與 Repository-level Engineering Harness 完整解析]] |     |
|                                                                                 |     |
#### 實作Level4 Multi-Agent CI/CD在04_Task Scheduler
```
所以假設我現在要完成公司project, 而這project就是ai-coding-interview-practice github的04_Task Scheduler題目. 我已經clone repo到我筆電的D:\others\[ AI coding ]\ai-coding-interview-practice, 然後04題目就是在D:\others\[ AI coding ]\ai-coding-interview-practice\problems\04_task_scheduler下面有data folder跟src folder. 我的筆電也安裝了coldex, python, git等.

假設我是初學者請幫我非常詳細從頭一步步的解說(目前不需要實作)用中文教我怎麼利用Codex(我已經有coldex, claude, github帳號)以及一系列AI工具及相關工具建立Level 4 — Multi-Agent / Agent-first Engineering (多代理 / 代理優先工程), 不再是單一 AI 處理所有事，而是將 Implementation（實作）、Review（審查）、Testing（測試）拆分成具備不同 System Prompt 的多個 Agent 進行協作。也建立完整CI/CD Pipeline
```
# 從零建立 Multi-Agent / Agent-first Engineering 與完整 CI/CD Pipeline

這次我們不把 `04_Task Scheduler` 當成一道單純的 Coding Interview 題目，而是把它當成你在公司擔任 Software Engineer、Senior Software Engineer 或 Tech Lead 時，接到的一項正式 Software Development Project。

你的目標不只是讓 Codex 幫你完成 `solver.py`、修正 Bugs 並通過 Unit Tests，而是建立一套**可重複使用、可驗證、可追蹤、可自動化的 AI Software Engineering Workflow**。將來換成 Computer Vision、LLM、AI Agent 或其他大型專案，仍然可以沿用這個架構。

我已經查閱了 `ai-coding-interview-practice` 的公開 GitHub Repository、04 題目的 README、Solver、Tests，以及截至 2026 年 12 月的 Codex、Claude Code 和 GitHub Actions 官方文件。

以下會使用你目前的 Windows 環境，以 **CMD + Codex CLI + Python + Git + GitHub Actions** 為主要工具，Claude Code 作為額外的獨立審查工具。

目前只進行教學與架構規劃，不會修改你的 Repository，也不會直接解答題目中兩個 Bugs 或實作 Solver。由於無法直接讀取你筆電的本地檔案，以下原始檔案結構以公開 Repository 為準，你的本地版本可能略有不同。

---

# 第一部分：了解什麼是 Level 4 — Agent-first Engineering

## 1.1 AI Coding 的五個成熟度等級

以下是為了學習 AI Engineering 所採用的成熟度分類，並非業界統一的正式標準。

|Level|開發方式|特徵|
|---|---|---|
|Level 1|AI-assisted Coding|使用 ChatGPT 詢問問題、產生程式碼，自己複製貼上|
|Level 2|AI Coding Agent|使用 Codex 或 Claude Code 直接讀取、修改及執行 Repository|
|Level 3|Structured Agent Engineering|建立 AGENTS.md、Skills、Testing、Git Workflow、CI|
|**Level 4**|**Multi-Agent / Agent-first Engineering**|多個具備獨立角色、指令、Context 與責任的 Agents 協作，結合完整 CI/CD|
|Level 5|Autonomous Software Engineering|自動接收 Issue、規劃、實作、測試、審查、提出 PR，並具備監控及受控的自動修復能力|

你之前練習 `03_Inventory Packer` 的方式，主要是在單一 Codex Agent 中進行理解程式碼、Debug、Implementation、Testing 與 Optimization。這次則要把這些工作拆分，並建立更完整的工程管理機制。

## 1.2 傳統 AI Coding 與 Multi-Agent Engineering 的差異

### 傳統 AI Coding

```
Developer
    │
    ▼
Codex / Claude
    │
    ├── Understand Requirements
    ├── Generate Code
    ├── Fix Bugs
    ├── Generate Tests
    └── Review Code
    │
    ▼
Developer 自己檢查結果
    │
    ▼
Git Push
```

問題是同一個 AI 同時負責所有工作。如果 AI 在理解需求時就產生錯誤，它可能接著寫出錯誤的 Code、配合錯誤邏輯建立 Unit Tests，最後又認為自己的 Code 沒有問題。

### Level 4 Multi-Agent Engineering

```
                   Human Engineer / Tech Lead
                              │
                    Requirements & Approval
                              │
                              ▼
                 ┌─────────────────────────┐
                 │   Orchestrator Agent    │
                 │   任務分配、流程管理       │
                 └────────────┬────────────┘
                              │
                              ▼
                      Planning Agent
                   需求分析、設計、拆解任務
                              │
                       Human Approval
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
     Implementation Agent               Testing Agent
     實作、Debug、Optimization            獨立設計測試
              │                               │
              └───────────────┬───────────────┘
                              ▼
                    Integration / Testing
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
        Review Agent                  Verification Agent
        邏輯、架構、安全                 執行測試、驗證結果
              │                               │
              └───────────────┬───────────────┘
                              ▼
                       Quality Gate
                       Pass / Fail
                         │       │
                       Pass     Fail ──► Implementation
                         │
                         ▼
                   GitHub Pull Request
                         │
                         ▼
                   GitHub Actions CI
                         │
                         ▼
                    Human Code Review
                         │
                         ▼
                     Merge to main
                         │
                         ▼
                   CD / Release Pipeline
                         │
                         ▼
                   Monitoring / Rollback
```

**這才是你這次要建立的完整系統。**

目前 Codex 原生已經支援 Subagents，可以設定不同的 Agent Instructions、模型與推理設定，並由主要 Agent 分配工作及收集結果。不需要為了實現基本的 Multi-Agent 協作，先自己開發一套 LangGraph 或其他 Agent Framework。[ChatGPT Learn](https://learn.chatgpt.com/docs/agent-configuration/subagents)

---

# 第二部分：需要哪些 AI 工具與相關技術？

## 2.1 完整工具清單

|工具 / 技術|用途|必要性|
|---|---|---|
|Codex CLI|主要 AI Coding Agent|必須|
|Codex Custom Subagents|建立不同角色的 Agents|必須|
|Claude Code|第二套 AI 獨立 Code Review|推薦|
|Git|Version Control|必須|
|GitHub|Repository、Issue、PR 管理|必須|
|GitHub CLI（gh）|透過 CMD 操作 GitHub|推薦|
|Git Worktree|隔離不同 Agent 的工作目錄|推薦|
|Python|執行及測試專案|必須|
|unittest|原始 Repository 使用的測試框架|必須|
|Coverage.py|Test Coverage Analysis|推薦|
|Ruff|Python Linting、Formatting|推薦|
|Bandit|Python Security Analysis|選用|
|GitHub Actions|CI/CD 自動化|必須|
|GitHub Rulesets|限制未通過測試的 Code 合併|推薦|
|AGENTS.md|Codex 共用專案規則|必須|
|CLAUDE.md|Claude Code 共用專案規則|使用 Claude Code 時推薦|
|Skills|定義可重複使用的工程流程|推薦|
|MCP|連接外部系統與工具|選用|
|OpenAI API|在雲端 CI 中執行 Codex Agent|進階選用|
|Docker|隔離及部署環境|進階選用|
|OpenAI Agents SDK / LangGraph|自行建立 Agent Orchestration System|進階選用|

第一階段不需要安裝所有工具。使用你已經擁有的 Codex、Git、Python 及 GitHub 帳號，就可以建立初步的 Level 4 Workflow。

## 2.2 Codex、Skills、Harness、MCP、RAG 各自扮演什麼角色？

|技術|在這個 Project 的具體用途|
|---|---|
|AI Model|理解需求、推理、產生 Code|
|Coding Agent|利用 AI Model 讀取檔案、執行 Command、修改 Code|
|Multi-Agent|將不同工作分配給各自獨立的 Agent|
|Agent Harness|提供 Agent 執行環境、工具、規則、Context、權限、測試及監控|
|AGENTS.md|告訴所有 Codex Agents 必須遵守的專案規範|
|Agent Instructions|告訴特定 Agent 它的角色與責任|
|Skills|告訴 Agent 如何按照標準步驟完成某類工作|
|MCP|讓 Agent 存取 GitHub、Jira、資料庫、外部文件等工具|
|RAG|從大型文件庫或知識庫檢索相關資訊給 AI|
|CI/CD|自動驗證、建置、發布及部署 Code|
|AI Code Review|利用獨立 AI 審查程式碼變更|
|Human-in-the-loop|人類在重要決策點審查、批准或拒絕|

可以將它們理解為：

```
AI Model          = 大腦
Agent             = 具備工作能力的工程師
Agent Instructions= 工程師的職務說明
AGENTS.md         = 公司共同規章
Skills            = 標準作業流程 SOP
MCP               = 公司內外部工具的存取介面
Harness           = 整套工程工作環境與管理機制
CI/CD             = 自動化品質檢驗與交付產線
```

針對這次的 Task Scheduler，**RAG 和 MCP 並不是必要條件**。因為 Repository 很小，而且 Codex 可以直接讀取本地原始碼及文件。不要為了使用熱門技術而增加不必要的系統複雜度。

---

# 第三部分：了解你的 04_Task Scheduler Project

## 3.1 目前 Repository 的結構

根據公開 GitHub Repository，相關檔案結構如下。[GitHub](https://github.com/azizu06/ai-coding-interview-practice/blob/main/problems/04_task_scheduler/README.md)

```
D:\others\[ AI coding ]\ai-coding-interview-practice\
│
├── AGENTS.md
├── README.md
├── RUBRIC.md
├── INTERVIEWER_PROMPT.md
│
├── .github/
│   └── workflows/
│
├── problems/
│   ├── 01_word_container/
│   ├── 02_spell_checker/
│   ├── 03_inventory_packer/
│   │
│   └── 04_task_scheduler/
│       │
│       ├── README.md
│       │
│       ├── data/
│       │   ├── tasks_small.txt
│       │   ├── tasks_medium.txt
│       │   └── gen_data.py
│       │
│       └── src/
│           ├── main.py
│           ├── task_graph.py
│           ├── task_data.py
│           ├── solver.py
│           ├── test_task_graph.py
│           └── test_solver.py
│
├── tools/
│   ├── session.py
│   ├── run.py
│   └── verify.py
│
└── solutions/
```

## 3.2 假設這是公司交給你的需求

|Requirement ID|功能需求|
|---|---|
|FR-001|建立及管理 Tasks 與各自執行時間|
|FR-002|建立 Tasks 之間的 Dependencies|
|FR-003|修正既有 TaskGraph 中的兩個 Bugs|
|FR-004|實作 `execution_order()`|
|FR-005|實作 `finish_times()`|
|FR-006|實作 `has_cycle()`|
|FR-007|有多個 Ready Tasks 時，按照名稱字母順序選擇|
|FR-008|偵測 Cycle，並按照既有 API Contract 回報錯誤|
|NFR-001|支援大型 Task Graph|
|NFR-002|支援非常長的 Dependency Chain|
|NFR-003|通過 Correctness Tests|
|NFR-004|通過 Performance Tests|
|NFR-005|保持既有 API 相容性|

其中 `execution_order()` 與 `finish_times()` 遇到 Cycle 時，按照原始 Solver 的 API 定義應該拋出 `ValueError`，而 `has_cycle()` 則回傳 Boolean。[GitHub](https://github.com/azizu06/ai-coding-interview-practice/blob/main/problems/04_task_scheduler/src/solver.py)

### 既有 Performance Requirements

原始測試程式包含以下效能目標，但需要在適當階段啟用相關測試。

|Test Case|Tasks 數量|原始時間上限|
|---|--:|--:|
|Medium Dataset|2,000|1 秒|
|Large Dataset|20,000|1 秒|
|Huge Dataset|100,000|2 秒|
|Long Dependency Chain|50,000|1 秒|

這些 Timed Tests 是針對 Solver 的 Execution Order 與 Finish Times 計算，而不是包含全部 Data Loading 及 Graph 建立時間。實際 CI 執行時間也會受到 Runner 硬體差異影響。[GitHub](https://github.com/azizu06/ai-coding-interview-practice/blob/main/problems/04_task_scheduler/src/test_solver.py)

這些需求之後就會成為 Planning、Implementation、Testing 和 Review Agents 的共同依據。

---

# 第四部分：建立 Multi-Agent Engineering 的 Repository 架構

我建議最終建立以下結構。這是我們要規劃的新增架構，不代表你的 Repository 目前已經有這些檔案。

```
D:\others\[ AI coding ]\ai-coding-interview-practice\
│
├── AGENTS.md
├── README.md
├── RUBRIC.md
├── INTERVIEWER_PROMPT.md
│
├── .github/
│   └── workflows/
│
├── problems/
│   └── 04_task_scheduler/
│       │
│       ├── README.md
│       ├── data/
│       │   ├── tasks_small.txt
│       │   ├── tasks_medium.txt
│       │   └── gen_data.py
│       └── src/
│           ├── main.py
│           ├── task_graph.py
│           ├── task_data.py
│           ├── solver.py
│           ├── test_task_graph.py
│           └── test_solver.py
│
├── tools/
│   ├── session.py
│   ├── run.py
│   └── verify.py
│
├── solutions/
│
│
│
│
├──(add) CLAUDE.md
├──(add) .gitignore
├──(add) pyproject.toml
├──(add) requirements-dev.txt
│
├──(add) scripts/
│   └── ci/
│       ├── check_test_inventory.py
│       └── benchmark.py
│
├──(modify) .github/
│   ├── CODEOWNERS
│   ├── pull_request_template.md
│   ├── ISSUE_TEMPLATE/
│   │
│   └── workflows/
│       ├── task-scheduler-ci.yml
│       ├── task-scheduler-release.yml
│       └── ai-review.yml
│
├──(add) docs/
│   └── task_scheduler/
│       ├── REQUIREMENTS.md
│       ├── DESIGN.md
│       ├── IMPLEMENTATION_PLAN.md
│       ├── TEST_PLAN.md
│       ├── REVIEW_REPORT.md
│       ├── PERFORMANCE_REPORT.md
│       └── RELEASE_NOTES.md
│
├──(add) .agents/
│   └── skills/
│       ├── development-workflow/
│       │   └── SKILL.md
│       ├── debug-workflow/
│       │   └── SKILL.md
│       ├── testing-workflow/
│       │   └── SKILL.md
│       ├── code-review/
│       │   └── SKILL.md
│       └── release-workflow/
│           └── SKILL.md
│
├──(add) .claude/
│   └── agents/
│       └── independent-reviewer.md
│
├──(add) .codex/
│   ├── config.toml
│   │
│   └── agents/
│       ├── planner.toml
│       ├── implementer.toml
│       ├── reviewer.toml
│       ├── tester.toml
│       ├── verifier.toml
│       └── release-engineer.toml
```

## 4.1 各種設定檔的差別

|檔案|誰會使用|負責內容|
|---|---|---|
|`AGENTS.md`|所有相關 Codex Agents|專案共用規則|
|`CLAUDE.md`|Claude Code|Claude Code 專案共用規則|
|`.codex/config.toml`|Codex Runtime|Agent Runtime Configuration|
|`.codex/agents/*.toml`|個別 Codex Subagents|各個 Agent 的角色指令|
|`.claude/agents/*.md`|Claude Subagents|Claude Agent 角色定義|
|`.agents/skills/*/SKILL.md`|Codex Skills|可重複執行的工程流程|
|`docs/REQUIREMENTS.md`|所有工程師與 Agents|要完成什麼|
|`docs/DESIGN.md`|Planner、Implementer、Reviewer|系統如何設計|
|`docs/TEST_PLAN.md`|Tester、Verifier|系統如何驗證|
|`.github/workflows/*.yml`|GitHub Actions Runner|CI/CD 自動化程序|
|`.github/CODEOWNERS`|GitHub|程式碼責任歸屬|
|`pyproject.toml`|Python Development Tools|Ruff、Coverage 等工具設定|

需要注意：不是建立越多 Markdown File 越好，而是每份文件應該有明確的責任，避免相同規則散落在很多地方而互相衝突。

---

# 第五部分：Step 1 — 準備本地開發環境

以下指令都是 Windows CMD 的使用方式。

## 5.1 開啟 CMD 並進入 Repository

```
cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice"
```

因為你的目錄名稱包含空格及中括號，所以應該使用雙引號。

確認目前位置：
```
cd
dir /a
```

確認 Git Repository：
```
git status
git branch --show-current
git remote -v
git log -5 --oneline
```

## 5.2 確認所有工具版本

```
python --version

git --version

codex --version

codex --help

codex exec --help
```

如果已經安裝 Claude Code CLI：

```
claude --version
```

擁有 Claude 帳號不一定代表已經安裝 Claude Code CLI，或者具有相關的使用權限。這部分可以之後再確認。

Codex 已經支援 Windows Native 環境，因此這個專案不需要特別使用 WSL2。[ChatGPT Learn](https://learn.chatgpt.com/docs/windows/windows-sandbox)

## 5.3 安裝 GitHub CLI

GitHub CLI 的指令是 `gh`，與 `git` 不同。

```
winget install --id GitHub.cli -e
```

重新開啟 CMD：

```
gh --version
```

登入 GitHub：

```
gh auth login
```

依照畫面指示選擇 GitHub.com、HTTPS 及瀏覽器登入。

驗證：

```
gh auth status
```

之後就可以直接透過 CMD 建立 GitHub Issues、Pull Requests、查看 CI 結果及進行 Releases。[GitHub CLI](https://cli.github.com/manual/?utm_source=chatgpt.com)

## 5.4 建立獨立的 Python Environment

雖然原始題目主要使用 Python Standard Library，但為了之後的 Testing、Linting 與 Security Scan，建議建立 Virtual Environment。

```
python -m venv .venv
```

啟用：

```
.venv\Scripts\activate.bat
```

安裝開發工具：

```
python -m pip install --upgrade pip

python -m pip install ruff coverage bandit
```

確認：

```
ruff --version

coverage --version

bandit --version
```

正式建立 CI/CD 時，再將經過驗證的工具版本固定於 `requirements-dev.txt`，避免不同工程師使用不同工具版本造成結果不一致。

---

# 第六部分：Step 2 — 建立自己的 GitHub Repository

你目前 Clone 的 Repository 有可能仍然指向原作者的 GitHub。

先確認：

```
git remote -v
```

如果顯示的是原作者：

```
origin  https://github.com/azizu06/ai-coding-interview-practice.git
```

你不應該直接對原作者的 Repository 進行 Push。

## 6.1 選擇 GitHub Repository 建立方式

|方案|優點|缺點|
|---|---|---|
|Fork 原始 Repository|最簡單、保留上游關係|公開 Repository 的 Fork 有可見性限制|
|建立自己的 Public Repository|適合作為 Portfolio|所有程式碼及 Agent 規則可能公開|
|建立自己的 Private Repository|最接近公司開發環境|GitHub Free 的部分管理功能有限|
|建立只有 Task Scheduler 的獨立 Repo|專案乾淨，不受其他題目影響|需要整理原始碼與授權資訊|

我建議你第一次使用自己的獨立 Repository，保留原始 MIT License，並把原本的 Repository 當作 Upstream。

假設你在 GitHub 建立了一個空的 Repository，且本地目前是乾淨的 `main` Branch，可以執行：

```
git remote rename origin upstream
```

```
git remote add origin https://github.com/YOUR_USERNAME/ai-coding-interview-practice.git
```

```
git remote -v
```

```
git push -u origin main
```

將 `YOUR_USERNAME` 換成自己的 GitHub Username。

如果保留完整原始 Repository，也會包含其他題目、原始 Workflows 及參考解答。因此第一次 Push 前應先檢查 `.github/workflows/`，避免不相關的 Workflow 自動執行。若希望完全排除參考答案對 Agents 的影響，最好另外建立只含 04 題目、不含答案及其 Git History 的獨立 Repository。

## 6.2 建立 Infrastructure Branch

先不寫 Task Scheduler 的功能，而是建立工程環境。

```
git switch -c chore/agent-engineering-setup
```

這個 Branch 專門負責：

|工作項目|用途|
|---|---|
|Agent Configuration|建立不同 Agents|
|AGENTS.md|專案規範|
|Skills|開發 SOP|
|CI Configuration|自動化測試|
|PR Template|Code Review 格式|
|Development Dependencies|開發環境管理|

將基礎設施與 Feature Implementation 拆成不同 PR，是很值得培養的公司開發習慣。

---

# 第七部分：Step 3 — 設計 AGENTS.md

## 7.1 為什麼不能直接沿用原始 AGENTS.md？

你的 Repository 本來就有 `AGENTS.md`，而且已經是初步的 Agent Harness。

不過原始 AGENTS.md 是為了 Interview Practice 設計的，主要包含：

- 預設進入 ASK MODE，不修改程式碼。
- EDIT MODE 僅允許修改指定問題目錄。
- 限制存取參考解答。
- 限制自動填入測試 Expected Values。
- 限制自動啟用 Timed Tests。
- 面試練習期間不得執行 `tools/verify.py`。[GitHub](https://github.com/azizu06/ai-coding-interview-practice/blob/main/AGENTS.md)

這與我們目前要模擬的公司工程專案不同。

因此，應該明確區分：

|Mode|使用方式|
|---|---|
|Interview Practice Mode|維持原始規則，模擬 Coding Interview|
|Engineering Mode|允許多 Agent 協作、獨立測試及 CI/CD 建置|
|Read-only Planning Mode|只做分析及規劃，不修改檔案|

Codex 會依照 Repository 與工作目錄載入不同層級的 AGENTS.md，因此可以透過專案共用規則以及子目錄的特殊規則進行管理。[ChatGPT Learn](https://learn.chatgpt.com/docs/agent-configuration/agents-md)

## 7.2 建議的 AGENTS.md 範例

這是未來 Engineering Mode 可以採用的規則範例，不需要現在覆蓋原始檔案。

```
# AGENTS.md

## Project

AI-assisted Task Scheduler Engineering Project.

## Operating Mode

Default: Read-only Planning.

Engineering Mode must be explicitly authorized
by the human project owner.

## Scope

Feature changes are limited to:

- problems/04_task_scheduler/
- docs/task_scheduler/

Infrastructure changes require separate approval.

## Source of Truth

- Project README
- REQUIREMENTS.md
- Approved DESIGN.md
- Existing public API contracts

## Prohibited Actions

- Never access solutions/.
- Never access reference answer keys.
- Never run tools/verify.py.
- Never hardcode expected answers.
- Never weaken existing test assertions.
- Never disable tests to make CI pass.
- Never commit credentials or API keys.
- Never push directly to main.
- Never merge or deploy without authorization.

## Agent Roles

- Planner: requirements and design.
- Implementer: production code.
- Tester: independent test development.
- Reviewer: read-only code review.
- Verifier: execute and validate tests.
- Release Engineer: release preparation.

## Development Workflow

1. Understand requirements.
2. Establish baseline tests.
3. Produce an implementation plan.
4. Obtain human approval.
5. Implement and develop tests.
6. Perform independent code review.
7. Resolve blocking findings.
8. Run verification.
9. Create pull request.
10. Pass CI.
11. Obtain human approval.
12. Merge and release.

## Definition of Done

- All requirements implemented.
- All required tests executed and passed.
- Performance requirements satisfied.
- No unresolved blocking review findings.
- CI passed.
- Human approval obtained.
```

### AGENTS.md 是否就是 System Prompt？

不完全是。

|層級|功能|
|---|---|
|Model System Instructions|AI 平台本身提供的高層規則|
|Developer Instructions|Agent 開發者設定的角色與操作指令|
|AGENTS.md|Repository 層級的工作規範|
|Task Prompt|當前需要處理的任務|

AGENTS.md 比較像所有 Agents 共用的 Repository Instruction，而不是你能直接取代 AI Model 的底層 System Prompt。

---

# 第八部分：Step 4 — 建立真正的 Multi-Agent System

這是整套 Level 4 Engineering 最核心的部分。

## 8.1 規劃六種 Agent

主要 Codex Session 擔任 Orchestrator，再由它管理以下 Agents。

|Agent|模擬公司角色|責任|預定檔案修改範圍|
|---|---|---|---|
|Orchestrator|Tech Lead / Project Manager|任務管理、協調、Quality Gate|依批准範圍|
|Planning Agent|Software Architect|需求分析、設計、任務拆解|設計文件|
|Implementation Agent|Software Engineer|Debug、Coding、Optimization|Production Code|
|Testing Agent|SDET / QA Engineer|獨立設計及撰寫 Tests|Test Files|
|Review Agent|Senior Engineer|Correctness、Security、Architecture Review|不修改|
|Verification Agent|QA / Build Engineer|執行測試及驗證品質|原則上不修改 Source|
|Release Agent|DevOps / Release Engineer|Packaging、Release Notes、部署規劃|Release Files|

這些 Agents 可以使用相同的 AI Model，也可以使用不同 Model。

**Multi-Agent 的核心不是一定要使用不同 AI Model，而是擁有不同角色、獨立 Context、任務範圍、輸入、輸出及驗證責任。**

## 8.2 建立 Codex Configuration

在 Repository Root 下建立：

```
.codex/config.toml
```

範例：

```
[agents]
enabled = true
max_concurrent_threads_per_session = 4
```

這個設定代表主要 Session 可以同時開啟最多四個 Subagent Threads。

目前 Codex 支援將自訂 Agent 定義放在 `.codex/agents/`，每個 Agent 使用獨立 TOML File，核心欄位包含 `name`、`description` 和 `developer_instructions`。舊版 Codex 的部分設定名稱可能不同，實際應以安裝版本為準。[ChatGPT Learn](https://learn.chatgpt.com/docs/agent-configuration/subagents)

## 8.3 Planning Agent

檔案：

```
.codex/agents/planner.toml
```

```
name = "planner"

description = """
Analyze requirements, inspect the existing codebase,
and produce an implementation plan.
"""

developer_instructions = """
You are a senior software architect.

Responsibilities:

1. Understand project requirements.
2. Inspect the existing source code.
3. Identify API contracts.
4. Identify risks and dependencies.
5. Evaluate algorithm options.
6. Produce a task breakdown.
7. Define acceptance criteria.
8. Identify verification requirements.

Do not modify production code.
Do not access reference solutions.
Do not implement algorithms.

Return:

- Requirements summary
- Architecture analysis
- Implementation plan
- Risk assessment
- Acceptance criteria
- Open questions

Wait for human approval before implementation.
"""
```

### Planning Agent 應該產生什麼？

假設它讀取 04 題目，最後應該整理：

```
Task 01: Understand TaskGraph API

Task 02: Reproduce existing bugs

Task 03: Design regression tests

Task 04: Fix TaskGraph defects

Task 05: Implement execution_order()

Task 06: Implement finish_times()

Task 07: Implement has_cycle()

Task 08: Validate correctness

Task 09: Validate performance

Task 10: Independent review
```

Planner 不應直接完成所有工作，而是將工作拆解成其他 Agents 可以執行的任務。

## 8.4 Implementation Agent

檔案：

```
.codex/agents/implementer.toml
```

```
name = "implementer"

description = """
Implement approved features and fix production bugs
within the assigned source code scope.
"""

developer_instructions = """
You are a senior Python software engineer.

Responsibilities:

1. Follow the approved implementation plan.
2. Reproduce and fix assigned bugs.
3. Implement required functionality.
4. Preserve existing public APIs.
5. Optimize time and space complexity.
6. Keep changes minimal and maintainable.

Allowed production files:

- problems/04_task_scheduler/src/task_graph.py
- problems/04_task_scheduler/src/solver.py

Do not:

- Modify test assertions.
- Disable existing tests.
- Modify CI workflows.
- Modify requirements.
- Access reference solutions.
- Commit or push without approval.

Return:

- Changed files
- Implementation summary
- Complexity analysis
- Tests executed
- Known limitations
"""
```

Implementation Agent 主要負責 Production Code。

如果它發現某個 Unit Test Fail，不能直接把測試改成符合它自己產生的程式碼。

## 8.5 Testing Agent

檔案：

```
.codex/agents/tester.toml
```

```
name = "tester"

description = """
Independently design regression, correctness,
edge case, and performance tests.
"""

developer_instructions = """
You are a software development engineer in test.

Derive expected behavior from requirements and
documented API contracts.

Do not assume the implementation is correct.

Responsibilities:

1. Reproduce reported bugs.
2. Design independent regression tests.
3. Test normal cases.
4. Test edge cases.
5. Test invalid inputs.
6. Test performance requirements.
7. Identify missing test coverage.

Allowed modifications:

- test_task_graph.py
- test_solver.py
- approved additional test files

Do not modify production code.
Do not weaken existing assertions.
Do not access reference solutions.

Return:

- Test plan
- Test cases added
- Requirement coverage
- Test execution results
- Missing coverage
"""
```

Testing Agent 最重要的特徵是：**不能以 Implementation Agent 的輸出作為唯一判定答案正確與否的依據。**

它應該從原始需求、API Contract 及獨立推導的 Expected Results 建立測試。

## 8.6 Review Agent

檔案：

```
.codex/agents/reviewer.toml
```

```
name = "reviewer"

description = """
Perform independent read-only code review
focused on correctness and engineering risks.
"""

developer_instructions = """
You are a senior software engineer responsible
for independent code review.

Review the approved requirements and Git diff.

Evaluate:

- Functional correctness
- Edge cases
- Algorithm complexity
- Memory usage
- API compatibility
- Security risks
- Maintainability
- Test adequacy
- Regression risks

Do not modify files.
Do not implement fixes.
Do not access reference solutions.

Every finding must include:

- Severity
- File and line number
- Description
- Evidence
- Impact
- Recommended correction

Return one verdict:

APPROVE
REQUEST_CHANGES
INCONCLUSIVE
"""
```

這個 Agent 不應直接修正 Code，因為修改後需要由 Implementation Agent 重新負責，再進行一次 Review。

## 8.7 Verification Agent

檔案：

```
.codex/agents/verifier.toml
```

```
name = "verifier"

description = """
Execute deterministic verification and validate
the actual engineering acceptance criteria.
"""

developer_instructions = """
You are a software verification engineer.

Responsibilities:

1. Execute required unit tests.
2. Verify required tests are enabled.
3. Run integration tests.
4. Run coverage analysis.
5. Run lint and security checks.
6. Run performance tests.
7. Record actual exit codes and results.

Do not modify production code.
Do not modify test assertions.
Do not report success without execution evidence.

Return:

- Git commit or diff identity
- Commands executed
- Test counts
- Passed tests
- Failed tests
- Skipped tests
- Coverage results
- Benchmark results
- PASS, FAIL, or BLOCKED
"""
```

這個 Agent 與 Testing Agent 的差異非常重要。

|項目|Testing Agent|Verification Agent|
|---|---|---|
|設計 Test Cases|Yes|No|
|撰寫測試程式|Yes|No|
|分析測試覆蓋範圍|Yes|Yes|
|執行完整測試|Yes|Yes|
|進行最終驗收|No|Yes|
|修改 Production Code|No|No|
|應對驗證結果提供實際證據|Yes|Yes|

## 8.8 Release Engineer Agent

檔案：

```
.codex/agents/release-engineer.toml
```

```
name = "release_engineer"

description = """
Prepare release artifacts, release notes,
and deployment verification.
"""

developer_instructions = """
You are a release and DevOps engineer.

Responsibilities:

- Check CI results.
- Prepare release notes.
- Validate package contents.
- Identify deployment risks.
- Prepare rollback procedures.
- Verify artifact version and commit SHA.

Do not publish releases without approval.
Do not deploy to production without approval.
Do not modify application logic.
Do not bypass failed quality gates.
"""
```

## 8.9 Agent Instructions 不等於真正的權限隔離

這一點是目前建立 Codex Multi-Agent System 時非常重要的技術細節。

即使你在 Reviewer 的 TOML 裡寫：

```
Do not modify files.
```

這仍然是給模型的指令，不一定是作業系統層級的安全限制。

目前 Codex Subagents 會繼承 Parent Session 的 Sandbox 與 Approval Policy，不能單靠 Custom Agent File 將某個 Agent 強制切換成完全不同的 Sandbox。[ChatGPT Learn](https://learn.chatgpt.com/docs/agent-configuration/subagents)

所以：

|方式|限制強度|
|---|---|
|Prompt 要求不修改 Code|軟性限制|
|Agent Instructions|角色規範|
|Read-only Sandbox|技術層級限制|
|Separate Worktree|降低工作目錄衝突|
|Separate Container / OS Account|更強的環境隔離|
|GitHub Branch Protection|伺服器端合併限制|
|CI Quality Gate|可執行的品質驗證|

正式公司環境不能只依靠 Prompt 來建立安全邊界。

---

# 第九部分：Step 5 — 建立 Skills

## 9.1 Agent 與 Skill 的差別

|Agent|Skill|
|---|---|
|定義由誰執行工作|定義如何執行工作|
|具備角色與責任|具備標準流程|
|Implementation Agent|Debug Workflow Skill|
|Testing Agent|Testing Workflow Skill|
|Review Agent|Code Review Skill|
|Release Agent|Release Workflow Skill|

不同 Agent 可以使用同一個 Skill。例如 Implementation Agent 與 Verification Agent 都可能需要使用 Testing Skill。

Codex 目前的 Repository Skills 可以放在 `.agents/skills/`，以 `SKILL.md` 定義可重複使用的流程，也可以包含 Scripts、Reference Documents 等資源。[ChatGPT Learn](https://learn.chatgpt.com/docs/build-skills)

## 9.2 建立 Development Workflow Skill

```
.agents/skills/development-workflow/SKILL.md
```

```
---
name: development-workflow
description: >
  Use this skill when implementing a software
  feature with independent planning, testing,
  review, and verification.
---

# Development Workflow

## Phase 1: Planning

- Read requirements.
- Identify acceptance criteria.
- Delegate analysis to planner.
- Obtain human approval.

## Phase 2: Implementation and Testing

- Delegate implementation to implementer.
- Delegate independent test design to tester.
- Keep production and test ownership separate.

## Phase 3: Review

- Delegate code review to reviewer.
- Collect severity-ranked findings.
- Return blocking findings to implementer.

## Phase 4: Verification

- Delegate execution to verifier.
- Verify actual test results.
- Verify benchmark requirements.

## Phase 5: Delivery

- Prepare pull request.
- Require CI success.
- Require human approval.
- Prepare release artifacts.

## Failure Handling

If any quality gate fails:

- Do not merge.
- Do not weaken tests.
- Record the failure.
- Return to the responsible agent.
```

## 9.3 其他建議建立的 Skills

|Skill|標準流程|
|---|---|
|`debug-workflow`|Reproduce → Root Cause → Regression Test → Fix → Verify|
|`testing-workflow`|Requirements → Test Matrix → Execution → Coverage → Report|
|`code-review`|Git Diff → Correctness → Performance → Security → Findings|
|`performance-analysis`|Benchmark → Profiling → Bottleneck → Optimization → Benchmark|
|`release-workflow`|CI → Package → Smoke Test → Release → Rollback|
|`fix-ci`|Read CI Logs → Reproduce → Fix → Local Tests → New Commit|

建立這些 Skills 的意義是，下一次你開發其他 Project，就不用重新輸入非常長的 Prompt。

---

# 第十部分：Step 6 — 正式啟動 Codex Multi-Agent Workflow

到這個階段，假設前面的 Agent Configuration 與 Skills 都已經建立完成。

## 10.1 第一次啟動 Codex：只允許 Planning

從 Repository Root 啟動：

```
cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice"
```

```
codex --sandbox read-only --ask-for-approval on-request
```

這樣可以先進行只讀分析。

進入 Codex 後，可以輸入以下 Prompt。

```
We are treating problems/04_task_scheduler as a
production software engineering project rather
than a timed coding interview.

We are currently in read-only planning mode.

Read AGENTS.md and the Task Scheduler requirements.

Identify the available custom subagents and skills.

Do not modify files, create commits, or access
reference solutions.

Delegate requirements analysis to the planner agent.

Report:

1. Project requirements
2. Existing architecture
3. Agent responsibilities
4. Proposed implementation workflow
5. Test strategy
6. CI/CD strategy
7. Open questions

Wait for human approval before implementation.
```

這裡你是 Human Engineer，主要 Codex Session 是 Orchestrator。

```
You
 │
 └── Codex Main Session
          │
          └── planner Agent
                   │
                   ├── Read README
                   ├── Inspect Existing Code
                   ├── Analyze Requirements
                   └── Return Plan
```

如果想查看 Codex Subagents 的執行情況，目前官方 CLI 提供：

```
/subagents
```

也可以使用：

```
/permissions
```

查看或調整目前 Session 的操作權限。[ChatGPT Learn](https://learn.chatgpt.com/docs/agent-configuration/subagents)

---

# 第十一部分：Step 7 — 建立公司式的 Project Requirements 與 Issue

## 11.1 GitHub Issue

在公司開發軟體時，通常不是直接打開 Codex，說「幫我完成這個功能」，而是先有可追蹤的 Issue 或 Ticket。

例如：

```
Issue #12

Implement Production-Ready Task Scheduler
```

Issue 應包含：

|欄位|內容|
|---|---|
|Business Objective|建立可靠的 Task Dependency Scheduler|
|Scope|TaskGraph、Solver、Tests|
|Out of Scope|GUI、Database、Distributed Scheduling|
|Functional Requirements|排程、完成時間、Cycle Detection|
|Non-functional Requirements|Performance、Reliability|
|Acceptance Criteria|所有必要 Tests 通過|
|Dependencies|TaskGraph API|
|Owner|Human Engineer|
|Priority|High|

你可以透過 GitHub 網頁的 Issues → New Issue 建立，也可以使用 CMD：

```
gh issue create --title "Implement production-ready Task Scheduler"
```

## 11.2 將 Issue 拆解為 Engineering Tasks

|Task ID|工作內容|負責人|Dependency|
|---|---|---|---|
|TS-01|Requirements Analysis|Planner|None|
|TS-02|Baseline Testing|Verifier|TS-01|
|TS-03|TaskGraph Regression Tests|Tester|TS-01|
|TS-04|Fix TaskGraph|Implementer|TS-03|
|TS-05|Solver Design|Planner|TS-01|
|TS-06|Solver Implementation|Implementer|TS-04、TS-05|
|TS-07|Independent Solver Tests|Tester|TS-05|
|TS-08|Integration Testing|Verifier|TS-06、TS-07|
|TS-09|Code Review|Reviewer|TS-08|
|TS-10|Performance Optimization|Implementer|TS-09 或效能失敗|
|TS-11|Final Verification|Verifier|TS-09、TS-10|
|TS-12|CI/CD Delivery|Release Engineer|TS-11|

這其實跟你要開發的 Task Scheduler 本身非常相似：每個 Engineering Task 也有自己的 Dependencies。

---

# 第十二部分：Step 8 — 建立 Baseline Testing

在修改任何程式碼之前，首先要了解目前專案有哪些 Tests Pass，哪些 Tests Fail。

## 12.1 執行既有 Demo

```
python problems\04_task_scheduler\src\main.py
```

## 12.2 執行原始 Unit Tests

```
python -m unittest discover -s problems\04_task_scheduler\src -v
```

或者：

```
cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice\problems\04_task_scheduler\src"
```

只測試 TaskGraph：

```
python -m unittest test_task_graph -v
```

只測試 Solver：

```
python -m unittest test_solver -v
```

按照原始 README，未完成的 Solver 測試出現 Failure 屬於初始狀態，而不是代表你的 Clone 壞掉。[GitHub](https://github.com/azizu06/ai-coding-interview-practice/blob/main/problems/04_task_scheduler/README.md)

## 12.3 指派 Verification Agent

回到 Repository Root 啟動 Codex，使用 Prompt：

```
Delegate baseline verification to the verifier agent.

Run the existing TaskGraph and Solver unit tests.

Do not modify files.

Report:

- Commands executed
- Tests discovered
- Passed tests
- Failed tests
- Skipped tests
- Disabled or commented-out tests
- Actual exit codes
- Baseline risks

Do not attempt to fix any failures.
```

Verification Agent 應該產生類似下面的結果格式。

以下是示意，不是我實際執行你的本地測試所得的結果。

```
BASELINE REPORT

Commit: abc1234

TaskGraph Tests:
    Status: PASS
    Active tests: ...

Solver Tests:
    Status: FAIL
    Reason: Solver methods not implemented.

Disabled Tests:
    Additional correctness tests
    Performance tests

Overall:
    BASELINE ESTABLISHED
    PROJECT NOT READY FOR RELEASE
```

**建立 Baseline 的目的，是確定我們後續的 Code Changes 真正改善了什麼，而不是靠 AI 宣稱修改成功。**

---

# 第十三部分：Step 9 — Implementation Agent 與 Testing Agent 協作

## 13.1 不要一開始就讓所有 Agents 同時修改 Code

以下方式很容易發生問題：

```
Implementation Agent ──► 修改 solver.py

Testing Agent ─────────► 修改 solver.py

Review Agent ──────────► 修改 solver.py

Optimization Agent ────► 修改 solver.py
```

多個 Agent 同時修改同一個檔案，可能導致互相覆蓋、衝突或不一致。

比較正確的方式是：

```
Implementation Agent ──► task_graph.py / solver.py

Testing Agent ─────────► test_task_graph.py
                         test_solver.py
                         additional tests

Review Agent ──────────► Review Report

Verification Agent ────► Test Report
```

## 13.2 建立 Feature Branch

假設 Infrastructure 已經準備完成並合併至 main：

```
git switch main
git pull --ff-only origin main
git switch -c feature/04-task-scheduler
```

## 13.3 方案 A：同一個 Codex Session 下的 Subagents

這是我最推薦初學者先使用的方式。

以受控的可寫權限啟動：

```
codex --sandbox workspace-write --ask-for-approval on-request
```

然後輸入：

```
Use the approved development-workflow skill.

Act as the orchestrator of the Task Scheduler
engineering project.

Delegate production implementation to implementer.

Delegate independent test development to tester.

The implementer owns production source files.

The tester owns test files only.

Both agents must follow the approved requirements.

Do not let either agent access reference solutions.

Do not allow concurrent modifications to the same file.

Wait for both agents to finish their assigned work.

Then delegate integrated verification to verifier.

Do not commit, push, merge, or release anything
without human approval.
```

主要 Codex Agent 應該負責協調：

```
                  Orchestrator
                       │
           ┌───────────┴───────────┐
           │                       │
           ▼                       ▼
     Implementation              Tester
           │                       │
           │                       ├── Requirements
           ├── Bug Fix             ├── Regression Tests
           ├── Solver              ├── Edge Cases
           └── Optimization        └── Performance Tests
           │                       │
           └───────────┬───────────┘
                       ▼
               Integrated Verification
```

Testing Agent 可以先獨立撰寫 Test Cases，但最終驗證必須在 Implementation 與 Tests 完成整合之後才進行。

## 13.4 方案 B：Git Worktree，讓 Agents 擁有獨立的工作環境

這是更接近正式公司多 Agent 並行開發的方式。

假設目前位於 Repository Root：

```
git worktree add "..\scheduler-implementation" -b agent/implementation
```

```
git worktree add "..\scheduler-testing" -b agent/testing
```

查看：

```
git worktree list
```

此時你的筆電會有三個工作目錄：

```
D:\others\[ AI coding ]\
│
├── ai-coding-interview-practice/
│   └── Integration Branch
│
├── scheduler-implementation/
│   └── agent/implementation Branch
│
└── scheduler-testing/
    └── agent/testing Branch
```

### 開啟 CMD 1

```
cd /d "D:\others\[ AI coding ]\scheduler-implementation"
```

```
codex --sandbox workspace-write
```

這個 Session 負責 Implementation。

### 開啟 CMD 2

```
cd /d "D:\others\[ AI coding ]\scheduler-testing"
```

```
codex --sandbox workspace-write
```

這個 Session 負責 Testing。

### 開啟 CMD 3

```
cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice"
```

這裡作為 Integration 與 Orchestrator 的工作目錄。

### Agent 分別完成工作後

檢查兩個 Branch 的 Git Diff，分別 Commit，再從 Integration Branch 合併：

```
git merge --no-ff agent/implementation
```

```
git merge --no-ff agent/testing
```

如果產生 Merge Conflict，應該由 Integration Owner 或 Human Engineer 決定如何處理。

|比較|同一 Session Subagents|Git Worktree|
|---|---|---|
|設定難度|低|中|
|Agent 協調|Codex 內建|需要自行管理或 Orchestrator|
|工作目錄隔離|可能共享|獨立|
|Git Branch 隔離|不一定|Yes|
|多 Agent 並行修改|需要明確分配檔案|較容易管理|
|適合專案|小型、中型|中型、大型|
|初學者推薦|★★★★★|★★★★☆|

Worktree 可以隔離 Git 工作目錄，但不是安全 Sandbox；Agents 仍然可能在權限允許時讀取其他目錄。因此大型公司還可能使用獨立 Container 或執行環境。

---

# 第十四部分：Step 10 — 建立完整 Testing Strategy

不能只要求 Testing Agent 執行現有的 Unit Tests。

你應該要求它根據需求建立完整的 Test Matrix。

## 14.1 Task Scheduler Test Matrix

|Test Category|Test Case|驗證目標|
|---|---|---|
|Unit Test|Add Task|基礎資料結構|
|Unit Test|Add Dependency|Dependency 方向正確|
|Regression Test|Bug 1|修正後不能再次出現|
|Regression Test|Bug 2|修正後不能再次出現|
|Correctness|Single Task|最基本 Case|
|Correctness|Independent Tasks|字母順序|
|Correctness|Multiple Dependencies|Dependency 完整性|
|Correctness|Diamond Graph|等待最慢 Dependency|
|Correctness|Disconnected Graph|多組獨立 Tasks|
|Edge Case|Empty Graph|邊界處理|
|Edge Case|Self Cycle|Cycle Detection|
|Edge Case|Multiple-node Cycle|Cycle Detection|
|Edge Case|Cycle 與 DAG 混合|部分 Graph 不可執行|
|Edge Case|Repeated Solver Calls|不破壞 Graph State|
|API Test|Cycle Exception|確認 `ValueError`|
|Integration Test|Small Data File|Loader + Graph + Solver|
|Integration Test|Medium Data File|End-to-end 功能|
|Performance Test|20,000 Tasks|Scalability|
|Performance Test|100,000 Tasks|Scalability|
|Stress Test|50,000-task Chain|避免 Recursion Depth 問題|
|Property-based Test|Random DAG|驗證 Graph Properties|
|Determinism Test|Repeated Runs|相同輸入得到一致結果|

部分邊界行為，例如 Empty Graph、重複 Dependency 或非法 Duration，應先依照既有 API Contract 決定，而不是讓 Testing Agent 自行定義新的產品行為。

## 14.2 Test-driven Development（TDD）

針對兩個 TaskGraph Bugs，最適合的流程是：

```
Testing Agent
      │
      ▼
建立可以重現 Bug 的 Regression Test
      │
      ▼
執行 Test → FAIL
      │
      ▼
Implementation Agent 修正 Bug
      │
      ▼
執行 Test → PASS
      │
      ▼
Review Agent 檢查 Fix
      │
      ▼
Verification Agent 執行全部 Tests
```

也就是常說的：

```
RED → GREEN → REFACTOR
```

|階段|意思|
|---|---|
|RED|先確認測試可以抓到 Bug|
|GREEN|進行最小修正讓測試通過|
|REFACTOR|在不改變功能的情況下改善程式碼|
|REGRESSION|確保原本功能沒有被破壞|

## 14.3 Test Coverage

安裝 Coverage.py 後：

```
python -m coverage run --branch --source=problems/04_task_scheduler/src -m unittest discover -s problems/04_task_scheduler/src -v
```

```
python -m coverage report -m
```

產生 HTML Report：

```
python -m coverage html
```

之後會產生：

```
htmlcov/index.html
```

不過要注意，你的 Coverage 應該主要分析 Production Code，而不是讓大量 Test Files 及 Data Generators 影響結果。正式使用時應透過 `pyproject.toml` 設定 Coverage 範圍。

### Coverage Metrics 建議

|Metric|建議目標|
|---|--:|
|Functional Requirements Coverage|100%|
|Line Coverage|≥ 90%|
|Branch Coverage|≥ 85%|
|Critical Cycle Detection Cases|全部通過|
|Regression Tests|全部通過|
|Required Performance Tests|全部執行並通過|
|Unresolved Critical Bugs|0|

以上是這個練習 Project 可以採用的品質目標，不是原始 Repository 的硬性規範，也不是每間公司的通用門檻。

---

# 第十五部分：Step 11 — 建立 Multi-layer AI Code Review

這一部分也很接近你之前研究過的多層程式碼審查架構。

不能只讓 Reviewer Agent 看一次程式碼，然後回覆 LGTM（Looks Good To Me）。

## 15.1 建議的七層 Code Review

|Layer|審查方式|負責者|
|---|---|---|
|Layer 1|Syntax、Linting、Formatting|Ruff / Python|
|Layer 2|Unit Tests、Regression Tests|unittest|
|Layer 3|Correctness、Edge Cases|Codex Review Agent|
|Layer 4|Architecture、Complexity、Performance|專業 Reviewer Agent|
|Layer 5|Security、Dependencies|Bandit / Security Tools|
|Layer 6|Cross-model Independent Review|Claude Code|
|Layer 7|Final Human Approval|Human Engineer|

```
Code Change
     │
     ▼
Static Analysis
     │
     ▼
Automated Testing
     │
     ▼
AI Correctness Review
     │
     ▼
Architecture & Performance Review
     │
     ▼
Security Review
     │
     ▼
Independent Claude Review
     │
     ▼
Human Approval
```

## 15.2 讓 Codex Reviewer 執行 Code Review

Prompt：

```
Delegate an independent review to the reviewer agent.

Review the complete Task Scheduler change
against the approved requirements.

Inspect the Git diff relative to main.

Focus on:

1. Functional correctness
2. Dependency direction
3. Cycle handling
4. Deterministic ordering
5. API compatibility
6. Time complexity
7. Space complexity
8. Large graph scalability
9. Test adequacy
10. Regression risks

Do not modify any files.

Report findings with severity, location,
evidence, and recommended fixes.
```

另外 Codex 本身也有內建的 Code Review 功能：

```
/review
```

可以用於審查 Git 工作目錄的變更或相對於 Base Branch 的差異。[ChatGPT Learn](https://learn.chatgpt.com/docs/code-review?trk=article-ssr-frontend-pulse_little-text-block&utm_source=chatgpt.com)

## 15.3 Code Review Report 格式

假設 Reviewer 回報以下問題：

```
REVIEW REPORT

Finding: R-001
Severity: P1
Location: solver.py:XX

Problem:
Cycle handling may not match the documented API.

Impact:
A caller may receive an incomplete result.

Recommendation:
Verify cycle detection and the required exception behavior.

Verdict:
REQUEST_CHANGES
```

這是示意的 Review Finding，並非原始程式的實際分析結果。

### Severity 定義

|Severity|意義|是否阻止合併|
|---|---|---|
|P0|Critical security / catastrophic failure|Yes|
|P1|Major correctness / functional issue|Yes|
|P2|Significant maintainability / performance issue|視 Acceptance Criteria|
|P3|Minor quality improvement|通常不阻止|
|Nit|Formatting、Naming 等小建議|No|

## 15.4 Review-Fix Loop

```
Reviewer Agent
      │
      ▼
REQUEST_CHANGES
      │
      ▼
Orchestrator
      │
      ▼
Implementation Agent
      │
      ▼
Fix Review Findings
      │
      ▼
Verification Agent
      │
      ▼
Reviewer Agent 再次審查
      │
      ├── Fail ──► Repeat
      │
      └── Pass ──► Pull Request
```

為了避免 Agents 無限互相修改，建議設定最多三輪自動修正。三輪之後仍未通過，就由 Human Engineer 介入判斷。

此外，每次 Code Modification 都可能使之前的 Review 失效，因此 Review Report 最好包含 Git Commit SHA。

---

# 第十六部分：Step 12 — 使用 Claude Code 作為獨立 Review Agent

你已經有 Codex 與 Claude 帳號，因此可以進一步建立 Cross-model Review。

## 16.1 建立 Claude Code Custom Agent

```
.claude/agents/independent-reviewer.md
```

```
---
name: independent-reviewer
description: Independently review Task Scheduler changes.
tools: Read, Grep, Glob
---

You are an independent senior software engineer.

Review the implementation against project requirements.

Do not assume Codex-generated code is correct.

Evaluate:

- Functional correctness
- Algorithm complexity
- Edge cases
- Performance risks
- Test adequacy
- Maintainability

Do not modify files.

Return severity-ranked findings and a final verdict.
```

Claude Code 使用 Markdown 加 YAML Frontmatter 定義 Subagents，並可以限制 Agent 可使用的工具。[Claude](https://code.claude.com/docs/en/sub-agents)

上面只允許讀取及搜尋工具，因此可以先由 Human Engineer 提供 Git Diff，避免需要開放額外的 Shell 權限。

## 16.2 AGENTS.md 與 CLAUDE.md

可以建立一個簡單的 `CLAUDE.md`：

```
# Claude Project Instructions

Read AGENTS.md and follow the shared
engineering requirements.

Your primary role in this project is
independent code review.

Do not modify production code.

Do not access reference solutions.

Review the implementation independently.
```

## 16.3 執行 Claude Code Review

從 CMD：

```
claude
```

輸入：

```
Use the independent-reviewer agent.

Review the Task Scheduler implementation
against the approved requirements.

Do not read previous AI review conclusions
before producing your own assessment.

Do not modify any files.

Return actionable findings with evidence.
```

這個流程會變成：

```
               Task Scheduler Requirements
                          │
                ┌─────────┴─────────┐
                ▼                   ▼
          Codex Reviewer       Claude Reviewer
                │                   │
                ▼                   ▼
          Review Report A     Review Report B
                │                   │
                └─────────┬─────────┘
                          ▼
                  Human Engineer
                          │
                          ▼
                   Final Decision
```

兩套不同的模型可能有不同的推理優勢及盲點，但它們同時認為 Code 正確，仍然不能證明 Code 一定正確。最終仍要依靠可執行的測試和人類判斷。

---

# 第十七部分：Step 13 — 建立 Git Development Workflow

## 17.1 公司常見的 Git Branch Workflow

```
main
 │
 ├── chore/agent-engineering-setup
 │              │
 │              └── PR #1 ──► Merge main
 │
 ├── feature/04-task-scheduler
 │              │
 │              ├── agent/implementation
 │              ├── agent/testing
 │              │
 │              ├── AI Review
 │              ├── Verification
 │              │
 │              └── PR #2 ──► Merge main
 │
 └── Release
        └── v0.1.0
```

## 17.2 建立有意義的 Commits

不要讓所有修改最後都變成一個 Commit：

```
git commit -m "AI finished task"
```

比較好的 Commit History：

```
chore: configure multi-agent engineering workflow

test: add regression tests for task graph

fix: correct task graph behavior

feat: implement task scheduler solver

test: add solver edge cases

perf: optimize scheduling for large graphs

docs: add performance verification report

ci: add task scheduler quality gates
```

每個 Commit 最好對應一個明確的工程責任。

## 17.3 檢查 Git Diff

```
git status
```

```
git diff
```

```
git diff --stat
```

```
git diff main...HEAD
```

Stage 指定檔案：

```
git add problems/04_task_scheduler/src/task_graph.py
```

```
git commit -m "fix: correct task graph behavior"
```

Push Feature Branch：

```
git push -u origin feature/04-task-scheduler
```

## 17.4 建立 Pull Request

```
gh pr create --base main --head feature/04-task-scheduler
```

也可以透過 GitHub 網頁建立 PR。

PR 描述應該包含：

|欄位|內容|
|---|---|
|Summary|這次完成哪些功能|
|Related Issue|對應 GitHub Issue|
|Implementation|實作方法|
|Tests|新增及執行哪些測試|
|Performance|Benchmark 結果|
|AI Review|Codex / Claude Review 結果|
|Known Limitations|尚有哪些限制|
|Risk|變更可能造成什麼問題|
|Rollback|如何復原|
|Human Review|最後審查結果|

這時 GitHub Actions 就會開始接管自動化驗證。

---

# 第十八部分：Step 14 — 建立完整 CI Pipeline

## 18.1 CI 是什麼？

CI（Continuous Integration）代表任何開發者或 Agent 將程式碼提交至 GitHub 時，都能自動進行一致的驗證。

它不是讓 AI 回答「Code 看起來沒有問題」，而是透過真正執行的程式建立品質門檻。

```
Developer / AI Agent
         │
         ▼
Git Commit
         │
         ▼
Git Push
         │
         ▼
GitHub Pull Request
         │
         ▼
GitHub Actions Runner
         │
         ├── Checkout Code
         ├── Setup Python
         ├── Install Dependencies
         ├── Static Analysis
         ├── Unit Tests
         ├── Regression Tests
         ├── Integration Tests
         ├── Coverage
         ├── Security Scan
         └── Performance Tests
         │
         ▼
      Quality Gate
       PASS / FAIL
```

GitHub Actions 可以透過 YAML File 定義 Workflow、Jobs、執行環境及 Steps。Python 專案可使用官方的 Python Environment Setup Action，再執行自己的測試。[GitHub Docs](https://docs.github.com/en/actions/tutorials/build-and-test-code/python?learn=continuous_integration&utm_source=chatgpt.com)

## 18.2 建立 CI Workflow

檔案：

```
.github/workflows/task-scheduler-ci.yml
```

以下是未來可使用的基礎範例。必須等相關測試啟用、工具版本及格式規則確認後，才適合設定成強制 Quality Gate。

```
name: Task Scheduler CI

on:
  pull_request:
    branches:
      - main

  push:
    branches:
      - main

  workflow_dispatch:

permissions:
  contents: read

jobs:

  correctness:

    name: Correctness Tests

    runs-on: ${{ matrix.os }}

    timeout-minutes: 10

    strategy:
      fail-fast: false

      matrix:
        os:
          - ubuntu-latest
          - windows-latest

        python-version:
          - "3.11"
          - "3.12"

    steps:

      - name: Checkout repository
        uses: actions/checkout@v5

      - name: Setup Python
        uses: actions/setup-python@v5

        with:
          python-version: ${{ matrix.python-version }}

      - name: Syntax check

        run: >
          python -m compileall
          problems/04_task_scheduler/src

      - name: Run unit tests

        run: >
          python -m unittest discover
          -s problems/04_task_scheduler/src -v


  performance:

    name: Performance Tests

    runs-on: ubuntu-latest

    needs: correctness

    timeout-minutes: 10

    steps:

      - name: Checkout repository
        uses: actions/checkout@v5

      - name: Setup Python
        uses: actions/setup-python@v5

        with:
          python-version: "3.12"

      - name: Run required performance tests

        working-directory: problems/04_task_scheduler/src

        run: >
          python -m unittest
          test_solver.TestSolverSpeed.test_medium_2000_tasks
          test_solver.TestSolverSpeed.test_large_20000_tasks
          test_solver.TestSolverSpeed.test_huge_100000_tasks
          test_solver.TestSolverSpeed.test_long_chain_50000_tasks
          -v


  quality-gate:

    name: Task Scheduler Quality Gate

    runs-on: ubuntu-latest

    if: ${{ always() }}

    needs:
      - correctness
      - performance

    steps:

      - name: Validate required jobs

        run: |
          test "${{ needs.correctness.result }}" = "success"
          test "${{ needs.performance.result }}" = "success"
```

### YAML 每個部分代表什麼？

|YAML Element|功能|
|---|---|
|`name`|Workflow 名稱|
|`on`|觸發 Workflow 的事件|
|`permissions`|GitHub Token 權限|
|`jobs`|獨立的工作單元|
|`runs-on`|使用哪種 Runner|
|`matrix`|測試不同 OS 與 Python 版本|
|`steps`|Job 裡面的執行步驟|
|`uses`|使用既有 GitHub Action|
|`run`|執行 Shell Command|
|`needs`|Job Dependency|
|`timeout-minutes`|避免執行時間無限延長|

這個範例會測試四種環境：

```
Ubuntu + Python 3.11
Ubuntu + Python 3.12
Windows + Python 3.11
Windows + Python 3.12
```

這對你目前使用 Windows 開發、未來可能在 Linux 部署 Python 或 AI Software 的情況特別實用。

### 為什麼 Performance Tests 要指定 Test Name？

因為原始 Repository 有些 Test Methods 是被 Comment Out 的。

如果只執行：

```
python -m unittest discover
```

CI 可能顯示：

```
Ran 8 tests
OK
```

但實際上重要的測試根本沒有執行。

因此指定必要 Test Methods 是一種簡單的防護措施。如果某個必要測試不存在，CI 就會失敗。

## 18.3 第二階段擴充 CI

|Quality Check|工具|Command|
|---|---|---|
|Syntax Check|Python|`python -m compileall`|
|Linting|Ruff|`ruff check`|
|Formatting Check|Ruff|`ruff format --check`|
|Unit Testing|unittest|`python -m unittest discover`|
|Code Coverage|Coverage.py|`coverage run`|
|Coverage Threshold|Coverage.py|`coverage report --fail-under=90`|
|Security Scan|Bandit|`bandit -r`|
|Performance|unittest / Benchmark Script|執行 Timed Tests|
|Test Inventory|自訂 Python Script|確認必要 Tests 存在|
|Secret Scanning|Gitleaks 等工具|掃描 Credentials|
|Artifact Verification|Smoke Test|驗證 Build Output|

不要一開始就強制所有 Legacy Code 滿足新規則。應該先建立 Baseline，再逐步加入可執行的品質標準，避免迫使 Agent 做大量不相關的 Refactoring。

---

# 第十九部分：Step 15 — 設定 GitHub Branch Protection

即使 GitHub Actions 顯示 Failure，如果沒有設定保護規則，工程師有可能仍然能夠合併 Pull Request。

所以你還需要 GitHub Rulesets 或 Branch Protection Rules。

## 19.1 在 GitHub 網頁設定

進入自己的 Repository：

```
Settings
    └── Rules
         └── Rulesets
              └── New branch ruleset
```

針對 `main` Branch 建議設定：

|Rule|設定|
|---|---|
|Require a pull request before merging|Enable|
|Require status checks to pass|Enable|
|Require Task Scheduler Quality Gate|Enable|
|Require branches to be up to date|推薦|
|Block force pushes|Enable|
|Block branch deletion|Enable|
|Require conversation resolution|推薦|
|Require human approval|有其他 Reviewer 時啟用|
|Dismiss stale approvals|推薦|
|Restrict bypass permissions|推薦|

這樣 Workflow 就會變成：

```
Pull Request
     │
     ├── CI Failed ──────────────► Cannot Merge
     │
     ├── Review Findings Open ───► Cannot Merge
     │
     ├── Required Approval Missing ► Cannot Merge
     │
     └── All Conditions Passed ──► Merge Allowed
```

GitHub Rulesets 對 Public Repository 的 GitHub Free 帳號通常可用，但 Private Repository 的相關功能可能需要 GitHub Pro、Team 或 Enterprise Cloud。若你只有自己一個開發者，也不要設定必須由另一位 Reviewer 批准而導致無法合併，因為 PR 作者不能自己提供有效的 PR Approval。[GitHub Docs](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets?utm_source=chatgpt.com)

---

# 第二十部分：Step 16 — 將 AI Code Review 加入 CI Pipeline

到目前為止，Codex Agents 都是在你的筆電執行。

更進階的做法是將 AI Reviewer 加入 GitHub Actions。

## 20.1 Local Agent 與 Cloud Agent 的差別

|項目|Local Codex|GitHub Actions Codex|
|---|---|---|
|執行地點|你的筆電|Cloud Runner|
|觸發方式|Human Prompt|GitHub Event|
|Authentication|本地 Codex Login|CI 支援的授權方式|
|Code Review|手動或 Orchestrator 呼叫|可以自動觸發|
|Testing|本地環境|一致的 Cloud Environment|
|Audit|Session Logs|GitHub Actions Logs|
|費用|Codex 帳號額度等|API 用量與 Runner 用量等|

OpenAI 已提供 Codex GitHub Action，能在 Workflow 內執行 Codex，並指定 Prompt、Sandbox 與輸出結果。官方 API Key 方案使用 `openai/codex-action@v1`。[ChatGPT Learn](https://learn.chatgpt.com/docs/github-action)

## 20.2 GitHub Actions AI Review 架構

```
Pull Request Created
          │
          ▼
GitHub Actions
          │
          ├── Normal CI Jobs
          │        └── Tests & Lint
          │
          └── AI Review Job
                   │
                   ├── Read Git Diff
                   ├── Read Requirements
                   ├── Analyze Code
                   └── Generate Review Report
                            │
                            ▼
                     Human Engineer
```

## 20.3 建立 API Secret

若使用 API Key 方案，在 GitHub Repository：

```
Settings
  └── Secrets and variables
       └── Actions
            └── New repository secret
```

建立：

```
OPENAI_API_KEY
```

注意：擁有 ChatGPT Plus 或 Codex 登入帳號，不代表 OpenAI API 用量自動包含在訂閱費用內。使用 API Key 的 CI 自動化需要另外確認 API Billing。官方也有其他進階授權方式，但初學階段不需要先設定。

## 20.4 AI Review Workflow 概念

```
name: AI Code Review

on:
  workflow_dispatch:

permissions:
  contents: read

jobs:

  ai-review:

    runs-on: ubuntu-latest

    steps:

      - name: Checkout code
        uses: actions/checkout@v5

        with:
          fetch-depth: 0
          persist-credentials: false

      - name: Run independent Codex review
        uses: openai/codex-action@v1

        with:
          openai-api-key: ${{ secrets.OPENAI_API_KEY }}

          sandbox: read-only

          prompt: |
            Review the Task Scheduler changes
            relative to origin/main.

            Focus on correctness, complexity,
            edge cases, and test adequacy.

            Do not modify files.
            Do not access reference solutions.

            Return severity-ranked findings.

          output-file: codex-review.md

      - name: Upload review report
        uses: actions/upload-artifact@v4

        with:
          name: codex-review
          path: codex-review.md
```

初期我建議使用：

```
workflow_dispatch:
```

也就是由你手動觸發可信任的 Feature Branch Review。等 Workflow 安全性與費用管理都確認後，再改成自動觸發的 PR Review。

特別是 Public Repository，不要隨意讓不受信任的 PR Code、Prompt、Scripts 與 API Secrets 在高權限環境中一起執行。官方文件也建議隔離 Credentials、限制 Trigger、限制 Agent 權限。[ChatGPT Learn](https://learn.chatgpt.com/docs/non-interactive-mode)

## 20.5 AI Review 能不能成為強制 Quality Gate？

可以，但不建議直接判斷 AI 回覆裡面有沒有：

```
APPROVE
```

因為 AI 可能同時輸出：

```
I cannot APPROVE this change.
```

如果使用簡單的字串搜尋，就可能錯誤通過。

正式系統應要求 Structured Output，例如：

```
{
  "commit_sha": "abc1234",
  "verdict": "REQUEST_CHANGES",
  "findings": [
    {
      "severity": "P1",
      "file": "solver.py",
      "line": 42,
      "description": "Potential correctness issue",
      "blocking": true
    }
  ]
}
```

由另一個 Deterministic Script 驗證 JSON Schema、Commit SHA、Blocking Findings 及狀態，再決定是否通過。

Codex 的 Non-interactive Mode 支援 `--output-schema`，可以讓 Agent 輸出符合指定 JSON Schema 的結果。[ChatGPT Learn](https://learn.chatgpt.com/docs/non-interactive-mode)

但 AI Review 結果初期最好作為 Advisory Check，真正強制的 Quality Gate 應以 Unit Tests、Security Rules、Performance Tests 和 Human Approval 為主。

---

# 第二十一部分：Step 17 — 建立 CD Pipeline

## 21.1 CI 與 CD 的差異

|階段|CI|CD|
|---|---|---|
|全名|Continuous Integration|Continuous Delivery / Deployment|
|主要目的|驗證程式碼品質|交付可使用的軟體|
|觸發時機|PR、Commit、Push|Merge、Release、Approval|
|Testing|Yes|Yes|
|Build Artifact|可以|Yes|
|Versioning|可以|Yes|
|Release|不一定|Yes|
|Production Deployment|No|Continuous Deployment 才自動進行|

你的 Task Scheduler 目前不是一個 Web Application，也沒有指定 AWS、Azure 或 Server 部署環境。

因此，最合理的第一階段是：

**Continuous Delivery：自動產生經過驗證、具有版本資訊的可下載 Release Artifact。**

不需要為了展示 CD 而硬將它部署到 AWS。

## 21.2 完整 Delivery Pipeline

```
Merge to main
      │
      ▼
Re-run Required CI Checks
      │
      ▼
Build Release Artifact
      │
      ▼
Artifact Smoke Test
      │
      ▼
Release Approval
      │
      ▼
GitHub Release
      │
      ▼
User Downloads Task Scheduler
      │
      ▼
Monitoring / Issue Reporting
```

## 21.3 Release Artifact 可以是什麼？

第一個版本可以包含：

```
task-scheduler-v0.1.0.zip
│
├── src/
│   ├── main.py
│   ├── task_graph.py
│   ├── task_data.py
│   └── solver.py
│
├── data/
│
├── README.md
├── LICENSE
└── RELEASE_NOTES.md
```

之後可以進一步擴充成：

|交付方式|適用情況|
|---|---|
|ZIP Release|初期 Python Project|
|Python Wheel|可透過 pip 安裝的 Library|
|CLI Package|Command Line Application|
|Docker Image|Container Deployment|
|FastAPI Service|Task Scheduler API|
|AWS ECS / Azure Container Apps|Cloud Production Deployment|
|Kubernetes|大規模服務部署|

## 21.4 Release Workflow 範例

```
name: Task Scheduler Release

on:
  workflow_dispatch:

permissions:
  contents: read

jobs:

  verify:

    runs-on: ubuntu-latest

    steps:

      - uses: actions/checkout@v5

      - uses: actions/setup-python@v5

        with:
          python-version: "3.12"

      - name: Verify release branch
        run: test "$GITHUB_REF" = "refs/heads/main"

      - name: Run tests
        run: >
          python -m unittest discover
          -s problems/04_task_scheduler/src -v

      - name: Run required performance tests

        working-directory: problems/04_task_scheduler/src

        run: >
          python -m unittest
          test_solver.TestSolverSpeed.test_medium_2000_tasks
          test_solver.TestSolverSpeed.test_large_20000_tasks
          test_solver.TestSolverSpeed.test_huge_100000_tasks
          test_solver.TestSolverSpeed.test_long_chain_50000_tasks
          -v

      - name: Build release artifact

        run: |
          git archive --format=zip \
            --output=task-scheduler.zip \
            HEAD \
            problems/04_task_scheduler \
            LICENSE

      - name: Smoke test packaged application

        run: |
          python -m zipfile -e task-scheduler.zip release-check
          python release-check/problems/04_task_scheduler/src/main.py

      - name: Upload artifact

        uses: actions/upload-artifact@v4

        with:
          name: task-scheduler-release
          path: task-scheduler.zip
          if-no-files-found: error


  release:

    needs: verify

    runs-on: ubuntu-latest

    environment: release

    permissions:
      contents: write

    steps:

      - name: Download verified artifact

        uses: actions/download-artifact@v5

        with:
          name: task-scheduler-release

      - name: Publish GitHub Release

        env:
          GH_TOKEN: ${{ github.token }}

        run: |
          gh release create "scheduler-${GITHUB_RUN_ID}" \
            task-scheduler.zip \
            --repo "$GITHUB_REPOSITORY" \
            --target "$GITHUB_SHA" \
            --generate-notes
```

這個範例會將測試與 Release 發布分成兩個 Jobs，只有 Release Job 具有寫入 GitHub 的權限。

GitHub Environments 還可以限制部署 Branch、管理 Secrets 與設定部署核准流程，但具體功能會受到 GitHub Plan 影響。[GitHub Docs](https://docs.github.com/en/actions/reference/workflows-and-actions/deployments-and-environments?utm_source=chatgpt.com)

這裡使用 GitHub Run ID 當作簡單的 Release Tag，真正的產品可以改成 Semantic Versioning，例如 `v0.1.0`。

---

# 第二十二部分：Step 18 — 建立 Monitoring、Rollback 與 Feedback Loop

一套完整的 CI/CD 不應該在 Release 完成之後就結束。

## 22.1 工程品質監控指標

|Metric|意義|
|---|---|
|CI Pass Rate|每次 Code Change 通過 CI 的比例|
|Test Coverage|測試對程式碼的覆蓋程度|
|Regression Count|已修正問題再次出現的次數|
|Performance Regression|新版本是否比舊版本慢|
|Defect Escape Rate|未在開發階段發現的問題比例|
|Revert Rate|變更合併後需要撤回的比例|
|Incident Rate|Release 後造成事故的頻率|
|Mean Time to Recovery|出現問題後的平均恢復時間|
|AI Review Precision|AI Review Findings 中真正有效的比例|
|Agent Success Rate|Agent 成功完成指定工作的比例|
|Agent Retry Count|平均需要幾輪修正|
|Token Cost per Task|完成每個工程任務的 AI 成本|

## 22.2 Release 發生 Bug 時怎麼辦？

假設新版本 Task Scheduler 出現 Cycle Detection 問題：

```
Release v0.1.0
      │
      ▼
Bug Report / Incident
      │
      ▼
Create GitHub Issue
      │
      ▼
Reproduce Failure
      │
      ▼
Rollback / Revert
      │
      ▼
Testing Agent 建立 Regression Test
      │
      ▼
Implementation Agent 修正
      │
      ▼
Review + Verification
      │
      ▼
CI/CD
      │
      ▼
Release v0.1.1
```

### Rollback 方法

|方式|用途|
|---|---|
|使用前一個 Release Artifact|快速恢復可用版本|
|Git Revert|在保留 History 的情況下撤銷錯誤變更|
|Hotfix Branch|緊急修正|
|Regression Test|防止相同 Bug 再次發生|
|Incident Review|找出為什麼原本的品質流程沒有發現問題|

Git Revert 應透過新的 PR 進行，不應直接使用 Force Push 重寫公司 Main Branch 的 History。

這也就是之前提到的工程理念：不只要提高 AI Coding 的開發速度，還要有可驗證的品質護欄及快速復原能力。

---

# 第二十三部分：Step 19 — 進一步建立自動化 Orchestrator

前面的方法主要透過你操作 Codex Main Session 來協調 Agents。

但真正成熟的 Level 4 系統，可以將 Workflow 進一步程式化。

## 23.1 三種 Multi-Agent Orchestration 方式

|方案|Orchestration|難度|推薦階段|
|---|---|--:|---|
|A|Codex 原生 Subagents|★★|現在|
|B|Python Script + Codex CLI|★★★|第二階段|
|C|OpenAI Agents SDK / LangGraph|★★★★★|第三階段|

## 23.2 方案 B：Codex Non-interactive Mode

Codex 不一定需要一直開啟互動式 Terminal。

例如：

```
codex exec --sandbox read-only "Analyze the Task Scheduler requirements."
```

可以將結果保存到檔案：

```
codex exec --sandbox read-only -o planning_report.md "Analyze the Task Scheduler requirements. Do not modify files."
```

也可以使用 Structured Output：

```
codex exec --sandbox read-only --output-schema schemas\review.json -o review.json "Review the Task Scheduler code."
```

`codex exec` 是 Codex 官方支援的非互動執行模式，適合放進 Python Scripts、CI Jobs 及自動化 Workflows。[ChatGPT Learn](https://learn.chatgpt.com/docs/non-interactive-mode)

因此你之後可以設計：

```
scripts/
└── orchestration/
    ├── orchestrator.py
    ├── agent_runner.py
    ├── quality_gate.py
    ├── workflow_state.py
    └── schemas/
        ├── plan.json
        ├── review.json
        └── verification.json
```

## 23.3 Orchestrator State Machine

```
START
  │
  ▼
PLANNING
  │
  ▼
WAITING_FOR_APPROVAL
  │
  ▼
IMPLEMENTING ◄─────────────────┐
  │                            │
  ▼                            │
TESTING                        │
  │                            │
  ▼                            │
REVIEWING                      │
  │                            │
  ├── REQUEST_CHANGES ─────────┤
  │                            │
  ▼                            │
VERIFYING                      │
  │                            │
  ├── FAIL ────────────────────┘
  │
  ▼
READY_FOR_PR
  │
  ▼
CI_RUNNING
  │
  ├── FAIL ──► FIX_REQUIRED
  │
  ▼
HUMAN_APPROVAL
  │
  ▼
RELEASE_READY
  │
  ▼
DONE
```

## 23.4 Orchestrator 應該是 AI 還是傳統程式？

我推薦 Hybrid Architecture。

|Decision|負責者|
|---|---|
|如何理解 Requirements|AI|
|如何拆分 Engineering Tasks|AI|
|如何分析 Bug|AI|
|如何實作程式碼|AI|
|如何分析 Review Findings|AI|
|是否有 Test Failure|Python / CI|
|是否達到 Coverage Threshold|Python / CI|
|是否超過 Retry Limit|Python|
|是否通過 Quality Gate|Deterministic Rules|
|是否有權限進行 Merge|GitHub|
|是否批准 Production Release|Human Engineer / Policy|

**不要讓 LLM 自己決定所有 Quality Gates。**

最可靠的設計是讓 AI 負責需要推理及語意理解的工作，傳統程式負責需要一致性、安全性和確定性的決策。

## 23.5 方案 C：OpenAI Agents SDK

如果未來你希望將這個 Project 發展為能夠自動處理公司 GitHub Issues 的 AI Engineering Platform，可以使用 OpenAI Agents SDK，並將 Codex CLI 作為 MCP Server，由不同 Agents 使用 Codex 的 Coding Capabilities。

```
OpenAI Agents SDK
       │
       ├── Project Manager Agent
       ├── Architect Agent
       ├── Coding Agent
       ├── QA Agent
       └── Reviewer Agent
                │
                ▼
          Codex MCP Server
                │
                ▼
        Repository / Terminal
```

OpenAI 官方也有類似的 Multi-Agent 範例，使用 Agents SDK 進行角色分工，透過 Codex MCP 執行程式開發工作，並記錄 Agent Handoffs 與 Tracing。[OpenAI Developers](https://developers.openai.com/cookbook/examples/codex/codex_mcp_agents_sdk/building_consistent_workflows_codex_cli_agents_sdk?utm_source=chatgpt.com)

不過對於目前這個 Task Scheduler，建議先熟悉 Codex 原生 Subagents，不必直接從 SDK 層開始開發。

---

# 第二十四部分：完整模擬一次公司的 Software Development Lifecycle

假設今天公司指派你完成 Task Scheduler，從接到需求直到 Release，完整流程應該如下：

|Step|階段|你需要做什麼|Agent / Tool|產出|
|--:|---|---|---|---|
|1|Requirement|確認產品需求|Human|GitHub Issue|
|2|Context Setup|提供專案規則|AGENTS.md|Shared Context|
|3|Planning|呼叫 Planner|Codex|Implementation Plan|
|4|Approval|審查技術方案|Human|Approved Plan|
|5|Branch Creation|建立 Feature Branch|Git|Feature Branch|
|6|Baseline|執行既有測試|Verifier|Baseline Report|
|7|Test Design|獨立設計 Regression Tests|Tester|Test Cases|
|8|Bug Fix|修正 TaskGraph|Implementer|Bug Fix|
|9|Feature|完成 Solver|Implementer|Production Code|
|10|Test Development|完成 Edge Case Tests|Tester|Test Code|
|11|Integration|整合 Implementation 與 Tests|Git / Orchestrator|Integrated Code|
|12|Local Verification|執行全部測試|Verifier|Test Report|
|13|Static Analysis|Lint、Security|Ruff / Bandit|Quality Report|
|14|Code Review|獨立審查|Codex Reviewer|Review Findings|
|15|Cross-model Review|第二套 AI 審查|Claude|Independent Findings|
|16|Fix Loop|修正 Blocking Findings|Implementer|Updated Code|
|17|Benchmark|確認效能|Verifier|Performance Report|
|18|Final Local Gate|確認全部達標|Orchestrator / Scripts|Ready for PR|
|19|Commit|建立可追蹤紀錄|Git|Commit History|
|20|Push|上傳 Feature Branch|Git|Remote Branch|
|21|PR|建立 Pull Request|GitHub|PR|
|22|CI|Cloud 自動測試|GitHub Actions|CI Result|
|23|Final Review|確認變更品質|Human|Approval|
|24|Merge|合併 Main|GitHub|Updated Main|
|25|Build|建立 Artifact|Release Pipeline|ZIP / Package|
|26|Smoke Test|驗證 Artifact|GitHub Actions|Verified Build|
|27|Release|發布版本|GitHub Releases|Versioned Release|
|28|Monitoring|追蹤問題及品質|Metrics / Issues|Feedback|
|29|Rollback|必要時恢復版本|Git / Release|Recovery|
|30|Improvement|更新 Harness 與 Skills|Human / Agents|Improved Workflow|

這個完整流程才是真正能展現你具備 Agent-first Software Engineering 能力的地方。

---

# 第二十五部分：建議你分成四個階段實際學習

雖然前面介紹了完整架構，但我不建議你第一次實作就全部建置。

## Phase 1：Native Multi-Agent Coding

|項目|完成目標|
|---|---|
|AGENTS.md|共用 Project Instructions|
|Codex config.toml|Multi-Agent Configuration|
|Planner Agent|獨立 Planning|
|Implementation Agent|獨立 Implementation|
|Testing Agent|獨立 Testing|
|Review Agent|獨立 Review|
|Verification Agent|獨立驗證|
|Development Skill|定義 SOP|

完成後，你就可以透過一個 Codex Session 管理多個 Agents。

## Phase 2：Engineering Quality

|項目|完成目標|
|---|---|
|Regression Testing|先重現再修正|
|Test Coverage|量化測試品質|
|Performance Benchmark|驗證 Scalability|
|Git Worktree|Agent Workspace Isolation|
|Claude Review|Cross-model Review|
|Review-Fix Loop|多輪品質改善|
|Structured Reports|可追蹤的驗證結果|

## Phase 3：完整 CI/CD

|項目|完成目標|
|---|---|
|GitHub Issues|Requirement Tracking|
|Feature Branch|Git Workflow|
|Pull Request|Team Collaboration|
|GitHub Actions CI|自動化 Testing|
|Branch Protection|強制 Quality Gates|
|Release Artifact|自動交付|
|GitHub Releases|Version Management|
|Rollback|Failure Recovery|

## Phase 4：Advanced Agent Harness

|項目|完成目標|
|---|---|
|Python Orchestrator|自動協調 Agents|
|Structured Output|機器可讀的 Agent Results|
|State Machine|管理 Lifecycle|
|Retry Policy|防止無限修正|
|Agent Tracing|追蹤 Agent Behavior|
|API Integration|Cloud AI Review|
|MCP Integration|連接 GitHub 等外部工具|
|Agent Evals|評估 Agent 品質|
|Cost Monitoring|管理 AI Token Cost|

---

# 第二十六部分：最終完成的 Level 4 Architecture

```
┌─────────────────────────────────────────────────────┐
│                 HUMAN ENGINEER                      │
│       Requirements / Decisions / Approval          │
└──────────────────────────┬──────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────┐
│                  AGENT HARNESS                      │
│                                                     │
│  AGENTS.md     Skills      Permissions      Context │
│  Agent Config  Worktrees   Logs             Schemas │
│                                                     │
│                  Orchestrator                       │
│                       │                             │
│       ┌───────────────┼───────────────┐             │
│       ▼               ▼               ▼             │
│    Planner        Implementer       Tester          │
│                       │               │             │
│                       └───────┬───────┘             │
│                               ▼                     │
│                            Reviewer                 │
│                               │                     │
│                       Claude Independent Review     │
│                               │                     │
│                            Verifier                 │
└───────────────────────────────┬─────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────┐
│                    GIT / GITHUB                     │
│                                                     │
│      Issue → Branch → Commit → Push → Pull Request  │
└───────────────────────────────┬─────────────────────┘
                                │
┌───────────────────────────────▼─────────────────────┐
│                    CI PIPELINE                      │
│                                                     │
│      Lint    Unit Tests    Coverage                 │
│      Security    Integration    Performance         │
│                                                     │
│                   QUALITY GATE                      │
└───────────────────────────────┬─────────────────────┘
                                │
                         Human Approval
                                │
                            Merge main
                                │
┌───────────────────────────────▼─────────────────────┐
│                    CD PIPELINE                      │
│                                                     │
│        Build → Smoke Test → Artifact → Release      │
│                                                     │
│             Monitoring / Rollback                   │
└─────────────────────────────────────────────────────┘
```

---

# 第二十七部分：這個 Project 對你未來求職有什麼價值？

以你目前 Lead Software Engineer、Computer Vision、Applied AI、Hardware-Software System Design 的背景來說，這個 Project 的價值不在於你能不能解出 Topological Sort 題目，而是你能否證明自己可以設計及管理 AI-native Software Engineering System。

|能力|如何在這個 Project 證明|
|---|---|
|AI Coding|使用 Codex 實作功能|
|Multi-Agent Engineering|多個具備獨立責任的 Agents|
|Agent Orchestration|管理任務依賴、重試與交接|
|Prompt Engineering|建立角色化 Instructions|
|Harness Engineering|建立 Context、Skills、Tools、Permissions|
|AI Code Review|獨立 AI 與 Cross-model Review|
|Software Testing|Unit、Regression、Integration、Stress Tests|
|Performance Engineering|支援大型 Graph 並量化效能|
|CI/CD|GitHub Actions 自動化驗證及發布|
|DevSecOps|最小權限、Secrets、Security Scan|
|Technical Leadership|Quality Gates、Human Approval、Ownership|
|Production Engineering|Release、Monitoring、Rollback|

當你確實完成並驗證這套系統後，履歷就可以考慮加入類似下面的描述：

> Architected an agent-first software engineering workflow with specialized AI agents for implementation, testing, code review, and verification, integrating automated quality gates, GitHub Actions CI/CD, and human-in-the-loop release governance.

如果未來再完成 Python Orchestrator、Structured Agent Output、Cross-model Review、Agent Evals 與成本監控，這個 Side Project 就能展示比單純使用 Codex 寫程式更完整的 AI Engineering 能力。

---

# 總結：我推薦你採用的技術組合

|功能|推薦選擇|
|---|---|
|Primary Coding Agent|Codex CLI|
|Multi-Agent Framework|Codex Native Subagents|
|Project Rules|AGENTS.md|
|Agent Configuration|TOML|
|Reusable Workflows|SKILL.md|
|Independent Review|Claude Code|
|Version Control|Git|
|Agent Parallel Workspace|Git Worktree|
|Project Management|GitHub Issues|
|Team Collaboration|GitHub Pull Requests|
|Testing|unittest|
|Coverage|Coverage.py|
|Static Analysis|Ruff|
|Security|Bandit + GitHub Security Controls|
|CI/CD|GitHub Actions|
|Quality Gates|GitHub Rulesets + Deterministic Checks|
|Deployment / Delivery|GitHub Releases|
|Advanced Orchestration|Python + Codex exec|
|Future Enterprise Extension|OpenAI Agents SDK + MCP|

**你的第一個實作目標應該不是完成 `solver.py`，而是先建立 Multi-Agent Engineering 的基礎設施。** 接著再以 Task Scheduler 作為第一個正式 Feature，完整走過 Planning、Implementation、Testing、Review、Verification、Git、PR、CI/CD 與 Release 的生命週期。

這樣完成的就不只是一道面試題，而是一個未來可以套用到 Computer Vision、AI Inference、LLM Agent 或大型 Hardware-Software Integration Project 的工程開發框架。

以上 Configuration、Prompts 和 YAML 都屬於教學與規劃範例，尚未在你的筆電或 GitHub Repository 實際執行。特別是原始測試的啟用狀態、Codex 安裝版本、GitHub Plan 支援的保護規則，以及 Performance Tests 在不同 CI Runner 的穩定性，應在正式實作時逐項驗證。

### 官方學習資源

|主題|官方文件|
|---|---|
|原始 Task Scheduler 題目|[04 Task Scheduler](https://github.com/azizu06/ai-coding-interview-practice/blob/main/problems/04_task_scheduler/README.md)|
|Codex Multi-Agent|[Codex Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents)|
|Codex AGENTS.md|[Custom Instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md)|
|Codex Skills|[Build Skills](https://learn.chatgpt.com/docs/build-skills)|
|Codex CLI Automation|[Non-interactive Mode](https://learn.chatgpt.com/docs/non-interactive-mode?utm_source=chatgpt.com)|
|Codex CI Integration|[Codex GitHub Action](https://learn.chatgpt.com/docs/github-action?utm_source=chatgpt.com)|
|Claude Code Agents|[Custom Subagents](https://code.claude.com/docs/en/sub-agents)|
|GitHub CI|[Building and Testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python?learn=continuous_integration&utm_source=chatgpt.com)|
|GitHub Branch Protection|[GitHub Rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/available-rules-for-rulesets?utm_source=chatgpt.com)|
|Advanced Multi-Agent|[Codex MCP and Agents SDK](https://developers.openai.com/cookbook/examples/codex/codex_mcp_agents_sdk/building_consistent_workflows_codex_cli_agents_sdk?utm_source=chatgpt.com)|




#### summary利用Codex建立Level 4多代理工程
```
請幫我summary你說的利用Codex(我已經有coldex, claude, github帳號)以及一系列AI工具及相關工具建立Level 4 — Multi-Agent / Agent-first Engineering (多代理 / 代理優先工程), 簡要總結project各個重要步驟不需要細節.
```
# **Level 4 — Multi-Agent / Agent-first Engineering Project 開發流程總結**

以 `ai-coding-interview-practice` 的 `04_Task Scheduler` 作為公司正式開發的 Project，使用 **Codex + Claude Code + Git + GitHub Actions**，建立具備獨立 Agent 分工、工程品質控制、團隊協作與完整 CI/CD 的開發系統。

核心理念是：**AI 負責分析、實作、測試與審查，傳統程式負責客觀驗證與品質控制，人類負責重要決策與最終核准。**

## **一、完整 Project Workflow**
![[Pasted image 20261215112310.png]]

## **二、Project 各階段重要步驟**

### **Phase 1 — Environment Setup（開發環境建置）**

|Step|重要步驟|工具／產出|
|---|---|---|
|1|確認開發工具與執行環境|Codex、Claude Code、Python、Git、GitHub CLI|
|2|建立獨立 Python Environment|venv、requirements-dev.txt|
|3|建立自己的 GitHub Repository|GitHub、Git Remote|
|4|建立開發基礎設施 Branch|`chore/agent-engineering-setup`|

### **Phase 2 — Agent Harness Engineering（AI 工程框架建置）**

|Step|重要步驟|工具／產出|
|---|---|---|
|5|建立所有 Agents 共用的專案規則|`AGENTS.md`、`CLAUDE.md`|
|6|定義不同 Agents 的角色與責任|`.codex/agents/*.toml`|
|7|建立可重複使用的工作流程 Skills|`.agents/skills/*/SKILL.md`|
|8|設定 Agent 權限與工作範圍|Sandbox、Permissions、Git Worktree|
|9|建立 Multi-Agent 協調機制|Codex Orchestrator|

### **Phase 3 — Requirements & Planning（需求分析與規劃）**

|Step|重要步驟|工具／產出|
|---|---|---|
|10|建立正式的 Project Requirement|GitHub Issue|
|11|分析既有 Code、API 與系統架構|Planning Agent|
|12|拆解任務、設計解法與驗收標準|Implementation Plan、Design、Acceptance Criteria|
|13|執行原始測試並建立 Baseline|Verification Agent、unittest|
|14|人工核准開發計畫並建立 Feature Branch|Human Approval、Git|

### **Phase 4 — Multi-Agent Development（多代理協作開發）**

|Step|重要步驟|工具／產出|
|---|---|---|
|15|獨立設計 Regression Tests，重現 Bugs|Testing Agent|
|16|修正 Bugs 並實作功能|Implementation Agent|
|17|獨立建立 Unit、Edge Case、Integration、Performance Tests|Testing Agent|
|18|整合不同 Agents 的程式碼變更|Orchestrator、Git Worktree|
|19|執行本地測試與效能分析|unittest、Coverage.py、Benchmark|

### **Phase 5 — Multi-layer Code Review & Verification（多層審查與驗證）**

|Step|重要步驟|工具／產出|
|---|---|---|
|20|靜態分析、程式碼格式與安全檢查|Ruff、Bandit|
|21|獨立 AI Code Review|Codex Review Agent|
|22|使用不同 AI Model 進行第二次審查|Claude Code Review Agent|
|23|根據 Review Findings 修正程式碼|Implementation Agent|
|24|重新測試、審查與驗證|Review-Fix-Verify Loop|
|25|確認所有 Acceptance Criteria 達標|Verification Agent、Quality Gate|

### **Phase 6 — GitHub Collaboration & CI（團隊協作與持續整合）**

|Step|重要步驟|工具／產出|
|---|---|---|
|26|建立有意義且可追蹤的 Commits|Git Commit|
|27|上傳 Feature Branch|Git Push|
|28|建立 Pull Request|GitHub PR|
|29|自動執行 Lint、Tests、Coverage、Security、Performance Checks|GitHub Actions CI|
|30|選擇性執行雲端 AI Code Review|Codex GitHub Action|
|31|強制所有必要 Quality Gates 通過|GitHub Rulesets、Branch Protection|
|32|人工最終審查與合併|Human Approval、Merge to main|

### **Phase 7 — CD & Maintenance（持續交付與維護）**

|Step|重要步驟|工具／產出|
|---|---|---|
|33|自動建立 Release Artifact|GitHub Actions CD|
|34|驗證實際交付的軟體|Smoke Test|
|35|版本管理與正式發布|Git Tag、GitHub Release|
|36|監控軟體品質與 Agent 效率|Monitoring、Metrics|
|37|處理新 Bugs、事故與版本復原|Git Revert、Rollback、Hotfix|
|38|持續改善 Agent Instructions、Skills 與 Harness|Feedback Loop|

## **三、Multi-Agent 角色分工**

![371](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20365%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%2285%22%20y%3D%225%22%20width%3D%22170%22%20height%3D%2240%22%20rx%3D%227%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.13%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2222%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EHuman%20Engineer%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2236%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3E%E9%9C%80%E6%B1%82%E3%80%81%E6%B1%BA%E7%AD%96%E3%80%81%E6%A0%B8%E5%87%86%3C%2Ftext%3E%3Cpath%20d%3D%22M170%2045%20V64%22%20stroke%3D%22currentColor%22%20opacity%3D%22.5%22%2F%3E%3Crect%20x%3D%2265%22%20y%3D%2264%22%20width%3D%22210%22%20height%3D%2244%22%20rx%3D%227%22%20fill%3D%22%237c3aed%22%20fill-opacity%3D%22.12%22%20stroke%3D%22%237c3aed%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2282%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20font-weight%3D%22bold%22%20fill%3D%22%237c3aed%22%3ECodex%20Orchestrator%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%2297%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E4%BB%BB%E5%8B%99%E5%88%86%E9%85%8D%E3%80%81%E5%8D%94%E8%AA%BF%E3%80%81%E6%B5%81%E7%A8%8B%E7%AE%A1%E7%90%86%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20108%20V123%20M85%20123%20H255%20M85%20123%20V138%20M255%20123%20V138%20M170%20123%20V306%20M170%20217%20H85%20V223%20M170%20217%20H255%20V223%20M170%20302%20H85%20V308%20M170%20302%20H255%20V308%22%20stroke%3D%22currentColor%22%20stroke-opacity%3D%22.35%22%20fill%3D%22none%22%2F%3E%3Crect%20x%3D%225%22%20y%3D%22138%22%20width%3D%22160%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%232563eb%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%232563eb%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%2285%22%20y%3D%22157%22%20text-anchor%3D%22middle%22%20font-size%3D%2211.5%22%20font-weight%3D%22bold%22%20fill%3D%22%232563eb%22%3EPlanning%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%2285%22%20y%3D%22173%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E9%9C%80%E6%B1%82%E5%88%86%E6%9E%90%E8%88%87%E7%B3%BB%E7%B5%B1%E8%A8%AD%E8%A8%88%3C%2Ftext%3E%3Crect%20x%3D%22175%22%20y%3D%22138%22%20width%3D%22160%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%230891b2%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%230891b2%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22255%22%20y%3D%22157%22%20text-anchor%3D%22middle%22%20font-size%3D%2211.5%22%20font-weight%3D%22bold%22%20fill%3D%22%230891b2%22%3EImplementation%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22255%22%20y%3D%22173%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%A8%8B%E5%BC%8F%E5%AF%A6%E4%BD%9C%E8%88%87%20Debug%3C%2Ftext%3E%3Crect%20x%3D%225%22%20y%3D%22223%22%20width%3D%22160%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%230891b2%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%230891b2%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%2285%22%20y%3D%22242%22%20text-anchor%3D%22middle%22%20font-size%3D%2211.5%22%20font-weight%3D%22bold%22%20fill%3D%22%230891b2%22%3ETesting%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%2285%22%20y%3D%22258%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%8D%A8%E7%AB%8B%E6%B8%AC%E8%A9%A6%E8%A8%AD%E8%A8%88%3C%2Ftext%3E%3Crect%20x%3D%22175%22%20y%3D%22223%22%20width%3D%22160%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%23d97706%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22255%22%20y%3D%22242%22%20text-anchor%3D%22middle%22%20font-size%3D%2211.5%22%20font-weight%3D%22bold%22%20fill%3D%22%23d97706%22%3EReview%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22255%22%20y%3D%22258%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3ECodex%20%2F%20Claude%20%E5%AF%A9%E6%9F%A5%3C%2Ftext%3E%3Crect%20x%3D%225%22%20y%3D%22308%22%20width%3D%22160%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%2316a34a%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%2285%22%20y%3D%22327%22%20text-anchor%3D%22middle%22%20font-size%3D%2211.5%22%20font-weight%3D%22bold%22%20fill%3D%22%2316a34a%22%3EVerification%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%2285%22%20y%3D%22343%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E5%AE%A2%E8%A7%80%E6%B8%AC%E8%A9%A6%E8%88%87%E5%93%81%E8%B3%AA%E9%A9%97%E8%AD%89%3C%2Ftext%3E%3Crect%20x%3D%22175%22%20y%3D%22308%22%20width%3D%22160%22%20height%3D%2248%22%20rx%3D%226%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%2316a34a%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22255%22%20y%3D%22327%22%20text-anchor%3D%22middle%22%20font-size%3D%2211.5%22%20font-weight%3D%22bold%22%20fill%3D%22%2316a34a%22%3ERelease%20Agent%3C%2Ftext%3E%3Ctext%20x%3D%22255%22%20y%3D%22343%22%20text-anchor%3D%22middle%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%3E%E7%89%88%E6%9C%AC%E7%AE%A1%E7%90%86%E8%88%87%E4%BA%A4%E4%BB%98%3C%2Ftext%3E%3C%2Fsvg%3E)

|Agent|模擬公司角色|主要責任|
|---|---|---|
|Orchestrator|Tech Lead|任務分配、Agent 協作、流程控制|
|Planner|Software Architect|需求分析、架構設計、Implementation Plan|
|Implementer|Software Engineer|Coding、Debug、Optimization|
|Tester|SDET / QA Engineer|獨立設計與撰寫 Tests|
|Reviewer|Senior Engineer|Correctness、Architecture、Security Review|
|Verifier|QA / Build Engineer|執行測試、效能分析、品質驗證|
|Release Engineer|DevOps Engineer|Build、Release、Deployment、Rollback|
|Human|Project Owner|技術決策、審查、最終核准|

其中 Implementation、Testing、Review 必須保持責任獨立，避免同一個 Agent 自己寫 Code、自己定義正確答案、自己審查並批准自己的結果。

## **四、最終需要建立的 Repository 架構**

```
ai-coding-interview-practice/
│
├── AGENTS.md
├── CLAUDE.md
├── pyproject.toml
├── requirements-dev.txt
│
├── .codex/
│   ├── config.toml
│   └── agents/
│       ├── planner.toml
│       ├── implementer.toml
│       ├── tester.toml
│       ├── reviewer.toml
│       ├── verifier.toml
│       └── release-engineer.toml
│
├── .claude/
│   └── agents/
│       └── independent-reviewer.md
│
├── .agents/
│   └── skills/
│       ├── development-workflow/
│       ├── debug-workflow/
│       ├── testing-workflow/
│       ├── code-review/
│       └── release-workflow/
│
├── .github/
│   ├── CODEOWNERS
│   ├── pull_request_template.md
│   └── workflows/
│       ├── task-scheduler-ci.yml
│       ├── task-scheduler-release.yml
│       └── ai-review.yml
│
├── docs/
│   └── task_scheduler/
│       ├── REQUIREMENTS.md
│       ├── DESIGN.md
│       ├── IMPLEMENTATION_PLAN.md
│       ├── TEST_PLAN.md
│       ├── REVIEW_REPORT.md
│       └── RELEASE_NOTES.md
│
├── scripts/
│   └── ci/
│
└── problems/
    └── 04_task_scheduler/
        ├── README.md
        ├── data/
        └── src/
```

這是預計建立的目標架構，並非目前已經完成的 Repository 結構。

## **五、完整 CI/CD Pipeline**

![[Pasted image 20261215113759.png]]
![[Pasted image 20261215113822.png]]
由於 Task Scheduler 目前不是雲端服務，因此 CD 先採用 Continuous Delivery，自動建置、驗證及發布軟體，不需要額外部署到 AWS。

## **六、所有相關 AI 工具與技術總結**

|技術分類|工具／技術|主要用途|建議程度|
|---|---|---|---|
|AI Coding|Codex CLI|主要程式開發|必須|
|Multi-Agent|Codex Subagents|多 Agent 分工協作|必須|
|Agent Orchestration|Codex Main Session|協調 Agents|必須|
|Cross-model Review|Claude Code|獨立 AI 審查|推薦|
|Context Engineering|AGENTS.md、CLAUDE.md|共用專案規則|必須|
|Agent Configuration|TOML、Markdown|個別 Agent Instructions|必須|
|Agent Skills|SKILL.md|標準工作流程|推薦|
|Harness Engineering|Permissions、Sandbox、Skills、Logs|Agent 執行與管理框架|必須|
|Version Control|Git|版本管理|必須|
|Workspace Isolation|Git Worktree|隔離 Agent 工作目錄|推薦|
|Project Management|GitHub Issues|需求與任務管理|推薦|
|Team Collaboration|GitHub PR|團隊協作與審查|必須|
|Automated Testing|unittest|功能驗證|必須|
|Test Coverage|Coverage.py|測試覆蓋率|推薦|
|Static Analysis|Ruff|Code Quality|推薦|
|Security Analysis|Bandit|安全檢查|推薦|
|CI/CD|GitHub Actions|自動化測試與交付|必須|
|Quality Gates|GitHub Rulesets|控制合併品質|推薦|
|Release Management|GitHub Releases|軟體發布與版本管理|推薦|
|Cloud AI Review|Codex GitHub Action|自動 AI Code Review|進階|
|MCP|Model Context Protocol|連接外部工具|選用|
|RAG|Retrieval-Augmented Generation|大型知識庫檢索|選用|
|Advanced Orchestration|Python、Codex exec|程式化 Agent 協作|進階|
|Agent Framework|OpenAI Agents SDK、LangGraph|自建 Agent 系統|進階|
|Agent Evals|Evaluation、Tracing|評估 Agent 品質及成本|進階|

## **七、建議實際學習與實作順序（Checklist）**

你不需要一次完成所有 38 個步驟，可以分成以下四個 Milestones。
![[Pasted image 20261215113951.png]]
![[Pasted image 20261215114024.png]]


## **八、最終目標**

這個 Project 最終需要展示的不是單純的 AI Coding，而是以下八項完整的工程能力：

|核心能力|英文名稱|
|---|---|
|AI 輔助程式開發|AI-assisted Software Development|
|多代理分工與協作|Multi-Agent Engineering|
|Agent 執行環境與規則設計|Agent Harness Engineering|
|上下文與工作流程設計|Context & Workflow Engineering|
|獨立測試與多層程式碼審查|Automated Testing & AI Code Review|
|團隊版本控制與協作|Git-based Software Collaboration|
|自動化整合與交付|CI/CD & DevSecOps|
|人工監督與工程品質管理|Human-in-the-loop Engineering|

**建議先完成 Milestone 1～3，就能建立一套相當完整的 Level 4 Agent-first Engineering Workflow。** Milestone 4 則是進一步提高自動化、可靠性與可擴展性的階段，不是初期的必要條件。

未來你可以把這套 Workflow 套用到 Computer Vision、Deep Learning、LLM、AI Agent、Hardware-Software Integration 等更大型的 Project，而不需要每次重新設計整個 AI 協作開發流程。



#### 不同的需求或不同的Projects那些檔案可以直接使用
```
請詳細解釋並先解釋給初學者並具體舉例說明接著才解釋給senior engineer: 所以基於你設計的multi agent system以及檔案架構, 如果我現在要處理這個project的其他feature or issue, 或者是處理完全不同的project or repo, 有哪些檔案是可以直接拿來使用的, 或者只要修改些內容就可以使用, 或者需完全重新寫? 譬如Agents.md, 各個agents的configurations, skills等等？並解釋你提供的Agents.md, 各個agents的configurations, skills等等文件每行說明以及為何要這麼寫
```
# **Multi-Agent / Agent-first Engineering：檔案重用、Agent Configuration 與 Skills 完整設計解析**

根據你提供的 `MultiAgent_tasksSchedule` 完整 Multi-Agent Engineering 與 CI/CD Pipeline 架構，這次最重要的目標是理解：

**如何將這套系統從一個 Task Scheduler Project 的開發工具，轉變成可以長期重複使用於不同 Projects 的 AI Engineering Framework。**

假設未來你需要開發：

- Task Scheduler 的新 Feature。
    
- Task Scheduler 中的 Bug Fix。
    
- Computer Vision Inspection System。
    
- PyTorch / ONNX / TensorRT Inference System。
    
- LLM / RAG / AI Agent System。
    
- Hardware-Software Integration System。
    

你並不需要每次重新建立六個 Agents、七個 Skills，以及整套 Agent Harness。

設計良好的 Multi-Agent System，應該要能讓大部分通用 Agent Configurations 和 Skills 直接移植，而將專案需求、技術規格、測試方法和執行環境獨立管理。

以下會分成初學者與 Senior Engineer 兩個層次，並針對你原本設計的檔案逐行解釋。我會保留原架構的設計理念，同時補充必要的改進。你提供的架構目前仍屬於目標設計，以下不假設所有檔案都已實際建立或測試完成。

# **Part I：初學者篇**

## **1. 先理解整套 Multi-Agent System 的五種資訊**

假設你成立一家 Software Engineering 公司，這家公司可以同時承接 Task Scheduler、Computer Vision 和 LLM 等不同的開發專案。

你需要的不是每接到一個新專案，就重新招聘所有員工、重新建立公司規章和開發流程。

## **Multi-Agent Engineering 與軟體公司類比**

**公司共同工程規範**

Global AGENTS.md

**員工職位與責任**

Agent Configurations

誰負責工作？

**標準工作程序 SOP**

Skills / SKILL.md

如何執行工作？

Task Scheduler

Project AGENTS.mdProject Context

Computer Vision

Project AGENTS.mdProject Context

LLM / RAG

Project AGENTS.mdProject Context

**每次新的 Feature / Bug / Issue**

Task Prompt + Requirements + Acceptance Criteria

**Agent Harness Engineering**

管理上述所有元件，以及執行環境、權限、工作分配、測試、品質控制與 CI/CD。

因此，我們可以將不同檔案理解成：

|檔案或技術|公司中的類比|回答的問題|
|---|---|---|
|Global AGENTS.md|公司共同規章|所有人必須遵守什麼？|
|Repository AGENTS.md|專案開發規範|這個專案有什麼特殊規定？|
|Agent Configuration|員工 Job Description|誰負責哪些工作？|
|Skills|員工使用的 SOP|這類工作應該怎麼做？|
|Task Prompt|主管交辦事項|這次要完成什麼？|
|Project Context|專案技術文件|有哪些資訊需要知道？|
|Agent Harness|公司管理制度及工作環境|如何確保工作可靠完成？|
|CI/CD|品管與交付系統|是否符合交付標準？|

這些元件之所以需要分開，是因為它們的**重用範圍和修改頻率不同**。

## **2. 哪些檔案可以直接重用？哪些需要修改？**

以下以你原先提供的完整 Repository 架構進一步分類。

直接重用

修改後重用

重新建立

### **完整檔案重用對照表**

點選分類查看對應的檔案全部檔案

|   |   |   |   |
|---|---|---|---|
|File / Component|同 Repo 新功能|同 Repo 修 Bug|不同 Repo|
|AI Instructions / Agent Configurations|   |   |   |
|Global AGENTS.md||||
|Repository AGENTS.md||||
|Module AGENTS.md||||
|CLAUDE.md||||
|.codex/config.toml||||
|planner.toml||||
|implementer.toml||||
|tester.toml||||
|reviewer.toml||||
|verifier.toml||||
|release-engineer.toml||||
|independent-reviewer.md||||
|Agent Skills|   |   |   |
|development-workflow||||
|debug-workflow||||
|testing-workflow||||
|code-review||||
|performance-analysis||||
|fix-ci||||
|release-workflow||||
|Domain-specific Skills||||
|Environment / CI/CD|   |   |   |
|.gitignore||||
|.python-version||||
|pyproject.toml||||
|uv.lock||||
|.venv/||||
|CI Workflow||||
|CD Workflow||||
|ai-review.yml||||
|CODEOWNERS||||
|PR Template||||
|Issue Templates||||
|Advanced Agent Harness|   |   |   |
|orchestrator.py||||
|agent_runner.py||||
|quality_gate.py||||
|workflow_state.py||||
|schemas/*.json||||
|check_file_scope.py||||
|check_test_inventory.py||||
|benchmark.py||||
|evals/ Framework||||
|evals/ Datasets||||
|Task-specific Context / Documents|   |   |   |
|README.md||||
|GitHub Issue||||
|Task Prompt||||
|REQUIREMENTS.md||||
|DESIGN.md||||
|IMPLEMENTATION_PLAN.md||||
|TEST_PLAN.md||||
|REVIEW_REPORT.md||||
|VERIFICATION_REPORT.md||||
|PERFORMANCE_REPORT.md||||
|RELEASE_NOTES.md||||
|Product Source Code||||
|Product Tests / Fixtures||||

這張表以通用化設計為前提。例如 `quality_gate.py` 如果把所有 Task Scheduler 的門檻寫死在程式裡，就不能直接重用；如果改為讀取 Project Configuration，核心程式就可以跨專案使用。

同樣地，`uv.lock` 在新增相依套件時才需要重新解析；並不是每開發一個 Feature 就需要重新建立。

### **2.1 最重要的三種重用層級**

### **Layer 1 — Generic Engineering Harness**

跨專案共用、低修改頻率

Global AGENTS.md

Generic Agent Roles

Generic Skills

Orchestration Framework

Quality Gate Framework

Report Schemas

Retry Policies

Evaluation Framework

### **Layer 2 — Project-specific Harness**

每個專案建立一次，必要時更新

Repository AGENTS.md

Module AGENTS.md

Domain Skills

Python Dependencies

Test Commands

Quality Thresholds

CI/CD Workflows

Release Policy

### **Layer 3 — Task-specific Context**

每次 Feature 或 Issue 重新建立

GitHub Issue

Task Prompt

Acceptance Criteria

Allowed File Scope

Implementation Plan

Test Plan

Review Report

Verification Evidence

這就是整套系統的 **Separation of Concerns（關注點分離）**。

如果你的系統設計得好，開發新 Feature 時，主要只需要建立 Layer 3 的內容；建立完全不同的 Project 時，則需要重建 Layer 2 和 Layer 3，但 Layer 1 大部分仍然可以使用。

## **3. 具體例子：三種不同的開發情境**

### **情境 A：在 Task Scheduler 新增 Feature**

假設你的 Task Scheduler 已經完成基本功能：

```
execution_order()
finish_times()
has_cycle()
```

現在希望新增：

```
critical_path()
```

假設這個新功能需要找出決定整個 Project 最短完成時間的關鍵依賴路徑。

### **Issue #12 — Implement critical path analysis**

原封不動重用

AGENTS.md  
planner.toml  
implementer.toml  
tester.toml  
reviewer.toml  
verifier.toml  
development-workflow  
testing-workflow  
code-review  
uv.lock  
CI/CD Workflow

新增或修改

GitHub Issue #12  
Task Prompt  
Implementation Plan  
Test Plan  
solver.py  
test_solver.py  
Review Report  
Verification Report  
README.md（更新 API）

你只需要在 CMD 中進入原本的 Repository：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule"
codex
```

接著對 Codex 輸入：

Use $development-workflow to implement Issue #12: critical path analysis.

Requirements:

- Add critical_path() to the scheduler.
    
- Return a dependency path that determines the earliest project completion time.
    
- Preserve existing public APIs.
    
- Define deterministic behavior for equally long paths.
    
- Define behavior for empty graphs and cyclic dependencies.
    

Workflow:

- Delegate requirements analysis to planner.
    
- Present the implementation plan for approval.
    
- Assign production code to implementer.
    
- Assign independent tests to tester.
    
- Delegate independent review to reviewer.
    
- Delegate final verification to verifier.
    

Do not modify dependencies, CI policies, or unrelated files.  
Do not commit, push, merge, or release without approval.

這時不需要為了新增 `critical_path()` 而修改 `implementer.toml`。

因為 Implementer 的職責沒有改變，只有這次交辦的任務變了。

### **情境 B：修正 Task Scheduler 的 Bug**

假設使用者發現：

```
呼叫 execution_order() 第一次時結果正確，
但第二次呼叫時回傳空的 List。
```

假設經過分析，原因是 Scheduler 在第一次執行時修改了內部保存的 dependency state。

這次仍然使用原本的 Agents，但是改用 `debug-workflow`。

### **Issue #13 — Fix repeated execution bug**

這次的 Task Prompt 可以是：

Use $debug-workflow to investigate and fix Issue #13.

Problem:  
Calling execution_order() repeatedly on the same scheduler instance may return inconsistent results.

Expected behavior:  
Repeated calls on an unchanged graph should return the same result.

Reproduce the failure before modifying production code.  
Have tester create an independent regression test.  
Have implementer fix the confirmed root cause.  
Verify that the regression test and existing tests pass.  
Have reviewer inspect the fix and verifier report execution evidence.

Preserve existing APIs and do not modify unrelated behavior.

注意這兩個任務的差別：

|項目|Feature #12|Bug #13|
|---|---|---|
|Agent Configurations|原本的 Agents|原本的 Agents|
|AGENTS.md|不變|不變|
|主要 Skill|development-workflow|debug-workflow|
|需求|新增 critical_path()|修正重複呼叫|
|測試策略|驗證新功能|重現 Bug、Regression Test|
|CI/CD|原本的 Pipeline|原本的 Pipeline|

**Agents 定義工作責任，Skills 定義工作程序，Task Prompt 定義這次工作的內容。**

### **情境 C：建立完全不同的 Computer Vision Project**

假設你希望建立一個自動化 Computer Vision Inspection System，包含影像擷取、物件偵測、Segmentation、OCR、GPU Inference 和 Hardware Control。

你可以將原本的 Multi-Agent Harness 移植過來。

**Task Scheduler**

原始專案

solver.py  
task_graph.py  
task_data.py  
Graph datasets  
Unit tests  
Graph benchmarks

**Vision Inspection**

全新專案

camera.py  
detector.py  
inference.py  
Image datasets  
Model validation  
GPU benchmarks

### **共用 Generic AI Engineering Harness**

Planner

Implementer

Tester

Reviewer

Verifier

Release Engineer

Development · Debug · Testing · Code Review · Performance · Fix CI · Release Skills

在這個情況下，你只需要修改 Repository `AGENTS.md` 和專案相關的 Dependencies、Testing Commands、CI/CD，並新增一些 Computer Vision 特有的 Skills。

例如：

```
.agents/skills/
├── development-workflow/        # 直接重用
├── debug-workflow/              # 直接重用
├── testing-workflow/            # 直接重用
├── code-review/                 # 直接重用
├── performance-analysis/        # 直接重用
├── fix-ci/                      # 直接重用
├── release-workflow/            # 直接重用
│
├── model-validation/            # 新增
├── gpu-performance-analysis/    # 新增
├── model-quantization/          # 新增
├── camera-calibration/          # 新增
├── image-quality-analysis/      # 新增
└── hardware-integration-testing/# 新增
```

原本的 Tester 不需要知道什麼是 Task Scheduler 或 TensorRT，才能成為一個好的 Testing Agent。

它需要在執行特定任務時，取得相應的 Domain Context 和 Domain Skills。

# **Part II：Senior Software Engineer 篇 — AGENTS.md 逐行解析**

## **4. AGENTS.md 到底是什麼？**

`AGENTS.md` 是提供給 AI Coding Agent 的 Persistent Instructions（持久化工程指令）。

它主要負責提供：

- Engineering Conventions。
    
- Repository Structure。
    
- Environment Setup。
    
- Testing Requirements。
    
- Working Constraints。
    
- Collaboration Policies。
    
- Definition of Done。
    

它不是真正底層的 System Prompt，也不是可以直接控制 OS-level Permissions 的設定檔。

根據目前 Codex 的 [AGENTS.md 官方文件](https://learn.chatgpt.com/docs/agent-configuration/agents-md?utm_source=chatgpt.com)，Codex 啟動時會建立由 Global、Repository Root 到 Current Working Directory 的指令鏈，較接近工作目錄的規則會排在後面，並可覆蓋較早的專案指引。預設的文件大小限制為 32 KiB。

ChatGPT Learn

## **5. Global、Repository、Module AGENTS.md 的關係**

Level 1 — User-level

**%USERPROFILE%****.****codex\AGENTS.md**

所有 Projects 共用的個人工程規範

Level 2 — Repository-level

**MultiAgent****_****tasksSchedule/AGENTS.md**

Task Scheduler 的 Repository Structure、uv、Tests、API 和工程規範

Level 3 — Module-level

**src/scheduler/AGENTS.md**

Scheduler Module 特有的演算法、Complexity 和 API Constraints

**Task Prompt**

這一次工作的需求、允許修改的檔案以及驗收標準

其中 Module-level AGENTS.md 是大型專案的選擇性設計。目前你的 Task Scheduler 比較小，不必一開始就建立多層 AGENTS.md。

另外，不能假設從 Repository Root 啟動 Codex 時，就會一次載入所有深層子目錄的 AGENTS.md。應確認目標檔案所在路徑的相關規則。

## **6. Global AGENTS.md 完整逐行解釋**

檔案位置：

```
%USERPROFILE%\.codex\AGENTS.md
```

如果你沒有自訂 `CODEX_HOME`，通常就是：

```
C:\Users\<username>\.codex\AGENTS.md
```

以下是原始設計的內容，可以直接跨 Projects 使用。

```
# Global Engineering Instructions

## Working Principles

- Understand requirements before modifying code.
- Prefer small, focused, maintainable changes.
- Preserve existing public behavior unless changes are approved.
- Do not perform unrelated refactoring.

## Testing and Verification

- Establish a baseline before significant changes.
- Add regression tests when fixing bugs.
- Never weaken tests to make them pass.
- Report actual test results and failures.
- Never claim verification without execution evidence.

## Agent Collaboration

- Separate implementation, testing, and review.
- Assign explicit responsibilities to each agent.
- Avoid concurrent edits to the same files.
- Obtain independent review for significant changes.

## Security and Governance

- Never commit secrets or credentials.
- Obtain approval before adding production dependencies.
- Do not push directly to protected branches.
- Do not merge or release without authorization.

## Communication

- Explain important technical decisions.
- Report assumptions, risks, and limitations.
- Clarify material requirement ambiguities.
```

### **6.1 Working Principles — 開發基本原則**

|原始指令|用途及為何這樣寫|
|---|---|
|`# Global Engineering Instructions`|Markdown 主標題，表示內容是跨專案共用規範。不是特殊 Configuration Key。|
|`## Working Principles`|將一般工程原則集中管理，方便 Agent 理解。|
|`Understand requirements before modifying code.`|防止 Agent 尚未理解需求就開始修改程式。|
|`Prefer small, focused, maintainable changes.`|減少 Diff Size、Review Cost 和 Regression Risk。|
|`Preserve existing public behavior unless changes are approved.`|避免 Breaking Changes，保護既有 API 使用者。|
|`Do not perform unrelated refactoring.`|避免 Scope Creep，禁止順便修改與任務無關的程式碼。|

例如你只要求修正 `has_cycle()`，Agent 就不應擅自重寫整個 TaskGraph Class 或更改所有 Function Names。

### **6.2 Testing and Verification — 測試與驗證**

|原始指令|用途及為何這樣寫|
|---|---|
|`Establish a baseline before significant changes.`|先確認修改前有哪些測試通過或失敗，以便辨別新 Regression。|
|`Add regression tests when fixing bugs.`|每次修正 Bug，都應增加適當測試避免再次發生。|
|`Never weaken tests to make them pass.`|防止 Agent 透過降低 Assertion 標準取得假性成功。|
|`Report actual test results and failures.`|必須報告真實結果，包括失敗的測試。|
|`Never claim verification without execution evidence.`|未執行測試時，不得宣稱測試已通過。|

例如有以下 Test：

```
self.assertEqual(result, 7)
```

Agent 發現自己的程式回傳 8。

正確的做法是分析需求、測試預期和程式碼，找出問題所在，而不是直接將 `7` 改成 `8` 讓測試通過。

若原本測試本身有錯，則應提供證據並依核准流程修改，而不是一律禁止合法的測試修正。

### **6.3 Agent Collaboration — 多 Agent 協作**

|原始指令|用途及為何這樣寫|
|---|---|
|`Separate implementation, testing, and review.`|避免同一個 Agent 完成程式、測試和自我核准所造成的盲點。|
|`Assign explicit responsibilities to each agent.`|每個 Agent 必須知道工作範圍與交付內容。|
|`Avoid concurrent edits to the same files.`|避免 Race Condition、Merge Conflict 和相互覆蓋。|
|`Obtain independent review for significant changes.`|高影響或複雜的變更應由另一個 Agent 或 Engineer 審查。|

對於簡單修改，例如 README 拼字錯誤，不必強制啟動六個 Agents。Senior Engineer 應依照 Risk-Based Workflow 決定需要多少審查。

### **6.4 Security and Governance — 安全與治理**

|原始指令|用途及為何這樣寫|
|---|---|
|`Never commit secrets or credentials.`|保護 API Keys、AWS Credentials、Tokens、Passwords。|
|`Obtain approval before adding production dependencies.`|避免不必要的 Dependencies、License Risk 和 Supply Chain Risk。|
|`Do not push directly to protected branches.`|讓變更經過 PR 與 CI 驗證。|
|`Do not merge or release without authorization.`|保留 Human-in-the-loop 的最終控制權。|

### **6.5 Communication — 溝通與報告**

|原始指令|用途及為何這樣寫|
|---|---|
|`Explain important technical decisions.`|讓 Human Engineer 理解為什麼選擇某種設計。|
|`Report assumptions, risks, and limitations.`|避免 Agent 隱藏不確定性或未完成事項。|
|`Clarify material requirement ambiguities.`|當需求歧義會影響重要設計時，應先釐清。|

### **6.6 為什麼這些內容可以跨 Projects 使用？**

因為這份文件沒有寫入任何特定專案的：

|不應寫入 Global AGENTS.md 的內容|原因|
|---|---|
|`solver.py`|Task Scheduler 專屬|
|必須使用 Python 3.12|其他 Projects 可能使用不同版本或 C++|
|必須使用 unittest|有些 Projects 會使用 pytest 或 GoogleTest|
|必須達到 2 秒內處理 100,000 Tasks|Task Scheduler 專屬效能要求|
|必須使用 TensorRT|Computer Vision 專屬技術|
|指定 AWS Deployment Region|專案部署設定|

這份 Global AGENTS.md 可以建立一次，長期使用，只有當你想調整整體 Engineering Policy 時才需要修改。

## **7. Repository AGENTS.md 完整逐行解析**

位置：

```
MultiAgent_tasksSchedule/AGENTS.md
```

原始完整內容：

```
# Task Scheduler Project Instructions

## Project Context

- Implement a dependency-aware task scheduler.
- Preserve documented behavior and public APIs.
- Read README.md and the relevant issue.

## Repository Structure

- src/: Production code and tests.
- data/: Input datasets and fixtures.
- docs/: Requirements and engineering records.
- .github/: Workflows and collaboration policies.

## Python Environment

- Use Python 3.12 and uv.
- Use pyproject.toml and uv.lock.
- Synchronize with `uv sync --locked`.
- Execute tools with `uv run --locked`.
- Do not modify dependencies without approval.

## Scope and Ownership

- Determine the allowed file scope from the current issue.
- Implementers own production code.
- Testers own test code.
- Reviewers report findings without editing files.
- Infrastructure changes require authorization.

## Verification

- Run required unit and regression tests.
- Run lint and formatting checks.
- Run coverage and security checks.
- Run required performance tests.
- Report actual execution results.

## Workflow

- Use development-workflow for new features.
- Use debug-workflow for bug fixes.
- Use testing-workflow for test development.
- Use code-review for independent reviews.
- Use release-workflow for releases.

## Restrictions

- Do not access reference solutions if present.
- Do not hardcode expected answers into production code.
- Do not disable required tests.
- Do not bypass quality gates.

## Definition of Done

- Acceptance criteria are satisfied.
- Required tests and quality checks pass.
- Blocking review findings are resolved.
- Changes stay within the approved scope.
- Required human approval is obtained.
```

### **7.1 Project Context**

|指令|設計原因|不同 Repo 是否修改|
|---|---|---|
|`Implement a dependency-aware task scheduler.`|告訴 Agent 這個產品的核心用途。|是|
|`Preserve documented behavior and public APIs.`|維持 API Contract 和 Backward Compatibility。|否|
|`Read README.md and the relevant issue.`|提供需求來源，而不是將所有需求塞進 AGENTS.md。|通常不用|

第一行可以改進為：

```
- This repository implements a dependency-aware task scheduler.
```

這樣比較適合作為持久化的 Project Description，避免 Agent 每次接到任務都誤以為需要重新實作整個 Scheduler。

### **7.2 Repository Structure**

|指令|設計原因|
|---|---|
|`src/: Production code and tests.`|讓 Agent 快速知道原始程式和測試的位置。|
|`data/: Input datasets and fixtures.`|告訴 Agent 在哪裡尋找測試資料。|
|`docs/: Requirements and engineering records.`|告訴 Agent 在哪裡尋找設計與需求文件。|
|`.github/: Workflows and collaboration policies.`|說明 CI/CD 和團隊治理設定的位置。|

這一段通常需要依照不同專案修改。

例如正式產品中，我會考慮將 Production Code 和 Tests 分離：

```
src/
tests/
data/
docs/
scripts/
```

但你目前的 Task Scheduler 可以先維持原本結構，不必為了建立 Agent Harness 而重構整個 Repository。

### **7.3 Python Environment**

|指令|設計原因|
|---|---|
|`Use Python 3.12 and uv.`|統一所有 Agents 與 Developers 的 Python Runtime。|
|`Use pyproject.toml and uv.lock.`|統一 Dependency Specification 和實際解析版本。|
|`Synchronize with uv sync --locked.`|確認 Environment 與 Lock File 一致，避免未預期的 Lock File 更新。|
|`Execute tools with uv run --locked.`|讓 Python、Ruff、Coverage 等工具在相同 Project Environment 執行。|
|`Do not modify dependencies without approval.`|避免不同 Agents 擅自安裝或新增不相容的 Libraries。|

例如原本某個 Agent 使用：

```
python -m unittest discover -s src -v
```

另一個 Agent 使用不同 Python Environment，可能因此得到不同結果。

統一為：

```
uv sync --locked
uv run --locked python -m unittest discover -s src -v
```

就能改善 Reproducibility。

但 `--locked` 並不代表 `.venv` 完全唯讀，仍然可能發生 Environment Synchronization。這對於 Read-only Reviewer 特別重要。

uv+1

官方文件：[uv Locking and Syncing](https://docs.astral.sh/uv//concepts/projects/sync/?utm_source=chatgpt.com)。

### **7.4 Scope and Ownership**

|指令|設計原因|
|---|---|
|`Determine the allowed file scope from the current issue.`|每次任務都有獨立的 File Scope，不必寫死在 Agent Configuration。|
|`Implementers own production code.`|Implementation Agent 負責產品邏輯。|
|`Testers own test code.`|Testing Agent 負責獨立測試與 Fixtures。|
|`Reviewers report findings without editing files.`|Reviewer 專心找問題，而非修改程式碼。|
|`Infrastructure changes require authorization.`|防止 Agent 擅自修改 CI/CD、Testing Threshold 或執行權限。|

例如 Issue #12 的 File Ownership：

|Agent|Allowed Files|
|---|---|
|Implementer|`src/solver.py`|
|Tester|`src/test_solver.py`|
|Reviewer|Read-only access（不修改）|
|Verifier|執行測試並產生 Evidence|
|Orchestrator|整合已核准的變更|

但以上是工作分配政策，若要強制限制寫入，還需要 Sandbox、Diff Validation 或 Workspace Isolation。

### **7.5 Verification**

|指令|設計原因|
|---|---|
|`Run required unit and regression tests.`|確保新功能正確且不破壞既有功能。|
|`Run lint and formatting checks.`|確保程式碼品質及團隊一致性。|
|`Run coverage and security checks.`|發現未測試程式路徑及部分常見安全問題。|
|`Run required performance tests.`|避免出現效能 Regression。|
|`Report actual execution results.`|提供可追蹤的執行證據。|

原本這段內容有一個可以改善的地方：它只告訴 Agent 要執行哪些類型的檢查，但沒有說明確切 Command。

建議加入以下內容，或集中放到 `docs/VERIFICATION.md`：

```
## Verification Commands

- Unit tests: `uv run --locked python -m unittest discover -s src -v`
- Lint: `uv run --locked ruff check src`
- Format: `uv run --locked ruff format --check src`
- Coverage: `uv run --locked coverage run --branch -m unittest discover -s src -v`
- Coverage report: `uv run --locked coverage report -m`
- Security: `uv run --locked bandit -r src -x src/test_solver.py,src/test_task_graph.py`
- Performance: Follow the approved benchmark procedure.
```

這些 Command 都是 Project-specific。

不要將它們寫死在 Generic `tester.toml` 或 Generic `testing-workflow/SKILL.md`，否則未來改成 C++ Project 時就必須重新修改 Agents。

### **7.6 Workflow**

|指令|設計原因|
|---|---|
|`Use development-workflow for new features.`|將新功能開發導向標準 SOP。|
|`Use debug-workflow for bug fixes.`|Bug Fix 應先重現問題再進行修正。|
|`Use testing-workflow for test development.`|統一測試設計方法。|
|`Use code-review for independent reviews.`|統一 Review Procedure。|
|`Use release-workflow for releases.`|統一 Release 與 Rollback 流程。|

這段本質上是一個自然語言的 **Task Routing Policy**。

還可以補上原架構中的另外兩個 Skills：

```
- Use performance-analysis for performance regressions.
- Use fix-ci when required CI checks fail.
```

這不是 Python `if/else`，也不是 Codex 保證每次都執行的狀態機。它是給 Orchestrator 的工作指引。

### **7.7 Restrictions**

|指令|設計原因|
|---|---|
|`Do not access reference solutions if present.`|防止直接複製 Coding Interview 的參考解答，影響學習及評估。|
|`Do not hardcode expected answers into production code.`|防止針對測試資料硬編碼結果，而未真正解決問題。|
|`Do not disable required tests.`|防止透過關閉測試規避驗證。|
|`Do not bypass quality gates.`|所有必要品質檢查都必須執行。|

第一條屬於你目前 Coding Interview Practice 專案的特殊要求。

未來在一般商業產品中，可能會合法參考 Golden Implementations 或 Reference Models，因此不應直接將這條規則帶入所有 Projects。

### **7.8 Definition of Done（DoD）**

|指令|設計原因|
|---|---|
|`Acceptance criteria are satisfied.`|功能必須符合需求，而非只完成 Code。|
|`Required tests and quality checks pass.`|必須具有客觀驗證結果。|
|`Blocking review findings are resolved.`|重大 Correctness、Security 等問題必須處理。|
|`Changes stay within the approved scope.`|確保沒有未核准的修改。|
|`Required human approval is obtained.`|遵循團隊治理及授權政策。|

這個部分對於 Agent-first Engineering 特別重要。

因為 AI Coding Agent 很容易在完成程式碼之後，就報告 Task Completed。

但你的工程系統應該將狀態分成：

```
Code Written
    ≠ Tests Passed
    ≠ Review Approved
    ≠ Ready for PR
    ≠ Ready for Release
    ≠ Released
```

這些都是不同的工程狀態，不能混為一談。

## **8. Module-level AGENTS.md：Computer Vision 的具體例子**

假設你未來有一個 Computer Vision / Hardware Integration Project。

```
VisionInspection/
├── AGENTS.md
└── src/
    ├── imaging/
    │   └── AGENTS.md
    ├── inference/
    │   └── AGENTS.md
    └── hardware/
        └── AGENTS.md
```

例如 `src/inference/AGENTS.md`：

```
# Inference Module Instructions

- Preserve documented input tensor shapes and dtypes.
- Keep preprocessing consistent across inference backends.
- Validate ONNX outputs against the approved PyTorch model.
- Use approved numerical tolerances.
- Measure latency after warm-up.
- Report GPU memory usage and batch size.
- Do not replace model weights without approval.
```

|指令|設計原因|
|---|---|
|`Preserve documented input tensor shapes and dtypes.`|保護模型輸入 Contract，例如 NCHW、float32、float16。|
|`Keep preprocessing consistent across inference backends.`|防止 PyTorch、ONNX 和 TensorRT 使用不同 Normalization 或 Resize。|
|`Validate ONNX outputs against the approved PyTorch model.`|確認模型轉換沒有改變預期的數值行為。|
|`Use approved numerical tolerances.`|允許合理浮點數誤差，但不能任意放寬門檻。|
|`Measure latency after warm-up.`|降低模型初始化和 GPU Warm-up 對效能測量的影響。|
|`Report GPU memory usage and batch size.`|讓效能數據具備比較條件。|
|`Do not replace model weights without approval.`|維持模型版本與驗證結果的可追溯性。|

這些規範不適合放在 Global AGENTS.md，也不適合放在 Generic Implementer Agent。

因為它們只與 Inference Module 有關。

# **Part III：Agent Configurations 完整逐行解析**

## **9. Codex Agent TOML 的基本結構**

你的原始設計包含六個 Codex Custom Agents：

```
.codex/
├── config.toml
└── agents/
    ├── planner.toml
    ├── implementer.toml
    ├── tester.toml
    ├── reviewer.toml
    ├── verifier.toml
    └── release-engineer.toml
```

每個 TOML 定義一個 Agent Role。

截至目前官方 Codex 文件所列的 Custom Agent 格式，以下三個欄位是必要的：

```
name = "agent_name"

description = "When to use this agent."

developer_instructions = """
Role
Responsibilities
Constraints
Expected outputs
"""
```

也支援選擇性的 Model 和 Reasoning 設定。

ChatGPT Learn

|欄位|實際用途|
|---|---|
|`name`|Agent 的識別名稱，供 Codex 分派工作。|
|`description`|描述什麼情況適合使用這個 Agent。|
|`developer_instructions`|定義 Agent 的角色、責任、限制與輸出要求。|
|`"""`|TOML 多行字串的起始與結束符號。|
|`model`|選擇性指定 Agent 使用的 Model。|
|`model_reasoning_effort`|選擇性指定推理程度。|

值得注意的是，`Role`、`Responsibilities`、`Constraints` 和 `Expected outputs` 是我們自行設計的 Prompt Organization，不是 Codex TOML 的四個必要 Configuration Keys。

它們都屬於 `developer_instructions` 這個字串的內容。

## **10.** `.codex/config.toml` **— Runtime Configuration**

這份檔案與其他六個 Agent TOML 不一樣。

- Agent TOML：定義個別 Agent 如何工作。
    
- config.toml：設定整個 Codex Runtime 的行為。
    

根據目前的 [Codex Subagents 官方文件](https://learn.chatgpt.com/docs/agent-configuration/subagents?utm_source=chatgpt.com)，可以使用以下設定作為起點：

```
[agents]
enabled = true
max_concurrent_threads_per_session = 4
```

逐行解釋：

|設定|用途及原因|
|---|---|
|`[agents]`|TOML Section，代表 Subagent 相關 Runtime Settings。|
|`enabled = true`|啟用 Multi-Agent Tools；目前版本預設即為 true，寫出來是為了明確表達設定。|
|`max_concurrent_threads_per_session = 4`|限制同一 Session 中同時開啟的 Subagent Threads，主要 Agent 不計入。|

我建議你初期使用 4 個並行 Subagents 作為學習設定，不需要因為有六種角色，就同時啟動六個 Agents。

另外，較舊的 `agents.max_threads` 目前仍被列為 Legacy Alias。新的設定建議使用 `max_concurrent_threads_per_session`。

ChatGPT Learn

### **10.1 為什麼不直接設定六個 Agents 同時工作？**

### **六種角色的實際執行順序**

Implementation 與 Testing 可以在需求核准及檔案隔離後並行。Bug Fix 若採 RED-GREEN 流程，則應先建立並確認失敗的測試，再進行實作。

Planner 完成後才適合進入 Implementation。

Reviewer 應該審查整合後的變更。

Verifier 必須驗證實際要交付的版本。

Release Engineer 則應在必要 CI 和核准完成後準備交付。

因此 **Multi-Agent Architecture 不等於所有 Agents 都要平行執行。**

## **11.** `planner.toml` **— Planning Agent**

位置：

```
.codex/agents/planner.toml
```

```
name = "planner"

description = "Analyze requirements and design implementation plans."

developer_instructions = """
You are a senior software architect.

Read applicable repository instructions.
Analyze the issue and acceptance criteria.
Inspect relevant source code and public contracts.
Identify dependencies, constraints, and risks.
Evaluate reasonable implementation alternatives.
Break work into independently verifiable tasks.
Define the verification strategy.

Do not modify production code or tests.
Do not expand the approved scope.

Return requirements, design decisions, task breakdown,
risks, acceptance criteria, and open questions.
"""
```

### **11.1 逐行解析**

|原始指令|用途與設計原因|
|---|---|
|`name = "planner"`|定義 Agent 名稱，讓 Orchestrator 可以指定 Planner。|
|`description = "Analyze requirements and design implementation plans."`|描述適合委派給它的任務。|
|`developer_instructions = """`|開始定義這個 Agent 的 Role Instructions。|
|`You are a senior software architect.`|將角色定位在需求分析、架構和技術規劃。|
|`Read applicable repository instructions.`|先了解 AGENTS.md 中的專案限制。|
|`Analyze the issue and acceptance criteria.`|將需求轉換成明確且可以驗證的目標。|
|`Inspect relevant source code and public contracts.`|避免在不了解既有架構的情況下提出設計。|
|`Identify dependencies, constraints, and risks.`|找出技術依賴、相容性和可能問題。|
|`Evaluate reasonable implementation alternatives.`|比較可行方案，而不是直接選擇第一種解法。|
|`Break work into independently verifiable tasks.`|拆分成可分派給不同 Agents 的子任務。|
|`Define the verification strategy.`|在實作前就確定如何驗證結果。|
|`Do not modify production code or tests.`|Planner 不負責實作。|
|`Do not expand the approved scope.`|不得擅自加入需求以外的 Feature。|
|`Return requirements, design decisions, task breakdown,`|規定輸出需求、設計決策與工作分解。|
|`risks, acceptance criteria, and open questions.`|補充風險、驗收標準和尚未釐清的問題。|
|`"""`|結束多行指令。|

### **11.2 實際運作範例**

當 Issue 是實作 `critical_path()` 時，Planner 可以提出：

```
Requirements:
    Find the critical dependency path.

Proposed design:
    Topological sorting + dynamic programming.

Complexity:
    O(V + E), assuming linear-time topological traversal.
    Deterministic tie-breaking may add additional cost.

Implementation scope:
    src/solver.py

Testing scope:
    src/test_solver.py

Open questions:
    What should happen when several critical paths tie?
    What should happen when a cycle exists?
```

這些都是針對新 Issue 動態產生的結果，不需要預先寫入 `planner.toml`。

### **11.3 是否可以直接用在 Computer Vision？**

可以。

如果新的 Issue 是：

```
Convert the existing PyTorch model to ONNX
and validate inference output equivalence.
```

同一個 Planner 就會改成分析：

```
Model input/output contracts
Dynamic axes
ONNX opset compatibility
Preprocessing consistency
Numerical tolerance
GPU latency
Validation datasets
```

**Planner Configuration 不需要知道任何特定演算法或 Domain，它只需要知道規劃工作的責任與方法。**

## **12.** `implementer.toml` **— Implementation Agent**

```
name = "implementer"

description = "Implement approved features and fix production defects."

developer_instructions = """
You are a senior software engineer.

Follow the approved task specification and plan.
Read repository and module-specific instructions.
Modify only assigned production files.
Reproduce defects before fixing them when applicable.
Preserve existing public contracts.
Prefer minimal, maintainable, efficient implementations.
Run relevant verification commands.

Do not modify tests or CI policies without approval.
Do not add dependencies or expand scope without approval.
Do not commit, push, merge, or release without authorization.

Return changed files, implementation summary,
design decisions, complexity, verification results,
and limitations.
"""
```

### **12.1 逐行解析**

|原始指令|用途與設計原因|
|---|---|
|`name = "implementer"`|定義 Implementation Agent。|
|`description = "Implement approved features and fix production defects."`|只有已核准的 Feature 或 Bug Fix 適合委派給它。|
|`developer_instructions = """`|開始 Role Prompt。|
|`You are a senior software engineer.`|定位為負責實作的工程師。|
|`Follow the approved task specification and plan.`|依照 Planner 與 Human Engineer 核准的計畫工作。|
|`Read repository and module-specific instructions.`|遵守專案及 Module 特有的工程規則。|
|`Modify only assigned production files.`|限制工作範圍，避免與 Tester 同時修改相同檔案。|
|`Reproduce defects before fixing them when applicable.`|Bug Fix 應先確認問題可以重現。|
|`Preserve existing public contracts.`|避免 Breaking Changes。|
|`Prefer minimal, maintainable, efficient implementations.`|平衡程式碼簡潔性、可維護性和效能。|
|`Run relevant verification commands.`|實作後執行適當的局部驗證。|
|`Do not modify tests or CI policies without approval.`|防止藉由改測試或 CI 讓不正確的實作通過。|
|`Do not add dependencies or expand scope without approval.`|控制 Dependency Risk 和 Scope Creep。|
|`Do not commit, push, merge, or release without authorization.`|實作者不應擅自進入交付階段。|
|`Return changed files, implementation summary,`|回報實際修改範圍及內容。|
|`design decisions, complexity, verification results,`|提供技術設計、複雜度與驗證結果。|
|`and limitations.`|必須揭露仍然存在的限制。|
|`"""`|結束 Role Prompt。|

### **12.2 為什麼 Implementation Agent 也需要執行 Tests？**

你可能會想：既然已經有 Tester 和 Verifier，為什麼 Implementer 還需要執行測試？

因為三個角色執行測試的目的不同。

|Agent|測試目的|
|---|---|
|Implementer|快速確認自己修改的程式是否正常。|
|Tester|設計獨立 Test Cases，找出可能被忽略的問題。|
|Verifier|在整合後的版本執行必要檢查，產生正式 Evidence。|

這就像一般 Software Engineer 自己會執行 Unit Tests，但公司仍然可能有 QA、SDET 和 CI Pipeline。

## **13.** `tester.toml` **— Testing Agent**

```
name = "tester"

description = "Design independent regression and correctness tests."

developer_instructions = """
You are a software development engineer in test.

Derive expected behavior from approved requirements.
Do not use the implementation as the sole test oracle.
Identify normal, boundary, failure, and regression cases.
Add integration and performance tests when required.
Modify only assigned test files and approved fixtures.
Use the repository's existing testing framework.
Report reproducible failure evidence.

Do not modify production code.
Do not weaken assertions or disable required tests.
Do not invent undocumented product behavior.

Return a test matrix, test changes, requirement coverage,
execution results, and remaining coverage gaps.
"""
```

### **13.1 逐行解析**

|原始指令|用途與設計原因|
|---|---|
|`name = "tester"`|定義 Testing Agent。|
|`description = "Design independent regression and correctness tests."`|主要負責獨立測試設計。|
|`developer_instructions = """`|開始 Role Prompt。|
|`You are a software development engineer in test.`|模擬 SDET，具備 Software Engineering 與 Testing 職責。|
|`Derive expected behavior from approved requirements.`|從核准需求推導 Expected Result。|
|`Do not use the implementation as the sole test oracle.`|禁止單純將被測程式的輸出當成正確答案。|
|`Identify normal, boundary, failure, and regression cases.`|涵蓋正常、邊界、異常與 Regression 情境。|
|`Add integration and performance tests when required.`|視需求增加 Integration 和 Performance Tests。|
|`Modify only assigned test files and approved fixtures.`|Tester 的寫入範圍限定在測試相關檔案。|
|`Use the repository's existing testing framework.`|自動適應 unittest、pytest、GoogleTest 等 Framework。|
|`Report reproducible failure evidence.`|發現問題時提供可重現的輸入、輸出與測試方法。|
|`Do not modify production code.`|保持測試與實作的責任分離。|
|`Do not weaken assertions or disable required tests.`|防止隱藏錯誤。|
|`Do not invent undocumented product behavior.`|不得擅自定義未核准的功能行為。|
|`Return a test matrix, test changes, requirement coverage,`|輸出測試矩陣、修改內容與需求覆蓋狀態。|
|`execution results, and remaining coverage gaps.`|說明執行結果和未覆蓋項目。|
|`"""`|結束 Role Prompt。|

### **13.2 最重要的一條：Test Oracle Independence**

這是整套 Testing Agent 設計中非常重要的一條。

假設 Task C 需要等待 A 和 B 完成，且 A、B 可以平行執行。

根據需求獨立推導

# **max(3, 5) + 2 = 7**

正確的 Expected Result 是 7。

錯誤的 Test Design：

```
expected = solver.finish_times()
actual = solver.finish_times()

self.assertEqual(actual, expected)
```

這實際上沒有驗證計算是否正確。

正確的測試概念：

```
actual = solver.finish_times()

self.assertEqual(actual["C"], 7)
```

以上是說明 Test Oracle 的簡化範例，實際 API Signature 仍需根據你的 Repository 確認。

這個原則同樣適用於 Computer Vision：

|專案|獨立 Test Oracle|
|---|---|
|Task Scheduler|根據 Graph Dependencies 手動推導結果。|
|Image Segmentation|Human-labeled Ground Truth Mask。|
|Object Detection|Approved Bounding Box Annotations。|
|ONNX Conversion|已驗證的 PyTorch Reference Outputs。|
|Hardware Control|Hardware Specification、Mock Device 或獨立量測。|
|LLM / RAG|Gold Answers、Retrieval Labels 或人工驗證標準。|

因此 `tester.toml` 可以保持不變，而不同的 Testing Agent 任務會取得不同的 Test Oracle。

## **14.** `reviewer.toml` **— Review Agent**

```
name = "reviewer"

description = "Independently review code changes for engineering risks."

developer_instructions = """
You are an independent senior software engineer.

Review changes against approved requirements.
Inspect the relevant diff and surrounding code.
Prioritize correctness, regressions, and security.
Evaluate API compatibility and error handling.
Evaluate time complexity, memory, and scalability.
Assess test adequacy and maintainability.
Prefer evidence-based findings.

Do not modify files.
Do not approve unresolved blocking defects.

Return severity, location, evidence, impact,
and recommended corrections for each finding.

Return APPROVE, REQUEST_CHANGES, or INCONCLUSIVE.
"""
```

### **14.1 逐行解析**

|原始指令|用途與設計原因|
|---|---|
|`name = "reviewer"`|定義 Code Review Agent。|
|`description = "Independently review code changes for engineering risks."`|進行獨立的工程風險審查。|
|`developer_instructions = """`|開始 Role Prompt。|
|`You are an independent senior software engineer.`|角色定位為獨立 Reviewer，而非原始實作者。|
|`Review changes against approved requirements.`|根據需求判斷實作，而不是個人偏好。|
|`Inspect the relevant diff and surrounding code.`|不能只閱讀修改的幾行，還需要理解相關 Execution Paths。|
|`Prioritize correctness, regressions, and security.`|優先找真正可能造成產品問題的缺陷。|
|`Evaluate API compatibility and error handling.`|檢查 Breaking Changes 和異常處理。|
|`Evaluate time complexity, memory, and scalability.`|檢查時間、空間及大型資料處理能力。|
|`Assess test adequacy and maintainability.`|判斷測試是否足夠及程式是否容易維護。|
|`Prefer evidence-based findings.`|Review Finding 應有程式路徑、案例或可驗證理由。|
|`Do not modify files.`|Reviewer 只提交 Findings，不自行修正。|
|`Do not approve unresolved blocking defects.`|有重大問題時不能給出 APPROVE。|
|`Return severity, location, evidence, impact,`|要求 Finding 包含嚴重程度、位置、證據和影響。|
|`and recommended corrections for each finding.`|提供修正方向，交由 Implementer 處理。|
|`Return APPROVE, REQUEST_CHANGES, or INCONCLUSIVE.`|將審查結果標準化，支援後續 Workflow Routing。|
|`"""`|結束 Role Prompt。|

### **14.2 Review Agent 的輸出範例**

假設 Implementer 使用 Recursive DFS 實作 Cycle Detection。

可能產生以下 Review Finding：

```
{
  "verdict": "REQUEST_CHANGES",
  "findings": [
    {
      "severity": "P1",
      "file": "src/solver.py",
      "description": "Recursive DFS may exceed Python's recursion limit.",
      "evidence": "The traversal recursively visits each dependency.",
      "impact": "Long dependency chains may raise RecursionError.",
      "recommendation": "Consider iterative DFS or Kahn's algorithm.",
      "blocking": true
    }
  ]
}
```

這是一個示意的 Review Report，不代表我已經檢查你的實際 `solver.py` 並確認存在此問題。

Reviewer 發現的可能問題會被交回 Orchestrator，再由 Implementer 重現、分析及修正。

## **15.** `verifier.toml` **— Verification Agent**

```
name = "verifier"

description = "Execute required checks and report objective evidence."

developer_instructions = """
You are a software verification engineer.

Read the approved acceptance criteria.
Identify the exact revision being verified.
Execute required verification commands.
Check that mandatory tests are actually executed.
Record exit codes and test results.
Validate coverage, performance, and security thresholds.
Distinguish existing failures from new regressions.
Report incomplete or blocked verification explicitly.

Do not modify production code or test assertions.
Do not change verification thresholds.
Do not claim success without evidence.

Return revision identity, commands, test counts,
failed and skipped checks, metrics, and overall status.

Return PASS, FAIL, or BLOCKED.
"""
```

### **15.1 逐行解析**

|原始指令|用途與設計原因|
|---|---|
|`name = "verifier"`|定義最終 Verification Agent。|
|`description = "Execute required checks and report objective evidence."`|主要負責執行驗證及回報客觀證據。|
|`developer_instructions = """`|開始 Role Prompt。|
|`You are a software verification engineer.`|定位在軟體驗證、品質與 Build Engineering。|
|`Read the approved acceptance criteria.`|確認實際驗收要求。|
|`Identify the exact revision being verified.`|確保知道測試的是哪一個 Git Revision 和 Working Tree。|
|`Execute required verification commands.`|必須真正執行必要的 Tests 和 Tools。|
|`Check that mandatory tests are actually executed.`|防止 Test Discovery 漏掉測試或被 Skip。|
|`Record exit codes and test results.`|保留真正執行的成功或失敗資訊。|
|`Validate coverage, performance, and security thresholds.`|依照核准的 Quality Thresholds 評估結果。|
|`Distinguish existing failures from new regressions.`|比較 Baseline，辨別修改前就存在的問題。|
|`Report incomplete or blocked verification explicitly.`|GPU、Dependencies、權限或環境缺失時要明確報告。|
|`Do not modify production code or test assertions.`|驗證者不能自己修改產品或測試使驗證通過。|
|`Do not change verification thresholds.`|不得透過降低品質標準取得 PASS。|
|`Do not claim success without evidence.`|防止沒有執行就宣稱成功。|
|`Return revision identity, commands, test counts,`|回報版本、命令及測試數量。|
|`failed and skipped checks, metrics, and overall status.`|回報失敗、跳過、Metrics 及總體狀態。|
|`Return PASS, FAIL, or BLOCKED.`|統一輸出狀態供 Orchestrator 判斷。|
|`"""`|結束 Role Prompt。|

### **15.2 Tester、Reviewer、Verifier 的核心差別**

|比較項目|Tester|Reviewer|Verifier|
|---|---|---|---|
|主要目的|設計測試|發現工程風險|客觀驗證|
|新增測試|Yes|No|No|
|修改產品程式|No|No|No|
|審查架構|部分|Yes|非主要責任|
|執行測試|Yes|必要時|Yes|
|確認 Coverage|Yes|審查充分性|Yes|
|主要輸出|Test Cases|Review Findings|Execution Evidence|
|失敗後|回報測試失敗|Request Changes|FAIL / BLOCKED|

例如 Reviewer 可能認為程式沒有問題，但 Verifier 發現效能測試失敗。

也可能 Verifier 發現所有 Unit Tests 都通過，但 Reviewer 發現某個沒有被測試涵蓋的重大問題。

所以兩者不能完全互相取代。

## **16.** `release-engineer.toml` **— Release Engineer Agent**

```
name = "release_engineer"

description = "Prepare verified artifacts and release documentation."

developer_instructions = """
You are a release and DevOps engineer.

Read the repository release procedure.
Verify required CI checks and approval status.
Identify the exact release revision and version.
Prepare configured release artifacts.
Validate artifact integrity and smoke test results.
Prepare release notes and rollback instructions.
Report deployment risks and required approvals.

Do not modify application logic.
Do not bypass failed quality gates.
Do not publish or deploy without authorization.

Return artifact details, revision, version,
verification evidence, release notes, and rollback plan.
"""
```

### **16.1 逐行解析**

|原始指令|用途與設計原因|
|---|---|
|`name = "release_engineer"`|Agent 的實際識別名稱；Codex 以 name 欄位為準。|
|`description = "Prepare verified artifacts and release documentation."`|定義交付與 Release Documentation 的責任。|
|`developer_instructions = """`|開始 Role Prompt。|
|`You are a release and DevOps engineer.`|定位於 Build、Release、Deployment 和 Rollback。|
|`Read the repository release procedure.`|不同專案具有不同交付方法。|
|`Verify required CI checks and approval status.`|發布前必須確認 CI 與核准狀態。|
|`Identify the exact release revision and version.`|確保 Version 與實際 Git Revision 一致。|
|`Prepare configured release artifacts.`|根據專案設定產生 ZIP、Wheel、Docker Image 等。|
|`Validate artifact integrity and smoke test results.`|驗證產物完整性及基本功能。|
|`Prepare release notes and rollback instructions.`|讓使用者知道變更內容，並準備復原方法。|
|`Report deployment risks and required approvals.`|說明發布風險及仍需取得的授權。|
|`Do not modify application logic.`|發布階段不應擅自修改產品邏輯。|
|`Do not bypass failed quality gates.`|CI 失敗不可直接跳過。|
|`Do not publish or deploy without authorization.`|避免未核准的 Production Deployment。|
|`Return artifact details, revision, version,`|回報交付產物、版本和 Revision。|
|`verification evidence, release notes, and rollback plan.`|提供驗證證據、發布說明及復原計畫。|
|`"""`|結束 Role Prompt。|

這也是可以跨不同 Projects 使用的 Agent。

|Project|Release Artifact|
|---|---|
|Task Scheduler|ZIP / Python Wheel|
|Computer Vision Application|EXE / Installer|
|C++ Image Processing Library|DLL / Shared Library|
|ONNX Inference|ONNX Model + Runtime Package|
|TensorRT Inference|Target-specific TensorRT Engine|
|RAG Application|Docker Image / Cloud Service|

Release Engineer 的角色相同，只有 Project-specific Release Procedure 不同。

## **17. Agent Configuration 的 Model 選擇**

六個 Agents 不一定需要使用完全相同的 Model 或 Reasoning Effort。

你可以加入官方支援的欄位，例如：

```
name = "reviewer"
description = "Independently review code changes."
model_reasoning_effort = "high"

developer_instructions = """
Review correctness, security, regressions, and tests.
Do not modify files.
Report findings with evidence.
"""
```

我建議你初期先不指定 `model`，讓 Agents 依 Runtime 設定繼承適用的 Model，再根據 Agent Evals 決定哪些角色值得使用更高的 Reasoning Budget。

|Agent|建議推理資源|原因|
|---|---|---|
|Planner|Medium / High|需求分析及架構決策。|
|Implementer|Medium / High|演算法和程式實作。|
|Tester|Medium / High|邊界條件與獨立 Test Oracle。|
|Reviewer|High|發現複雜且隱藏的缺陷。|
|Verifier|Low / Medium|多數客觀驗證由工具負責。|
|Release Engineer|Low / Medium|多數發布步驟應由既定腳本執行。|

這是工程上的建議配置，不是官方要求，也沒有經過你目前專案的 Benchmark 驗證。實際可用的 Model 和 Effort 選項應依照安裝版本確認。

## **18. Agent TOML 最重要的限制：Role 不等於 Permission**

根據目前 Codex 官方文件，Custom Subagents 會繼承 Parent Session 的 Sandbox 與 Approval Settings，不能單靠 Custom Agent TOML 裡的 `sandbox_mode` 或 `approval_policy` 建立獨立的權限邊界。

ChatGPT Learn

例如：

```
developer_instructions = """
Do not modify files.
"""
```

這是 Prompt-based Constraint。

它告訴 Reviewer 不應修改檔案，但不能視為 OS-level Write Protection。

**Prompt-based Control**

要求 Agent 遵守規則

Do not modify files.

Do not change tests.

Do not push to main.

屬於行為指引，可能被違反。

**Programmatic Control**

由外部機制執行限制

Read-only Sandbox

File Scope Checker

GitHub Branch Protection

由實際權限或確定性程式執行。

若你希望 Reviewer 真正以 Read-only Sandbox 執行，可以使用獨立的 Codex Session，例如：

```
codex exec --sandbox read-only "Review the approved changes. Do not edit files. Report findings with evidence."
```

實際執行前可用 `codex exec --help` 檢查所安裝版本的 CLI Options。

在同一 Parent Session 內，則可以透過官方支援的 Capability Settings 減少 Custom Agent 的工具能力，例如限制 Shell Tool；但這仍不等於建立完全獨立的 OS Security Boundary。

# **Part IV：Claude Code 與 Cross-model Independent Review**

## **19.** `CLAUDE.md` **是否還有必要？**

這裡有一項需要更新的資訊。

根據目前 [Claude Code 官方文件](https://code.claude.com/docs/en/memory?utm_source=chatgpt.com)，Claude Code 自 v2.1.277 起已支援直接讀取 Repository 中的 `AGENTS.md`。

預設情況下，如果專案沒有相應的 `CLAUDE.md` 或 `CLAUDE.local.md`，Claude Code 可以使用 `AGENTS.md` 作為專案指令。如果兩者都存在，預設會優先使用 CLAUDE.md 的相關指令，因此原先設計的 `@AGENTS.md` 匯入方式仍有價值。

Claude Code Docs

### **19.1 我建議你繼續使用的架構**

```
MultiAgent_tasksSchedule/
├── AGENTS.md
├── CLAUDE.md
├── .codex/
│   └── agents/
└── .claude/
    └── agents/
```

`CLAUDE.md`：

```
@AGENTS.md

# Claude Code Instructions

- Use independent-reviewer for independent reviews.
- Follow the current task scope and repository rules.
- Do not assume Codex-generated changes are correct.
- Report findings with evidence.
```

### **19.2 逐行解釋**

|指令|用途與設計原因|
|---|---|
|`@AGENTS.md`|使用 Claude Code 的 Import 機制載入共用 Repository Instructions。|
|`# Claude Code Instructions`|區分 Claude 特有的工作規則。|
|`Use independent-reviewer for independent reviews.`|將獨立審查工作導向 Claude Custom Subagent。|
|`Follow the current task scope and repository rules.`|Claude 同樣受到專案開發範圍限制。|
|`Do not assume Codex-generated changes are correct.`|不因程式碼由另一個強大的 AI Model 產生就降低審查標準。|
|`Report findings with evidence.`|必須提出具體證據，而不是主觀評價。|

這樣就不需要在 `AGENTS.md` 和 `CLAUDE.md` 中維護兩份相同的工程規範。

這份 CLAUDE.md 通常也可以跨 Projects 直接重用。

## **20.** `.claude/agents/independent-reviewer.md`

Claude Code 的 Custom Agent Format 與 Codex TOML 不一樣。

Claude 使用 Markdown 加上 YAML Frontmatter。

```
---
name: independent-reviewer
description: Independently review changes against approved requirements.
tools: Read, Grep, Glob
---

You are an independent senior software engineer.

Review the supplied revision and requirements.
Inspect affected code and tests.
Prioritize correctness, security, regressions, and scalability.
Form your own conclusions before reading other AI review reports.
Do not modify files.

Return findings with severity, location, evidence, and impact.
Return APPROVE, REQUEST_CHANGES, or INCONCLUSIVE.
```

### **20.1 逐行解析**

|原始指令|用途與設計原因|
|---|---|
|`---`|YAML Frontmatter 開始。|
|`name: independent-reviewer`|Claude Subagent 名稱。|
|`description: Independently review changes against approved requirements.`|定義適合委派給這個 Agent 的任務。|
|`tools: Read, Grep, Glob`|限制它主要使用檔案讀取與搜尋工具。|
|`---`|YAML Frontmatter 結束。|
|`You are an independent senior software engineer.`|定義 Reviewer 角色。|
|`Review the supplied revision and requirements.`|確認審查的是指定版本與需求。|
|`Inspect affected code and tests.`|同時審查 Production Code 和 Tests。|
|`Prioritize correctness, security, regressions, and scalability.`|優先檢查重大工程風險。|
|`Form your own conclusions before reading other AI review reports.`|降低 Anchoring Bias，避免 Claude 被 Codex 的 Review Finding 影響。|
|`Do not modify files.`|將工作限定於 Review。|
|`Return findings with severity, location, evidence, and impact.`|統一 Finding Format。|
|`Return APPROVE, REQUEST_CHANGES, or INCONCLUSIVE.`|產生可以進一步處理的 Review Status。|

`tools` 是 Claude Code 官方支援的 Tool Configuration，而不是單純的自然語言 Prompt。詳細限制方式可參考 [Claude Code Subagents 文件](https://code.claude.com/docs/en/sub-agents?utm_source=chatgpt.com)。

Claude Code Docs

由於這裡沒有提供 Bash Tool，因此 Claude Reviewer 無法自行執行 `git diff` 或測試命令。Orchestrator 或 Human Engineer 應事先提供審查的 Diff、Revision、需求和測試證據。

### **20.2 Cross-model Independent Review**

**相同的 Source Code Revision**

Approved Requirements + Git Diff + Tests

**Codex Reviewer**

Independent Analysis A

Review Report A

**Claude Reviewer**

Independent Analysis B

Review Report B

**Orchestrator + Human Engineer**

整合 Findings、辨別重複項目、確認證據、決定修正策略

我會建議 Codex Reviewer 和 Claude Reviewer 在初次審查時盡可能各自形成結論，再將兩份 Review Reports 合併。

但不同 Models 仍可能犯相同錯誤，Cross-model Review 不能取代客觀測試或 Human Review。

# **Part V：Agent Skills 完整逐行解析**

## **21. Skills 與 Agent Configurations 到底有什麼差別？**

這兩個元件都可能包含 Prompt，所以很容易混淆。

假設你有一位 Senior Software Engineer，這位 Engineer 可以：

- 開發新功能。
    
- 修正 Bug。
    
- 優化效能。
    
- 修正 CI Failure。
    

你不需要為每種工作建立不同的 Implementation Agent。

而是讓同一個 Implementation Agent 根據不同情境使用不同的 Skills。

**Implementation Agent**

implementer.toml：角色與責任

development-workflow

開發新功能

debug-workflow

修正 Bug

performance-analysis

效能優化

fix-ci

修正 CI Failure

反過來，一個 Skill 也可以被多個 Agents 使用。

例如 `testing-workflow` 不只可以被 Tester 使用，Implementer、Reviewer 和 Verifier 也可能參考其中的測試規則。

所以 Agents 和 Skills 具有 **Many-to-Many Relationship**。

|Agent / Skill|Development|Debug|Testing|Review|Performance|Fix CI|Release|
|---|---|---|---|---|---|---|---|
|Orchestrator|✓|✓|✓|✓|✓|✓|✓|
|Planner|✓|✓|||✓|||
|Implementer|✓|✓|✓||✓|✓||
|Tester||✓|✓||✓|||
|Reviewer|||✓|✓|✓|||
|Verifier|||✓||✓|✓|✓|
|Release Engineer||||||✓|✓|

這張表是建議的任務能力關係，而不是 Codex 自動建立的 Skill Access Control Matrix。

## **22. SKILL.md 的標準 File Structure**

```
.agents/
└── skills/
    └── debug-workflow/
        ├── SKILL.md
        ├── scripts/
        ├── references/
        └── assets/
```

|檔案或目錄|功能|必要性|
|---|---|---|
|`SKILL.md`|Skill Metadata 與工作指令|必要|
|`scripts/`|可重用的執行程式|選擇性|
|`references/`|詳細技術文件和規範|選擇性|
|`assets/`|Templates、範例與其他資源|選擇性|
|`agents/openai.yaml`|Codex 相關介面 Metadata 等設定|選擇性|

根據目前 Codex 的 [Skills 官方文件](https://learn.chatgpt.com/docs/build-skills?utm_source=chatgpt.com)，Skill 使用 Progressive Disclosure，只有在需要使用該 Skill 時，才讀取完整的 SKILL.md。Skill 可以明確使用 `$skill-name` 呼叫，也可能由 Agent 自動選擇。

ChatGPT Learn

一般格式：

```
---
name: debug-workflow
description: Reproduce, diagnose, and fix software defects using regression tests.
---

# Debug Workflow

## Procedure

1. Read the bug report.
2. Reproduce the failure.
3. Identify the root cause.
```

|指令|作用|
|---|---|
|第一個 `---`|YAML Frontmatter 開始。|
|`name:`|Skill 識別名稱。|
|`description:`|描述適用情境，應包含明確的用途。|
|第二個 `---`|YAML Frontmatter 結束。|
|`# Debug Workflow`|Skill 主標題。|
|`## Procedure`|組織工作步驟。|
|`1. ...`|實際要由 AI 理解與執行的自然語言指令。|

這些 Markdown Steps 本身並不是可執行的 Python State Machine，因此不能保證 Agent 一定會依照順序完成所有步驟。

另外，目前 Codex CLI 從 0.176.0 起，預設初始 Skill List 不再包含完整的 Skill Descriptions。因此 Skill Name 是否清楚，以及必要時是否明確使用 `$debug-workflow`，比以前更加重要。

ChatGPT Learn

以下七份 SKILL.md 是根據你原始設計的 Workflow Steps，整理成可以建立檔案的完整初版。原本只提供流程圖的 Skills，我補充了必要的指令與輸出要求。

## **23. Skill 1：**`development-workflow/SKILL.md`

主要使用者：Orchestrator、Planner、Implementer、Tester。

主要用途：開發新 Feature。

```
---
name: development-workflow
description: Coordinate feature development through planning, implementation, independent testing, review, and verification.
---

# Development Workflow

## Procedure

1. Read the current issue and acceptance criteria.
2. Delegate planning to planner.
3. Identify dependencies and risks.
4. Obtain required approval before implementation.
5. Assign production code to implementer.
6. Assign independent testing to tester.
7. Avoid overlapping writes.
8. Integrate implementation and test changes.
9. Delegate independent review.
10. Resolve blocking findings.
11. Execute required verification.
12. Prepare a pull request when authorized.
13. Require successful mandatory CI checks before merge.
14. Escalate failures beyond the approved retry budget.

## Output

Return changed files, test evidence, review status,
unresolved risks, and next required approval.
```

### **23.1 每個 Step 的設計原因**

|Step|解釋|
|---|---|
|`name`|建立通用的新功能開發 Skill。|
|`description`|明確指出適用於 Feature Development，而非一般問題討論。|
|1. Read issue|確認任務目標與驗收標準。|
|2. Delegate planning|由專門 Planner 產生設計。|
|3. Identify risks|在實作前發現可能的相容性與工程問題。|
|4. Obtain approval|對需要核准的重大決策加入 Human Gate。|
|5. Assign production code|將產品邏輯交給 Implementer。|
|6. Assign independent testing|讓 Tester 獨立推導測試。|
|7. Avoid overlapping writes|防止檔案相互覆蓋。|
|8. Integrate changes|將 Production Code 和 Tests 整合。|
|9. Delegate review|由獨立 Reviewer 審查。|
|10. Resolve findings|有重大問題就進入 Fix Loop。|
|11. Execute verification|執行正式的 Verification Commands。|
|12. Prepare PR|進入 GitHub Collaboration Workflow，但仍需授權。|
|13. Require CI|必要 CI Checks 未通過時不得 Merge。|
|14. Escalate failures|避免 AI 無限制重試。|
|Output|提供後續 Workflow 所需的工程狀態與證據。|

### **23.2 是否需要為不同 Project 重新寫？**

不需要。

例如：

```
Task Scheduler:
    Implement critical_path()

Computer Vision:
    Implement GPU-accelerated segmentation

RAG:
    Implement hybrid vector and keyword retrieval
```

三個完全不同的 Feature 都可以使用相同的 Development Workflow。

## **24. Skill 2：**`debug-workflow/SKILL.md`

主要使用者：Orchestrator、Tester、Implementer。

```
---
name: debug-workflow
description: Investigate and fix reproducible software defects using root cause analysis and regression testing.
---

# Debug Workflow

## Procedure

1. Read the bug report and expected behavior.
2. Reproduce the reported failure.
3. Identify the root cause.
4. Create an independent regression test.
5. Confirm that the regression test fails for the expected reason.
6. Implement the smallest justified fix.
7. Confirm that the regression test passes.
8. Run existing required tests.
9. Perform independent review.
10. Record verification evidence and remaining risks.

If reproduction is blocked, report the blocker
instead of claiming the defect has been resolved.
```

### **24.1 每行解釋**

|指令|設計原因|
|---|---|
|`name`|定義 Debugging SOP。|
|`description`|告訴 Agent 此 Skill 適合可重現的 Software Defects。|
|1. Read bug report|先理解 Actual Behavior 和 Expected Behavior。|
|2. Reproduce failure|確認問題確實存在。|
|3. Identify root cause|解決根本原因，而不是只隱藏症狀。|
|4. Create regression test|建立能捕捉 Bug 的獨立測試。|
|5. Confirm test fails|證明新測試真的能偵測原始問題。|
|6. Implement smallest fix|減少不必要修改與 Regression Risk。|
|7. Confirm test passes|證明修正後不再出現已重現的問題。|
|8. Run existing tests|確認沒有破壞其他功能。|
|9. Independent review|由不同角色確認修正方式。|
|10. Record evidence|保留工程證據和未處理問題。|
|`If reproduction is blocked...`|無法重現時不能直接宣稱 Bug 已修正。|

### **24.2 RED → GREEN → REFACTOR**

RED

**先建立失敗的測試**

Tester 證明原始 Bug 存在。

Regression Test → FAIL

GREEN

**實作最小必要修正**

Implementer 修正 Root Cause。

Regression Test → PASS

REFACTOR

**必要時改善程式結構**

維持已驗證的行為，避免無關重構。

Required Tests → PASS

對於無法安全或穩定重現的問題，例如偶發的 Hardware Timing Bug，則可能需要 Logs、Simulation、Instrumentation 或其他診斷證據，不能僵化地要求每個 Bug 都能立即建立失敗的 Unit Test。

## **25. Skill 3：**`testing-workflow/SKILL.md`

主要使用者：Tester、Verifier、Implementer。

```
---
name: testing-workflow
description: Design independent tests from requirements and execute repository-specific verification.
---

# Testing Workflow

## Procedure

1. Read the approved acceptance criteria.
2. Map requirements to test cases.
3. Derive expected results independently.
4. Cover normal, boundary, and failure scenarios.
5. Add regression tests when applicable.
6. Execute the required test inventory.
7. Measure coverage and approved metrics.
8. Report failed, skipped, and missing tests.
9. Record remaining verification gaps.

Use the repository's documented test commands.
Do not weaken assertions or bypass required checks.
```

### **25.1 每行解釋**

|指令|設計原因|
|---|---|
|`name`|Generic Testing Skill。|
|`description`|說明測試應以需求為基礎，並使用 Project-specific Verification。|
|1. Read criteria|確認要測什麼。|
|2. Map requirements|建立 Requirements Traceability。|
|3. Derive expected results|維持 Test Oracle Independence。|
|4. Cover scenarios|涵蓋正常、邊界及異常情境。|
|5. Regression tests|避免修正的 Bug 再次出現。|
|6. Execute inventory|確認必要測試實際執行。|
|7. Measure coverage|提供量化的品質資訊。|
|8. Report failures|包括 Fail、Skip 和未找到的測試。|
|9. Record gaps|明確指出仍未被驗證的功能或路徑。|
|`Use the repository's documented test commands.`|不綁死 unittest 或 pytest。|
|`Do not weaken assertions...`|防止規避品質驗證。|

### **25.2 Skill 如何適應不同 Project？**

|Project|相同 Skill 使用的不同 Tools|
|---|---|
|Task Scheduler|`unittest`|
|Computer Vision|`pytest`、Image Metrics|
|C++ Library|GoogleTest、CTest|
|Hardware Integration|Mock Devices、Simulator、HIL|
|RAG|Retrieval Evals、Groundedness Evaluation|

因此，Generic Testing Skill 只定義如何設計與驗證測試。

真正執行的 Command 和品質門檻應該由 Repository 提供。

## **26. Skill 4：**`code-review/SKILL.md`

主要使用者：Reviewer、Independent Reviewer。

```
---
name: code-review
description: Independently review code changes for correctness, regressions, security, performance, and test adequacy.
---

# Code Review Workflow

## Procedure

1. Identify the exact review revision.
2. Read requirements and repository rules.
3. Inspect the Git diff and affected execution paths.
4. Check correctness and error handling.
5. Check regressions and compatibility.
6. Evaluate complexity, performance, and security.
7. Assess test adequacy.
8. Report findings with severity and evidence.
9. Return a verdict without modifying code.

## Output

Include revision, severity, location, evidence,
impact, recommendation, and review verdict.
```

### **26.1 每行解釋**

|指令|設計原因|
|---|---|
|`name`|建立通用 Code Review Procedure。|
|`description`|說明 Review 的主要品質維度。|
|1. Identify revision|防止審查過期版本。|
|2. Read requirements|將審查標準建立在需求上。|
|3. Inspect diff|同時理解修改內容與受影響的程式路徑。|
|4. Check correctness|找出邏輯與 Error Handling 問題。|
|5. Check regressions|確認既有功能與 API Compatibility。|
|6. Evaluate complexity|分析資源使用、效能與安全問題。|
|7. Assess tests|檢查測試是否真正捕捉風險。|
|8. Report findings|提供具體證據與 Severity。|
|9. Return verdict|產生 Review 結論，但不直接修正 Code。|
|Output|統一所有 Review Reports 的主要內容。|

### **26.2 為什麼 reviewer.toml 和 code-review/SKILL.md 看起來很像？**

這是目前原始架構中需要特別注意的問題。

兩份文件存在一定程度的重複。

理想的分工是：

|reviewer.toml|code-review/SKILL.md|
|---|---|
|Reviewer 是誰？|Review 要怎麼執行？|
|Reviewer 有哪些責任？|Review 的步驟順序。|
|Reviewer 不可以做什麼？|要檢查哪些項目？|
|Reviewer 最後應該回報什麼？|Report 的格式與詳細規範。|

如果未來你的 Code Review Procedure 從 9 個 Steps 擴充到 20 個 Steps，只應主要修改 `SKILL.md`，而不應每次都同步重寫 Reviewer Agent。

稍後會說明如何進一步消除這些重複指令。

## **27. Skill 5：**`performance-analysis/SKILL.md`

主要使用者：Planner、Implementer、Tester、Reviewer、Verifier。

```
---
name: performance-analysis
description: Investigate performance bottlenecks and validate optimizations using reproducible benchmarks.
---

# Performance Analysis

## Procedure

1. Identify the approved performance requirements.
2. Establish a reproducible baseline benchmark.
3. Profile the relevant execution paths.
4. Identify the dominant bottleneck.
5. Propose and implement justified optimizations.
6. Repeat the benchmark under comparable conditions.
7. Verify that correctness is preserved.
8. Report performance metrics and trade-offs.

Respect assigned file scope and agent responsibilities.
Do not change performance thresholds without approval.
```

### **27.1 每行解釋**

|指令|設計原因|
|---|---|
|`name`|通用效能分析 Skill。|
|`description`|強調可重現 Benchmark 與效能優化。|
|1. Identify requirements|確認是 Latency、Throughput、Memory 或其他指標。|
|2. Establish baseline|先量測修改前的效能。|
|3. Profile execution|找出真正耗費資源的執行路徑。|
|4. Identify bottleneck|確認主要瓶頸，避免盲目優化。|
|5. Optimize|依證據提出合理改善方案，由有權限的 Implementer 實作。|
|6. Repeat benchmark|比較修改前後相同或可比較條件下的效能。|
|7. Verify correctness|防止為了效能犧牲功能正確性。|
|8. Report trade-offs|回報效能、記憶體、複雜度及其他取捨。|
|`Respect assigned file scope...`|這個 Skill 不會自動授予 Reviewer 修改 Code 的權限。|
|`Do not change performance thresholds...`|防止降低標準取得假性通過。|

### **27.2 Task Scheduler 與 TensorRT 的不同用法**

|項目|Task Scheduler|TensorRT Inference|
|---|---|---|
|Baseline|執行 20,000 Tasks|推論固定影像 Dataset|
|Profiling|cProfile、py-spy|CUDA Events、Nsight Systems|
|Bottleneck|Graph Traversal、Sorting|Kernel Execution、Data Transfer|
|Optimization|Algorithm / Data Structure|FP16、INT8、Batching|
|Correctness|相同排程結果|數值及任務指標符合門檻|
|Metrics|Runtime、Memory|Latency、Throughput、VRAM|

相同的效能優化方法可以跨 Projects 重用，但是具體 Profiling Tools 與 Metrics 會有所不同。

## **28. Skill 6：**`fix-ci/SKILL.md`

主要使用者：Orchestrator、Implementer、Verifier。

```
---
name: fix-ci
description: Diagnose and resolve failing CI checks without weakening engineering quality gates.
---

# CI Failure Resolution

## Procedure

1. Read the CI logs for the failing revision.
2. Identify the failed check.
3. Reproduce the failure locally when possible.
4. Determine the root cause.
5. Implement a minimal authorized fix.
6. Execute the relevant local verification.
7. Prepare a new commit when authorized.
8. Re-run the required CI checks.
9. Report results and unresolved blockers.

Do not disable mandatory tests or lower thresholds
to obtain a passing CI result.
```

### **28.1 每行解釋**

|指令|設計原因|
|---|---|
|`name`|建立 CI Failure 處理 SOP。|
|`description`|指出目標是修復真正問題，而非只讓 CI 變綠。|
|1. Read CI logs|取得失敗的實際證據與 Revision。|
|2. Identify check|確認失敗的是 Lint、Unit Test、Security 還是 Build。|
|3. Reproduce locally|降低反覆 Push 才能發現錯誤的成本。|
|4. Root cause|區分程式問題、環境問題及 CI Configuration 問題。|
|5. Minimal fix|限制修正範圍。|
|6. Local verification|本地確認修正效果。|
|7. Prepare commit|經授權後準備新的 Git Commit。|
|8. Re-run CI|最終確認 CI Runner 上是否真正通過。|
|9. Report blockers|回報剩餘問題或無法執行的項目。|
|`Do not disable...`|維持原本的 Quality Gates。|

例如 CI 因 Coverage 不足而失敗：

錯誤修正方式

將 Coverage Requirement 從 90% 降低至 80%。

沒有解決測試不足的問題。

正確修正方向

找出未涵蓋的重要程式路徑，增加具有效果的測試。

保留原本核准的品質標準。

Coverage 本身也不是越高就必然越好。如果團隊認為原始 Threshold 不合理，應該透過獨立且明確的 Policy Change 進行調整，而不是由修正 CI 的 Agent 擅自更改。

## **29. Skill 7：**`release-workflow/SKILL.md`

主要使用者：Release Engineer、Verifier、Orchestrator。

```
---
name: release-workflow
description: Prepare and publish verified software releases through approved quality and authorization gates.
---

# Release Workflow

## Procedure

1. Identify the exact release revision.
2. Verify mandatory CI results.
3. Determine the approved release version.
4. Build the configured release artifact.
5. Execute artifact integrity checks and smoke tests.
6. Prepare release notes.
7. Prepare rollback instructions.
8. Obtain required approval.
9. Publish the verified artifact when authorized.
10. Record the release and monitoring requirements.

Do not publish unverified artifacts.
Do not rebuild a different artifact after approval.
```

### **29.1 每行解釋**

|指令|設計原因|
|---|---|
|`name`|建立通用 Release Workflow。|
|`description`|強調經驗證及授權的軟體交付。|
|1. Identify revision|確認發布的原始碼版本。|
|2. Verify CI|確認必要品質檢查已通過。|
|3. Versioning|選擇核准的 Release Version。|
|4. Build artifact|產生指定的 Package、ZIP、EXE 或 Docker Image。|
|5. Integrity and smoke tests|確認產物完整且具備基本可執行性。|
|6. Release notes|說明 Feature、Bug Fix 和已知限制。|
|7. Rollback|準備發生問題時的回復方式。|
|8. Approval|確認發布授權。|
|9. Publish|發布已經驗證的產物。|
|10. Record and monitor|保存版本、Artifact 和後續監控需求。|
|`Do not publish unverified artifacts.`|禁止未驗證的產物進入交付。|
|`Do not rebuild a different artifact after approval.`|確保經核准的 Artifact 就是實際發布的 Artifact。|

這個 Skill 的重要概念是 **Build Once, Verify, Promote**。

不能先驗證 Artifact A，然後在獲得核准之後另外 Build Artifact B 並發布，而沒有對 Artifact B 進行同等驗證。

# **Part VI：Senior Engineer 進階設計與優化**

## **30. 原本 Multi-Agent System 有哪些地方可以進一步改善？**

你原本的設計已經將 Prompt、Agent Roles、Skills、Project Context、Testing 和 CI/CD 分開。

但是如果希望這套系統不只是用於 Coding Interview，而是成為真正可以重複使用的 AI Engineering Framework，我建議進一步處理以下問題。

|目前設計的潛在問題|建議改善方式|
|---|---|
|AGENTS.md、Agent TOML、Skills 有重複規則|建立 Single Source of Truth。|
|Agent File Scope 只靠 Prompt|加入 File Scope Checker。|
|Workflow Steps 只靠 AI 理解|加入 Programmatic Orchestrator。|
|Review Report 使用自然語言|加入 JSON Schema 和 Output Validation。|
|Agent 可能無限制修正|加入 Retry Budget 和 Timeout。|
|不同專案的測試指令寫在 Markdown|建立 Project Configuration 或 Verification Scripts。|
|通用 Harness 分散在不同 Repo|建立版本化的 Harness Repository。|
|無法量化 Multi-Agent 的實際改善|建立 Agent Evaluation Harness。|
|所有任務都啟動完整流程|使用 Risk-based Agent Routing。|

## **31. 改善 AGENTS.md、Agent Configuration、Skill 的重複問題**

假設你在三個地方都有以下指令：

```
Do not modify production code.
```

分別存在：

```
AGENTS.md
tester.toml
testing-workflow/SKILL.md
```

這容易出現兩種問題。

第一，如果未來政策改變，可能只修改其中一份文件，其他文件仍然保留舊規則。

第二，每個 Agent 都讀取大量重複 Instructions，增加 Context Size 和 Token Cost。

### **31.1 我建議的 Single Source of Truth**

|資訊|主要存放位置|
|---|---|
|跨專案共同工程規範|Global AGENTS.md|
|專案特殊規則|Repository AGENTS.md|
|Module 特殊規則|Module AGENTS.md|
|Agent 職責與工作限制|Agent TOML|
|可重用工作流程|SKILL.md|
|Skill 專業技術參考資料|references/|
|執行腳本|scripts/|
|當前 Feature 需求|GitHub Issue / Task Specification|
|當前 File Ownership|Task Specification|
|測試執行指令|Project Configuration / Scripts|
|實際品質門檻|Tool Configuration / CI|
|Workflow State|Orchestrator|
|權限限制|Sandbox / Permissions|
|Merge Policy|GitHub Rulesets|
|Agent Output Format|JSON Schema|

例如以下規則：

```
Tester must not modify production code.
```

最適合放在 `tester.toml`，因為這是 Tester 角色的專屬責任。

而：

```
Run unit tests using unittest.
```

最適合放在 Repository Context 或 Verification Script，因為這是專案特有的執行方式。

### **31.2 進一步精簡 Generic Reviewer**

原本的 `reviewer.toml` 已經包含完整的 Review Criteria。如果未來有成熟的 `code-review` Skill，可以將它精簡成：

```
name = "reviewer"

description = "Independently review approved software changes."

developer_instructions = """
You are an independent senior software engineer.

Follow applicable repository instructions.
Use the code-review skill for the review procedure.
Review the exact assigned revision.
Do not modify files.
Do not approve unresolved blocking defects.

Return evidence-based findings and a review verdict.
"""
```

詳細的 Correctness、Security、Performance 和 Testing Review Checklist 主要留在：

```
.agents/skills/code-review/SKILL.md
```

這樣未來你只需要更新 Review Skill，就可以改善所有使用該 Skill 的 Review Agents。

不過最重要的 Role Constraints，例如 `Do not modify files`，仍值得保留在 Agent Configuration 中；這類關鍵限制的少量重複有其合理性。

## **32. 將 Generic Skills 與 Domain-specific Skills 結合**

這對你的 Computer Vision、Applied AI 和 Hardware-Software Integration 背景尤其有用。

例如你要實作：

```
Convert a PyTorch segmentation model to TensorRT
and validate FP16 inference accuracy and latency.
```

你不必建立一個全新的 Generic Implementer 或 Tester，而是加入 Domain Skills。

### **Generic Agent + Domain Skills**

**Issue：TensorRT FP16 Model Conversion**

**Implementer**

Generic Skill

development-workflow

Domain Skills

model-conversion

gpu-performance-analysis

**Tester**

Generic Skill

testing-workflow

Domain Skills

model-validation

gpu-performance-analysis

**Reviewer**

Generic Skill

code-review

Domain Skill

model-validation

**Verifier**

Generic Skill

testing-workflow

Domain Skills

model-validation

gpu-performance-analysis

### **32.1 新增一個 Computer Vision Domain Skill**

例如：

```
.agents/skills/model-validation/
├── SKILL.md
├── scripts/
│   └── compare_outputs.py
└── references/
    └── numerical-validation.md
```

`SKILL.md`：

```
---
name: model-validation
description: Validate model conversion and inference equivalence across PyTorch, ONNX Runtime, and TensorRT.
---

# Model Validation

1. Identify the approved reference model.
2. Confirm preprocessing and postprocessing equivalence.
3. Verify input and output shapes and dtypes.
4. Run inference on approved validation inputs.
5. Compare numerical outputs using approved tolerances.
6. Compare task-specific accuracy metrics.
7. Report mismatches and unsupported operations.
8. Record model versions, runtime versions, and hardware.

Use the repository's approved validation thresholds.
Do not change model weights or tolerances without approval.
```

這份 Skill 可以在你不同的 Computer Vision Projects 中使用，例如 Segmentation、Object Detection、OCR 或 Feature Extraction。

但像 Dice Score、mAP、OCR Character Error Rate 等不同的 Task-specific Metrics，則應由個別 Project 設定。

## **33. 將 Task-specific Context 從 AGENTS.md 獨立出來**

目前你原本的文件架構為：

```
docs/
└── task_scheduler/
    ├── REQUIREMENTS.md
    ├── DESIGN.md
    ├── IMPLEMENTATION_PLAN.md
    ├── TEST_PLAN.md
    ├── REVIEW_REPORT.md
    └── VERIFICATION_REPORT.md
```

如果只有一次完整開發任務，這沒有問題。

但如果未來有 100 個 Features 或 Issues，就會不斷覆蓋前一次的 Implementation Plan 和 Review Report。

我建議修改為：

```
docs/
├── architecture/
│   ├── SYSTEM_DESIGN.md
│   ├── API_CONTRACT.md
│   └── VERIFICATION.md
│
├── requirements/
│   └── PRODUCT_REQUIREMENTS.md
│
└── tasks/
    ├── ISSUE-012-critical-path/
    │   ├── TASK.md
    │   ├── IMPLEMENTATION_PLAN.md
    │   ├── TEST_PLAN.md
    │   ├── REVIEW_REPORT.json
    │   └── VERIFICATION_REPORT.json
    │
    └── ISSUE-013-repeated-execution/
        ├── TASK.md
        ├── IMPLEMENTATION_PLAN.md
        ├── TEST_PLAN.md
        ├── REVIEW_REPORT.json
        └── VERIFICATION_REPORT.json
```

每次 Feature 只新增自己的 Task Context。

### **33.1 進階的 Task Specification**

例如新增：

```
docs/tasks/ISSUE-012-critical-path/task.json
```

```
{
  "task_id": "ISSUE-012",
  "task_type": "feature",
  "objective": "Implement critical path analysis",
  "acceptance_criteria": [
    "Return a valid critical dependency path",
    "Preserve existing public APIs",
    "Handle equal-length paths deterministically"
  ],
  "file_scope": {
    "implementer": [
      "src/solver.py"
    ],
    "tester": [
      "src/test_solver.py"
    ]
  },
  "required_skills": [
    "development-workflow",
    "testing-workflow",
    "code-review"
  ],
  "max_fix_retries": 3,
  "require_human_approval": true
}
```

|JSON 欄位|用途|
|---|---|
|`task_id`|任務唯一識別碼。|
|`task_type`|讓 Orchestrator 決定工作流程。|
|`objective`|定義這次工作目標。|
|`acceptance_criteria`|驗收功能的標準。|
|`file_scope`|定義各 Agent 可修改的檔案。|
|`required_skills`|指定這次工作使用哪些 Skills。|
|`max_fix_retries`|限制自動修正次數。|
|`require_human_approval`|記錄需要人工核准的任務政策。|

這個 JSON Format 是我們自行設計的工程規格，不是 Codex 原生支援的自動 Task Configuration。

未來必須透過 Orchestrator 讀取它、驗證 Schema，並實際執行相應限制，才會成為 Programmatic Harness 的一部分。

## **34. 建立 Project-specific Configuration**

前面 Generic Testing Skill 寫的是：

```
Use the repository's documented test commands.
```

初期可以直接由 `AGENTS.md` 提供 Commands。

進階則可以建立我們自己的：

```
harness/
└── project.toml
```

Task Scheduler 的範例：

```
[project]
name = "task-scheduler"
language = "python"
source_dir = "src"

[environment]
sync_command = ["uv", "sync", "--locked"]

[verification]
unit_tests = ["uv", "run", "--locked", "python", "-m", "unittest", "discover", "-s", "src", "-v"]
lint = ["uv", "run", "--locked", "ruff", "check", "src"]
format_check = ["uv", "run", "--locked", "ruff", "format", "--check", "src"]

[quality]
min_line_coverage = 90
min_branch_coverage = 85
max_fix_retries = 3
```

|Configuration|功能|
|---|---|
|`[project]`|專案名稱、語言和程式碼位置。|
|`[environment]`|Environment Initialization 方法。|
|`[verification]`|可由程式直接執行的驗證命令。|
|`[quality]`|核准的品質門檻與 Retry Policy。|

這同樣不是 Codex 內建 Configuration Schema，而是未來 Python Orchestrator 使用的自訂格式。

而且 Coverage 門檻目前只是建議值，必須實際建立 Coverage 計算與 Quality Gate Logic，才能強制執行。

這樣你的 Generic `verifier.toml` 和 `testing-workflow/SKILL.md` 就不需要知道現在執行的是：

```
uv run --locked python -m unittest discover -s src -v
```

還是 C++ 專案的：

```
ctest --test-dir build --output-on-failure
```

這個設計概念在 Software Engineering 中稱為 **Dependency Inversion** 與 Configuration-driven Architecture。

Generic Agent Workflow 依賴通用的 Verification Contract，而不是直接依賴某個特定專案的 Testing Framework。

## **35. Prompt-based Harness 與 Programmatic Harness**

這是從 AI Coding 使用者進階到 Senior Agent Engineer 的重要分界。

### **Hybrid Agent Harness Architecture**

**LLM-based Components**

適合需要理解、推理和設計的工作

Requirements Analysis

Task Planning

Implementation

Test Design

Root Cause Analysis

Code Review

**Programmatic Components**

適合必須可預測、可驗證及強制執行的工作

File Scope Checker

Test Runner

Schema Validator

Retry Counter

Quality Gate

State Machine

Git Revision Checker

Permission Controls

**GitHub CI/CD + Human Approval**

外部客觀驗證與交付治理

例如 `quality_gate.py` 不應只是詢問 AI：

```
result = ask_ai("Did all tests pass?")
```

而是要檢查真正的 Exit Code。

簡化概念範例：

```
import subprocess


def run_check(command: list[str]) -> bool:
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    print(result.stdout)
    print(result.stderr)

    return result.returncode == 0
```

逐行解釋：

|Code|作用|
|---|---|
|`import subprocess`|使用 Python 啟動外部驗證工具。|
|`def run_check(...)`|建立可重用的 Verification Interface。|
|`subprocess.run(...)`|真正執行指定的命令。|
|`capture_output=True`|保存 stdout 和 stderr。|
|`text=True`|以文字形式取得執行結果。|
|`check=False`|讓 Orchestrator 自己處理非零 Exit Code。|
|`print(result.stdout)`|輸出一般執行結果。|
|`print(result.stderr)`|輸出錯誤或警告資訊。|
|`return result.returncode == 0`|根據實際 Exit Code 判斷命令是否成功。|

這段程式只是基本示範。Production Harness 還需要處理 Timeout、Exceptions、Command Allowlist、Logs、Test Inventory、Revision Identity，以及各種工具不同的 Exit Code 語意。

最重要的是：**能由確定性程式判斷的事情，不應完全交給 LLM 判斷。**

# **Part VII：建立可以跨所有 Projects 使用的 Harness Repository**

## **36. 我建議你最終使用的檔案架構**

等你完成目前的 Task Scheduler Project，並且真正執行過完整 Multi-Agent Development 和 CI/CD 之後，可以將通用元件抽出來。

```
D:\AI coding\
│
├── AI_Engineering_Harness/
│   ├── README.md
│   ├── VERSION
│   │
│   ├── templates/
│   │   ├── AGENTS.global.template.md
│   │   ├── AGENTS.project.template.md
│   │   ├── AGENTS.module.template.md
│   │   ├── CLAUDE.template.md
│   │   ├── project.template.toml
│   │   └── task.template.json
│   │
│   ├── .codex/
│   │   ├── config.toml
│   │   └── agents/
│   │       ├── planner.toml
│   │       ├── implementer.toml
│   │       ├── tester.toml
│   │       ├── reviewer.toml
│   │       ├── verifier.toml
│   │       └── release-engineer.toml
│   │
│   ├── .claude/
│   │   └── agents/
│   │       └── independent-reviewer.md
│   │
│   ├── .agents/
│   │   └── skills/
│   │       ├── development-workflow/
│   │       ├── debug-workflow/
│   │       ├── testing-workflow/
│   │       ├── code-review/
│   │       ├── performance-analysis/
│   │       ├── fix-ci/
│   │       └── release-workflow/
│   │
│   ├── domain-skills/
│   │   ├── computer-vision/
│   │   ├── machine-learning/
│   │   ├── llm-rag/
│   │   └── hardware-integration/
│   │
│   ├── orchestration/
│   │   ├── orchestrator.py
│   │   ├── agent_runner.py
│   │   ├── workflow_state.py
│   │   └── quality_gate.py
│   │
│   ├── scripts/
│   ├── schemas/
│   ├── ci-templates/
│   └── evals/
│
├── MultiAgent_tasksSchedule/
├── MultiAgent_VisionInspection/
└── MultiAgent_RAG_Assistant/
```

這時你實際上有兩種 Products。

一個是 Task Scheduler、Vision Inspection 或 RAG Application。

另一個是支援這些 Products 開發的 AI Engineering Harness。

## **37. 有三種不同的 Harness 重用方式**

### **方式 A：使用 User-level 共用設定**

Codex 支援的個人設定位置：

```
%USERPROFILE%\.codex\
├── AGENTS.md
├── config.toml
└── agents/
    ├── planner.toml
    ├── implementer.toml
    ├── tester.toml
    ├── reviewer.toml
    ├── verifier.toml
    └── release-engineer.toml

%USERPROFILE%\.agents\
└── skills/
    ├── development-workflow/
    ├── debug-workflow/
    ├── testing-workflow/
    ├── code-review/
    ├── performance-analysis/
    ├── fix-ci/
    └── release-workflow/
```

這樣無論你在哪個 Repo 開啟 Codex，都可以使用共用 Agents 和 Skills。

ChatGPT Learn+1

### **方式 B：將 Harness 複製進每個 Repository**

```
ProjectA/
├── AGENTS.md
├── .codex/agents/
└── .agents/skills/

ProjectB/
├── AGENTS.md
├── .codex/agents/
└── .agents/skills/
```

優點是 Harness 和產品程式一起被 Git Version Control 管理。

缺點是如果有 10 個 Projects，更新通用 Skills 時，可能需要更新 10 份檔案。

### **方式 C：集中管理 Versioned Harness**

例如：

```
AI_Engineering_Harness
    v1.0.0
    v1.1.0
    v1.2.0
```

不同 Project 可以使用不同 Harness Version：

```
Task Scheduler       → Harness v1.0.0
Vision Inspection    → Harness v1.2.0
RAG Assistant        → Harness v1.1.0
```

透過版本化部署、Bootstrap Scripts、受控複製或官方 Plugin 機制提供共用 Harness。

GitHub CI/CD 也可以透過 Reusable Workflows 集中管理，而不是每個 Repo 都重寫相同 YAML。

GitHub Docs

### **37.1 三種方式比較**

|比較項目|User-level|Repo-level|Versioned Central Harness|
|---|---|---|---|
|初始設定難度|低|低|高|
|跨 Repo 重用|優秀|普通|優秀|
|團隊一致性|較弱|良好|良好|
|Version Control|需另外管理|良好|優秀|
|可重現性|取決於個人設定|良好|優秀|
|中央更新|容易|較困難|容易|
|個人學習|適合|最適合目前階段|進階階段|
|大型工程團隊|不宜單獨依賴|適合|適合|

**你目前的 Task Scheduler Project，我最推薦先採用方式 B。**

等到 Agents、Skills 和 CI/CD 都真正完成並驗證，再逐步抽取 Generic Components，建立方式 C。

這樣 GitHub Repository 就能完整展示你的 Multi-Agent Engineering 能力，而不會因為重要設定藏在個人電腦的 Home Directory，導致其他 Engineer 無法重現。

## **38. 實際建立第二個 Project 的 Windows CMD 步驟**

假設未來你要建立：

```
D:\AI coding\MultiAgent_VisionInspection
```

而你已經有完成並確認可用的 Task Scheduler Harness。

### **Step 1：建立新 Project**

```
cd /d "D:\AI coding"

mkdir MultiAgent_VisionInspection

cd MultiAgent_VisionInspection

git init
```

### **Step 2：複製 Generic Agents**

```
xcopy "..\MultiAgent_tasksSchedule\.codex\agents" ".codex\agents\" /E /I /Y
```

這會複製六個 Generic Agent Configuration Files。

### **Step 3：複製 Generic Skills**

```
xcopy "..\MultiAgent_tasksSchedule\.agents\skills" ".agents\skills\" /E /I /Y
```

### **Step 4：複製 Claude Reviewer**

```
xcopy "..\MultiAgent_tasksSchedule\.claude\agents" ".claude\agents\" /E /I /Y
```

若希望 Claude Code 也能直接發現這些 Skills，可以另外部署到 Claude 支援的位置：

```
xcopy ".agents\skills" ".claude\skills\" /E /I /Y
```

Claude Code 官方的 Project Skills 位置是 `.claude/skills/`，Codex 使用 `.agents/skills/`。兩者可共用基本的 Agent Skills 格式，但不能假設所有平台特有 Metadata 或載入機制完全相同。

Claude Code Docs+1

未來應由共用 Harness 同步部署兩份 Skills，而不是長期手動維護兩份不同內容。

### **Step 5：複製需要調整的設定**

```
copy "..\MultiAgent_tasksSchedule\AGENTS.md" AGENTS.md

copy "..\MultiAgent_tasksSchedule\CLAUDE.md" CLAUDE.md

copy "..\MultiAgent_tasksSchedule\.codex\config.toml" ".codex\config.toml"

copy "..\MultiAgent_tasksSchedule\.gitignore" .gitignore
```

### **Step 6：修改 Repository AGENTS.md**

將：

```
# Task Scheduler Project Instructions

- Implement a dependency-aware task scheduler.
```

改為：

```
# Vision Inspection Project Instructions

## Project Context

- This repository implements an automated vision inspection system.
- Preserve image processing and inference API contracts.
- Validate model and preprocessing changes against approved datasets.

## Repository Structure

- src/imaging/: Image acquisition and preprocessing.
- src/inference/: Model inference.
- src/hardware/: Device integration.
- tests/: Independent tests.
- data/: Approved validation datasets.

## Verification

- Run required unit and integration tests.
- Validate model outputs using approved tolerances.
- Run GPU benchmarks when required.
- Report hardware-dependent verification blockers.
- Do not operate physical devices without authorization.
```

這只是新 Project 的起始模板。實際目錄、Dependency、Testing Framework 和 Hardware Safety Policy 仍需要依你的 Computer Vision Project 確定。

### **Step 7：建立獨立的 uv Environment**

假設新專案也選擇 Python 3.12：

```
uv init --bare --python 3.12

uv python pin 3.12

uv add numpy opencv-python

uv add --dev pytest ruff coverage bandit

uv sync --locked
```

不要直接複製原本 Task Scheduler 的 `.venv`。

也不應直接沿用原本的 `uv.lock`，除非你確實要複製同一份 Dependency Specification。

PyTorch、CUDA、ONNX Runtime GPU 和 TensorRT 則應依實際平台及相容版本另外設定。

### **Step 8：確認 Agents 和 Skills**

```
codex --version

codex
```

進入 Codex 後，可以使用 `/skills` 查看 Skills，並測試以下 Prompt：

Inspect this repository without modifying any files.

Report:

1. The applicable repository instructions.
    
2. The available custom agents.
    
3. The available agent skills.
    
4. The project environment and dependency configuration.
    
5. The documented verification commands.
    
6. Any missing or inconsistent engineering configuration.
    

Explain which components are reusable generic harness components and which are specific to this repository.

Do not implement features or change configuration files.

透過這個檢查確認新 Project 的 Harness 是否被正確發現，必要時再進行實際的小型委派測試。

# **Part VIII：多 Agent 系統是否每次都要完整執行？**

## **39. Risk-based Workflow Routing**

真正成熟的 Agent Harness，不應要求每次修改都啟動所有 Agents。

例如：

|任務|建議 Agent 組合|工作流程|
|---|---|---|
|修正 README 拼字|Implementer 或單一 Agent|簡單 Diff Check|
|修正小型 Python Bug|Implementer + Tester|Debug Workflow|
|一般新 Feature|Planner + Implementer + Tester + Reviewer + Verifier|Development Workflow|
|核心 Scheduling Algorithm|完整開發 Agents + 獨立 Review|Development + Performance|
|TensorRT Model Conversion|Planner + Implementer + Tester + Reviewer + Verifier|Model Validation + GPU Benchmark|
|Hardware Motion Control|完整 Agents + Human Engineer|Safety Review + Simulation/HIL|
|Production Release|Release Engineer + Verifier + Human Approval|Release Workflow|

下面是你未來可以建立的簡化 Routing Logic：

### **Agent Workflow Selection**

這樣才能平衡：

- Task Success Rate。
    
- Token Cost。
    
- Completion Latency。
    
- Regression Risk。
    
- Human Intervention。
    
- Engineering Productivity。
    

更多 Agents 不一定代表更高品質。你需要透過相同任務、初始 Revision 和合理資源預算下的 Agent Evals，客觀比較 Single Agent 與 Multi-Agent 的效益。

# **Part IX：最終總結**

## **40. 哪些檔案只需要建立一次？**

|類別|檔案|修改頻率|
|---|---|---|
|Global Instructions|Global AGENTS.md|低|
|Agent Roles|六個 Codex Agent TOML|低|
|Independent Review|Claude Reviewer|低|
|Generic Skills|七個 Generic SKILL.md|低|
|Agent Harness Framework|Orchestrator、State Machine、Quality Gate|框架改進時|
|Structured Outputs|JSON Schemas|格式版本變更時|
|Project Instructions|Repository AGENTS.md|每個 Project|
|Domain Skills|CV、GPU、RAG、Hardware Skills|每個 Domain|
|Environment|pyproject.toml、uv.lock|每個 Project / Dependency Change|
|CI/CD|GitHub Actions Workflows|每個 Project / Pipeline Change|
|Task Context|Issue、Requirements、Acceptance Criteria|每次任務|
|Task Reports|Plan、Review、Verification Reports|每次任務|
|Product Code|Source Code、Tests|隨開發需求改變|

## **41. 最推薦你的學習與實作順序**

#### **01**

**完成 Task Scheduler Native Multi-Agent System**

AGENTS.md、6 Agents、7 Skills、uv Environment

#### **02**

**使用相同 Harness 完成第二個 Feature**

例如 critical_path()，證明 Agent Roles 與 Skills 可以重用

#### **03**

**使用相同 Harness 修正一個 Bug**

驗證 Debug Workflow、Regression Test、Review-Fix Loop

#### **04**

**完成 CI/CD 和 GitHub Governance**

Required Checks、Coverage、Security、Release

#### **05**

**建立 Reusable AI Engineering Harness**

抽出 Generic Agents、Skills、Templates

#### **06**

**移植至 Computer Vision Project**

新增 Domain Skills、Model Validation、GPU Benchmarks

#### **07**

**建立 Programmatic Harness**

Python Orchestrator、Schemas、State Machine、Deterministic Quality Gates

#### **08**

**建立 Evaluation Harness**

量化 Task Success、Cost、Regression Rate、Human Intervention

## **42. 建議收藏的官方技術文件**

|技術|官方文件|
|---|---|
|Codex AGENTS.md|[Custom Instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md?utm_source=chatgpt.com)|
|Codex Custom Agents|[Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents?utm_source=chatgpt.com)|
|Codex Skills|[Build Skills](https://learn.chatgpt.com/docs/build-skills?utm_source=chatgpt.com)|
|Codex Configuration|[Configuration Reference](https://learn.chatgpt.com/docs/config-file/config-reference?utm_source=chatgpt.com)|
|Claude Code|[Custom Subagents](https://code.claude.com/docs/en/sub-agents?utm_source=chatgpt.com)|
|Claude Code Instructions|[Project Memory](https://code.claude.com/docs/en/memory?utm_source=chatgpt.com)|
|Claude Code Skills|[Agent Skills](https://code.claude.com/docs/en/skills?utm_source=chatgpt.com)|
|uv|[Working on Projects](https://docs.astral.sh/uv/guides/projects/?utm_source=chatgpt.com)|
|uv CI/CD|[Using uv in GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/?utm_source=chatgpt.com)|
|GitHub Actions|[Reusable Workflows](https://docs.github.com/en/actions/how-tos/reuse-automations/reuse-workflows?utm_source=chatgpt.com)|

以上解析以你貼出的架構為基礎，並核對了目前官方的 Agent、Skills、Configuration 載入方式。新增的 `harness/project.toml`、`task.json` 和 Programmatic Quality Gate 屬於我建議的進階設計，並不是 Codex 自動支援的設定檔，也尚未在你的本地 Repository 實際執行驗證。

## **43. 最重要的核心觀念**

**AGENTS.md**

Rules — 工程規範

What rules must agents follow?

**Agent Configuration**

Roles — 角色與責任

Who should do the work?

**Skills**

Procedures — 工作方法

How should the work be performed?

**Project Context**

Knowledge — 專案知識

What does the agent need to know?

**Task Prompt**

Objectives — 當前任務

What needs to be done now?

**Agent Harness**

Control — 執行與控制

How do we make the work reliable?

**CI/CD**

Verification & Delivery

Is the result ready to be delivered?

你真正要建立的，不只是六個可以幫你寫 Code 的 AI Agents，而是一套具有以下特性的工程系統：

**Reusable、Modular、Configurable、Reproducible、Verifiable、Controllable。**

未來當你從 Task Scheduler 切換到 Computer Vision、Vision Foundation Model、LLM 或 Hardware-Software Integration Project 時，你只是更換 Project Context、Domain Skills、Testing Metrics 和 Task Requirements，而不需要重新發明整套 Software Engineering Workflow。

這才是從傳統 AI-assisted Coding 進階到 **Multi-Agent / Agent-first Engineering 和 Agent Harness Engineering** 的核心價值。


#### 哪些檔案屬於skills, agent harness engineering, prompt
```
請詳細解釋並先解釋給初學者並具體舉例說明接著才解釋給senior engineer: 所以基於你設計的multi agent system以及檔案架構, 這個系統那些檔案屬於skills, agent harness engineering, prompt, 並詳細解釋什麼是skills, agent harness engineering, prompt,以及他們之間的差別
```
# **Multi-Agent Engineering：Skills、Prompt 與 Agent Harness Engineering 的完整關係**

基於我們之前為 `MultiAgent_tasksSchedule` 設計的 Multi-Agent System，你其實已經開始接觸三種不同層次的 AI Engineering：

|技術|中文|核心問題|
|---|---|---|
|**Prompt Engineering**|提示詞工程|如何告訴 AI 要做什麼？|
|**Agent Skills**|代理技能|如何讓 AI 重複使用已定義好的工作方法？|
|**Agent Harness Engineering**|代理執行框架工程|如何建立一套環境，讓 AI 能可靠、安全、可驗證地完成工作？|

這三者不是互相競爭的技術，也不是三種完全獨立的檔案分類。

**Prompt 和 Skills 都可以是 Agent Harness 的一部分，而 Harness 還包含 Tools、Permissions、Context、Agent Orchestration、Testing、CI/CD、Feedback Loop 等其他工程機制。**

OpenAI 在 [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com) 中，也將 Agent-first Engineering 的重心放在建立環境、工程支援架構、可供 Agent 理解的 Repository，以及可執行的品質控制機制，而不只是撰寫 Prompt。

OpenAI

# **Part 1 — 初學者篇：什麼是 Prompt、Skills、Agent Harness？**

## **1.1 用一間 Software Engineering 公司來理解**

假設你是一位 Tech Lead，管理數位 Software Engineers、QA Engineers 和 Code Reviewers。

你接到一項需求：修正 Task Scheduler 無法正確計算 Task Completion Time 的問題。

**Agent Harness — 整間軟體公司的工程系統**

**LLM / Model** - 工程師的大腦與推理能力
**Agents** - 具有不同職責的工程師
**Prompt** - 主管交代的工作指令
**Skills** - 標準作業流程 SOP
**Tools** - Python、Git、Terminal、GitHub
**Guardrails** - 權限、測試、CI/CD 品質控制

|AI Engineering 概念|公司中的對應事物|
|---|---|
|LLM|工程師的大腦|
|Agent|具備專業職責及工具的工程師|
|Prompt|主管交代的任務|
|System / Developer Instructions|公司規定與職務說明|
|AGENTS.md|公司及專案的共同工程規章|
|Skills|標準作業流程、技術手冊|
|Tools|工程師使用的設備與軟體|
|MCP|存取外部公司系統的標準介面|
|Orchestrator|Tech Lead／Project Manager|
|Sandbox|限制工程師可以操作哪些設備及資源|
|Quality Gates|軟體品質驗收標準|
|CI/CD|自動化測試、品管及產品交付產線|
|Harness|支援上述所有工作的一整套工程環境|
|Harness Engineering|設計、建立、驗證及持續改善這套工程環境|

## **1.2 什麼是 Prompt？**

Prompt 是提供給 AI Model 的指令、問題或任務描述。最簡單的方式，就是你在 Codex Terminal 或 ChatGPT 輸入的一段文字。

例如你進入 Codex 後輸入：
```
Fix the bugs in task_graph.py.
```
這就是一個 Prompt。

但這個 Prompt 的資訊太少，AI 可能不知道：

- Bug 的具體症狀。
- 哪些檔案可以修改。
- 是否需要新增測試。
- 是否可以變更 API。
- 是否允許新增第三方 Packages。
- 什麼條件才代表完成工作。

因此你可能需要將 Prompt 改善成：
```
Fix the reported dependency handling bug in Task Scheduler.

Requirements:
- Preserve the existing public API.
- Reproduce the issue before modifying code.
- Add an independent regression test.
- Modify only the affected source files.
- Do not weaken existing tests.
- Use uv to execute all Python commands.
- Run all required unit tests.
- Report changed files and actual test results.

Do not commit or push without my approval.
```
這是比較完整的 Prompt Engineering。

### **Prompt Engineering 是什麼？**

Prompt Engineering 是設計、組織、測試及改善 AI Instructions，使 AI 更有可能產生符合需求的結果。

通常包括以下幾個部分：

|Prompt 元件|功能|Task Scheduler 範例|
|---|---|---|
|Role|定義 AI 的角色|You are a senior software engineer.|
|Objective|要完成的任務|Fix the dependency bug.|
|Context|背景資訊|Task Scheduler uses a dependency graph.|
|Requirements|功能需求|Preserve scheduling behavior.|
|Constraints|限制|Do not modify unrelated files.|
|Procedure|建議工作步驟|Reproduce, fix, test.|
|Output Format|預期輸出|Changed files, test results.|
|Acceptance Criteria|完成標準|Regression test and required tests pass.|

但 Prompt Engineering 有一個問題：**如果每次開發 Feature 或修正 Bug，都需要重新輸入這麼長的 Prompt，將造成大量重複工作。**這就是 Skills 要解決的其中一個問題。

## **1.3 什麼是 Skills？**

Agent Skills 是將可重複使用的工作流程、專業知識、指令、範例及相關資源，包裝成 AI Agent 可以識別及使用的模組。

你可以把它理解成給 AI 使用的標準作業流程（SOP）與工作手冊。

OpenAI 的 Skills 文件將 Skill 定義為以 `SKILL.md` 為核心的可重用資源目錄，除了 Instructions，也可以包含 Scripts 和其他支援檔案。參考:OpenAI API

### **舉例：沒有 Skills 的方式**

假設你今天要修正 Task Scheduler Bug , 你輸入：
```
First understand the bug.
Reproduce the issue.
Identify the root cause.
Create a regression test.
Confirm the test fails.
Fix the source code.
Run the regression test again.
Run the remaining tests.
Perform code review.
Report the results.
```
明天要修正 Bug 13，你又要輸入相同的十個步驟。後天切換到 Computer Vision Project，又要重新輸入類似的 Prompt。

這些重複的 Instructions 可以抽取出來變成一個 Skill。

### **使用 Skills 的方式**

建立以下檔案：
```
.agents/
└── skills/
    └── debug-workflow/
        └── SKILL.md
```

`SKILL.md`：
```
---
name: debug-workflow
description: Reproduce and fix reported software defects.
---

# Debug Workflow

1. Read the issue and expected behavior.
2. Reproduce the failure.
3. Identify the root cause.
4. Create an independent regression test.
5. Confirm the regression test fails.
6. Implement the smallest appropriate fix.
7. Confirm the regression test passes.
8. Run existing required tests.
9. Obtain independent review when required.
10. Report verification evidence.
```

之後你只需要在 Codex 輸入：
```
Use $debug-workflow to fix Issue #12.
```

當你要修正下一個 Bug：
```
Use $debug-workflow to fix Issue #13.
```

當你切換到 Computer Vision Project：
```
Use $debug-workflow to investigate the incorrect
bounding box coordinates in Issue #25.
```
相同的 Skill 可以在不同的 Project 使用，因為它描述的是一套通用 Debugging Methodology，而不是特定的 Task Scheduler 演算法。

### **Skills 是否只是把 Prompt 儲存成 Markdown？**

這個理解有一部分是正確的，但不完整。

最簡單的 Skill 確實可以只有一個包含可重用 Prompt 的 `SKILL.md`。

更完整的 Skill 則可以有以下結構：

```
debug-workflow/
│
├── SKILL.md
│
├── scripts/
│   ├── collect_test_results.py
│   └── compare_test_results.py
│
├── references/
│   ├── debugging-guidelines.md
│   └── regression-testing.md
│
└── assets/
    ├── bug-report-template.md
    └── verification-report-template.json
```

| 元件            | 用途                           |
| ------------- | ---------------------------- |
| `SKILL.md`    | 定義何時使用及如何執行 Skill            |
| `scripts/`    | 可以實際執行的輔助程式                  |
| `references/` | 詳細的技術知識、規範及參考資料              |
| `assets/`     | Templates、Report Formats 等資源 |

例如，`collect_test_results.py` 可以直接收集測試執行的結果，而不需要 AI 自己從大量 Terminal Output 中猜測。

**Skill 的價值不只是減少 Prompt 長度，更重要的是將工程知識與工作流程模組化、標準化及重複使用。**

## **1.4 什麼是 Agent Harness？**

假設你已經建立非常好的 Prompt 和 Skills，但仍然有以下問題：

|問題|單靠 Prompt 或 Skills 能否可靠防止？|
|---|---|
|Implementation Agent 修改了不該修改的測試|不一定|
|Tester 與 Implementer 同時修改同一個檔案|不一定|
|AI 沒有執行測試卻說測試全部通過|不一定|
|不同 Agents 使用不同 Python 版本|不一定|
|Agent 不小心把 API Key 提交到 GitHub|不一定|
|CI Failure 後 Agent 仍然合併 PR|不一定|
|Agent 在修正失敗後無限重試|不一定|
|Reviewer 審查的是上一個 Commit|不一定|

這些問題無法僅靠撰寫更長的 Prompt 完整解決。

你需要建立一整套 Agent Execution Environment。

這就是 Agent Harness 的概念。

### **Agent Harness 的主要組成**

**Agent Harness**
Agent 執行、控制、協作與品質保障環境

|                      |                          |
| -------------------- | ------------------------ |
| **Instructions**     | Prompts、AGENTS.md        |
| **Skills**           | Reusable Workflows       |
| **Orchestration**    | Agent 分工與任務協調            |
| **Tools**            | Terminal、Git、MCP         |
| **Context**          | Code、Docs、Issues         |
| **Execution**        | uv、Python、Worktree       |
| **Guardrails**       | Sandbox、Permissions      |
| **Verification**     | Tests、CI、Quality Gates   |
| **State Management** | Task State、Retry、Handoff |
| **Observability**    | Logs、Metrics、Tracing     |


**LLM + Harness → 能夠執行工作的 Agent System**

LLM 本身主要負責理解、推理及產生輸出，而 Harness 負責讓模型可以取得 Context、操作工具、執行工作、接收結果並進行後續決策。

Codex 本身就已經包含一套原生的 Agent Harness，例如 Session State、Tool Execution、Agent Loop、Sandbox 與 Approval Policy。你不需要從零重新實作這些功能

我們現在建立的是**在 Codex 原生 Harness 之上的 Repository-level Engineering Harness**，將 Codex 的通用能力轉換成適合你公司 Project 的工程開發系統。

## **1.5 什麼是 Agent Harness Engineering？**

Agent Harness 是你建立的工程環境，而 Agent Harness Engineering 是建立、整合、驗證及持續改善這套環境的工程工作。

例如你進行以下操作：

|工程工作|是否屬於 Harness Engineering？|
|---|---|
|建立 AGENTS.md|Yes，Instructions 與 Context|
|建立不同 Agent Configurations|Yes，Agent Role Design|
|建立可重用 Skills|Yes，Workflow Engineering|
|設定 Codex Sandbox|Yes，Execution Control|
|使用 Git Worktree 隔離不同 Agent|Yes，Workspace Management|
|使用 uv 統一 Dependencies|Yes，Environment Reproducibility|
|建立自動化 Unit Tests|Yes，若用於 Agent 的驗證與回饋|
|建立 GitHub Actions|Yes，若整合到 Agent 的品質控制流程|
|設定 Branch Protection|Yes，Governance|
|建立 Agent Retry Limit|Yes，Orchestration Control|
|記錄 Agent Token Cost 與成功率|Yes，Observability|
|修改 Task Scheduler 的演算法|主要屬於產品功能開發，而非 Harness 本身|

因此 Harness Engineering 不是某一種特定的 Markdown File，也不是某個 Python Package。

**它是一種 System Engineering Methodology，重點是讓 AI 不只會產生 Code，而是能在適當的限制與回饋機制下，可靠地完成整個 Software Engineering Lifecycle。**

# **Part 2 — 你的 Multi-Agent Repository 中，哪些檔案屬於哪一類？**

以我們之前設計的 `MultiAgent_tasksSchedule` Repository 為例，可以將所有檔案按照功能分類。

## **2.1 Repository Structure 與技術分類**

```
MultiAgent_tasksSchedule/
│
├── AGENTS.md                       [Prompt + Harness]
├── CLAUDE.md                       [Prompt + Harness]
│
├── .codex/
│   ├── config.toml                 [Harness]
│   └── agents/
│       ├── planner.toml            [Prompt + Harness]
│       ├── implementer.toml        [Prompt + Harness]
│       ├── tester.toml             [Prompt + Harness]
│       ├── reviewer.toml           [Prompt + Harness]
│       ├── verifier.toml           [Prompt + Harness]
│       └── release-engineer.toml   [Prompt + Harness]
│
├── .claude/
│   └── agents/
│       └── independent-reviewer.md [Prompt + Harness]
│
├── .agents/
│   └── skills/
│       ├── development-workflow/
│       │   └── SKILL.md            [Skill]
│       ├── debug-workflow/
│       │   └── SKILL.md            [Skill]
│       ├── testing-workflow/
│       │   └── SKILL.md            [Skill]
│       ├── code-review/
│       │   └── SKILL.md            [Skill]
│       └── release-workflow/
│           └── SKILL.md            [Skill]
│
├── .github/
│   ├── CODEOWNERS                  [Harness - Governance]
│   ├── pull_request_template.md    [Harness - Template]
│   └── workflows/
│       ├── task-scheduler-ci.yml   [Harness - CI]
│       ├── task-scheduler-release.yml
│       │                           [Harness - CD]
│       └── ai-review.yml           [Harness + Prompt]
│
├── docs/
│   └── task_scheduler/
│       ├── REQUIREMENTS.md         [Context]
│       ├── DESIGN.md               [Context]
│       ├── IMPLEMENTATION_PLAN.md  [Context + Instructions]
│       ├── TEST_PLAN.md            [Context + Instructions]
│       ├── REVIEW_REPORT.md        [Feedback]
│       └── RELEASE_NOTES.md        [Output]
│
├── scripts/
│   ├── ci/
│   │   ├── check_test_inventory.py [Harness - Quality Gate]
│   │   └── benchmark.py            [Harness - Verification]
│   │
│   └── orchestration/
│       ├── orchestrator.py         [Harness - Control]
│       ├── agent_runner.py         [Harness - Execution]
│       ├── quality_gate.py         [Harness - Quality Gate]
│       └── workflow_state.py       [Harness - State]
│
├── pyproject.toml                  [Harness - Environment]
├── uv.lock                         [Harness - Environment]
├── .python-version                [Harness - Environment]
├── .gitignore                      [Harness - Hygiene]
├── .venv/                          [Execution Environment]
│
├── data/                           [Product Data / Fixtures]
│
└── src/
    ├── main.py                     [Product Code]
    ├── solver.py                   [Product Code]
    ├── task_graph.py               [Product Code]
    ├── task_data.py                [Product Code]
    ├── test_solver.py              [Product Tests]
    └── test_task_graph.py          [Product Tests]
```

其中 `scripts/orchestration/` 是我們之前規劃的進階階段，目前使用 Codex 原生 Subagents 時，不一定需要自己建立這些 Python Files。

## **2.2 完整分類表**

|檔案／技術|Prompt|Skill|Harness 或其支援元件|
|---|---|---|---|
|使用者輸入 Codex 的 Prompt|✓||✓|
|AGENTS.md|✓||✓|
|CLAUDE.md|✓||✓|
|各 Agent TOML 的 `developer_instructions`|✓||✓|
|各 Agent TOML 的 Runtime 設定|||✓|
|.codex/config.toml|||✓|
|.claude/agents/*.md|✓||✓|
|development-workflow/SKILL.md|✓|✓|✓|
|debug-workflow/SKILL.md|✓|✓|✓|
|testing-workflow/SKILL.md|✓|✓|✓|
|code-review/SKILL.md|✓|✓|✓|
|release-workflow/SKILL.md|✓|✓|✓|
|Skills 內的 Scripts、Assets||✓|✓|
|GitHub Actions CI YAML|||✓|
|GitHub Actions CD YAML|||✓|
|AI Review YAML|✓||✓|
|Orchestrator Python Script|||✓|
|Quality Gate Python Script|||✓|
|Git Worktree|||✓|
|Codex Sandbox|||✓|
|GitHub Rulesets|||✓|
|pyproject.toml|||✓|
|uv.lock|||✓|
|Agent Logs / Tracing / Evals|||✓|

這裡使用的是廣義的 Repository Engineering Harness 分類。嚴格來說，`uv.lock` 本身是 Dependency Lock File，而不是 Agent Runtime；GitHub Actions 本身是 CI/CD System。但當我們利用它們來控制及驗證 Agent 的工作時，它們就成為整體 Engineering Harness 的支援元件。

## **2.3 用集合關係理解**

這是概念架構而非互斥的檔案分類：Skill 內可以含有 Prompt，也可以含有可執行程式。

所以不能簡單地說 AGENTS.md 屬於 Prompt，因此它就不屬於 Harness。

正確的理解是：**AGENTS.md 是 Harness 中的持久化 Instruction 元件，而 SKILL.md 是 Harness 中的可重用工作流程元件。**

# **Part 3 — Prompt、Skills、Agent Configuration 有什麼差別？**

這部分尤其重要，因為它們可能都是文字檔案，而且內容看起來非常相似。

## **3.1 AGENTS.md 算不算 Prompt？**

算是廣義的 Prompt / Persistent Instructions，但它與你每次在 Codex 輸入的 User Prompt 不完全相同。

Codex 官方將 AGENTS.md 定位為持久化的專案指引，使工程規則能夠隨 Repository 一起保存。

ChatGPT Learn+1

假設有以下四種 Instructions。

Global Instructions

**%USERPROFILE%****.****codex\AGENTS.md**

```
Never commit credentials.
Never weaken tests to make them pass.
```

適用於你的所有 Projects。

Repository Instructions

**MultiAgent****_****tasksSchedule/AGENTS.md**

```
Use Python 3.12 and uv.
Preserve the public scheduler API.
```

適用於 Task Scheduler Project。

Agent Role Instructions

**.codex/agents/tester.toml**

```
developer_instructions = """
Derive expected results from requirements.
Do not modify production code.
"""
```

適用於 Testing Agent。

Task Prompt

**Codex Terminal 中的輸入**

```
Add independent tests for Issue #12,
covering diamond dependency graphs.
```

只適用於本次開發任務。

它們全部都會影響 Agent 的行為，但生效範圍和目的不同。

## **3.2 AGENTS.md 是不是 System Prompt？**

嚴格來說，不是。

|Instruction Type|來源|作用|
|---|---|---|
|System Instructions|AI 平台／Runtime|定義模型的基本行為及高層規則|
|Developer Instructions|AI 應用開發者|定義應用程式及 Agent 的行為|
|Repository Instructions|AGENTS.md|定義 Project 的工程規範|
|Role Instructions|Agent Configuration|定義特定 Agent 的責任|
|Skill Instructions|SKILL.md|定義可重用的工作方法|
|User / Task Prompt|Human 或 Orchestrator|定義本次要完成的任務|
|Tool Results|Terminal、GitHub、Tests|提供執行結果與外部資訊|

在 Codex 的 Custom Agent TOML 中，我們使用 `developer_instructions` 定義不同角色的指令。

日常討論時可以把這些稱為各 Agent 的 Role Prompt 或角色設定，但它們並不代表你能任意覆寫模型平台的 System Instructions。

此外，上表是邏輯上的指令來源分類，不是所有 AI Framework 都採用完全相同的 Message Hierarchy。實際載入與優先順序由 Runtime 決定。

## **3.3 為什麼不能將所有 Instructions 都放在 AGENTS.md？**

假設我們將所有工作方法都寫入 AGENTS.md：

```
# AGENTS.md

## Development workflow
...100 lines...

## Debug workflow
...100 lines...

## Testing workflow
...100 lines...

## Code review workflow
...100 lines...

## Release workflow
...100 lines...

## Computer Vision workflow
...200 lines...

## AWS deployment workflow
...200 lines...
```

當你只是要修正 README 的拼字錯誤時，Codex 並不需要閱讀 AWS Deployment、GPU Testing 或完整 Release Procedure。

這樣設計會造成：

|問題|影響|
|---|---|
|Context Bloat|載入大量與當前任務無關的資訊|
|Token Overhead|增加模型處理的 Tokens|
|Instruction Conflict|不同規則可能互相矛盾|
|Maintenance Cost|文件越來越難管理|
|Over-constrained Agent|Agent 對簡單任務也執行過於複雜的流程|

更好的設計方式是讓 AGENTS.md 保持簡潔：

```
# AGENTS.md

## Engineering rules

- Use uv for Python commands.
- Preserve documented API contracts.
- Do not weaken required tests.

## Workflows

- Use development-workflow for new features.
- Use debug-workflow for reproducible defects.
- Use code-review for independent review.
- Use release-workflow when preparing releases.
```

詳細 SOP 放進不同 Skills，需要時才載入。

這就是 Progressive Disclosure（漸進式資訊揭露）。

### **沒有 Progressive Disclosure**

每次任務都載入全部 Instructions

### **使用 Skills 與 Progressive Disclosure**

Bug Fix 只載入共用規則及相關 Skill

AGENTS.md

Development Skill

Debug Skill

Testing Skill

Review Skill

Release Skill

概念示意圖，非實際 Token 用量測量。

Codex Skills 採用類似的載入機制：先讓 Agent 知道 Skill 名稱和用途，在選擇使用時才讀取完整指令。OpenAI 2026 年 9 月的工程文章也特別建議縮短 Skill Descriptions、減少不必要的 AGENTS.md 規則，以及避免所有任務都強制閱讀完整文件。

ChatGPT Learn+1

## **3.4 為什麼 Agent Configuration 和 Skills 應該分開？**

假設有一個 `tester.toml`：

```
name = "tester"

description = "Design independent software tests."

developer_instructions = """
You are a software testing engineer.

Derive expected results from requirements.
Do not modify production code.

Use testing-workflow when designing tests.
Use debug-workflow when reproducing defects.

Report test coverage and reproducible evidence.
"""
```

其中：

|內容|分類|
|---|---|
|`name = "tester"`|Agent Identity|
|`description = ...`|Agent Discovery / Selection|
|`You are a software testing engineer.`|Role Prompt|
|`Derive expected results...`|Role Responsibility|
|`Do not modify production code.`|Role Constraint|
|`Use testing-workflow...`|Skill Selection Instruction|
|`Use debug-workflow...`|Skill Selection Instruction|
|`Report test coverage...`|Output Contract|

Agent Configuration 不需要重複寫完整的 Testing Procedure，因為這些內容可以放在 `testing-workflow/SKILL.md`。

這也讓不同 Agents 能夠共用同一個 Skill。

例如：

|Agent|可使用的 Skills|
|---|---|
|Planner|development-workflow|
|Implementer|debug-workflow、development-workflow|
|Tester|testing-workflow、debug-workflow|
|Reviewer|code-review|
|Verifier|testing-workflow|
|Release Engineer|release-workflow|

Agent 的角色限制仍然適用於它所使用的 Skill。例如 Tester 使用 Debug Skill 時，只應進行重現問題、建立 Regression Tests 等獲授權的步驟，不能因為 Skill 包含修正 Production Code 的步驟，就擅自越權實作。

# **Part 4 — 具體例子：三者如何一起完成一個 Task Scheduler Bug Fix？**

假設現在你已經完成 Task Scheduler 的第一個版本，有一個新的 GitHub Issue。

以下是教學用的假設情境，不代表你的實際程式存在這個 Bug。

## **4.1 GitHub Issue #12**

```
# Incorrect finish time for multiple dependencies

Task C depends on Task A and Task B.

A duration = 3
B duration = 5
C duration = 2

Expected finish time of C = 7

Actual finish time of C = 5

Acceptance criteria:

- Calculate the correct finish time.
- Preserve public APIs.
- Add an independent regression test.
- Pass all required existing tests.
```

Task Dependency 如下：

**Finish time = max(3, 5) + 2 = 7 秒**

假設 A、B 可以平行執行，且沒有 Worker Capacity 限制。

## **4.2 Step 1：你輸入 Task Prompt**

```
Use $debug-workflow to resolve GitHub Issue #12.

Delegate regression testing to tester,
implementation to implementer,
and independent review to reviewer.

Use verifier for final verification.

Do not merge without my approval.
```

這段文字是 **Task Prompt**。

它告訴 Codex 本次要處理哪個 Issue、使用哪個 Skill、如何分配 Agent，以及有哪些操作限制。

你不需要重新解釋所有 Debugging Steps。

## **4.3 Step 2：Codex 載入 Instructions**

Codex 取得適用的：

```
Global AGENTS.md
        +
Repository AGENTS.md
        +
Current Task Prompt
        +
Selected Skill
```

AGENTS.md 告訴 Codex 使用 `uv`、保持 API 相容性、不要弱化測試等。

這是 Harness 中的 Context 與 Instruction Management。

## **4.4 Step 3：Codex 使用 Debug Skill**

Codex 讀取：

```
.agents/skills/debug-workflow/SKILL.md
```

取得 Debugging SOP，知道必須先重現問題，再建立 Regression Test、修正程式、重新執行測試及審查。

這是 **Skill**。

## **4.5 Step 4：Orchestrator 分配任務**

根據：

```
.codex/agents/tester.toml
.codex/agents/implementer.toml
.codex/agents/reviewer.toml
.codex/agents/verifier.toml
```

Orchestrator 啟動不同 Agents。

每個 Agent 根據自己的 Role Instructions 執行工作。

1. Tester Agent

**建立 Regression Test**

Expected C = 7；原始程式應使測試失敗。

2. Implementation Agent

**修正 solver.py**

只修改核准的 Production Code。

3. Reviewer Agent

**獨立審查 Git Diff**

檢查正確性、其他 Graph Cases 和 Regression Risks。

4. Verification Agent

**執行所有必要測試**

收集真實 Exit Code、Test Counts 和 Coverage。

這是 **Multi-Agent Orchestration**，屬於 Harness 的核心組成。

## **4.6 Step 5：Agents 使用 Tools 和 Execution Environment**

Testing Agent 與 Verification Agent 執行：

```
uv run --locked python -m unittest discover -s src -v
```

執行 Coverage：

```
uv run --locked coverage run --branch -m unittest discover -s src -v
```

執行 Linting：

```
uv run --locked ruff check src
```

檢查 Git Diff：

```
git diff
```

這裡各個工具的角色不同：

|技術|分類|
|---|---|
|uv|Environment / Dependency Tool|
|unittest|Testing Framework|
|Ruff|Static Analysis Tool|
|Git|Version Control Tool|
|Terminal|Execution Tool|
|Skill|指導 Agent 何時及如何使用上述工具|
|Harness|提供工具、權限、環境、協調與結果處理機制|

## **4.7 Step 6：GitHub Actions 自動驗證**

當程式碼被提交到 Feature Branch，並建立 Pull Request，GitHub Actions CI 開始執行。

**GitHub Pull Request**

**CI/CD Quality Gate**

Dependency Lock Validation

Unit & Regression Tests

Lint & Formatting

Coverage & Security

Required Performance Tests

FAIL

Return to Implementer

PASS

Human Approval → Merge

這是 **Harness Engineering 中的 Deterministic Verification 與 Governance**。

如果 GitHub 已設定必要的 Status Checks 與 Branch Protection，即使 AI 認為程式碼沒有問題，也不能正常合併尚未通過必要檢查的 PR。

## **4.8 整個流程中三者扮演什麼角色？**

|階段|使用的概念|
|---|---|
|告訴 Codex 修正 Issue #12|Task Prompt|
|讀取共用工程規範|Persistent Prompt / Context|
|選擇 Debugging SOP|Skill|
|啟動 Tester、Implementer、Reviewer|Agent Orchestration|
|提供每個 Agent 的職務說明|Role Prompt|
|執行 uv、Python、Git|Harness Tools|
|隔離 Agent Workspace|Harness Execution Control|
|自動測試及審查|Harness Verification|
|禁止未經核准的 Merge|Harness Governance|
|收集測試結果與進行修正|Harness Feedback Loop|

這個完整流程比單純寫一個 Prompt 更可靠，而且下一個 Issue 可以直接重用大部分系統。

# **Part 5 — Senior Engineer 篇：三者的技術本質與系統設計差異**

從 Senior Software Engineer 或 AI Engineer 的角度來看，Prompt Engineering、Skills Engineering 和 Harness Engineering 主要對應到不同的系統抽象層級（Abstraction Levels）。

## **5.1 三種技術的完整比較**

|比較項目|Prompt Engineering|Skills Engineering|Harness Engineering|
|---|---|---|---|
|抽象層級|Instruction Level|Capability Level|System Level|
|核心目標|改善模型對指令的理解|將工作能力模組化|建立可靠的 Agent System|
|核心問題|What to do?|How to do it?|How to execute reliably?|
|主要對象|LLM Instructions|Reusable Agent Workflows|整體 Agent Lifecycle|
|主要實作|Natural Language|Markdown、Scripts、References|Python、TOML、YAML、Infrastructure|
|使用範圍|單次任務或持久化規則|特定類型的重複任務|整個 Project 或 Organization|
|Reusability|視設計而定|高|高|
|Context Management|指令組織|按需求載入|Context Selection、State Management|
|Tools Integration|可以要求呼叫工具|定義工具使用方法|實際提供與控制工具|
|Multi-Agent|可以要求角色分工|定義協作 SOP|管理 Agent Lifecycle|
|Security|主要是文字限制|指導安全操作|Sandbox、ACL、Permissions|
|Verification|要求 AI 驗證|定義驗證流程|實際執行與強制驗證|
|Failure Recovery|要求 AI 重試|定義重試方法|Retry Policy、State Machine|
|Observability|要求 AI 回報|定義報告格式|Logs、Tracing、Metrics|
|Deterministic Control|低|視內含 Scripts 而定|可建立強制控制機制|
|評估方式|Prompt Evals|Skill Evals|End-to-end System Evals|

### **最重要的技術差別**

Prompt Engineering 主要改善 Model Behavior。

Skills Engineering 主要改善 Capability Reusability。

Harness Engineering 則改善整體 System Reliability、Security、Controllability 與 Reproducibility。

## **5.2 從 LLM 到完整 Agent Engineering System**

可以將整個 AI Coding 系統的技術層級畫成以下架構。

Layer 2～7 可以共同構成廣義的 Agent Harness。此七層分類是針對你的學習 Project 設計的概念模型，而非業界統一標準。

這也解釋了為什麼只使用性能更強大的 LLM，不一定就能解決所有 AI Coding 問題。

即使 Foundation Model 非常強大，如果沒有測試環境、沒有需求文件、沒有適當的 Tool Permissions，仍然很難可靠地完成複雜的工程任務。

# **Part 6 — Senior Engineer 如何設計 Agent Harness？**

## **6.1 首先區分三種不同的 Harness**

這是比較進階，但很重要的區別。

|Harness 類型|主要負責內容|你的 Project 中的例子|
|---|---|---|
|**Agent Runtime Harness**|模型與工具之間的執行迴圈|Codex CLI 原生 Harness|
|**Repository Engineering Harness**|專案規則、工具、環境、測試、協作|AGENTS.md、Skills、uv、Git、CI/CD|
|**Evaluation Harness**|系統化評估 Agents 的工作品質|Golden Tasks、Agent Evals、Metrics|

### **A. Agent Runtime Harness**

Codex 本身已經提供：

- LLM Interaction
    
- Tool Calling
    
- Agent Loop
    
- Session Management
    
- Context Management
    
- Sandbox
    
- Approval Policy
    
- Subagent Execution
    

所以你目前不需要重新開發一套 Codex。

### **B. Repository Engineering Harness**

這是我們這次開發的主要內容。

包括：

```
AGENTS.md
Agent Configurations
Skills
Repository Documentation
uv Environment
Git Worktree
CI/CD
Quality Gates
Branch Protection
```

你正在做的是將 Codex 的通用能力轉換為特定公司及 Project 可以使用的 Engineering System。

### **C. Evaluation Harness**

這是未來更加進階的部分。

例如你修改了 `reviewer.toml`，需要客觀證明新的 Reviewer 比舊版更好，而不是只看 AI 的回答是否比較詳細。

Evaluation Harness 可以使用一系列預先準備的 Coding Tasks、Buggy Code、Expected Findings 和 Acceptance Criteria 來評估不同版本的 Prompt、Skills 與 Agents。

## **6.2 Agent Loop 的技術原理**

一般的 AI Chat 可以簡化成：

```
Input → LLM → Output
```

但 Coding Agent 通常需要多輪操作。

#chatgpt-mermaid-_r_52u_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(13, 13, 13);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-_r_52u_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_52u_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-_r_52u_ .error-icon{fill:rgb(243, 243, 243);}#chatgpt-mermaid-_r_52u_ .error-text{fill:rgb(13, 13, 13);stroke:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-_r_52u_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-_r_52u_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-_r_52u_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-_r_52u_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-_r_52u_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-_r_52u_ .marker{fill:rgb(143, 143, 143);stroke:rgb(143, 143, 143);}#chatgpt-mermaid-_r_52u_ .marker.cross{stroke:rgb(143, 143, 143);}#chatgpt-mermaid-_r_52u_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-_r_52u_ p{margin:0;}#chatgpt-mermaid-_r_52u_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ .cluster-label text{fill:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ .cluster-label span{color:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-_r_52u_ .label text,#chatgpt-mermaid-_r_52u_ span{fill:rgb(13, 13, 13);color:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ .node rect,#chatgpt-mermaid-_r_52u_ .node circle,#chatgpt-mermaid-_r_52u_ .node ellipse,#chatgpt-mermaid-_r_52u_ .node polygon,#chatgpt-mermaid-_r_52u_ .node path{fill:rgb(222, 234, 251);stroke:rgb(83, 154, 248);stroke-width:1px;}#chatgpt-mermaid-_r_52u_ .rough-node .label text,#chatgpt-mermaid-_r_52u_ .node .label text,#chatgpt-mermaid-_r_52u_ .image-shape .label,#chatgpt-mermaid-_r_52u_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-_r_52u_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-_r_52u_ .rough-node .label,#chatgpt-mermaid-_r_52u_ .node .label,#chatgpt-mermaid-_r_52u_ .image-shape .label,#chatgpt-mermaid-_r_52u_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-_r_52u_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-_r_52u_ .root .anchor path{fill:rgb(143, 143, 143)!important;stroke-width:0;stroke:rgb(143, 143, 143);}#chatgpt-mermaid-_r_52u_ .arrowheadPath{fill:rgb(143, 143, 143);}#chatgpt-mermaid-_r_52u_ .edgePath .path{stroke:rgb(143, 143, 143);stroke-width:1px;}#chatgpt-mermaid-_r_52u_ .flowchart-link{stroke:rgb(143, 143, 143);fill:none;}#chatgpt-mermaid-_r_52u_ .edgeLabel{background-color:rgb(252, 252, 252);text-align:center;}#chatgpt-mermaid-_r_52u_ .edgeLabel p{background-color:rgb(252, 252, 252);}#chatgpt-mermaid-_r_52u_ .edgeLabel rect{opacity:0.5;background-color:rgb(252, 252, 252);fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_52u_ .labelBkg{background-color:rgba(252, 252, 252, 0.5);}#chatgpt-mermaid-_r_52u_ .cluster rect{fill:rgb(243, 243, 243);stroke:rgba(0, 0, 0, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_52u_ .cluster text{fill:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ .cluster span{color:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(243, 243, 243);border:1px solid rgba(0, 0, 0, 0.1);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-_r_52u_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(13, 13, 13);}#chatgpt-mermaid-_r_52u_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-_r_52u_ .icon-shape,#chatgpt-mermaid-_r_52u_ .image-shape{background-color:rgb(252, 252, 252);text-align:center;}#chatgpt-mermaid-_r_52u_ .icon-shape p,#chatgpt-mermaid-_r_52u_ .image-shape p{background-color:rgb(252, 252, 252);padding:2px;}#chatgpt-mermaid-_r_52u_ .icon-shape .label rect,#chatgpt-mermaid-_r_52u_ .image-shape .label rect{opacity:0.5;background-color:rgb(252, 252, 252);fill:rgb(252, 252, 252);}#chatgpt-mermaid-_r_52u_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-_r_52u_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-_r_52u_ .node .neo-node{stroke:rgb(83, 154, 248);}#chatgpt-mermaid-_r_52u_ [data-look="neo"].node rect,#chatgpt-mermaid-_r_52u_ [data-look="neo"].cluster rect,#chatgpt-mermaid-_r_52u_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-_r_52u_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_52u_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-_r_52u_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-_r_52u_-gradient);stroke-width:1px;}#chatgpt-mermaid-_r_52u_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_52u_ [data-look="neo"].node .neo-line path{stroke:rgb(83, 154, 248);filter:none;}#chatgpt-mermaid-_r_52u_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-_r_52u_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_52u_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-_r_52u_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-_r_52u_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_52u_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-_r_52u_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-_r_52u_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(65, 65, 65);}#chatgpt-mermaid-_r_52u_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(65, 65, 65);}#chatgpt-mermaid-_r_52u_ .node tspan[font-weight="normal"],#chatgpt-mermaid-_r_52u_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-_r_52u_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(252, 252, 252);stroke:rgb(219, 219, 219);stroke-width:1px;}#chatgpt-mermaid-_r_52u_ .node rect,#chatgpt-mermaid-_r_52u_ .node circle,#chatgpt-mermaid-_r_52u_ .node ellipse,#chatgpt-mermaid-_r_52u_ .node polygon,#chatgpt-mermaid-_r_52u_ .node path{fill:rgb(243, 243, 243);stroke:rgba(0, 0, 0, 0.1);stroke-width:1px;}#chatgpt-mermaid-_r_52u_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-_r_52u_ .mermaid-decision .label-container{fill:rgb(249, 249, 249);stroke:rgb(219, 219, 219);stroke-dasharray:2,2;}#chatgpt-mermaid-_r_52u_ .edgePaths .flowchart-link{stroke:rgb(143, 143, 143);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-_r_52u_ .marker{fill:rgb(143, 143, 143);stroke:rgb(143, 143, 143);}#chatgpt-mermaid-_r_52u_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Task PromptAssemble ContextLLM ReasoningNeed a tool?Tool permission checkExecute toolObserve actual resultProposed resultVerification gateFeedbackReturn resultYesNoFailPass

例如 Implementation Agent：

1. 讀取 `solver.py`。
    
2. 分析程式。
    
3. 修改程式。
    
4. 執行 unittest。
    
5. 取得 Test Failure。
    
6. 分析 Failure。
    
7. 再次修改。
    
8. 重新執行 unittest。
    
9. 取得 Pass。
    
10. 回報結果。
    

Prompt 主要定義目標及行為；Skill 定義適合採用的工作方式；Harness 則實際管理這個 Agent Loop 中的工具呼叫、環境及結果。

其中最關鍵的是：**Harness 必須將真正的執行結果回饋給 Agent，才能建立 Closed-loop Engineering。**

## **6.3 Prompt-based Control vs. Programmatic Control**

這是整套 Agent-first Engineering 最值得掌握的概念之一。

假設我們在 AGENTS.md 中寫：

```
Do not modify test files.
Do not bypass failed tests.
Do not merge without approval.
```

這些屬於 Prompt-based Control，也就是透過文字指導 Agent。

但是 AI 不一定能在所有情況下正確遵守。

Senior Engineer 會進一步建立 Programmatic Control。

|工程規則|Prompt-based Control|Programmatic Control|
|---|---|---|
|Reviewer 不可修改 Code|`Do not modify files`|Read-only Sandbox|
|Implementer 不可修改 Tests|Agent Role Instructions|File Scope Checker、受限寫入權限|
|Agents 不可互相覆寫檔案|提醒避免衝突|Separate Git Worktrees|
|不可隨意更新 Dependencies|AGENTS.md|Dependency Diff Check|
|測試一定要執行|Testing Skill|CI Required Tests|
|Coverage 必須達標|Prompt 要求 90%|Coverage Exit Code|
|不可直接 Push main|Prompt 禁止|Branch Protection|
|不可無限重試|Prompt 限制三次|Retry Counter|
|不可發布未驗證版本|Release Skill|Protected Release Pipeline|
|不可洩露 Secrets|安全規則|Credential Isolation、Secret Scanning|

Git Worktree 本身只能隔離工作目錄，不能當成安全 Sandbox；`CODEOWNERS` 也必須配合必要的 Review Rules 才能強制審查。

### **具體例子：Coverage Quality Gate**

如果你只寫：

```
Test coverage must be at least 90%.
```

這只是一項 Instruction。

如果你在 GitHub Actions 中執行：

```
uv run --locked coverage report --fail-under=90
```

當 Coverage 只有 75% 時，命令會回傳非零 Exit Code，使相應的 CI Step 失敗。

Minimum Coverage

# **90%**

Actual Coverage（示例）

# **75%**

0%Required: 90%100%

Quality Gate: FAIL

Non-zero exit code

即使 AI Reviewer 回覆 `APPROVE`，也不能取代這個實際檢查結果。

這就是 Harness Engineering 的核心理念之一：**能由程式客觀驗證的規則，盡量不要只交給 LLM 判斷。**

## **6.4 Context Engineering 在其中的位置**

Context Engineering 是另一個經常與 Prompt Engineering 和 Harness Engineering 一起出現的概念。

|技術|主要處理問題|
|---|---|
|Prompt Engineering|如何表達指令？|
|Context Engineering|應該提供哪些資訊給模型？|
|Skills Engineering|如何提供可重用的專業能力？|
|Harness Engineering|如何將上述能力組合成可靠的執行系統？|

例如你現在要修改 Task Scheduler 的 `finish_times()`。

不需要讓 Implementation Agent 讀取整個 Repository 的所有文件，它真正需要的是：

```
Relevant AGENTS.md
Current Issue
Approved Implementation Plan
solver.py
task_graph.py
Public API Contracts
Relevant Test Cases
Applicable Skills
```

Reviewer 則需要：

```
Current Issue
Acceptance Criteria
Git Diff
Affected Source Code
Existing Tests
Verification Results
```

Release Engineer 需要的 Context 又不同：

```
Release Revision
CI Results
Version Information
Release Procedure
Artifact Manifest
Rollback Instructions
```

好的 Context Engineering 不只是增加 Context，而是選擇正確、必要、可信且符合權限的 Context。

這也是為什麼我們要將 REQUIREMENTS.md、DESIGN.md、TEST_PLAN.md、Skills 和 Agent Configurations 分離。

# **Part 7 — 如何進一步建立 Programmatic Multi-Agent Harness？**

目前我們規劃使用 Codex Native Subagents。

這個階段主要由 Codex Main Session 擔任 Orchestrator，並透過 Prompt 和 Skill 分配任務。

但是從 Senior Engineer 的角度，可以進一步使用 Python 建立更確定性的 Workflow Control。

## **7.1 Orchestration State Machine**

Failure Loop 必須受到 Retry Budget、Scope Control 及 Human Escalation 限制。

這時不再只是要求 Codex 按照 SKILL.md 的流程執行，而是由 Python Orchestrator 管理正式的 State Transitions。

## **7.2 Skill-based Orchestration 與 Programmatic Orchestration 比較**

|項目|Skill-based|Programmatic|
|---|---|---|
|流程定義|SKILL.md|Python State Machine|
|決定下一步|LLM|Python Rules + LLM|
|Agent Selection|LLM 推理|明確設定或動態路由|
|Retry Limit|Prompt 要求|Counter 強制限制|
|Failure Handling|AI 判斷|明確 Error Policy|
|State Persistence|Agent Session|JSON、Database 等|
|Quality Gate|AI 呼叫驗證工具|程式檢查 Exit Codes|
|可稽核性|Session Logs|Structured Events|
|彈性|高|依設計而定|
|建置成本|低|較高|
|初學者|推薦|第二階段|
|公司大型專案|可採用|適合需強制控制的流程|

### **Programmatic Harness 概念程式碼**

以下是 Orchestrator 的概念性 Pseudocode，不是可以直接執行的完整 Python 程式。

```
plan = run_agent("planner", task)require_human_approval(plan)for attempt in range(3):    implementation = run_agent("implementer", plan)    tests = run_agent("tester", task)    integrate_changes(implementation, tests)    review = run_agent("reviewer", current_revision)    verification = run_required_checks()    if verification.passed and not review.blocking_findings:        prepare_pull_request()        break    feedback = collect_failures(review, verification)    plan = create_fix_plan(feedback)else:    escalate_to_human()
```

這段程式的價值是：

- 最多允許三輪修正。
    
- 所有驗證結果都必須實際檢查。
    
- Blocking Review Findings 不得忽略。
    
- 超過重試次數就交給人類。
    
- 不由 AI 自行決定是否無限繼續工作。
    

正式版本還要驗證各 Agent 的修改範圍、使用相同的待審查 Revision，處理 Agent Crash、Invalid Output、Timeout、取消操作與 Git 衝突。

這才是由 Prompt-based Agent Workflow 逐步發展成受控的 Agent Orchestration Harness。

# **Part 8 — Skills、Tools、MCP、RAG、Agents、Harness 之間的完整差別**

因為你之前也研究過 MCP、RAG、Agent Orchestration 和 AI Code Review，可以將這些技術放在同一張表裡理解。

|技術|核心功能|在 Task Scheduler Project 的例子|
|---|---|---|
|LLM|推理及產生輸出|Codex 使用的模型|
|Prompt|指定目標與行為|Fix Issue #12|
|AGENTS.md|持久化專案指令|使用 uv、保持 API 相容性|
|Agent|具備角色與工具的執行單元|Tester、Reviewer|
|Skill|可重用工作能力|Debug Workflow|
|Tool|實際操作能力|Git、Terminal、Python|
|MCP|標準化外部工具及資源整合|存取 GitHub Issue、Jira|
|RAG|檢索相關知識並提供給模型|搜尋大量內部技術文件|
|Context Engineering|組織與選擇相關資訊|根據 Agent Role 提供必要文件|
|Agent Orchestration|管理多個 Agents 的協作|Planner → Implementer → Reviewer|
|Sandbox|隔離及限制 Agent 的操作|Read-only Reviewer|
|Guardrails|限制行為與確保安全|File Scope、Permissions|
|Evaluation|衡量 AI 工作品質|Agent Success Rate|
|CI/CD|自動化驗證與交付|GitHub Actions|
|Harness|組合上述能力的執行及工程框架|整個 Multi-Agent System|
|Harness Engineering|建立及改善該框架|設計、實作與優化整套系統|

## **8.1 Skill 與 Tool 的差別**

例如：

```
Tool: Git
```

Git 能夠執行：

```
git diff
git status
git log
```

但是 Git 本身不知道應該如何審查 Task Scheduler。

```
Skill: code-review
```

Code Review Skill 知道應該先取得 Diff，分析正確性、Regression Risk、Security 及 Complexity，再產生 Findings。

所以：

- Tool 提供實際操作能力。
    
- Skill 提供如何運用這些能力的指導。
    
- Agent 根據指令及 Context 決定如何操作。
    
- Harness 提供、管理並限制這些操作。
    

同樣的，GitHub MCP Server 可以提供 Issue 和 Pull Request 等外部資源或操作能力，但不會自動取代你的 Development Workflow Skill。

你目前已經安裝 GitHub CLI，因此不一定需要再設定 GitHub MCP 才能開始開發。

# **Part 9 — Senior Engineer 如何評估 Harness Engineering 是否真的有效？**

建立許多 AGENTS.md、Skills 和 Agent Configurations，不代表工程品質一定提升。

Senior Engineer 需要建立可量化的 Evaluation System。

## **9.1 設計四組實驗**

假設準備 30 個具有代表性的 Coding Tasks，包括 Feature Implementation、Bug Fix、Refactoring 和 Performance Optimization。

|實驗組|開發方式|
|---|---|
|A|單一 Codex Agent + Task Prompt|
|B|Codex + AGENTS.md|
|C|Codex + AGENTS.md + Skills|
|D|完整 Multi-Agent Harness + Skills + CI/CD|

在相同模型、初始 Repository 版本、任務及預算限制下，比較以下指標。

|Evaluation Metric|衡量內容|
|---|---|
|Task Success Rate|是否完成需求|
|First-pass Success Rate|第一次實作是否通過驗證|
|Regression Rate|是否破壞既有功能|
|Code Review Recall|是否找出已知缺陷|
|Code Review Precision|Reviewer 提出的問題有多少是真正問題|
|Test Coverage|測試覆蓋程度|
|Requirement Coverage|產品需求有多少被驗證|
|Scope Violation Rate|Agent 是否修改不允許的檔案|
|Human Intervention Count|人類需要介入多少次|
|Token Cost|AI 使用成本|
|Completion Latency|完成任務所需時間|
|Revert Rate|合併後需要撤回的比例|

## **9.2 假設性的 Evaluation Results**

以下數值只是教學示意，並不是實際執行 Task Scheduler 或 Codex 得到的實驗結果。

### **Task Success Rate**

A — Prompt only

60%

B — AGENTS.md

70%

C — Skills

80%

D — Multi-Agent Harness

90%

假設性數據，用來展示 Evaluation 方法，而不是保證 Multi-Agent 一定比較好。

### **其他工程指標**

|   |   |   |
|---|---|---|
|Metric|A|D|
|Regression Rate|20%|7%|
|Scope Violation Rate|17%|3%|
|Relative Token Cost|1.0x|2.8x|
|Relative Latency|1.0x|1.8x|

假設 Multi-Agent Harness 可以提高成功率、降低 Regression Risk，但是成本增加了 2.8 倍，Senior Engineer 就必須判斷：

- 簡單的修改是否只需要單一 Agent？
    
- 中型 Feature 是否需要 Implementer + Tester + Reviewer？
    
- 高風險 Feature 是否需要完整 Multi-Agent Harness？
    
- 哪些測試需要每次執行，哪些可以交給完整 CI？
    
- 是否值得使用另一個 AI Model 進行獨立 Review？
    

這才是有系統地改善 AI Engineering，而不是盲目增加 Agents、Skills 或 Prompt 長度。

OpenAI 也有專門介紹如何對 Agent Skills 進行系統化 Evals 的工程文章，值得在你完成第一個 Project 後參考。

OpenAI Developers

# **Part 10 — 實際開發不同 Projects 時，應該修改 Prompt、Skill 還是 Harness？**

假設你的 AI Engineering Framework 已經完成，現在遇到以下問題。

|問題或新需求|優先修改哪裡？|
|---|---|
|AI 不知道本次 Feature 要做什麼|Task Prompt / GitHub Issue|
|AI 不知道專案使用 uv|AGENTS.md|
|AI 不知道 Tester 不可以修改 Production Code|tester.toml|
|AI 每次修 Bug 都忘記建立 Regression Test|debug-workflow Skill|
|AI 每次 Review 都漏掉 Complexity Analysis|code-review Skill / reviewer.toml|
|AI 明知不能修改 Tests 卻仍然修改|File Permission / Scope Checker|
|不同 Agents 使用不同 Dependencies|uv.lock / Environment Harness|
|Agents 同時修改相同檔案|Git Worktree / Orchestration|
|AI 宣稱 Tests Pass，但根本沒有執行|Verification Script / CI|
|AI 在測試失敗後無限重試|Orchestrator Retry Policy|
|AI 審查了錯誤的 Commit|Revision Tracking|
|CI Failure 後仍可 Merge|GitHub Rulesets|
|Agent Token Cost 太高|Context Engineering / Model Routing|
|無法知道修改 Skill 後是否有改善|Evaluation Harness|
|切換至新的 Computer Vision Project|Repository Context + Domain Skills|

這張表很重要，因為不是每一個 AI Coding 問題都應該透過修改 Prompt 解決。

# **Part 11 — 以 Computer Vision Project 為例**

假設你接下來要開發一套使用 PyTorch、OpenCV、ONNX Runtime 或 TensorRT 的 Vision Inspection System。

原本的 Task Scheduler Framework 可以繼續使用。

## **11.1 可以直接重用的 Agent Roles**

```
planner.toml
implementer.toml
tester.toml
reviewer.toml
verifier.toml
release-engineer.toml
```

只要這些 Agent Roles 沒有寫死 Task Scheduler 的檔案名稱或特定測試框架，就不必重新設計。

## **11.2 可以直接重用的 Generic Skills**

```
development-workflow
debug-workflow
testing-workflow
code-review
release-workflow
```

但你可以額外增加 Computer Vision 專屬 Skills。

**model-validation**

比較 PyTorch Model 與 ONNX Model 的輸出，檢查 Tensor Shapes、Dtypes、Numerical Differences 和 Accuracy。

**gpu-performance-analysis**

執行 Warm-up、GPU Synchronization、Latency Benchmark、Throughput 和 GPU Memory Analysis。

**model-quantization**

執行 FP32、FP16、INT8 模型量化，使用適當 Calibration Dataset，比較 Accuracy 與 Performance。

**camera-calibration**

執行 Camera Calibration、Reprojection Error Analysis、Calibration Regression Tests。

**hardware-integration-testing**

使用 Mock Devices、Simulator 或經授權的 Hardware-in-the-loop Environment 驗證硬體整合。

## **11.3 需要修改的 Harness 元件**

|元件|Task Scheduler|Vision Inspection|
|---|---|---|
|AGENTS.md|Graph Scheduling Rules|Imaging、Inference、Hardware Rules|
|Python Dependencies|少量開發工具|PyTorch、OpenCV、ONNX Runtime|
|Test Data|Graph Fixtures|Golden Images、Annotations|
|Verification|Exact Output Comparison|Accuracy、IoU、Numerical Tolerance|
|Performance|Execution Time|Latency、FPS、GPU Memory|
|CI Runner|CPU Runner|CPU + GPU Runner|
|Sandbox|Local File Access|Hardware/GPU Access Control|
|CD|ZIP / Python Package|EXE、Container、Model Artifact|
|Monitoring|Bugs、Performance|Accuracy Drift、Latency、Device Errors|
|Domain Skills|Scheduling-related|Calibration、Quantization、Inference|

這時你只需要增加 Domain-specific Skills 並調整 Project Context 和 Execution Environment，不必重新建立整套 Multi-Agent Engineering System。

# **Part 12 — 推薦你的最終架構：Generic Harness + Project-specific Harness**

長期而言，建議將你的 AI Engineering Framework 分成三大類。

### **A. Generic Engineering Harness**

跨 Project 共用，建立一次並持續改善

Global AGENTS.md

Generic Agents

Generic Skills

Orchestrator

Review Templates

Quality Gate Framework

Retry Policy

Agent Evals

### **B. Project-specific Harness**

每個 Repository 自己定義

Repository AGENTS.md

Domain Skills

Dependencies

Project Architecture

Test Commands

CI/CD Configuration

Quality Thresholds

Deployment Policy

### **C. Task-specific Context**

每個 Feature 或 Issue 重新提供

GitHub Issue

Task Prompt

Requirements

Acceptance Criteria

Implementation Plan

File Scope

Test Plan

Execution Evidence

## **12.1 建議實作順序**

## **0** **/** **8**

Harness Engineering Checklist

**Stage 1 — Prompt & Context Engineering**

建立 AGENTS.md、CLAUDE.md、Role Prompts、Task Requirements。

**Stage 2 — Skills Engineering**

建立 Development、Debug、Testing、Review、Release Skills。

**Stage 3 — Native Multi-Agent Harness**

設定 Codex Subagents、Orchestrator、Agent Responsibilities。

**Stage 4 — Execution Harness**

整合 uv、Git、GitHub CLI、Worktree、Sandbox。

**Stage 5 — Verification Harness**

建立 unittest、Coverage、Ruff、Bandit、Quality Gates。

**Stage 6 — CI/CD & Governance**

整合 GitHub Actions、Branch Protection、Release、Human Approval。

**Stage 7 — Advanced Harness Engineering**

加入 Python Orchestration、State Machine、Structured Outputs、Tracing。

**Stage 8 — Evaluation & Optimization**

比較 Prompt、Skills、Agents 及 Harness 的實際效能與成本。

複製 Checklist 至 Obsidian

目前你的 Project 可以先完成 Stage 1～6。Stage 7～8 是進階的 AI Engineering System，不需要在第一個 Task Scheduler Project 一開始就全部實作。

# **Part 13 — 面試時如何解釋三者的差別？**

假設你未來面試 Senior Software Engineer、Senior Applied AI Engineer 或 AI Agent Engineer，面試官問：

> What is the difference between prompt engineering, agent skills, and harness engineering?

你可以這樣回答：

**Prompt Engineering** focuses on designing instructions and context that guide model behavior toward a desired outcome.

**Agent Skills** encapsulate reusable workflows, domain knowledge, instructions, scripts, and supporting resources, allowing agents to perform recurring tasks consistently across different projects.

**Harness Engineering** operates at the system level. It combines prompts, skills, tools, execution environments, permissions, multi-agent orchestration, automated verification, observability, and feedback loops to make agent behavior reliable, controllable, and reproducible.

For example, in a multi-agent software engineering system, I would use role-specific prompts to define implementation, testing, and review responsibilities; reusable skills to standardize development and debugging workflows; and an engineering harness to enforce workspace isolation, dependency consistency, automated testing, CI/CD quality gates, and human approval.

The key principle is to use LLMs for reasoning and implementation, while relying on executable checks and policy enforcement for critical quality and security decisions.

# **Part 14 — 官方參考資料**

|主題|參考文件|
|---|---|
|Harness Engineering|[OpenAI — Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com)|
|Agent Runtime|[OpenAI — Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/?utm_source=chatgpt.com)|
|Skills|[Codex — Build skills](https://learn.chatgpt.com/docs/build-skills?utm_source=chatgpt.com)|
|AGENTS.md|[Codex — Custom instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md?utm_source=chatgpt.com)|
|Prompt 與 Skills 最佳化|[OpenAI — Rethinking skills and prompts](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra?utm_source=chatgpt.com)|
|Skills Evaluation|[OpenAI — Testing Agent Skills Systematically with Evals](https://developers.openai.com/blog/eval-skills?utm_source=chatgpt.com)|
|Reusable Development Workflow|[OpenAI — Iterating Development Workflows with Codex](https://developers.openai.com/cookbook/examples/codex/iterating-development-workflows-with-codex?utm_source=chatgpt.com)|

以上架構、分類和程式碼均以我們先前規劃的 Project 為基礎，屬於教學設計，尚未在你的本地 Repository 實際執行或驗證。

# **最終總結**

## **Prompt Engineering**

**讓 AI 知道該做什麼。**

AGENTS.md、CLAUDE.md、Role Instructions、Task Prompts

## **Skills Engineering**

**讓 AI 知道如何重複完成某類工作。**

SKILL.md、Reusable Workflows、Scripts、References、Templates

## **Harness Engineering**

**讓 AI 能可靠、安全、可控制、可驗證地完成工作。**

Agents、Prompts、Skills、Tools、Sandbox、Orchestration、CI/CD、Evals、Feedback Loop

你目前設計的 Level 4 — Multi-Agent / Agent-first Engineering Project，並不只是 Prompt Engineering，也不只是 Skills Engineering。

它實際上是一個以 **Agent Harness Engineering 為整體架構，以 Prompt Engineering 和 Skills Engineering 為其中兩個重要元件，再結合 Multi-Agent Orchestration、Context Engineering、Software Engineering、Testing 與 CI/CD** 的完整 AI-native Software Development System。

對於 Senior Software Engineer 而言，真正有價值的能力不是能寫出多複雜的 Prompt，而是知道哪些問題應交給 LLM、哪些工作應抽取為 Skills、哪些限制必須透過程式與基礎設施強制執行，以及如何客觀證明整套系統確實提高了工程品質。





#### 用手錶的各個微觀影像解釋SKILL.md
```
在沒有 Skills 的方式輸入:
---
First understand the bug.
Reproduce the issue.
Identify the root cause.
Create a regression test.
Confirm the test fails.
Fix the source code.
Run the regression test again.
Run the remaining tests.
Perform code review.
Report the results.
---
這裡regression test跟unit test的差別在哪裡? 是否unit test只是regression test的一部分針對單元or function. 可以說regression test是集合一個完整產品 or project的所有unit tests完整跑一次? 那有沒有包括performance test? 有沒有包括git merge譬如到main branch的test

而如果是使用Skills, 就可以把上面同樣的輸入:
---
name: debug-workflow
description: Reproduce and fix reported software defects.
---

# Debug Workflow
First understand the bug.
Reproduce the issue.
Identify the root cause.
Create a regression test.
Confirm the test fails.
Fix the source code.
Run the regression test again.
Run the remaining tests.
Perform code review.
Report the results.
---
寫進去SKILL.md, 然後就可以類似這樣呼叫並執行:
Use $debug-workflow to fix Issue #12
所以是不是可以這樣想成SKILL.md是一連串指令組成的bat, skills可以是一個unit test, 可以是一整個regression test, 也可以是一整個ci/cd? 那如果我平常算法設計是偏向computer vision, 譬如需要針對手錶的各個微觀影像(一個手錶有超過50幾張不同部位images)進行各項分析, 有不同的segmentation, 有ord, 有紋理分析, 有hdr imaging, 有auto-focus, auto-white-balance, camera calibration等等, 那會建議怎麼設計skills? 是針對每個images都有各自的SKIIL.md, 還是類似功能譬如segmentation都放在同一個SKIIL.md? 還是用不同的算法的segmentation methods也要放在不同SKIIL.md, 還是對所有images全部都放在同一個SKIIL.md? 那如果有牽涉到camera hardware embedding or control的部分要怎麼設計SKIIL.md? 請針對這手錶的例子具體提供數個經典的SKIIL.md並詳細解釋.
```
# **Part I：Unit Test、Regression Test、Performance Test 與 CI/CD 的關係**

你提出的問題其實涉及兩個重要的 Software Engineering 觀念：

- **Testing Architecture**：不同種類的測試如何分類，以及如何整合進 CI/CD。
    
- **Agent Skills Architecture**：如何將重複性的工程流程、Computer Vision 專業知識、演算法驗證及 Hardware Control 封裝成可重用的 Skills。
    

尤其是你之前開發的手錶自動化影像檢測系統，涉及大量影像、多種 Computer Vision Algorithms、精密硬體控制及 AI Inference，非常適合作為建立 Domain-specific Agent Skills 的實際案例。

## **1. Unit Test 和 Regression Test 的差別**

你目前的理解有一部分是正確的，不過 **Unit Test 和 Regression Test 並不是同一個分類維度的測試。**

|比較項目|Unit Test|Regression Test|
|---|---|---|
|中文|單元測試|回歸測試|
|核心問題|某個單元是否正常運作？|修改程式後，原本正常的功能是否被破壞，或已修正的 Bug 是否再次出現？|
|分類依據|測試範圍|測試目的|
|測試對象|Function、Class、小型 Module|已有功能、已修正 Bug、Module 或整個 System|
|是否需要修改程式才執行|不一定|通常與程式、設定、環境等變更相關|
|是否可以包含 Performance Test|可以有單元層級的效能檢查|可以|
|是否可以測試整個產品|通常不是|可以|
|是否可以重複執行|可以|可以|

最重要的概念：

**Unit Test 是根據測試範圍（Scope）來分類；Regression Test 是根據測試目的（Purpose）來分類。**

因此，同一個 Test 可以同時是 Unit Test 和 Regression Test。

### **Unit Test 與 Regression Test 的交集**

Unit Test 不一定是為了 Regression 而建立；Regression Test 也不限於 Unit Test。

## **2. 使用 Computer Vision 的具體例子**

假設你的手錶影像分析系統有一個 Function，用於計算兩個圓形物件的中心距離，以分析 Pin Ring Concentricity（同心度）。

```
import math


def center_distance(center1, center2):
    dx = center1[0] - center2[0]
    dy = center1[1] - center2[1]

    return math.sqrt(dx**2 + dy**2)
```

### **2.1 一般 Unit Test**

```
import unittest


class TestCenterDistance(unittest.TestCase):

    def test_same_center(self):
        result = center_distance((10, 10), (10, 10))
        self.assertEqual(result, 0)

    def test_different_centers(self):
        result = center_distance((0, 0), (3, 4))
        self.assertEqual(result, 5)
```

這兩個 Test 是 Unit Tests，因為它們只測試 `center_distance()` 這個 Function。

它們是為了確認 Function 在正常情境下是否運作正確。

### **2.2 發現 Bug 後建立 Regression Test**

假設後來發現某些高解析度影像經過 ROI Transformation 之後，座標可能出現負數，而舊版演算法無法正確處理。

此時增加一個 Test：

```
def test_negative_coordinates_regression(self):
    result = center_distance((-3, -4), (0, 0))
    self.assertEqual(result, 5)
```

假設舊版有缺陷的程式無法通過這個 Test，而修正後的程式可以通過。

這個 Test 同時具有兩個身分：

|分類|原因|
|---|---|
|Unit Test|只測試單一 Function。|
|Regression Test|防止這個已發現的 Bug 再次發生。|

這就是為什麼在 `debug-workflow` 裡面會要求：

```
Create a regression test.
Confirm the test fails.
Fix the source code.
Run the regression test again.
```

它的目的不只是確認新程式可以執行，而是要證明這個 Test 確實有能力偵測原本的 Bug。

### **Bug Fix 的 RED → GREEN 驗證流程**

01

**Original Implementation**

使用有 Bug 的原始程式

02

**Add Regression Test**

Expected = 5，Actual ≠ 5

FAIL

03

**Fix Implementation**

修正座標計算邏輯

04

**Run the Same Test**

Expected = 5，Actual = 5

PASS

05

**Run Existing Test Suite**

確認其他功能沒有因此受到影響

PASS

以上是示意案例，並不是指你實際的 Pin Ring 演算法存在這個 Bug。

## **3. Regression Test 是否等於將所有 Unit Tests 完整跑一次？**

**不完全等於，但是將所有既有 Unit Tests 跑一次，確實是一種 Regression Testing 的方式。**

假設你的手錶檢測產品有以下測試：

|Test Suite|測試數量（假設）|測試內容|
|---|---|---|
|Unit Tests|300|各個 Functions、Classes|
|Integration Tests|50|Camera、Image Processing、Inference、Database 整合|
|Algorithm Validation Tests|100|Segmentation、OCR、Texture Analysis|
|End-to-end Tests|20|完整手錶檢測流程|
|Performance Tests|15|CPU、GPU、Latency、Throughput|
|Hardware-in-the-loop Tests|15|真實 Camera、Motion Stage、Lighting|
|合計|500|完整測試集合|

你修改了 `segmentation.py`，可以有不同程度的 Regression Testing：

|Regression Testing 範圍|執行內容|
|---|---|
|Targeted Regression|只執行與 Segmentation 修改直接相關的測試。|
|Selective Regression|執行 Segmentation，以及所有受它影響的下游模組測試。|
|Full Regression|執行專案定義的完整 Regression Test Suite。|

因此，Full Regression Test Suite 不一定只有 Unit Tests，也不一定包含專案歷史上每一個測試。它包含哪些項目，應由團隊根據風險及 Release Policy 定義。

### **Full Regression Test Suite 範例**

Unit Tests

300

Integration Tests

50

Algorithm Validation

100

End-to-end Tests

20

Performance Tests

15

Hardware-in-the-loop

15

假設的 500 個測試案例；Regression 是這些測試在程式變更後的驗證用途。

### **3.1 Regression Test 是否包含 Performance Test？**

可以，而且對於 Computer Vision、AI Inference 和 Imaging System 非常重要。

這稱為 **Performance Regression Testing（效能回歸測試）**。

例如你將原本的 OpenCV Segmentation Algorithm 替換成另一種演算法。

|Metric|修改前|修改後|判斷|
|---|---|---|---|
|IoU|0.95|0.96|改善|
|Processing time / image|100 ms|350 ms|效能 Regression|
|GPU Memory|2 GB|2.2 GB|需要評估|
|Processing time / 90 images|9 秒|31.5 秒|效能 Regression|

0 秒9 秒18 秒27 秒36 秒修改前修改後

即使修改後的 Segmentation Accuracy 更高，也不代表這個修改可以直接 Merge。

假設你的產品要求：

```
Segmentation IoU >= 0.94
Processing time <= 150 ms/image
```

新演算法通過 Accuracy Requirement，卻不符合 Latency Requirement。

因此最終 Quality Gate 仍然應該是 FAIL。

實際產品如果採用 GPU Batching、Multi-threading 或 Pipeline Parallelism，整個手錶的處理時間不能直接用單張時間相乘；上述只是 Serial Processing 的簡化範例。

### **3.2 更嚴格的 Software Testing 術語**

按照 [ISTQB Software Testing Glossary](https://glossary.istqb.org/en_US/search?attributes=%5B%22name%22,%22abbreviation%22,%22definition%22,%22synonyms%22,%22reference%22%5D&exact_matches_first=true&keywords_only=true&syllabus_id=23&term&utm_source=chatgpt.com)，還可以區分兩個概念：

|名稱|目的|
|---|---|
|Confirmation Testing / Re-testing|確認原本發現的 Bug 已經修正。|
|Regression Testing|確認修改沒有導致其他既有功能出現問題。|

在日常 Software Engineering 中，我們經常將為已知 Bug 新增、並長期保留的 Test 稱為 Regression Test。

因此，你原本的 Debug Workflow 可以更精確地理解為：

```
Understand the bug.
Reproduce the issue.
Identify the root cause.

Create a regression test.
Confirm the test fails.

Fix the source code.

Run the new test again.    ← Confirmation Testing
Run the remaining tests.   ← Regression Testing

Perform code review.
Report the results.
```

新建立的 Test 在未來的每一次 CI 中持續執行，就能避免相同的 Bug 再次出現。

## **4. Regression Testing 是否包含 Git Merge 到 main Branch 的測試？**

可以在 Git Merge 前後執行 Regression Testing，但是 Git Merge 本身不是一種 Test。

Git Merge 是 Version Control Operation；Regression Testing 是 Verification Activity；CI 則是自動觸發並執行驗證的工程機制。

假設你有兩個 Engineers 同時開發：

- Engineer A 修改 Segmentation Algorithm。
    
- Engineer B 修改 Image Preprocessing Pipeline。
    

兩個 Feature Branch 各自執行 Unit Tests 都通過。

但是 Merge 在一起之後，可能出現 Image Format、Pixel Intensity Range 或 ROI Coordinates 不相容的問題。

因此，需要驗證兩個變更整合後的結果。

### **Git Branch、Merge 與 Regression Testing**

實際工程中，整合後的 Regression Testing 最好也在正式 Merge 前執行；Merge 後再進行必要的確認與 Smoke Tests。

### **4.1 建議在以下六個階段執行測試**

|開發階段|測試內容|
|---|---|
|1. Local Development|Targeted Unit Tests、Bug Regression Test|
|2. Before Git Push|Unit Tests、相關 Integration Tests、Lint|
|3. Pull Request CI|Unit Tests、Regression Tests、Algorithm Validation、Security|
|4. Pre-merge Verification|驗證 Feature Branch 與最新 main 整合後的結果|
|5. Post-merge CI|驗證正式 main Revision|
|6. Nightly / Release Testing|大型 Dataset Regression、GPU Benchmarks、Hardware Tests、End-to-end Tests|

GitHub Actions 可以透過以下 Events 啟動對應的 Workflow：

```
on:
  pull_request:
    branches: [main]

  push:
    branches: [main]

  merge_group:
    types: [checks_requested]

  workflow_dispatch:
```

|YAML|用途|
|---|---|
|`pull_request`|PR 建立或更新時進行 CI；一般 PR Workflow 可測試合併預覽版本。|
|`push`|正式 main Branch 更新後執行。|
|`merge_group`|使用 GitHub Merge Queue 時，驗證排隊準備整合的變更。|
|`workflow_dispatch`|允許人工觸發，例如執行完整 Regression Suite。|

`merge_group` 需要配合 GitHub Merge Queue 設定。官方說明可參考 [Managing a merge queue](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-a-merge-queue?utm_source=chatgpt.com)。

GitHub Docs

對於你的手錶影像分析產品，我不建議每次修改一行 Python Code，就立即使用實體設備重新擷取所有手錶影像。

比較合理的是：

|Test Suite|PR|Nightly|Release|
|---|---|---|---|
|Unit Tests|✓|✓|✓|
|Software Integration|✓|✓|✓|
|Small Image Regression Dataset|✓|✓|✓|
|Full Image Regression Dataset|選擇性|✓|✓|
|GPU Performance Benchmark|視變更|✓|✓|
|Mock Camera Tests|✓|✓|✓|
|Real Camera / Motion HIL|視變更及授權|受控執行|受控執行|
|Full Watch Inspection E2E|Recorded images|✓|✓|

這樣可以同時兼顧開發速度、產品品質以及硬體操作安全。

# **Part II：Skills 是否可以理解成 BAT File？**

## **5. 你的理解基本正確，但有一個重要差別**

你提供的例子：

沒有 Skills 時，每次都要輸入：

```
First understand the bug.
Reproduce the issue.
Identify the root cause.
Create a regression test.
Confirm the test fails.
Fix the source code.
Run the regression test again.
Run the remaining tests.
Perform code review.
Report the results.
```

有 Skills 時，將內容儲存為：

```
.agents/skills/debug-workflow/SKILL.md
```

之後只需要輸入：

```
Use $debug-workflow to fix Issue #12.
```

**這個理解是正確的，也是 Skills 最基本的使用方式。**

根據目前 Codex 的 [Build Skills 官方文件](https://learn.chatgpt.com/docs/build-skills?kbid=111697&utm_source=chatgpt.com)，Skills 可以包含持久化的 Instructions、Scripts、References 和 Assets，並透過 `$skill-name` 明確呼叫。Codex 也可以根據任務選擇適當的 Skill。

ChatGPT Learn

但 SKILL.md 和 BAT File 最重要的差別是：

**BAT File 是由電腦直接執行的確定性命令；SKILL.md 是由 AI Agent 理解並採取行動的工作說明。**

## **6. BAT、Python Script、Skill、CI/CD 的差別**

|比較項目|BAT File|Python Script|SKILL.md|CI/CD YAML|
|---|---|---|---|---|
|執行者|CMD|Python Interpreter|AI Agent|CI/CD Runner|
|主要內容|Shell Commands|程式邏輯|Instructions、SOP、Resources|Automated Jobs|
|能否理解自然語言需求|否|一般不能|可以|一般不能|
|能否分析未知 Bug|否|限於程式設計範圍|可以嘗試|依工具能力|
|能否根據問題選擇演算法|固定邏輯|固定邏輯或外部 AI|可以推理|依設定|
|執行一致性|高|高|可能有變異|高|
|適合強制 Quality Gate|可以|可以|不宜單獨使用|可以|
|可以呼叫其他工具|可以|可以|可以|可以|

### **6.1 具體例子：執行測試**

假設你建立一個 `run_tests.bat`：

```
@echo off

uv run --locked python -m pytest tests\unit -v

if errorlevel 1 exit /b 1

uv run --locked python -m pytest tests\regression -v

if errorlevel 1 exit /b 1

echo All required tests passed.
```

這份 BAT File 只會執行你寫好的 Commands。

如果 Unit Test 失敗，BAT File 會停止並回傳錯誤。

但它不會主動理解：

- 為什麼 Test 失敗？
    
- 是 Production Code 有問題，還是 Test 本身寫錯？
    
- 是否為 Camera Calibration 改變造成的 Regression？
    
- 應該使用 Otsu Thresholding 還是 Deep Learning Segmentation？
    

如果你使用 Skill：

```
---
name: diagnose-test-failure
description: Diagnose failing tests and propose justified fixes.
---

# Test Failure Diagnosis

1. Execute the required test command.
2. Inspect failed assertions and error messages.
3. Identify affected source files.
4. Compare expected and actual behavior.
5. Determine the likely root cause.
6. Propose a minimal correction.
7. Re-run the required tests after an authorized fix.
8. Report the evidence.
```

AI Agent 就可以根據不同 Test Failure，採取不同的分析方式。

因此更準確的類比是：

**BAT / Python Script**

預先寫好的機器執行指令。

How to execute a known operation

**Skill**

提供 AI 工程師的標準作業程序及工具包。

How to solve a recurring class of tasks

**Agent**

理解任務、選擇方法、呼叫工具、分析結果。

Reasoning and decision-making

**Harness / CI/CD**

確保必要流程真正執行，並強制執行品質和權限限制。

Execution, enforcement and governance

## **7. Skill 可以是一個 Unit Test、一整個 Regression Test 或 CI/CD 嗎？**

從 **Skill 的工作範圍** 來看，完全可以。

但嚴格來說，Skill 是讓 Agent 知道如何設計、執行和分析這些工作，而不是取代 Test Code 或 CI/CD Pipeline 本身。

|Skill Granularity|Skill 範例|實際工作|
|---|---|---|
|小型|`run-unit-tests`|執行 Unit Tests 並分析結果|
|中型|`segmentation-validation`|驗證 Segmentation 的準確率及效能|
|大型|`full-regression`|執行多種 Regression Suites|
|Workflow 型|`debug-workflow`|從 Bug Reproduction 到修正及驗證|
|Pipeline 型|`release-workflow`|準備 Release、確認 CI、Artifact、Rollback|
|專案級|`watch-inspection-development`|協調完整手錶檢測功能的開發|

例如你可以建立：

```
.agents/skills/run-full-regression/
├── SKILL.md
├── scripts/
│   └── run_regression.py
└── references/
    └── regression-policy.md
```

其中：

- `SKILL.md` 告訴 Agent 什麼時候執行、如何處理失敗。
    
- `run_regression.py` 真正執行所有核准的測試。
    
- `regression-policy.md` 定義測試涵蓋範圍、門檻及例外情況。
    

因此同一個 Python Test Runner 可以同時被 Human Engineer、Codex Agent 和 GitHub Actions 使用。

這是一個很好的 Agent Harness Design：**AI Agent 和 CI 使用相同的驗證工具，而不是各自發明一套不同的測試方法。**

# **Part III：如何設計手錶 Computer Vision Inspection System 的 Skills？**

## **8. 先理解你的產品應該有哪些不同的技術層級**

以你之前的 Moonlight V2 Watch Inspection System 為例，每個手錶需要擷取約 90 張不同部位、角度及光照條件的高解析度影像，並進行不同的 Computer Vision Analysis。

包含 Dial OCR、Crown Dots、Bezel Inspection、Pin Ring Concentricity、Surface Texture Analysis、Auto-focus、多相機 Imaging 及精密運動控制等。

以下將你提到的 `ord` 暫時理解為 OCR（Optical Character Recognition）。

整套產品可以分為以下技術層級：

## **Watch Inspection System**

Layer 1 — Hardware Abstraction & Control

Industrial Camera

Motion Stage

Lighting Controller

Liquid Lens

Laser Sensor

Safety Interlock

Layer 2 — Image Acquisition & ISP

Auto-focus

Auto-exposure

White Balance

HDR Imaging

Camera Calibration

Image Registration

Layer 3 — Generic Computer Vision Algorithms

Segmentation

Object Detection

OCR

Texture Analysis

Geometric Fitting

Feature Matching

Layer 4 — Watch-specific Inspection

Dial OCR

Crown Dots

Bezel Analysis

Pin Ring

Dial Texture

Case Inspection

**Layer 5 — Inspection Orchestration**

Multi-image Analysis · Result Aggregation · Quality Decision · PDF Report · Database

**Cross-cutting Engineering Harness**

Testing · Regression · Performance · Code Review · CI/CD · Hardware Safety

這個產品架構不代表每個 Function 都需要一個 SKILL.md。

Skills 的分類應根據 Agent 需要重複使用的工程能力和工作流程，而不是單純根據原始程式碼的 Function 數量。

## **9. 究竟應該依 Image、Algorithm、Function 還是 Project 建立 Skills？**

這是整個問題最重要的設計決策。

|設計方案|範例|建議程度|原因|
|---|---|---|---|
|每張 Image 一個 Skill|`image-001` 到 `image-090`|不建議|大量重複內容，難以維護。|
|每個 Function 一個 Skill|`calculate-iou`、`resize-image`|通常不建議|Function 應由程式碼實作，而非 AI Instructions。|
|每種演算法一個 Skill|`otsu-segmentation`、`watershed-segmentation`|視情況|若只是不同 Algorithm Options，應放在同一 Skill 的 References。|
|每類技術能力一個 Skill|`image-segmentation`、`ocr-analysis`|**強烈建議**|具有明確且可重用的 Domain Capability。|
|每類產品檢測工作一個 Skill|`watch-crown-dot-inspection`|建議|適合具有特殊 Domain Rules 的工作。|
|每種硬體工程能力一個 Skill|`camera-integration`、`autofocus-development`|**強烈建議**|涉及特殊 SDK、測試方式及安全限制。|
|整個 Project 一個 Skill|`watch-inspection`|適合作為上層 Workflow|不適合將所有技術細節放在同一文件。|

### **9.1 最不推薦：每張影像一個 SKILL.md**

例如：

```
.agents/skills/
├── watch-image-001/
├── watch-image-002/
├── watch-image-003/
...
└── watch-image-090/
```

如果每張影像都只是不同的：

- Camera ID。
    
- ROI Coordinates。
    
- Exposure Time。
    
- Illumination Setting。
    
- View Angle。
    
- Segmentation Threshold。
    
- Model Path。
    

那麼這些差異都屬於 **Configuration / Input Data**，而不是新的 Skill。

應該使用 YAML、JSON 或 Database 管理，而不是複製 90 份 SKILL.md。

### **9.2 最推薦：按照可重用的技術能力和檢測工作分類**

### **多張影像共用同一個 Segmentation Skill**

[San Martin 6200 Diver Watch - SN0004-G-A2](https://images.openai.com/static-rsc-4/qi4Uctx1p_5N5NQn-dWKxgppLp-V9T1f_mmIigxWOOiiPHg4fh2t3JcqKRq78eocY7ESupjNF99vnAWutKM-KpVVJFWwTR4YYTxobiKxm6cLu1-GWtMI-y9ek_PCfNisXKcWfa7u98HfqzAsG1Wo1PwVxCr1P6xx_TCkKrTK-Dk?purpose=inline)

Crown

[San Martin Diver Watch - SN0051-G-1](https://images.openai.com/static-rsc-4/HyQQrBDOoBL3JMufuOa_s-oshoycWvbZxeAQY9ZKnzdmEnJLf1pZmzUuUF7w98oOTXrPTyDS_2Mu1Rlux5OsjnZE_9kEPyl7r3t0Yw1hGfdLnwL_8zJLJcrxZYVO8-hux8LpAQHxhNVJ_0vKtouWZX8FmSxP8jisjjiteUb5maE?purpose=inline)

Bezel

[Formex Essence 39 Automatic Chronometer Watch - Green / Steel Bracelet | WatchGecko](https://images.openai.com/static-rsc-4/xtpjF0nWVQGQbBSYeFJQC2e01wZF3emMOF19TSp6dxAtws0PXX1ETZstEFrboO65Uk9ifXe-gCHVdlXLVQ4JmrIMZXARbrf2XC9wgcxSWfMU-Q5LlNTaOecRiTsY4JVmo3WJUVcPy7pa1X84ISxxGwqhm_mUK0QNoWsGUgZ4VpE?purpose=inline)

Dial

不同 Watch Views 示意圖，非你實際的產品影像。

**image-segmentation/SKILL.md**

共用 Segmentation 開發與驗證 SOP

Classical CV

Deep Learning

Hybrid CV + AI

同一個 Segmentation Skill 可以告訴 Agent：

- 如何分析影像和目標物件。
    
- 如何選擇 Classical CV 或 Deep Learning。
    
- 如何建立 Segmentation Baseline。
    
- 如何驗證 Mask、IoU、Dice、Boundary Accuracy。
    
- 如何處理反光、不同材質和照明變異。
    
- 如何執行 Regression Tests。
    

而 Crown、Dial、Bezel 的不同 ROI、Threshold 和 Algorithm Configuration，則由 Project-specific Configurations 提供。

## **10. 是否應該針對不同 Segmentation Algorithms 建立不同 Skills？**

我的建議是：**初期不要針對每種演算法各自建立 Skill，而是先建立 Generic Segmentation Skill，再將不同演算法放入 References。**

例如：

```
image-segmentation/
├── SKILL.md
├── references/
│   ├── thresholding.md
│   ├── morphology.md
│   ├── watershed.md
│   ├── contour-analysis.md
│   ├── deep-learning-segmentation.md
│   └── segmentation-metrics.md
└── scripts/
    ├── evaluate_masks.py
    └── visualize_masks.py
```

其中：

|File|內容|
|---|---|
|`SKILL.md`|如何分析需求、選擇演算法、實作及驗證。|
|`thresholding.md`|Global Threshold、Otsu、Adaptive Threshold。|
|`morphology.md`|Erosion、Dilation、Opening、Closing。|
|`watershed.md`|如何處理接觸或相互重疊的物件。|
|`contour-analysis.md`|Contour Filtering、Shape Analysis。|
|`deep-learning-segmentation.md`|U-Net、Mask R-CNN、SAM 等方法的適用條件。|
|`segmentation-metrics.md`|IoU、Dice、Boundary Metrics。|
|`evaluate_masks.py`|實際計算量化評估結果。|

當 Agent 遇到一張 Crown Dots Image 時，可以先讀取 `SKILL.md`。

如果發現圓點與背景具有清楚的灰階差異，就進一步參考 `thresholding.md`、`morphology.md` 和 `contour-analysis.md`。

如果傳統方法無法處理複雜反光，才評估 Deep Learning。

這就是 **Progressive Disclosure**：Agent 不需要每次都將所有演算法的技術細節讀入 Context。

### **10.1 什麼時候值得將某個演算法拆成獨立 Skill？**

|判斷條件|是否值得獨立成 Skill|
|---|---|
|只是 OpenCV 的另一個 Function|否|
|只是不同 Threshold Parameter|否|
|有獨立的 Model Training Lifecycle|是|
|有專門的 Dataset Labeling Workflow|是|
|有獨立的模型轉換及部署流程|是|
|需要特殊 GPU Environment|可能|
|需要專門的安全或硬體操作流程|是|

例如 SAM2 Segmentation 如果只是呼叫一個已部署的模型，可以留在 Generic Segmentation Skill 裡。

但是如果你需要完成：

```
Dataset Preparation
    -> Annotation
    -> SAM2 Fine-tuning
    -> Model Evaluation
    -> ONNX Export
    -> TensorRT Deployment
```

這時 `segmentation-model-training` 和 `model-conversion` 就值得建立獨立 Skills。

因為它們已經是不同的 Engineering Workflows，而不只是不同演算法。

# **Part IV：建議的完整 Watch Inspection Skills 架構**

## **11. 四層 Skills Architecture**

我建議將 Skills 分成四個層級。

01

**Generic Software Engineering Skills**

所有 Software Projects 可以共用

development-workflow · debug-workflow · testing-workflow · code-review · fix-ci · release-workflow

02

**Computer Vision & Imaging Skills**

Computer Vision、Microscopy、Machine Vision 等專案共用

image-segmentation · ocr-analysis · texture-analysis · hdr-imaging · autofocus-development · camera-calibration

03

**Hardware Integration Skills**

具有 Camera、Motion、Lighting 等硬體的產品共用

camera-integration · motion-control-integration · hardware-integration-testing

04

**Watch-specific Skills**

手錶鑑定及檢測產品專屬

watch-inspection-workflow · watch-crown-dot-inspection · watch-pin-ring-inspection · watch-bezel-analysis · watch-inspection-regression

## **12. 建議的 Repository File Structure**

以下是以你原有的 Multi-Agent 架構延伸出來的目標設計，不代表 Moonlight V2 目前已經有這些檔案。

```
WatchInspection/
│
├── AGENTS.md
├── CLAUDE.md
├── pyproject.toml
├── uv.lock
│
├── .codex/
│   └── agents/
│       ├── planner.toml
│       ├── implementer.toml
│       ├── tester.toml
│       ├── reviewer.toml
│       ├── verifier.toml
│       └── release-engineer.toml
│
├── .agents/
│   └── skills/
│       │
│       │   # Generic Software Engineering
│       ├── development-workflow/
│       ├── debug-workflow/
│       ├── testing-workflow/
│       ├── code-review/
│       ├── performance-analysis/
│       ├── fix-ci/
│       ├── release-workflow/
│       │
│       │   # Computer Vision
│       ├── image-segmentation/
│       ├── geometric-measurement/
│       ├── ocr-analysis/
│       ├── texture-analysis/
│       ├── image-registration/
│       ├── model-validation/
│       │
│       │   # Imaging / ISP
│       ├── hdr-imaging/
│       ├── auto-exposure/
│       ├── auto-white-balance/
│       ├── autofocus-development/
│       ├── camera-calibration/
│       │
│       │   # Hardware Integration
│       ├── camera-integration/
│       ├── motion-control-integration/
│       ├── illumination-control/
│       ├── hardware-integration-testing/
│       │
│       │   # Watch-specific
│       ├── watch-inspection-workflow/
│       ├── watch-crown-dot-inspection/
│       ├── watch-pin-ring-inspection/
│       ├── watch-bezel-analysis/
│       └── watch-inspection-regression/
│
├── config/
│   ├── devices/
│   │   ├── camera_profiles.yaml
│   │   ├── motion_limits.yaml
│   │   └── lighting_profiles.yaml
│   ├── imaging/
│   │   ├── exposure_profiles.yaml
│   │   ├── focus_profiles.yaml
│   │   └── calibration_profiles.yaml
│   ├── watch/
│   │   ├── view_registry.yaml
│   │   ├── inspection_recipes.yaml
│   │   └── reference_templates.yaml
│   └── quality/
│       ├── accuracy_thresholds.yaml
│       └── performance_budgets.yaml
│
├── src/
│   ├── hardware/
│   ├── imaging/
│   ├── algorithms/
│   │   ├── segmentation/
│   │   ├── ocr/
│   │   ├── texture/
│   │   └── geometry/
│   ├── inspection/
│   │   ├── crown/
│   │   ├── bezel/
│   │   ├── dial/
│   │   └── pin_ring/
│   └── orchestration/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── regression/
│   ├── performance/
│   ├── hardware/
│   └── e2e/
│
├── datasets/
│   ├── manifests/
│   ├── golden/
│   └── regression/
│
├── scripts/
│   ├── evaluation/
│   ├── benchmarks/
│   └── ci/
│
└── .github/
    └── workflows/
        ├── software-ci.yml
        ├── image-regression.yml
        ├── gpu-validation.yml
        ├── hardware-validation.yml
        └── release.yml
```

以上是完整的擴充方向。初期不需要一次建立所有 Skills。

另外，Codex 的 Repository Skills 官方載入位置可以使用 `.agents/skills/`。個人跨 Repo 共用的 Skills 也可以放在使用者 Home Directory 下的 `.agents/skills/`。

ChatGPT Learn

## **13. 如何管理 50～90 張不同的 Watch Images？**

建議建立：

```
config/watch/view_registry.yaml
```

例如：

```
views:

  crown_end:
    camera_profile: crown_camera
    pixel_format: Mono8
    roi_profile: crown_end_roi
    illumination_profile: crown_diffuse
    inspection_tasks:
      - crown_dot_segmentation
      - crown_dot_measurement

  dial_front:
    camera_profile: dial_camera
    pixel_format: Mono8
    roi_profile: dial_text_roi
    illumination_profile: dial_uniform
    inspection_tasks:
      - dial_ocr
      - dial_texture_analysis

  bezel_angle_0:
    camera_profile: bezel_camera
    roi_profile: bezel_roi
    illumination_profile: bezel_directional
    inspection_tasks:
      - bezel_segmentation
      - reflection_analysis

  pin_ring:
    camera_profile: pin_camera
    roi_profile: pin_ring_roi
    inspection_tasks:
      - pin_ring_segmentation
      - concentricity_measurement
```

這是我們自行設計的 Project Configuration Schema，並不是 Codex 官方的 Skill Configuration Format。

假設 90 張影像分別來自 15 種 View、不同的 Focus Position、Exposure Level 或 Lighting Pattern，就可以透過 `view_registry.yaml` 搭配 Capture Manifest 管理。

|資訊|應存放位置|
|---|---|
|哪張影像是 Crown Image|View Registry / Capture Manifest|
|使用哪個 Camera|Device Configuration|
|Camera Exposure 設定|Exposure Profile|
|ROI Coordinates|ROI Profile|
|選擇哪個 Segmentation Algorithm|Inspection Recipe|
|Algorithm Parameter|Algorithm Configuration|
|如何開發 Segmentation Algorithm|Segmentation SKILL.md|
|如何計算 Crown Dot 數量|Production Code|
|如何驗證 Crown Dot Algorithm|Watch-specific Skill + Tests|
|每次修改的驗收標準|Issue / Task Specification|

這樣即使日後每個手錶需要擷取 200 張影像，也不需要增加 110 個新的 SKILL.md。

# **Part V：具體 SKILL.md 設計範例與逐行解釋**

以下提供 12 個具有代表性的 Skills。每份都是可以作為初版的設計範本，使用英文 Instructions，方便 Codex、Claude Code 和團隊共同維護。

其中提及的專案設定、驗證工具及測試腳本，需要在 Repository 中實際建立並確認後才能使用。

## **14. Skill 1 — Image Segmentation**

[Algorithms for Vision-Based Quality Control of Circularly Symmetric Components](https://images.openai.com/static-rsc-4/s3SOA6jizoDaeTx7sl_RrRGCCukGnVsJvtQRbSOsL9pj0Jryi0gYtq26aONTdpBjv_lwlJ3_3cq4T581nTQc2mZ0EnQFQUQ0v5v_HP1IGw1g-2Lu55685LUoi2_xT6ccgNPO75WYF0WdPBAN0bYN3w1cpQysHS1bcM-4nn0qWuk?purpose=inline)

**image-segmentation**

適用於 Crown Dots、Pin Ring、Bezel、Dial Markers，以及其他需要從背景分離物件的 Computer Vision 工作。

Generic Computer Vision Skill，可跨產品重用。

檔案位置：

```
.agents/skills/image-segmentation/SKILL.md
```

```
---
name: image-segmentation
description: Develop, debug, optimize, and validate image segmentation algorithms for classical computer vision and deep learning applications.
---

# Image Segmentation

## Inputs

- Target image dataset and ROI.
- Approved segmentation requirements.
- Ground-truth masks or annotations.
- Accuracy and performance requirements.

## Procedure

1. Inspect image characteristics and target structures.
2. Verify image format, dtype, intensity range, and ROI coordinates.
3. Establish a reproducible segmentation baseline.
4. Evaluate suitable classical and learning-based methods.
5. Select a method based on accuracy, robustness, and cost.
6. Implement the approved algorithm within the assigned scope.
7. Validate masks using independent ground truth.
8. Evaluate difficult and representative image conditions.
9. Measure runtime and memory usage.
10. Run affected regression tests.
11. Save diagnostic visualizations and evaluation metrics.

## Constraints

- Preserve source images and annotations.
- Do not tune parameters exclusively on the test dataset.
- Do not hardcode expected segmentation results.
- Do not change approved thresholds without authorization.

## Output

Report the selected method, parameters, changed files,
accuracy metrics, runtime, failure cases, and limitations.
```

### **14.1 每行設計原因**

|指令|解釋|
|---|---|
|`name: image-segmentation`|使用通用名稱，不限定於手錶或某種演算法。|
|`description:`|定義 Skill 的適用情境，包含開發、修正、優化和驗證。|
|`Target image dataset and ROI`|必須知道要分析哪些影像與區域。|
|`Approved segmentation requirements`|明確目標是前景、圓點、文字、Ring 還是其他物件。|
|`Ground-truth masks or annotations`|提供獨立 Test Oracle；若沒有標註，應報告驗證限制。|
|`Accuracy and performance requirements`|不能只追求準確率，也要考慮產品效能要求。|
|1. Inspect characteristics|分析 Contrast、Noise、Reflection、Scale、Shape。|
|2. Verify image format|避免 Mono8、Mono16、RGB、BGR 或 ROI Coordinate 錯誤。|
|3. Establish baseline|建立修改前的量化結果。|
|4. Evaluate methods|根據影像選擇 Thresholding、Watershed、U-Net 等。|
|5. Select a method|平衡 Accuracy、Robustness、Runtime、Maintainability。|
|6. Implement algorithm|在核准的 File Scope 內實作；只有具備寫入責任的 Agent 執行。|
|7. Validate masks|使用獨立標註驗證，避免將自己的輸出當成答案。|
|8. Difficult conditions|測試反光、低對比、不同材質及失焦影像。|
|9. Measure runtime|避免準確率改善卻造成整個系統變慢。|
|10. Regression tests|確認其他 Watch Views 和下游模組不受影響。|
|11. Diagnostic visualizations|保存 Original Image、Mask、Overlay、Failure Cases。|
|Preserve source images|避免覆寫原始資料或 Ground Truth。|
|Do not tune on test dataset|防止 Data Leakage 和 Overfitting。|
|Do not hardcode results|確保演算法具備 Generalization。|
|Do not change thresholds|防止 AI 降低驗收標準。|
|Output|提供 Reviewer、Verifier、Human Engineer 所需證據。|

### **14.2 如何選擇 Segmentation Algorithm？**

|影像條件|可以優先評估的方法|
|---|---|
|背景均勻、前景差異明顯|Global Thresholding、Otsu|
|照明不均勻|Adaptive Thresholding、Background Correction|
|存在小型 Noise|Morphological Opening|
|前景存在小型孔洞|Morphological Closing|
|多個物件相互接觸|Distance Transform、Watershed|
|圓形或環形結構|Contour Analysis、Circle / Ellipse Fitting|
|複雜紋理或材質|Texture Features、Learning-based Methods|
|高度變異、傳統方法不穩定|U-Net、Mask R-CNN、SAM-based Methods|

這張表可以放在：

```
image-segmentation/references/method-selection.md
```

不需要將所有演算法都建立成獨立 Skill。

### **14.3 實際的 Segmentation Evaluation**

### **Mask IoU 與 Dice 的計算概念**

Prediction Mask 偏移量

**14** **px**

IoU

# **0.622**

Intersection / Union

Dice Score

# **0.767**

2 × Intersection / Total Area

拖曳 Slider 改變 Mask 偏移量，觀察兩種 Segmentation Metrics。這是簡化的幾何示意。

在你的產品中，Pin Ring Concentricity 不能只依賴 IoU。即使 IoU 很高，Circle Center 仍可能存在數個 Pixels 的偏差，直接影響最終量測。

因此還需要根據 Downstream Task 設計 Boundary Error、Center Error 和實際物理尺寸誤差。

## **15. Skill 2 — Watch Crown Dot Inspection**

[Jaki zegarek zamiast Rolex Submariner ? - Przewodnik ZEGAREK.NET](https://images.openai.com/static-rsc-4/b5e6j_P1zGiXQzLSKj-QW2hBPOfkgUJpDCzbz4BIXBUelVg3_JeUdB-mooeHcbcOl9d4rv2cfo94UTQJUVfxJF92nwK5k2d5KmGh7JrVDUd3Y4Wlc4UPEp3uHHFfHjNidstavBYgRL2vcA0Neg24-Omh2cIf0PWfYeo4h5nnEug?purpose=inline)

**watch-crown-dot-inspection**

這個 Skill 不負責重新定義所有 Segmentation 方法，而是定義 Crown Dots 特有的檢測流程、物件結構與驗證標準。

Watch-specific Domain Skill

```
.agents/skills/watch-crown-dot-inspection/SKILL.md
```

```
---
name: watch-crown-dot-inspection
description: Develop and validate crown dot detection, segmentation, counting, and geometric measurement for watch inspection.
---

# Watch Crown Dot Inspection

## Procedure

1. Load the approved crown view and inspection recipe.
2. Inspect image focus, illumination, and saturation.
3. Locate the crown region and verify ROI alignment.
4. Use the image-segmentation skill when developing masks.
5. Detect candidate dot regions.
6. Evaluate area, shape, and spatial arrangement.
7. Reject unsupported or ambiguous detections.
8. Measure dot count and geometry.
9. Compare results with approved reference templates.
10. Validate on representative watches and failure cases.
11. Run crown-related regression tests.

## Constraints

- Do not assume all watch references have the same dot pattern.
- Do not treat specular reflections as confirmed dots.
- Do not change reference templates without approval.
- Report uncertain or insufficient-quality observations.

## Output

Return detected regions, dot count, geometry,
confidence or quality indicators, and validation evidence.
```

### **15.1 每個 Step 的用途**

|Step|設計原因|
|---|---|
|1. Load recipe|不同 Watch Models 可能有不同的 Crown Structure。|
|2. Image quality|先排除失焦、過曝及照明問題。|
|3. Locate ROI|避免分析到 Crown 以外的金屬結構。|
|4. Segmentation Skill|重用通用 Segmentation 開發能力。|
|5. Detect candidates|找出可能是 Dot 的區域。|
|6. Shape and arrangement|使用 Area、Circularity、Position 等特徵。|
|7. Reject ambiguity|不將不確定區域強行判定為真正的 Dot。|
|8. Measurements|取得數量、位置、大小和間距。|
|9. Reference templates|根據相應手錶型號的核准模板進行比較。|
|10. Validate watches|避免只針對單一手錶調整演算法。|
|11. Regression tests|確認舊有 Crown Models 的檢測沒有被破壞。|

### **15.2 它和 Generic Segmentation Skill 的關係**

**watch-crown-dot-inspection**

定義產品需要辨識什麼及如何量測

**image-segmentation**

提供產生及驗證 Mask 的通用開發方法

Thresholding

Contour Analysis

Deep Learning

假設你未來開發 Microscopy Cell Segmentation，可以直接重用 `image-segmentation`，但不需要 `watch-crown-dot-inspection`。

這就是 Generic Skill 和 Product-specific Skill 的差別。

## **16. Skill 3 — OCR Analysis**

[ORIS Aquis Date Calibre 400 43.5MM Blue Dial 01 400 7763 4135-07 8 24 09PEB - CB Stark Jewelers](https://images.openai.com/static-rsc-4/N4oVeMTset8GH5xk6sLGH49qq2Lg3SaT2AmhNym0xaGqsMr7xZjaIqtXDfzUqtJfFtc6oSLQmwq5iyWUO9XnrRi-ln6KFAgG6TlDLgskVGvb0UWuXOpSNi6TIqvxmFubl0xE3S-LR-tBuv1ExyXEloLAXWR_qmfs4uqdJmbOAio?purpose=inline)

**ocr-analysis**

適用於手錶 Dial、Serial Number、刻字、微小文字，以及一般 Industrial OCR。

可以跨 Watch Inspection、Document OCR、Manufacturing Inspection 使用。

```
.agents/skills/ocr-analysis/SKILL.md
```

```
---
name: ocr-analysis
description: Develop and evaluate OCR pipelines including text detection, recognition, preprocessing, and character-level analysis.
---

# OCR Analysis

## Procedure

1. Inspect text size, orientation, contrast, and image quality.
2. Define the expected text detection and recognition tasks.
3. Load approved text annotations and reference data.
4. Establish the current OCR baseline.
5. Evaluate ROI extraction and image preprocessing.
6. Evaluate suitable OCR engines or recognition models.
7. Preserve raw recognized text before postprocessing.
8. Measure character and text detection accuracy.
9. Analyze recognition failures and ambiguous characters.
10. Measure runtime and resource usage.
11. Run OCR regression tests across representative samples.

## Constraints

- Do not replace recognized text with expected template text.
- Do not expose confidential serial numbers in public reports.
- Separate measured recognition from template-assisted inference.
- Do not suppress low-confidence or failed recognition results.

## Output

Return detected regions, raw text, normalized text,
recognition scores, error metrics, and failure analysis.
```

### **16.1 逐步解釋**

|Step|設計原因|
|---|---|
|1. Inspect image|小型文字容易受到 Focus、Reflection、Resolution 影響。|
|2. Define tasks|區分 Text Detection、Text Recognition、Character Analysis。|
|3. Load annotations|建立真正的 OCR Expected Result。|
|4. Baseline|例如比較目前 Tesseract、DocTR 或其他 OCR Engine。|
|5. Preprocessing|評估 Contrast Enhancement、Deskew、Binarization、Resize。|
|6. OCR engines|根據實際 Dataset 選擇適當模型。|
|7. Preserve raw text|防止 Postprocessing 隱藏真正的 Recognition Error。|
|8. Accuracy|使用 CER、WER、Exact Match、Detection Metrics 等。|
|9. Analyze failures|例如 O/0、I/1、8/B 的辨識錯誤。|
|10. Runtime|比較 OCR 準確率及 Processing Cost。|
|11. Regression|防止對某個 Dial 優化後破壞其他 Dial Models。|

### **16.2 為什麼 Raw Recognition 和 Reference Template 必須分開？**

假設 Reference Template 是：

```
SWISS MADE
```

OCR 實際辨識：

```
SW1SS MADE
```

錯誤的產品設計，是直接將 OCR 結果替換為：

```
SWISS MADE
```

然後宣稱 OCR Accuracy = 100%。

這會掩蓋真正的辨識差異，在手錶鑑定類產品中特別不適合。

比較合理的資料輸出：

```
{
  "raw_ocr": "SW1SS MADE",
  "reference_text": "SWISS MADE",
  "normalized_text": "SW1SS MADE",
  "edit_distance": 1,
  "requires_review": true
}
```

對於微觀文字鑑定，Character Stroke、Skeleton、Font Shape、Spacing 和實際 OCR 內容都是不同的量測項目。

因此可以在這個 Skill 下面增加：

```
ocr-analysis/
├── SKILL.md
└── references/
    ├── ocr-engine-selection.md
    ├── text-preprocessing.md
    ├── character-skeleton-analysis.md
    └── stroke-comparison.md
```

如果 Character Shape Authentication 未來發展成完整而獨立的鑑定流程，再將它拆成自己的 Skill。

## **17. Skill 4 — Texture Analysis**

[Extreme Macro Close-Up of Brushed Metal Surface Detail on Watch Case Edge Showing Fine Scratches and Texture](https://images.openai.com/static-rsc-4/m-3FTijFDtzX1CyEmpHi2VeJNnh8Z0HOpJMxMCMWsNvbFgYArZ4eQnIu5kRZ10Xzxj2A8HiXqU29k06qaVTgkcraZSZVIz6JWF26Nn0l2lm007G0R267FQmbch3zM8sA_wyRxf8otfYYLgrKRLXl3woKegMs980tdw55wda2R1ci5ItJgjZ6Z2aGOOtK_k-F?purpose=inline)

**texture-analysis**

適用於 Watch Dial Surface、Metal Brushing、Engraving、Surface Roughness 的影像特徵，以及微觀紋理相似度分析。

可重用於一般 Industrial Inspection 與 Microscopy。

```
---
name: texture-analysis
description: Develop and validate image texture descriptors, surface comparison, and similarity analysis under controlled imaging conditions.
---

# Texture Analysis

## Procedure

1. Identify the physical surface and texture requirements.
2. Verify image scale, focus, orientation, and illumination.
3. Align comparable regions when required.
4. Preserve meaningful texture and frequency information.
5. Establish a reference descriptor baseline.
6. Evaluate suitable statistical, spectral, or learned features.
7. Compare repeatability across repeated acquisitions.
8. Evaluate discrimination across different surface samples.
9. Analyze sensitivity to lighting and imaging variations.
10. Measure computational cost.
11. Run texture regression tests.

## Constraints

- Do not remove relevant microtexture through excessive filtering.
- Do not confuse imaging artifacts with physical surface features.
- Keep training, calibration, and test samples independent.
- Do not claim product authenticity from unvalidated scores.

## Output

Report descriptors, similarity metrics, repeatability,
discrimination results, and failure conditions.
```

### **17.1 各個 Step 的設計原因**

|Step|設計原因|
|---|---|
|1. Physical surface|先定義真正想要量測的是加工紋理、刻字還是材料特徵。|
|2. Scale / focus|微觀紋理高度依賴 Optical Magnification 和 Focus。|
|3. Alignment|避免位置偏移被誤判成不同紋理。|
|4. Frequency information|避免 Blur、Resize 或過度 Denoising 破壞細節。|
|5. Baseline|建立可比較的原始方法。|
|6. Features|選擇 LBP、GLCM、Gabor、FFT、Wavelet 或 Deep Features。|
|7. Repeatability|同一表面重複擷取應具有合理一致性。|
|8. Discrimination|不同表面應能在適當條件下被區分。|
|9. Sensitivity|評估光照、角度、失焦造成的 Feature Drift。|
|10. Cost|確認多張高解析度 Images 的計算成本。|
|11. Regression|避免演算法修改造成舊有 Reference Data 不相容。|

### **17.2 如何設計 Texture Validation？**

對於你這種具有手錶微觀鑑定需求的系統，不能只檢查：

```
Feature extraction function executes successfully.
```

還需要評估 Same-object Repeatability 與 Different-object Discrimination。

### **Texture Similarity Score 分布**

Similarity threshold

**0.65**

False Acceptance Rate

# **10****%**

不同表面被判為相同

False Rejection Rate

# **20****%**

相同表面被判為不同

示意資料，每組 10 個比較案例。Similarity 超過或等於 Threshold 時判定為匹配，並非你實際產品的效能。

這個 Skill 可以跨不同 Texture Descriptors 重用。

更換 LBP 為 DINO-based Features，不代表需要重寫整個 Texture Analysis Skill；通常只是更新 Algorithm Implementation、References 和驗證方法。

## **18. Skill 5 — HDR Imaging**

```
.agents/skills/hdr-imaging/SKILL.md
```

```
---
name: hdr-imaging
description: Develop and validate multi-exposure HDR and exposure-fusion pipelines for controlled machine vision imaging.
---

# HDR Imaging

## Procedure

1. Identify the required imaging and measurement objectives.
2. Inspect source exposures and acquisition metadata.
3. Verify pixel format and intensity response.
4. Check frame alignment and acquisition consistency.
5. Identify saturated and underexposed regions.
6. Evaluate suitable HDR or exposure-fusion methods.
7. Preserve source frames and exposure information.
8. Generate the required analysis and display outputs.
9. Validate detail recovery and downstream measurements.
10. Measure acquisition and processing latency.
11. Run HDR and affected inspection regression tests.

## Constraints

- Do not overwrite raw source frames.
- Do not assume unknown exposure metadata.
- Do not use display tone mapping as a quantitative measurement
  transform unless it has been validated.
- Do not change physical camera settings without authorization.

## Output

Report exposure parameters, method, image quality,
alignment errors, latency, and downstream validation results.
```

### **18.1 每個 Step 的設計原因**

|Step|設計原因|
|---|---|
|1. Imaging objectives|先確定 HDR 是為了人眼觀看，還是為了定量量測。|
|2. Exposure metadata|確保每張影像具有相應的 Exposure Time、Gain 等資訊。|
|3. Intensity response|確認 Sensor Output、Gamma、Bit Depth 和 Camera Response。|
|4. Alignment|避免不同 Exposure Images 產生 Ghosting。|
|5. Saturation|找出過曝及曝光不足的區域。|
|6. HDR methods|選擇 Radiance Reconstruction 或 Exposure Fusion。|
|7. Preserve frames|原始影像是後續鑑定與驗證的重要依據。|
|8. Analysis / display|分開供演算法分析及供 UI 顯示的影像。|
|9. Validate details|確認 HDR 不會改變重要邊界、尺寸及微觀紋理。|
|10. Latency|HDR 可能增加 Capture Time 和 Processing Time。|
|11. Regression|驗證 OCR、Segmentation、Texture Analysis 是否受到影響。|

### **18.2 HDR 在 Watch Inspection 的影像處理架構**

曝光與影像處理示意。分析用影像應採經過量測驗證的表示方式，不應直接假設顯示用 Tone Mapping 可以用於定量分析。

例如 OpenCV 的 Debevec、Robertson 和 Mertens Methods 可以作為不同候選方法，但 Mertens Exposure Fusion 與 Radiometric HDR Reconstruction 並不完全相同。

OpenCV Documentation

在你的 Watch Inspection Project 裡，這些技術差異應放進：

```
hdr-imaging/references/hdr-methods.md
```

而不是建立 `debevec-skill`、`mertens-skill`、`robertson-skill` 三個高度重複的 Skills。

## **19. Skill 6 — Auto-focus Development**

這是你的 Watch Inspection System 中特別重要的 Imaging Skill。

你先前規劃的系統包含高解析度 Industrial Cameras、Liquid Lens、精密運動控制及距離感測等元件。因此 Auto-focus 不只是呼叫 OpenCV 計算 Sharpness，而是包含 Optical、Algorithm 和 Hardware Integration 的完整流程。

```
.agents/skills/autofocus-development/SKILL.md
```

```
---
name: autofocus-development
description: Develop and validate autofocus algorithms using recorded focus stacks, image sharpness metrics, and approved focus-control interfaces.
---

# Autofocus Development

## Procedure

1. Identify the optical setup and focus requirements.
2. Load recorded focus stacks and acquisition metadata.
3. Select representative focus evaluation ROIs.
4. Evaluate suitable focus metrics.
5. Analyze metric stability across focus positions.
6. Compare candidate focus search strategies.
7. Implement the algorithm against a mock focus controller.
8. Validate repeatability and failure handling offline.
9. Measure focus accuracy and convergence time.
10. Perform hardware validation only after explicit approval.
11. Run autofocus and downstream imaging regression tests.

## Constraints

- Use recorded data or simulation by default.
- Respect approved motion and optical limits.
- Do not bypass safety interlocks.
- Do not issue physical motion commands without authorization.
- Stop on invalid sensor data or unsafe device states.

## Output

Report the focus metric, search strategy, focus curves,
accuracy, repeatability, latency, and failure cases.
```

### **19.1 逐步解析**

|Step|設計原因|
|---|---|
|1. Optical setup|確認是 Mechanical Z Stage、Liquid Lens 或其他 Focus Control。|
|2. Recorded stacks|使用已擷取的 Focus Sweep Dataset 離線開發。|
|3. ROI|避免無紋理背景影響 Focus Score。|
|4. Focus metrics|比較 Variance of Laplacian、Tenengrad、Brenner 等。|
|5. Metric stability|確認 Focus Curve 是否有足夠辨識能力。|
|6. Search strategy|比較 Full Sweep、Coarse-to-fine、Hill Climbing 等。|
|7. Mock controller|不需要實際移動機械設備就能測試 Algorithm。|
|8. Repeatability|檢查 Noise、Invalid Frames、Multiple Peaks 等問題。|
|9. Accuracy and time|同時評估最佳焦點選擇和搜尋耗時。|
|10. Hardware validation|只有在授權及安全條件符合時才操作實體設備。|
|11. Regression|確認下游 OCR、Texture、Segmentation 未受到負面影響。|

### **19.2 Auto-focus Algorithm 的具體例子**

假設你已擷取不同 Focus Positions 的影像。

### **Focus Curve — Sharpness vs. Position**

Focus Position

**0** **µm**

Focus Score

# **77**

Distance from simulated best focus

# **20** **µm**

這是合成的單峰 Focus Curve，僅供理解搜尋演算法；Slider 不會控制實體設備，範圍也不是設備安全限位。

透過這種離線 Dataset，你可以要求 Agent：

```
Use $autofocus-development to compare Variance of
Laplacian and Tenengrad on recorded crown focus stacks.

Compare focus repeatability and convergence time.

Use mock controllers only.
Do not operate physical hardware.
```

這個工作只需要原始 Focus Images、Metadata 和模擬的 Focus Controller，不需要讓 AI 直接操作 Zaber Motion Stage。

### **19.3 是否要拆成不同 Autofocus Skills？**

|功能|建議位置|
|---|---|
|Variance of Laplacian|`references/focus-metrics.md`|
|Tenengrad|同一份 References|
|Full Sweep / Hill Climbing|`references/search-strategies.md`|
|Liquid Lens Control|Camera / Focus Hardware Adapter|
|Z Stage Control|Motion Control Adapter|
|Laser-assisted Focus|特定的 Domain Reference 或較大型獨立 Workflow|
|Autofocus Evaluation|`scripts/evaluate_focus.py`|
|真實設備驗證|`hardware-integration-testing` Skill|

因此 Autofocus Skill 可以同時支援不同 Focus Hardware，但底層控制必須由核准的 Hardware API 負責。

## **20. Skill 7 — Auto-white-balance / ISP Color Calibration**

這裡對你的實際產品有一個重要區分：你之前規劃的部分相機使用 Monochrome Sensors。

**Mono Camera 本身沒有 RGB Channels，因此不適用一般意義上的 Auto-white-balance。**

對於 Mono Camera，需要的可能是：

- Auto-exposure。
    
- Black-level Correction。
    
- Flat-field Correction。
    
- Gain Normalization。
    
- Illumination Uniformity Correction。
    
- Photometric Calibration。
    

如果另一個 Camera 使用 Bayer Color Sensor 或 RGB Output，才需要 Color White Balance。

```
.agents/skills/auto-white-balance/SKILL.md
```

```
---
name: auto-white-balance
description: Develop and validate white-balance and color-normalization methods for color machine vision cameras.
---

# Auto White Balance

## Procedure

1. Verify that the camera produces color image data.
2. Inspect Bayer pattern, channel order, and ISP settings.
3. Load approved neutral or color reference targets.
4. Establish the baseline color response.
5. Evaluate suitable white-balance methods.
6. Estimate and apply approved channel gains.
7. Validate neutral response and color error.
8. Check saturation, clipping, and temporal stability.
9. Evaluate downstream inspection consistency.
10. Run color-processing regression tests.

## Constraints

- Skip white balance for monochrome sensors.
- Avoid uncontrolled automatic adjustments during quantitative
  acquisition.
- Do not modify physical camera settings without authorization.
- Preserve raw image data and calibration metadata.

## Output

Report channel gains, color metrics, stability,
camera configuration, and downstream validation results.
```

### **20.1 每個 Step 的用途**

|Step|設計原因|
|---|---|
|1. Color data|避免錯誤地將 AWB 套用到 Mono Camera。|
|2. Bayer / channel order|避免 RGB/BGR 和 Demosaicing 設定錯誤。|
|3. Reference targets|使用 Gray Card 或適當 Color Target。|
|4. Baseline|比較修正前的 Color Response。|
|5. Methods|評估 Gray World、White Patch、Reference-based Correction。|
|6. Channel gains|依演算法調整 R、G、B Channels。|
|7. Validation|使用 Neutral Error、Color Difference，例如 Delta E。|
|8. Stability|避免每張影像產生不同的 Color Normalization。|
|9. Downstream tasks|確認 Color Correction 不會破壞後續分析。|
|10. Regression|驗證不同 Lighting Conditions 與 Reference Images。|

對於量測型 Machine Vision System，我會優先考慮固定且可重現的 Calibration Profile，而不是讓 Camera Continuous Auto-white-balance 不斷改變影像。

尤其手錶金屬表面的色彩或反射特徵本身可能就是待分析訊號，不能在沒有驗證的情況下任意正規化。

## **21. Skill 8 — Camera Calibration**

```
.agents/skills/camera-calibration/SKILL.md
```

```
---
name: camera-calibration
description: Develop and validate geometric camera calibration and physical measurement accuracy for machine vision systems.
---

# Camera Calibration

## Procedure

1. Identify the camera, lens, resolution, and optical configuration.
2. Determine the required calibration type.
3. Load approved calibration targets and image datasets.
4. Verify calibration target dimensions and units.
5. Detect calibration features and reject invalid observations.
6. Estimate the required camera parameters.
7. Evaluate reprojection or fitting errors.
8. Validate calibration using independent measurement targets.
9. Evaluate accuracy across the working field and focus range.
10. Version the calibration artifacts and metadata.
11. Run calibration and measurement regression tests.

## Constraints

- Do not overwrite approved calibration files.
- Do not mix incompatible camera or lens configurations.
- Do not assume pixel-to-micron conversion is globally constant.
- Do not modify production calibration without approval.

## Output

Report calibration parameters, error statistics,
measurement accuracy, validity conditions, and artifact versions.
```

### **21.1 每個 Step 的設計原因**

|Step|設計原因|
|---|---|
|1. Camera configuration|同一台 Camera 使用不同 Lens、ROI、Resolution 可能需要不同 Calibration。|
|2. Calibration type|區分 Intrinsic、Extrinsic、Distortion、Pixel Scale、Stage Mapping。|
|3. Calibration target|使用核准的 Checkerboard、Dot Grid 或 Metrology Target。|
|4. Dimensions and units|防止將 mm、µm 或 Pixels 混淆。|
|5. Detect features|找出可靠的 Corners、Dots 或標定點。|
|6. Estimate parameters|計算 Intrinsic Matrix、Distortion Coefficients 或其他參數。|
|7. Fitting errors|檢查 Calibration Model 與觀測點的吻合程度。|
|8. Independent targets|避免只在 Calibration Dataset 上證明準確。|
|9. Field accuracy|評估 FOV 不同位置、不同焦距或工作距離的誤差。|
|10. Version artifacts|記錄 Camera Serial、Lens、Resolution、Calibration Date。|
|11. Regression|確認最終 Physical Measurements 仍符合要求。|

### **21.2 Camera Calibration 與 Pin Ring Concentricity 的關係**

### **Pin Ring Concentricity Measurement**

兩個圓心的距離需要透過有效的 Calibration Model 轉換成物理量測值。

### **Pixel-to-Micron 量測範例**

Δx

**3** **pixels**

Δy

**4** **pixels**

Calibrated scale

**2.0** **µm/pixel**

Center Distance

# **5.00** **px**

Physical Center Offset

# **10.00** **µm**

\[ d_{\mu m}=\sqrt{\Delta x^2+\Delta y^2}\cdot s \]

假設局部具有均勻且等向性的 Pixel Scale，並已適當處理光學失真。數值僅為示意，並非實際相機標定結果。

這代表即使你的 Segmentation 和 Circle Fitting Algorithms 都沒有改變，只要 Camera Calibration 改變，就可能造成 Pin Ring Concentricity Measurement Regression。

因此 Camera Calibration 的 Regression Suite 應該包含受到影響的 Downstream Measurements。

這也是為什麼大型 Computer Vision Systems 需要 Cross-module Regression Testing。

## **22. Skill 9 — Camera Hardware Integration**

這個 Skill 專門處理 Camera SDK、Hardware API、Image Acquisition 和 Driver Integration。

例如你先前規劃的 Industrial Cameras、PoE / GigE Imaging、GenICam Feature Control 等。

它和 `camera-calibration` 是不同的 Skill：

|Skill|主要責任|
|---|---|
|camera-calibration|確保 Camera 的幾何與物理量測準確。|
|camera-integration|確保 Camera 能穩定、安全、正確地連接及擷取影像。|
|autofocus-development|確保可以找到適當焦點。|
|hdr-imaging|確保多曝光影像正確合成。|

檔案：

```
.agents/skills/camera-integration/SKILL.md
```

```
---
name: camera-integration
description: Develop, debug, and validate industrial camera interfaces, acquisition pipelines, SDK integration, and device error handling.
---

# Camera Hardware Integration

## Procedure

1. Identify the approved camera model, SDK, and interface.
2. Read the device specification and supported features.
3. Inspect the existing camera abstraction and API contracts.
4. Identify acquisition states and required configuration.
5. Validate pixel format, image dimensions, and buffer handling.
6. Implement device-independent interfaces where appropriate.
7. Use mock or recorded camera data for development.
8. Validate timeouts, disconnects, and incomplete frames.
9. Verify thread safety and device resource cleanup.
10. Perform approved physical-device validation.
11. Run camera integration and acquisition regression tests.

## Constraints

- Do not assume all cameras support identical features.
- Do not connect to physical devices without authorization.
- Do not change firmware, network configuration, or persistent
  device settings without explicit approval.
- Do not bypass acquisition or safety limits.
- Do not silently discard acquisition failures.

## Output

Report API changes, supported device capabilities,
acquisition evidence, failure handling, and remaining risks.
```

### **22.1 每個 Step 的設計原因**

|Step|設計原因|
|---|---|
|1. Camera model / SDK|不同廠牌、SDK 和介面可能具有不同操作方式。|
|2. Supported features|GenICam Feature 是否存在、可讀或可寫，必須根據實際裝置確認。|
|3. Abstraction|保持上層 Imaging Pipeline 不依賴特定 Camera SDK。|
|4. Acquisition states|定義 Connect、Configure、Start、Capture、Stop、Disconnect。|
|5. Buffer handling|避免錯誤 Pixel Format、Stride、Buffer Lifetime、Incomplete Frame。|
|6. Interfaces|讓真實 Camera、Mock Camera 和 Replay Camera 可以共用 API。|
|7. Recorded data|在沒有實體硬體時仍然可以開發。|
|8. Failure handling|測試網路中斷、Timeout、Frame Corruption。|
|9. Thread safety|防止多 Camera Pipeline 出現 Race Conditions 或 Memory Leaks。|
|10. Hardware validation|在受控設備環境中進行實際驗證。|
|11. Regression|確認 Driver 修改沒有破壞原有 Imaging Pipeline。|

### **22.2 Senior Engineer 應如何設計 Camera Abstraction？**

### **Hardware Abstraction Layer（HAL）**

**Watch Inspection Pipeline**

HDR · Autofocus · Calibration · Segmentation

**CameraInterface**

connect() · configure() · capture() · close()

**RealCamera**

Vendor SDK / GenICam

**ReplayCamera**

Recorded Images

**MockCamera**

Synthetic Responses

AI Agents 預設使用 ReplayCamera 或 MockCamera 進行開發和測試。只有在取得授權及安全條件符合時，才使用 RealCamera。

例如：

```
from typing import Protocol

import numpy as np


class CameraInterface(Protocol):

    def connect(self) -> None:
        ...

    def configure(self, settings: dict) -> None:
        ...

    def capture(self) -> np.ndarray:
        ...

    def close(self) -> None:
        ...
```

你可以有三種不同的 Implementation：

```
RealCamera(CameraInterface)
ReplayCamera(CameraInterface)
MockCamera(CameraInterface)
```

這樣同一個 HDR Pipeline 或 Autofocus Algorithm 可以使用不同 Camera Backend 進行測試。

上述 Interface 是簡化示範。正式的 Industrial Camera API 還應處理 Frame Metadata、Pixel Format、Timestamp、Sequence ID、Buffer Ownership 和錯誤狀態等。

這種 Software Architecture 可以大幅提升 AI Agent 開發 Hardware-related Code 時的可測試性。

## **23. Skill 10 — Hardware Integration Testing**

你的 Watch Inspection System 不只有 Camera，還涉及 Motion Stage、Rotary Stage、Lighting Controller、Distance Sensor、Liquid Lens 和 Safety Interlock。

這些都具有 Physical Side Effects，因此不能完全使用一般 Software Agent 的開發方式。

```
.agents/skills/hardware-integration-testing/SKILL.md
```

```
---
name: hardware-integration-testing
description: Plan and validate hardware-software integration using mocks, simulation, recorded data, and explicitly authorized physical-device tests.
---

# Hardware Integration Testing

## Procedure

1. Identify the affected devices and approved operating limits.
2. Inspect hardware interfaces and safety requirements.
3. Define the permitted test scope and execution environment.
4. Run unit tests against mock devices.
5. Run integration tests using simulation or recorded data.
6. Test timeout, disconnect, invalid-data, and fault handling.
7. Prepare an explicit physical-device test plan if required.
8. Obtain required human authorization.
9. Verify device identity, safety state, and exclusive access.
10. Execute only the approved hardware test procedure.
11. Stop on faults, invalid states, or safety violations.
12. Record test evidence and restore approved device states.

## Constraints

- Physical-device execution is disabled by default.
- Never bypass emergency stops or safety interlocks.
- Never expand motion or electrical limits autonomously.
- Do not continue automatically after a safety-related fault.
- Do not perform unapproved firmware or persistent settings changes.
- Mark unavailable hardware verification as BLOCKED.

## Output

Report test mode, device identity, approved scope,
executed checks, fault evidence, and verification status.
```

### **23.1 每個 Step 的設計原因**

|Step|設計原因|
|---|---|
|1. Devices and limits|確認這次涉及 Camera、Motion、Lighting 或其他設備。|
|2. Safety requirements|先了解 Interlock、Emergency Stop、Limit Switch 等規範。|
|3. Test scope|明確區分允許的設備、測試項目與執行環境。|
|4. Mock tests|測試 Driver Logic，而不操作真實硬體。|
|5. Simulation|驗證不同設備的協作流程。|
|6. Fault handling|測試 Disconnect、Timeout、Invalid Sensor Data。|
|7. Hardware test plan|事先提出實際測試範圍。|
|8. Human authorization|不得由 Agent 自行授權 Physical Operation。|
|9. Safety state|確認設備識別、互鎖狀態和沒有其他 Agent 同時控制設備。|
|10. Approved procedure|只能執行已核准的硬體測試。|
|11. Stop on faults|出現異常時停止測試，不繼續無限制 Retry。|
|12. Evidence / restoration|保留紀錄，並依核准程序恢復設備狀態；故障後不能任意重新啟動。|

### **23.2 Software Testing、Simulation、Hardware-in-the-loop 的差別**

|測試方式|真實硬體|主要驗證內容|建議執行時機|
|---|---|---|---|
|Unit Test|不需要|Individual Functions / Classes|每次 PR|
|Mock Device Test|不需要|Camera SDK Interface、Error Handling|每次 PR|
|Replay Test|不需要|使用原始影像及 Sensor Logs 重播|每次 PR|
|Simulation|不需要或部分使用|Device Sequence、Motion Logic|每次相關修改|
|Hardware-in-the-loop (HIL)|部分或全部真實硬體|真實控制、Timing、Device Response|受控、核准後|
|Full System Acceptance|全部必要硬體|完整手錶擷取、分析和交付流程|Release 前|

### **23.3 Motion Control 是否要獨立建立 Skill？**

**建議要。**

因為 Motion Control 與 Camera Integration 有不同的 Failure Modes 和 Safety Requirements。

例如：

```
motion-control-integration/
├── SKILL.md
├── references/
│   ├── device-api.md
│   ├── coordinate-systems.md
│   └── fault-handling.md
└── scripts/
    └── validate_simulated_motion.py
```

但以下資訊應由經核准的 Device Configuration 和實際 Hardware Safety System 管理，而非寫死在 Generic Skill：

|資訊|建議存放位置|
|---|---|
|軸向 Soft Limits|`config/devices/motion_limits.yaml`|
|Travel Range|Device-specific Configuration|
|Collision Constraints|Safety Controller / Validated Motion Policy|
|Emergency Stop|實體安全電路及核准的控制系統|
|Device Home State|Hardware Controller|
|AI Agent 權限|Execution Harness|
|Human Approval|Hardware Test Authorization|

### **AI Agent 與硬體之間的安全控制架構**

**Codex Agent**

Hardware Integration Skill

**Authorized Hardware Tool Gateway**

Permission · Allowed Operations · Exclusive Lock

**Validated Device Controller**

State Validation · Motion Limits · Fault Handling

**Physical Devices**

Camera · Motion · Lighting

**Independent Safety System**

E-stop · Interlock · Limits

這個架構中：

- Skill 告訴 Agent 應該如何工作。
    
- Hardware Gateway 決定 Agent 有權執行哪些操作。
    
- Device Controller 進行實際控制和狀態驗證。
    
- Independent Safety System 不依賴 LLM 是否遵守 Instructions。
    

**不要將 AI Agent 或 SKILL.md 當成實體設備的 Safety Controller。**

## **24. Skill 11 — Watch Inspection Development Workflow**

前面的 Skills 都是在處理某一類技術能力。

現在可以建立一個高層級的 Skill，負責協調整個 Watch Inspection Feature 的開發。

```
.agents/skills/watch-inspection-workflow/SKILL.md
```

```
---
name: watch-inspection-workflow
description: Coordinate development and validation of watch inspection features involving multiple image views, imaging pipelines, computer vision algorithms, and hardware interfaces.
---

# Watch Inspection Development Workflow

## Procedure

1. Read the current issue and approved acceptance criteria.
2. Identify affected watch views and inspection tasks.
3. Load the relevant inspection recipes and reference data.
4. Identify affected acquisition and analysis dependencies.
5. Delegate planning to the planner agent.
6. Select the required domain skills.
7. Define approved file ownership and verification scope.
8. Obtain required implementation approval.
9. Delegate implementation and independent test development.
10. Integrate the approved changes.
11. Run targeted and affected downstream regression tests.
12. Perform independent code review.
13. Execute required verification on the integrated revision.
14. Report software, algorithm, and hardware validation status.
15. Prepare the pull request when authorized.

## Skill Routing

- Segmentation: image-segmentation
- Text analysis: ocr-analysis
- Surface features: texture-analysis
- HDR: hdr-imaging
- Focus: autofocus-development
- Calibration: camera-calibration
- Camera SDK: camera-integration
- Physical-device tests: hardware-integration-testing

## Constraints

- Do not modify unrelated watch inspection modules.
- Do not operate physical devices without authorization.
- Do not weaken verification or change approved reference data.

## Output

Return affected views, selected skills, changed modules,
test evidence, review findings, and remaining blockers.
```

### **24.1 這個 Skill 有什麼特別？**

這是一個 **Composite Workflow Skill / Orchestration Skill**。

它不是自己包含所有 Computer Vision Algorithms 的詳細 Instructions，而是根據 Issue 決定需要參考哪些 Domain Skills、委派哪些 Agent 和使用哪些 Tools。

|Step|用途|
|---|---|
|1–3|取得 Task Context、View Registry 和 Reference Data。|
|4|建立 Impact Analysis，確認哪些下游功能可能受到影響。|
|5|委派 Planner 進行設計。|
|6|選擇相關 Skills。|
|7–8|確認 File Scope 和 Human Approval。|
|9–10|多 Agent 分工及整合。|
|11|執行 Targeted / Downstream Regression Testing。|
|12|Independent Review。|
|13|由 Verifier 執行必要驗證。|
|14|分開回報 Software、Algorithm、Hardware 的驗證狀態。|
|15|經授權後準備 PR。|

`Skill Routing` 在這裡仍然是給 Agent 的自然語言指引，不是 Codex 保證會執行的函式呼叫或 State Machine。

如果你需要強制所有 Subagents 都使用指定 Skills、按照固定順序執行，就應由 Task Specification、Programmatic Orchestrator 和 Output Validation 進一步控制。

## **25. Skill 12 — Full Watch Inspection Regression**

這個 Skill 對應你一開始問的：

> Skills 是否可以是一個完整的 Regression Test？

可以設計這樣的 Regression Workflow Skill。

```
.agents/skills/watch-inspection-regression/
├── SKILL.md
├── references/
│   ├── regression-matrix.md
│   └── quality-gate-policy.md
└── scripts/
    └── run_regression.py
```

`SKILL.md`：

```
---
name: watch-inspection-regression
description: Execute and analyze watch inspection regression suites covering software correctness, image-analysis accuracy, performance, and authorized hardware verification.
---

# Watch Inspection Regression

## Procedure

1. Identify the exact source revision and configuration versions.
2. Identify the changed modules and affected inspection tasks.
3. Load the approved regression dataset manifest.
4. Select the required regression suite.
5. Execute the documented deterministic test runner.
6. Validate that mandatory test cases were actually executed.
7. Compare algorithm metrics with approved baselines.
8. Compare runtime and memory against approved budgets.
9. Analyze new failures, skipped checks, and missing evidence.
10. Run authorized hardware verification when required.
11. Generate the regression report.
12. Return PASS, FAIL, or BLOCKED.

## Constraints

- Do not modify source code or test assertions during verification.
- Do not change ground truth, baselines, or thresholds.
- Do not report skipped mandatory checks as passing.
- Do not operate physical hardware without authorization.
- Do not merge or release automatically.

## Output

Return revision, dataset version, executed test inventory,
accuracy metrics, performance metrics, failures, and status.
```

### **25.1 每個 Step 的設計原因**

|Step|主要目的|
|---|---|
|1. Revision / configuration|確保知道實際測試的是哪個 Code、Model、Calibration Version。|
|2. Impact analysis|確定此次修改影響哪些 Watch Views。|
|3. Dataset manifest|確保使用核准版本的影像與標註。|
|4. Test selection|決定 Targeted、Selective 或 Full Regression。|
|5. Test runner|使用確定性程式執行，而不是讓 Agent 自行宣稱 PASS。|
|6. Test inventory|防止測試未被 Discovery、被 Skip 或遺漏。|
|7. Accuracy metrics|評估 IoU、CER、Concentricity Error、Texture Metrics 等。|
|8. Performance|評估 CPU、GPU、Memory、Latency、Throughput。|
|9. Failure analysis|區分 Existing Failures、New Regressions 和環境問題。|
|10. Hardware|必要時經授權執行 Hardware Tests。|
|11. Report|保存完整 Regression Evidence。|
|12. Status|提供統一的 Quality Gate Status。|

### **25.2 Regression Testing 應包含哪些量化指標？**

以下是建議的 Metrics，不是你產品已核准的驗收門檻。

|Module|Accuracy / Correctness Metrics|Performance / Stability Metrics|
|---|---|---|
|Segmentation|IoU、Dice、Boundary Error|Latency、Peak Memory|
|Crown Dots|Dot Count Accuracy、Center Error|Processing Time|
|Pin Ring|Center Offset Error、Radius Error|Measurement Repeatability|
|OCR|CER、WER、Exact Match|Recognition Latency|
|Texture Analysis|FAR、FRR、Similarity Separation|Feature Extraction Time|
|HDR|Detail Recovery、Clipping、Registration Error|Capture + Merge Time|
|Autofocus|Focus Position Error、Repeatability|Convergence Time|
|Camera Calibration|Reprojection Error、Physical Measurement Error|Calibration Stability|
|Camera Acquisition|Complete Frame Rate、Metadata Correctness|Frame Rate、Timeout Rate|
|Motion Control|Position Error、Sequence Correctness|Settling Time、Fault Recovery|
|Full Watch Pipeline|Inspection Result Consistency|Total Inspection Time、Memory|

# **Part VI：Senior Engineer 如何整合 Skills、Multi-Agent 和 CI/CD？**

## **26. 完整案例：改善 Crown Dot Segmentation**

假設你現在收到一個 Issue：

```
Issue #128

Crown dot detection fails on highly reflective
watch surfaces.

The current segmentation algorithm produces
false-positive dot detections under specular reflection.
```

你希望 AI Agents 自動協助分析、開發、測試和審查。

### **26.1 你需要修改哪些 Skills？**

如果前面設計的 Skills 已經建立完成，這次通常不需要修改任何 Skill。

你只需要提供 Task Prompt：

```
Use $watch-inspection-workflow to resolve Issue #128.

Problem:
Specular reflections cause false-positive crown dot detections.

Use the following skills:
- $debug-workflow
- $watch-crown-dot-inspection
- $image-segmentation
- $testing-workflow
- $code-review
- $watch-inspection-regression

Requirements:
1. Reproduce failures using recorded crown images.
2. Establish the current algorithm baseline.
3. Identify the root cause of false-positive detections.
4. Evaluate suitable segmentation improvements.
5. Preserve performance and existing watch reference behavior.
6. Create independent regression tests.
7. Validate results across affected crown datasets.

Do not modify unrelated modules.
Do not modify approved reference annotations.
Do not operate physical hardware.
Do not commit, push, merge, or release without approval.
```

這個 Task Prompt 對應的 Multi-Agent System 如下：

### **Issue #128 — Multi-Agent Development Workflow**

**Human Engineer / Issue #128**

False-positive crown dot detection

**Orchestrator**

watch-inspection-workflow + debug-workflow

**Planner Agent**

分析反光來源、比較可行演算法、定義測試範圍及 Acceptance Criteria。

Skills: image-segmentation, watch-crown-dot-inspection

**Human Approval**

**Tester Agent — RED**

建立反光影像 Regression Test，證明原始演算法產生 False Positives。

Skills: testing-workflow, watch-crown-dot-inspection

**Implementer Agent — GREEN**

分析反光區域、改善 Segmentation 或 Candidate Filtering。

Skills: image-segmentation, watch-crown-dot-inspection

**Independent Reviewer**

確認演算法正確性、一般化能力、複雜度及測試充分性。

Skills: code-review, image-segmentation

**Verifier Agent**

執行 Crown Regression、Affected Watch Tests、Performance Benchmark。

Skills: watch-inspection-regression, performance-analysis

**Deterministic Quality Gate**

FAIL

Fix Loop / Escalation

PASS

Prepare PR + CI

### **26.2 Agent 與 Skill 的對應關係**

|Agent|主要 Skills|輸出|
|---|---|---|
|Orchestrator|watch-inspection-workflow、debug-workflow|工作分配與流程狀態|
|Planner|image-segmentation、crown-dot-inspection|Implementation Plan|
|Tester|testing-workflow、crown-dot-inspection|Independent Regression Tests|
|Implementer|image-segmentation、crown-dot-inspection|Production Code Changes|
|Reviewer|code-review、image-segmentation|Review Findings|
|Verifier|watch-inspection-regression|Verification Evidence|

注意到不同 Agents 可以使用同一個 Skill，但各自的責任不同。

例如 Tester 使用 `image-segmentation` 是為了理解 Mask 與 Evaluation Requirements，而 Implementer 是為了開發 Algorithm。

因此 Skill 不應自動授予任何 Agent 新的 File Write Permission。

## **27. 如何建立真正的 Regression Test Code？**

例如你的 Crown Dot Algorithm 可以採用以下測試結構：

```
tests/
├── unit/
│   └── test_crown_dot_geometry.py
├── integration/
│   └── test_crown_inspection_pipeline.py
├── regression/
│   ├── test_crown_reflection_issue_128.py
│   ├── test_crown_golden_dataset.py
│   └── test_bezel_golden_dataset.py
├── performance/
│   └── test_crown_latency.py
└── hardware/
    └── test_crown_camera_acquisition.py
```

假設使用 pytest，以下是為 Issue #128 新增的 Regression Test 示意：

```
def test_issue_128_specular_reflection(
    crown_detector,
    golden_crown_sample,
):
    image = golden_crown_sample.image
    expected_count = golden_crown_sample.dot_count

    result = crown_detector.detect(image)

    assert result.dot_count == expected_count
```

逐行解釋：

|Code|用途|
|---|---|
|`test_issue_128_specular_reflection`|將 Regression Test 與已知 Bug 關聯。|
|`crown_detector`|使用 pytest Fixture 提供待測 Detector。|
|`golden_crown_sample`|由獨立、已核准的 Dataset 提供影像及預期結果。|
|`image = ...`|讀取曾造成 Bug 的影像。|
|`expected_count = ...`|取得獨立標註的 Dot Count。|
|`result = ...`|真正執行 Production Algorithm。|
|`assert ...`|驗證辨識數量是否符合預期。|

這份 Test 只是一個起點。因為即使 Dot Count 正確，也可能找錯位置，因此正式測試還應驗證 Dot Locations、Mask 或 Geometric Error。

最重要的是，這段 Python Code 才是真正執行的 Regression Test，SKILL.md 則告訴 Tester 如何建立、執行及分析這些測試。

## **28. Skill 裡面應該直接寫入執行指令嗎？**

可以，但是建議將通用 Skill 與 Project-specific Command 分開。

例如 `watch-inspection-regression/SKILL.md` 寫：

```
Execute the regression commands defined in the
repository verification configuration.

Record exit codes, executed test counts, failed tests,
and generated evaluation reports.
```

實際命令則放入：

```
config/verification.toml
```

例如：

```
[verification.unit]
command = [
    "uv", "run", "--locked",
    "python", "-m", "pytest",
    "tests/unit", "-v"
]

[verification.regression]
command = [
    "uv", "run", "--locked",
    "python", "-m", "pytest",
    "tests/regression", "-v"
]

[verification.integration]
command = [
    "uv", "run", "--locked",
    "python", "-m", "pytest",
    "tests/integration", "-v"
]

[verification.performance]
command = [
    "uv", "run", "--locked",
    "python", "-m", "pytest",
    "tests/performance", "-v"
]
```

這是自訂 Configuration Schema，需要你的 Harness 程式讀取和執行。

它的好處是 Generic Skills 不需要知道這個 Project 使用：

```
unittest
pytest
GoogleTest
CTest
Custom C++ Test Framework
```

只需要依照 Repository Verification Configuration 操作。

## **29. 如何讓 AI Agent、Human 和 GitHub Actions 使用同一套 Regression Pipeline？**

建議建立：

```
scripts/ci/run_verification.py
```

並設計三種 Profile：

|Profile|包含內容|
|---|---|
|`fast`|Unit Tests、Lint、主要 Regression Cases|
|`full`|Unit、Integration、完整影像 Regression、Performance|
|`hardware`|核准的 Physical-device Tests|

假設該 Script 已實作這些參數，Human Engineer 在 Windows CMD 就可以輸入：

```
uv run --locked python scripts/ci/run_verification.py --profile fast
```

完整測試：

```
uv run --locked python scripts/ci/run_verification.py --profile full
```

AI Agent 可以根據 Skill 選擇執行相同指令：

```
Use $watch-inspection-regression to execute
the full verification profile.

Report failed, skipped, and missing tests.

Do not modify source code or verification thresholds.
Do not operate physical hardware.
```

GitHub Actions 也使用相同 Test Runner，例如 Workflow 中的某個 Step：

```
steps:
  - name: Execute software regression
    run: >
      uv run --locked python
      scripts/ci/run_verification.py
      --profile full
```

以上只是 CI Step 範例，不是完整可以直接部署的 Workflow；仍需要 Checkout、Setup uv、Dependency Installation、Dataset Provisioning 等設定。

### **29.1 真正應該判定 PASS 的元件是誰？**

不是 Agent。

應該由 `run_verification.py`、Test Runner、Evaluation Scripts 和 CI Quality Gate 根據以下資訊判定：

|檢查項目|判定來源|
|---|---|
|Unit Tests 是否通過|pytest Exit Code|
|是否有必要測試未執行|Test Inventory Checker|
|IoU 是否達標|Segmentation Evaluation Script|
|OCR 是否達標|OCR Evaluation Script|
|Runtime 是否達標|Benchmark Script|
|Hardware Tests 是否完成|Hardware Test Evidence|
|Dataset 是否正確|Dataset Manifest / Hash|
|Revision 是否正確|Git Commit SHA + Working Tree State|
|是否允許 Merge|GitHub Rulesets|
|是否允許 Release|Release Policy / Human Approval|

AI Agent 可以解釋 Failure、分析原因、提出修正方案，但不應擅自覆蓋客觀的 Quality Gate 結果。

# **Part VII：進階的 Skills Engineering 設計原則**

## **30. 最重要的區分：Skill 是用來開發產品，還是執行產品？**

在設計 Computer Vision / Applied AI Systems 時，這一點非常重要。

假設你的手錶檢測系統每天需要分析許多手錶，每個手錶有 90 張 Images。

不應該將 Production Pipeline 設計成：

```
Image 1
    -> LLM Agent
    -> Read Segmentation Skill
    -> Generate Segmentation Code
    -> Execute Code

Image 2
    -> LLM Agent
    -> Read Segmentation Skill
    -> Generate Segmentation Code
    -> Execute Code
```

這樣每張影像都要呼叫 LLM，會增加 Latency、Token Cost、不可預測性和驗證難度。

更適合你這類 Industrial Machine Vision Product 的方式是：

### **Development Time**

AI Agent Engineering

Human Requirements

Agent + Skills

Design + Code + Tests

Verified Software

### **Production Runtime**

Computer Vision Product

90 Watch Images

Verified CV Pipeline

CPU / GPU Processing

Inspection Results

左邊是 AI Engineering System，右邊是 Product System。

Skill 是用於協助開發、維護、優化和驗證右邊的產品，不代表右邊產品的每一次運作都要呼叫 AI Coding Agent。

除非你本來就希望產品包含 LLM-driven Adaptive Reasoning，否則兩個系統應該保持分離。

## **31. 不同種類的 Skills 可以怎麼分類？**

|Skill Type|核心用途|你的案例|
|---|---|---|
|Workflow Skill|定義完整工作程序|debug-workflow|
|Domain Knowledge Skill|提供專業知識和決策方法|image-segmentation|
|Product-specific Skill|定義產品領域特殊流程|watch-crown-dot-inspection|
|Tool-oriented Skill|定義工具或 SDK 使用方式|camera-integration|
|Verification Skill|執行及分析驗證|watch-inspection-regression|
|Orchestration Skill|協調不同 Agent 和工作流程|watch-inspection-workflow|
|Release Skill|準備及驗證交付|release-workflow|

一個 Skill 可以同時包含多種元素，這不是官方要求的固定分類，而是我們用來管理大型工程系統的設計方式。

## **32. SKILL.md、References、Scripts 和 Configuration 應該如何分工？**

假設建立一個成熟的 `image-segmentation` Skill。

```
image-segmentation/
├── SKILL.md
├── references/
│   ├── classical-methods.md
│   ├── model-based-methods.md
│   ├── method-selection.md
│   └── evaluation-metrics.md
├── scripts/
│   ├── evaluate_masks.py
│   └── visualize_masks.py
└── assets/
    └── evaluation-report-template.md
```

|元件|應該放什麼|不應該放什麼|
|---|---|---|
|SKILL.md|工作流程、決策方法、限制|所有 Algorithm Source Code|
|references/|詳細技術知識、Method Selection|每次 Issue 的新需求|
|scripts/|可重用、確定性的驗證工具|大量一次性的臨時操作|
|assets/|Report Templates、固定資源|頻繁變動的大型產品 Dataset|
|config/|ROI、Threshold、Camera Profiles|大段 Agent Role Instructions|
|src/|Production Algorithms|AI Agent 自然語言 SOP|
|tests/|Unit、Regression、Integration Tests|未經驗證的 AI Review 結論|
|docs/tasks/|每次 Issue 的需求及報告|所有跨專案共用規範|

當 Skill 內容過多時，應將詳細演算法說明移入 References，而不是不斷擴充 SKILL.md。

當某個步驟必須確定性執行時，應將其實作成 Script，而不是只用自然語言要求 AI 執行。

## **33. 如何判斷要建立新的 Skill 還是修改現有 Skill？**

### **Skill Granularity Decision Tool**

選擇你現在遇到的開發情境。

只有 ROI、曝光、Threshold 或其他參數不同

同一類功能使用不同演算法

具有特殊產品需求與獨立驗證規格

具有不同工作流程、輸入、輸出或工具

具有實體硬體、安全權限及特殊失敗模式

## **使用 Configuration**

例如 90 張不同 Watch Images 共用 Segmentation Skill，各自有 View Profile。

config/watch/view_registry.yaml

Senior Engineer 在設計 Skills 時，應考慮的不是 Skill 數量越多越好，而是：

**每個 Skill 是否具有 Cohesion（高內聚）、Low Coupling（低耦合）、Reusability（可重用性）及明確的 Inputs / Outputs。**

過度拆分 Skills 會造成 Skill Discovery、維護及工作流程組合成本。

過度集中則會造成 Context Bloat，Agent 每次都需要讀取大量無關 Instructions。

# **Part VIII：針對你目前 Project 的最終建議**

## **34. 建議分三個階段建立 Skills**

以你的 Computer Vision、Image Processing、AI Inference 和 Hardware-Software Integration 背景，我會建議不要一開始就建立 30～50 個 Skills，而是從最常使用且具有高重用價值的能力開始。

### **Phase 1 — Generic Engineering Skills**

先完成原本 Task Scheduler Project 的七個 Skills：

|Skill|重要程度|
|---|---|
|development-workflow|必要|
|debug-workflow|必要|
|testing-workflow|必要|
|code-review|必要|
|performance-analysis|必要|
|fix-ci|推薦|
|release-workflow|推薦|

這七個可以直接跨 Projects 重用。

### **Phase 2 — Computer Vision / Imaging Domain Skills**

|Skill|優先程度|適用範圍|
|---|---|---|
|image-segmentation|P1|Segmentation 開發及驗證|
|model-validation|P1|PyTorch、ONNX、TensorRT|
|geometric-measurement|P1|Circle、Ellipse、Concentricity|
|ocr-analysis|P1|Dial OCR、Character Analysis|
|texture-analysis|P1|Microtexture Inspection|
|autofocus-development|P1|Focus Algorithms|
|camera-calibration|P1|幾何及尺寸量測|
|hdr-imaging|P2|Multi-exposure Imaging|
|image-registration|P2|Alignment、Reference Matching|
|auto-exposure|P2|曝光控制|
|auto-white-balance|P3|適用於具有 Color Sensor 的系統|

### **Phase 3 — Hardware / Watch-specific Skills**

|Skill|優先程度|
|---|---|
|camera-integration|P1|
|hardware-integration-testing|P1|
|motion-control-integration|P1|
|watch-inspection-workflow|P1|
|watch-inspection-regression|P1|
|watch-crown-dot-inspection|P2|
|watch-pin-ring-inspection|P2|
|watch-bezel-analysis|P2|
|illumination-control|P2|

### **建議的 Skills 發展路線**

Phase 1 — Generic Software Engineering

**7** **Skills**

先驗證可重用的開發流程

Phase 2 — Computer Vision & Imaging

**11** **Skills**

建立專業技術能力

Phase 3 — Hardware & Watch Inspection

**9** **Skills**

建立產品及硬體專屬流程

完整擴充後的建議規模

# **27 Skills**

初期建議優先建立

# **5–7 Skills**

這 27 個是可逐步擴充的設計方向，不是必須達到的 Skill 數量。

建議先挑選具有實際 Issue 可以驗證的 Skills，確認它們能改善開發品質，再逐步增加。

## **35. 最終總結：Skills 的最佳設計方式**

你可以將整套 Agent-first Engineering System 理解為：

|元件|類比|你的 Watch Inspection 案例|
|---|---|---|
|AGENTS.md|公司與專案規範|不得覆寫 Raw Images、不得擅自操作硬體|
|Agent Configuration|工程師職位|Implementer、Tester、Reviewer|
|Generic Skills|通用工程 SOP|Debug、Testing、Code Review|
|Domain Skills|專業工程能力|Segmentation、OCR、HDR、Autofocus|
|Product Skills|產品專屬 SOP|Crown、Bezel、Pin Ring Inspection|
|Configuration|工作參數與產品規格|ROI、Camera ID、Exposure、Threshold|
|Scripts|可直接執行的工程工具|Mask Evaluation、Benchmark|
|Production Code|真正的產品實作|OpenCV、PyTorch、C++、Camera SDK|
|Tests|客觀品質驗證|Unit、Regression、HIL|
|Harness|Agent 執行及控制框架|Permissions、Routing、Retry、Quality Gate|
|CI/CD|自動化驗證與交付|GitHub Actions、PR Checks、Release|

最後回答你最初提出的幾個問題：

|問題|結論|
|---|---|
|Unit Test 是 Regression Test 的一部分嗎？|可以重疊，但兩者是不同分類維度。|
|Regression Test 是跑完整產品的所有 Unit Tests 嗎？|不限於 Unit Tests，也可以包含 Integration、Algorithm、Performance、HIL 和 E2E。|
|Regression Test 包含 Git Merge Testing 嗎？|可以在 Merge 前後執行 Regression，但 Git Merge 本身不是 Test。|
|SKILL.md 類似 BAT File 嗎？|類似可重用的工作程序，但由 AI 理解和執行，而非 CMD 直接解譯。|
|Skill 可以管理整個 Regression Suite 嗎？|可以，實際測試應由 Test Runner 負責。|
|Skill 可以管理整個 CI/CD 嗎？|可以協助操作及分析，但不能取代 CI/CD 的強制驗證機制。|
|每張 Image 都要一個 Skill 嗎？|不需要，應使用 Image Metadata 和 Configuration。|
|每種 Segmentation Algorithm 都要一個 Skill 嗎？|通常不需要，先使用 Generic Segmentation Skill + References。|
|Crown、Dial、Bezel 要不要各自有 Skill？|若具有獨立檢測流程及特殊驗證標準，值得建立。|
|Camera Hardware 要不要獨立 Skills？|建議要，並且必須搭配真正的權限及硬體安全控制。|

對於你目前的 Watch Inspection System，最有價值的長期架構是：

```
Reusable Engineering Harness
    +
Generic Engineering Skills
    +
Computer Vision Domain Skills
    +
Hardware Integration Skills
    +
Watch-specific Skills
    +
Project Configuration
    +
Deterministic Verification
```

未來即使你不再開發手錶檢測，而是回到 Microscopy Imaging、Cell Segmentation、Industrial Machine Vision、Vision Foundation Models 或其他 Applied AI Projects，絕大部分 Generic Engineering Skills、Computer Vision Skills、Camera Skills 和 Multi-Agent Harness 都可以繼續使用。

只有產品專屬的 Watch Inspection Skills、Image Recipes、Reference Templates、Dataset 和 Acceptance Criteria 需要替換。

這才是建立 Skills Architecture 的真正價值：**將你的 Computer Vision 與 Software Engineering 專業經驗，轉化為可被 AI Agents 重複使用、持續改善、版本管理及客觀驗證的工程能力。**

以上 SKILL.md、Configurations、Test Code 和 CI 範例是根據你的產品背景提出的設計，並未在你的 Moonlight V2 Repository 或實體設備上執行驗證。正式採用前，仍需要核對實際 Camera SDK、API Contracts、影像資料、硬體安全規範及品質門檻。




#### 進階SKILL.md用法指令
```
使用SKILL.md除了類似Use $debug-workflow to fix Issue #12的基本指令還有甚麼常用或進階用法指令, 譬如同時use多個skills, or使用某個skill但基於這skill做修正並使用, or 在指令加入更多特定目標, 條件, 限制等等
```
# **Codex Agent Skills：從基本呼叫到進階組合、參數化與 Multi-Agent Orchestration**

你可以將 `SKILL.md` 想成一個**可重用、可組合、可根據當前任務調整的 AI 工作流程模組（Reusable AI Workflow Module）**。

它不像傳統 Function 或 BAT File，只能接受預先定義的參數和執行固定指令。你可以透過自然語言讓 Agent 在使用 Skill 時加入新的 Context、Objectives、Constraints、Acceptance Criteria，甚至組合多個 Skills 完成一個複雜的工程任務。

例如，以下都是合理的使用方式：

```
Use $debug-workflow to fix Issue #12.
```

```
Use $debug-workflow and $testing-workflow to fix Issue #12.
```

```
Use $image-segmentation, but evaluate classical CV
methods only. Do not use deep learning.
```

```
Use $watch-inspection-regression in verification-only mode.
Do not modify any source code.
```

```
Use $debug-workflow as a starting point.
Adapt its procedure for hardware-related defects,
but do not modify the original SKILL.md.
```

不過必須區分兩件事：

- **Codex 官方支援的呼叫機制**：例如 `$skill-name`、`/skills`、Implicit Invocation。
    
- **我們自行設計的 Prompt Engineering Patterns**：例如執行部分步驟、組合 Skills、指定執行順序、傳入參數、暫時調整流程。
    

後者雖然可以透過自然語言實現，但並不代表 Codex 存在對應的固定程式語法、參數解析器或 Workflow Engine。

# **Part I：Skills 常用與進階使用方式**

## **1. 15 種 Skills Invocation Patterns**

以下整理你在 Software Engineering、Computer Vision 和 Multi-Agent Development 中最可能使用的方式。

|#|使用方式|指令範例|
|---|---|---|
|1|Explicit Invocation 明確呼叫|`Use $debug-workflow`|
|2|Implicit Invocation 自動選擇|`Investigate and fix this bug`|
|3|Multi-skill Composition 多技能組合|`Use $debug-workflow and $testing-workflow`|
|4|Sequential Execution 指定順序|`First use $debug-workflow, then $code-review`|
|5|Parallel Execution 平行委派|`Run two independent evaluations in parallel`|
|6|Conditional Execution 條件式使用|`Use $performance-analysis if latency regresses`|
|7|Parameterized Invocation 參數化|`Use $image-segmentation with target IoU >= 0.95`|
|8|Constraint Injection 加入限制|`Do not modify tests or dependencies`|
|9|Partial Execution 部分執行|`Execute only the diagnosis phase`|
|10|Temporary Adaptation 暫時調整|`Adapt the workflow for this task only`|
|11|Persistent Modification 永久修改|`Update the existing SKILL.md`|
|12|Skill Specialization 建立衍生 Skill|`Create a hardware-specific debugging skill`|
|13|Composite / Meta Skill 上層工作流程|`Use $watch-inspection-workflow`|
|14|Multi-Agent Skill Assignment|`Assign $code-review to reviewer`|
|15|Skill Evaluation & Improvement|`Evaluate and improve $debug-workflow`|

其中第 1、2 項屬於官方的 Skill Invocation 機制；第 3～15 項主要是建立在 Skill Invocation 之上的工程設計與自然語言控制方法。

根據目前 Codex 的 [Build Skills 官方文件](https://learn.chatgpt.com/docs/build-skills?kbid=111697&utm_source=chatgpt.com)，Codex 會先取得可用 Skills 的資訊，在選擇使用某個 Skill 時讀取完整的 `SKILL.md`。這種設計稱為 Progressive Disclosure，可以減少不必要的 Context 使用。

ChatGPT Learn

## **2. 先理解 Skill 和 Task Prompt 之間的關係**

**SKILL.md**

Reusable Workflow

Reproduce bug  
Identify root cause  
Create regression test  
Fix implementation  
Verify results

**Task Prompt**

Task-specific Instructions

Fix Issue #12  
Crown images only  
Use OpenCV  
Latency ≤ 100 ms  
No hardware operation

**AI Agent**

結合 Skill、Task Prompt、Repository Instructions 與執行環境

**Task-specific Execution Plan**

符合本次任務的實作、測試、審查及驗證流程

你可以類比成 Python Function：

```
debug_workflow(    issue=12,    target_module="crown_segmentation",    allowed_methods=["opencv"],    max_latency_ms=100,    allow_hardware=False,)
```

但這只是概念上的類比。Codex 並不會自動將自然語言轉換成具有嚴格型別檢查的 Python Function Parameters。

若需要真正的參數驗證與強制執行，就必須另外建立 Scripts、Configuration Schema 或 Programmatic Harness。

# **Part II：基本呼叫、組合及執行順序**

## **3. Explicit vs. Implicit Invocation**

### **3.1 明確指定 Skill（推薦）**

在 Windows CMD 進入 Repository：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule"

codex
```

進入 Codex 互動介面之後，輸入：

```
Use $debug-workflow to fix Issue #12.
```

也可以使用：

```
/skills
```

或輸入 `$` 選擇可用的 Skill。

### **3.2 讓 Agent 自動選擇 Skill**

```
Investigate why execution_order() returns inconsistent
results when called repeatedly.

Reproduce and fix the defect.
```

Codex 可能自行選擇 `debug-workflow`。

不過對於正式工程任務，我比較推薦明確指定 Skill，尤其是：

- 特定的 Testing Workflow。
    
- 重要的 Code Review。
    
- 複雜的 Computer Vision Algorithm 開發。
    
- Hardware Integration。
    
- Release Verification。
    

另外，Codex CLI 自 0.176.0 起，預設初始 Skill 清單不再包含完整的 Description，因此清楚的 Skill Name 和明確呼叫更加重要。

ChatGPT Learn

## **4. 同時使用多個 Skills（Multi-skill Composition）**

這是你未來最常使用的進階方式之一。

### **Example A：一般 Software Engineering Bug Fix**

```
Use $debug-workflow, $testing-workflow, and $code-review
to fix Issue #12.

Preserve existing public APIs.
Report regression test results and review findings.
```

三個 Skills 各自提供不同能力：

|Skill|負責的工作|
|---|---|
|`$debug-workflow`|Bug Reproduction、Root Cause Analysis、Fix|
|`$testing-workflow`|Test Design、Test Execution、Coverage|
|`$code-review`|Correctness、Security、Maintainability Review|

### **Example B：Computer Vision Segmentation**

假設你現在要改善手錶 Crown Dots 的辨識。

```
Use $watch-crown-dot-inspection,
$image-segmentation,
$performance-analysis,
and $testing-workflow.

Improve crown dot detection on highly reflective surfaces.

Use recorded images and approved annotations.
Preserve existing detection accuracy on other watch models.
```

watch-crown-dot-inspection

產品需求、圓點數量、形狀及位置

image-segmentation

Mask 產生、演算法選擇與驗證

performance-analysis

Profiling、Latency、Memory

testing-workflow

Ground Truth、Regression Tests

**Codex Agent**

整合四種工程能力

**Crown Dot Algorithm Improvement**

Accuracy + Robustness + Performance + Regression Evidence

但要注意：**使用四個 Skills 不代表自動啟動四個 Agents。**

一個 Agent 可以同時使用多個 Skills；多個 Agents 也可以共用同一個 Skill。

## **5. 指定 Skills 的執行順序（Sequential Execution）**

單純輸入：

```
Use $debug-workflow and $testing-workflow and $code-review.
```

Agent 可能自行決定執行順序。

如果你希望更加明確，可以寫：

```
Fix Issue #12 using the following workflow.

Phase 1:
Use $debug-workflow to reproduce the bug
and identify the root cause.

Phase 2:
Use $testing-workflow to create a failing regression test.

Phase 3:
Implement the minimal source-code fix.

Phase 4:
Run the regression test and existing test suite.

Phase 5:
Use $code-review to independently review the changes.

Phase 6:
Use $watch-inspection-regression to verify
the integrated revision.

Do not proceed to the next phase if a mandatory
prerequisite has failed.
```

**Phase 1 — Diagnosis**

debug-workflow

Prerequisite satisfied

**Phase 2 — Test Design**

testing-workflow · RED

Prerequisite satisfied

**Phase 3 — Implementation**

Production Code Fix

Prerequisite satisfied

**Phase 4 — Testing**

GREEN + Existing Tests

Prerequisite satisfied

**Phase 5 — Independent Review**

code-review

Prerequisite satisfied

**Phase 6 — Verification**

watch-inspection-regression

這種方式很接近傳統 Software Engineering 的 Workflow Pipeline。

但這仍然是 Prompt-based Orchestration。如果需要保證 Phase 2 沒完成就絕對不會進入 Phase 3，應該由 Python State Machine 或其他 Programmatic Harness 強制執行。

## **6. 平行執行 Skills（Parallel Execution）**

例如你想比較三種 Segmentation Approaches：

```
Use $image-segmentation to evaluate three candidate
segmentation approaches.

Spawn three independent subagents and assign:

Agent A:
Evaluate Otsu thresholding and morphology.

Agent B:
Evaluate adaptive thresholding and contour filtering.

Agent C:
Evaluate watershed segmentation.

Use the same approved dataset and evaluation metrics.

Each agent must work in an isolated workspace
or remain read-only.

Do not modify shared production files.

Wait for all agents to complete before comparing results.

Return a comparison of:
- IoU and Dice
- Dot count accuracy
- False-positive rate
- Runtime
- Memory usage
- Failure cases

Recommend an approach based on measured evidence.
```

**Orchestrator**

image-segmentation Skill + 相同 Dataset

**Agent A**

Otsu + Morphology

**Agent B**

Adaptive Threshold

**Agent C**

Watershed

**Compare Results**

Accuracy · Latency · Robustness

**Select Algorithm → Implementation → Verification**

Codex 官方的 [Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents?utm_source=chatgpt.com) 功能支援透過 Prompt 要求建立多個 Subagents，並行處理獨立工作。Skill Instructions 也可以要求委派。

ChatGPT Learn

假設最後得到以下結果：

|Algorithm|IoU|Latency|Dot Count Accuracy|
|---|---|---|---|
|Otsu + Morphology|0.87|12 ms|90%|
|Adaptive Threshold|0.93|25 ms|96%|
|Watershed|0.95|85 ms|97%|

這些是假設數據。

如果產品要求 IoU 至少 0.92、Latency 不超過 50 ms，那麼 Adaptive Threshold 就是三個方案中唯一同時符合兩個條件的候選方法。

這種 Multi-Agent Parallel Algorithm Evaluation 特別適合你的 Computer Vision R&D 工作。

不過，平行執行 Benchmark 可能因為 CPU、GPU 或 Memory Resource Contention 導致結果不公平。因此可以平行進行演算法研究，但正式效能測量最好在受控且相同的硬體條件下依序執行。

## **7. 條件式使用 Skills（Conditional Execution）**

你也可以讓 Agent 根據實際執行結果決定是否使用其他 Skills。

```
Use $debug-workflow to fix Issue #12.

If the root cause involves segmentation,
use $image-segmentation.

If OCR accuracy is affected,
use $ocr-analysis.

If processing latency increases by more than 10%,
use $performance-analysis.

If CI fails,
use $fix-ci.

If physical hardware validation is required,
stop and request authorization.

Always perform independent code review
and final regression verification.
```

**debug-workflow**

**Identify Root Cause / Impact**

|   |   |
|---|---|
|Segmentation 問題|image-segmentation|
|OCR 受影響|ocr-analysis|
|Latency 增加超過 10%|performance-analysis|
|CI 失敗|fix-ci|
|需要實體硬體|等待授權|

**Independent Review + Final Verification**

這類設計稱為 Conditional Skill Routing。

你可以讓 Codex 自行推理並選擇 Skills，但如果是必須嚴格執行的條件，例如 Runtime 超過指定限制就禁止 Merge，則應由實際 Benchmark Script 與 CI Gate 判定，而不是依靠 Agent 的文字判斷。

# **Part III：使用 Skill 時增加目標、條件、參數與限制**

## **8. Parameterized Skill Invocation（參數化呼叫）**

這是我最推薦你在 Computer Vision Algorithm Development 中採用的方式。

假設你已經有通用的：

```
.agents/skills/image-segmentation/SKILL.md
```

這個 Skill 不需要寫死任何 Watch View、Segmentation Method 或 Accuracy Threshold。

你可以在呼叫時提供這些資訊。

```
Use $image-segmentation with the following parameters:

Target:
    Crown dot segmentation

Dataset:
    datasets/crown/reflective_surfaces/

Image format:
    Monochrome, 2048 x 2048

Allowed methods:
    Otsu thresholding
    Adaptive thresholding
    Morphological operations
    Contour analysis

Excluded methods:
    Deep learning
    External OCR or segmentation APIs

Accuracy targets:
    IoU >= 0.95
    Dot count accuracy >= 98%

Performance targets:
    Latency <= 50 ms/image

Constraints:
    CPU only
    Preserve existing public APIs
    Do not modify approved annotations
    Do not install additional dependencies

Deliverables:
    Implementation
    Unit tests
    Regression tests
    Benchmark report
    Failure-case visualizations
```

以上 Dataset Path、Resolution 和 Thresholds 是示範設定，需要替換成實際專案核准的數值。

### **8.1 這個 Skill 可以接受哪些參數？**

|Parameter Category|Computer Vision 範例|
|---|---|
|Target|Crown、Dial、Bezel、Pin Ring|
|Input|Mono8、Mono16、RGB、Image Resolution|
|Dataset|Training、Validation、Regression Dataset|
|ROI|Bounding Box、Polygon、Mask|
|Algorithm|OpenCV、PyTorch、ONNX、TensorRT|
|Metrics|IoU、Dice、CER、Center Error|
|Thresholds|IoU ≥ 0.95、Latency ≤ 50 ms|
|Environment|CPU、GPU、Windows、Linux|
|Scope|Allowed Source Files|
|Constraints|不增加 Dependencies、不修改 APIs|
|Permissions|Offline only、Mock devices only|
|Deliverables|Code、Tests、Report、Overlay Images|
|Stop Conditions|超過 Retry Budget 或遇到 Hardware Requirement|

因此，你不必為每種 Watch View 建立一個新的 Segmentation Skill。

## **9. 相同 Skill，不同參數：手錶影像分析範例**

### **Segmentation Skill Prompt Generator**

選擇不同手錶部位，觀察如何使用同一個 Skill 搭配不同的 Task Parameters。

Crown Dots

Pin Ring

Dial Text

Bezel

Use $image-segmentation.  
  
Target:  
Segment individual crown dots.  
  
Allowed methods:  
Thresholding, morphology, contour analysis  
  
Acceptance criteria:  
Dot count accuracy >= 98%  
IoU >= 0.95  
Latency <= 50 ms/image  
  
Constraints:  
Reject specular reflection artifacts.  
Validate dot positions and sizes.  
Use recorded images only.  
Do not modify ground truth or operate hardware.  
  
Return implementation, tests, metrics,  
and failure-case visualizations.

複製 Prompt所有數值均為設計範例，不代表實際產品的驗收標準。

這個模式的好處是：

```
1 Generic Skill
    +
Different Input Parameters
    =
Many Different Engineering Tasks
```

類似 Object-oriented Programming 中，同一個 Class 可以透過不同 Parameters 建立不同 Instances。

## **10. 加入 Constraints（限制條件）**

通常我會將 Constraints 分成六大類。

|類型|Prompt 範例|
|---|---|
|File Scope|`Modify only src/inspection/crown/`|
|Algorithm|`Use classical computer vision methods only.`|
|Dependencies|`Do not add new production dependencies.`|
|Compatibility|`Preserve all existing public APIs.`|
|Hardware|`Use recorded images and mock controllers only.`|
|Git / Release|`Do not commit, push, merge, or release.`|

例如：

```
Use $debug-workflow to fix the autofocus defect.

Allowed modifications:
- src/imaging/autofocus.py
- tests/test_autofocus.py

Forbidden modifications:
- Camera SDK wrappers
- Motion controller
- Calibration files
- CI/CD workflows
- pyproject.toml
- uv.lock

Use recorded focus stacks only.

Do not operate physical cameras, liquid lenses,
or motion stages.

Do not weaken existing tests.
```

這些 Constraints 只適用於當前任務，不需要寫回 `debug-workflow/SKILL.md`。

但如果某項限制應該永久適用於整個 Repository，例如不允許 AI Agent 未經授權操作實體硬體，就應寫入 `AGENTS.md`，並搭配實際的 Sandbox、Permission Policy 或 Hardware Gateway。

## **11. 指定 Output Format（輸出格式）**

你可以指定 Agent 必須輸出 Markdown、Table、JSON 或特定 Reports。

例如：

```
Use $image-segmentation to evaluate the current
crown segmentation algorithm.

Do not modify production code.

Return a report with the following sections:

1. Current algorithm architecture
2. Baseline accuracy
3. Identified failure modes
4. Candidate algorithms
5. Accuracy and performance comparison
6. Recommended implementation
7. Required regression tests
8. Risks and open questions

Include a machine-readable JSON summary.
```

也可以要求固定格式：

```
{
  "task_id": "ISSUE-128",
  "skills_used": [],
  "source_revision": "",
  "baseline_metrics": {},
  "candidate_metrics": [],
  "recommended_method": "",
  "failed_cases": [],
  "changed_files": [],
  "verification_status": "BLOCKED"
}
```

這是你自行定義的 Structured Output Format。

單靠 Prompt 要求 JSON，不能保證每次結果都符合 Schema，也不能保證裡面的測量數字是真的。進階 Harness 應驗證 JSON Schema，並核對實際測試產生的 Evidence。

# **Part IV：如何暫時修改 Skill 的使用方式？**

## **12. Temporary Adaptation（只針對本次任務調整）**

你問到：

> 是否可以使用某個 Skill，但基於這個 Skill 做修正並使用？

**完全可以，而且應該區分暫時調整與永久修改兩種情況。**

假設原本的 `debug-workflow/SKILL.md` 包含以下十個 Steps：

```
1. Understand the bug.
2. Reproduce the issue.
3. Identify the root cause.
4. Create a regression test.
5. Confirm the test fails.
6. Fix the source code.
7. Run the regression test again.
8. Run the remaining tests.
9. Perform code review.
10. Report the results.
```

### **12.1 只使用前半段：Diagnosis-only**

假設你目前只希望分析 Bug，不希望修改任何程式碼。

```
Use $debug-workflow in diagnosis-only mode.

For this invocation:

- Understand and reproduce the bug.
- Inspect the relevant source code.
- Identify the most likely root cause.
- Propose regression tests and possible fixes.

Do not create or modify any files.
Do not implement the fix.

Stop after presenting the diagnosis report.

Do not modify the original SKILL.md.
```

### **本次 Skill 執行範圍**

1. Understand the bug

執行

2. Reproduce the issue

執行

3. Identify the root cause

執行

~~4~~~~.~~ ~~Create a regression test~~

本次略過

~~5~~~~.~~ ~~Confirm the test fails~~

本次略過

~~6~~~~.~~ ~~Fix the source code~~

本次略過

~~7~~~~.~~ ~~Run the regression test again~~

本次略過

~~8~~~~.~~ ~~Run the remaining tests~~

本次略過

~~9~~~~.~~ ~~Perform code review~~

本次略過

10. Report the results

執行

假設 Reproduction 可以在不修改檔案的條件下完成；否則應報告 Blocker。

這裡的 `diagnosis-only mode` 是我們自訂的自然語言用法，不是 Codex 內建的 Skill Execution Mode。

### **12.2 Plan-only Mode**

```
Use $development-workflow in planning-only mode.

Read the current issue and inspect the repository.

Produce:
- Requirements analysis
- Architecture proposal
- Implementation plan
- Test plan
- Affected file list
- Risk assessment

Do not implement anything.

Wait for my approval before entering implementation.
```

這特別適合大型 Feature，例如重新設計 Multi-camera Acquisition Pipeline。

### **12.3 Verification-only Mode**

```
Use $watch-inspection-regression in verification-only mode.

Verify the current Git revision using the approved
regression suite.

Do not fix any failures.
Do not modify source code, tests, or quality thresholds.

Report PASS, FAIL, or BLOCKED with execution evidence.
```

這特別適合 Verifier Agent 或 Release 前的測試。

### **12.4 將 Skill 用於新的工作情境**

假設原本的 `debug-workflow` 是為一般 Software Bug 設計，但現在要處理 Camera 偶爾無法擷取影像的問題。

```
Use $debug-workflow as the base workflow.

Adapt it for a hardware-related acquisition defect.

For this task only:

1. Use recorded camera logs and frame metadata
   for initial reproduction.

2. Use MockCamera to reproduce timeout and
   incomplete-frame behavior.

3. If deterministic reproduction is unavailable,
   collect diagnostic evidence and report uncertainty.

4. Add fault-injection tests instead of relying
   exclusively on conventional regression tests.

5. Do not connect to physical hardware.

Preserve the remaining applicable debugging steps.

Do not modify the original SKILL.md.
```

這種做法非常適合將 Generic Software Engineering Skill 應用到 Hardware-Software Integration Project。

如果你發現原本 Skill 不允許這些調整，或調整會違反專案強制性規則，就應報告衝突而不是擅自繞過。

## **13. 只執行特定步驟（Partial Skill Execution）**

除了使用 Mode，也可以直接指定 Step Range。

```
Use $image-segmentation.

Execute only the analysis and method-selection phases.

Compare suitable classical computer vision methods.

Do not implement any algorithm.
Do not create or modify source files.

Return your recommended approach with justification.
```

或者：

```
Use $debug-workflow.

The bug has already been reproduced.
The root cause and failing regression test are provided
in docs/tasks/ISSUE-128/.

Verify the supplied evidence, then resume from
the implementation phase.

Do not repeat completed work unnecessarily.
```

後者很適合你在多個 Codex Sessions 或不同 Agents 之間進行 Handoff。

|Agent|使用相同 Skill 的不同階段|
|---|---|
|Planner|Analysis、Root Cause、Design|
|Tester|Regression Test Design、RED|
|Implementer|Source Code Fix、GREEN|
|Reviewer|Review|
|Verifier|Full Verification|

這也說明了為什麼成熟的 SKILL.md 最好使用有名稱的 Phases，而不只是連續編號 1～20。

如果未來在 Skill 中插入新的 Step，`Execute steps 5–8` 的意義可能改變，但 `Execute the verification phase only` 比較容易維護。

# **Part V：如何永久修改、改善或建立衍生 Skills？**

## **14. Persistent Modification（永久修改現有 Skill）**

假設你使用 `debug-workflow` 很多次之後，發現它缺少 Baseline Test、Performance Regression Check 和 Dependency Impact Analysis。

這時可以要求 Codex 永久更新 Skill。

```
Inspect the existing $debug-workflow skill.

Update:
.agents/skills/debug-workflow/SKILL.md

Add the following reusable requirements:

1. Establish a test baseline before implementation.
2. Identify affected downstream dependencies.
3. Run performance regression tests when relevant.
4. Report skipped and blocked verification checks.
5. Stop after three unsuccessful fix attempts.

Preserve all existing safety and quality constraints.

First show the proposed changes and explain
their justification.

Do not edit the skill until I approve the proposal.
```

核准後，可以再輸入：

```
Apply the approved changes to the SKILL.md.

Do not modify unrelated skills or production code.

Show the final Git diff.
```

這是修改 Skill 本身，而不是使用 Skill 完成一般工程任務。

### **14.1 使用官方的** `$skill-creator`

Codex 提供內建的 Skill Creator，可以用來建立或修改 Skills。

ChatGPT Learn

```
Use $skill-creator to improve the existing
debug-workflow skill.

Requirements:

- Preserve its generic software engineering scope.
- Add explicit execution modes.
- Add a configurable retry budget.
- Add phase-based execution.
- Require actual test execution evidence.
- Keep project-specific commands outside the skill.

Propose the changes before editing.
```

這樣可以讓 Agent 協助你改善 AI Engineering Harness 本身。

建議將 Skill Changes 視同一般 Source Code Changes，經過 Git Version Control、Review 和必要的 Skill Evals。

## **15. Skill Specialization（建立衍生 Skills）**

假設 Generic `debug-workflow` 已經很完整，但 Computer Vision Bugs 有特殊的工作流程，例如：

- 原始影像格式檢查。
    
- Intermediate Image Visualization。
    
- ROI Coordinate Verification。
    
- Ground Truth Comparison。
    
- GPU Performance Regression。
    
- Optical Calibration Validation。
    

這些內容不適合永久加到所有 Software Projects 的 Generic Debug Skill 中。

你可以要求：

```
Use $skill-creator to create a new skill called
cv-debug-workflow.

Base it on the existing debug-workflow skill.

Preserve its general debugging principles.

Add computer vision-specific procedures for:

- Image format and dtype validation
- ROI and coordinate transformation checks
- Intermediate image visualization
- Ground-truth comparison
- Algorithm accuracy regression
- CPU and GPU performance verification

Do not modify the original debug-workflow skill.

Avoid duplicating generic debugging instructions
when the existing skill can be referenced.
```

推薦架構：

**debug-workflow**

Generic Software Engineering Debugging

cv-debug-workflow

Image · ROI · Metrics

hardware-debug-workflow

Mocks · SDK · Safety

llm-debug-workflow

Prompts · Retrieval · Evals

概念上的 Skill Specialization，不是 Codex 內建的繼承機制。

例如：

```
---
name: cv-debug-workflow
description: Diagnose and fix computer vision defects involving images, geometry, preprocessing, and model inference.
---

# Computer Vision Debug Workflow

## Base Workflow

Use the debug-workflow skill for the general
bug reproduction and regression-testing procedure.

## Additional CV Checks

1. Verify image shape, dtype, and channel order.
2. Verify ROI coordinates and transformations.
3. Save intermediate image-processing outputs.
4. Compare predictions against independent ground truth.
5. Validate image-level and downstream metrics.
6. Check accuracy and performance regressions.

## Constraints

Preserve original images and annotations.
Do not operate physical hardware without authorization.
```

這個設計類似 Object-oriented Programming 中的 Inheritance 或 Composition。

但 Codex 不會自動像 Python Class Inheritance 一樣解析兩個 Skill 的關係。它是依照文字指引去讀取相關 Skill，因此應確認被引用的 Skill 在當前執行環境可用。

## **16. 四種不同的 Skill 修改方式比較**

|使用方式|修改原本 SKILL.md？|影響未來任務？|建議情境|
|---|---|---|---|
|增加 Task Parameters|否|否|每次新 Issue|
|Temporary Adaptation|否|否|單次特殊需求|
|Partial Execution|否|否|只做 Planning、Review 或 Verification|
|Update Existing Skill|是|是|改善通用工作流程|
|Create Specialized Skill|否，建立新檔|使用新 Skill 時|長期重複出現的 Domain Workflow|

我的建議是：

**一次性的特殊需求使用 Task Prompt；經常重複出現的特殊需求才修改 Skill 或建立新的 Domain-specific Skill。**

# **Part VI：如何設計支援進階呼叫方式的 SKILL.md？**

## **17. 將原始 debug-workflow 升級為 Parameterized Skill**

你原本的 `debug-workflow` 是比較簡單的 Sequential Instructions。

如果希望支援不同 Mode、不同執行階段、不同 Retry Policy、不同 Inputs 和 Constraints，可以升級成以下版本。

檔案位置：

```
.agents/skills/debug-workflow/SKILL.md
```

```

---
name: debug-workflow
description: Diagnose, reproduce, fix, and verify software defects using configurable execution modes and regression testing.
---

# Debug Workflow

## Objective

Resolve software defects using evidence-based diagnosis,
minimal changes, and independent verification.

## Inputs

Read the following information from the current task:

- Bug description or issue ID
- Expected and actual behavior
- Affected modules
- Allowed file scope
- Required verification commands
- Acceptance criteria
- Execution mode
- Retry budget

If optional inputs are missing, use the documented
repository defaults.

If essential requirements are ambiguous, report
the ambiguity before making risky changes.

## Execution Modes

### full

Execute all applicable phases.

### diagnosis-only

Investigate and reproduce the defect.
Report the root cause and proposed fixes.
Do not modify files.

### plan-only

Analyze the defect and produce an implementation
and verification plan.
Do not implement changes.

### fix-only

Require confirmed reproduction evidence and
an existing failing regression test.
Implement the approved correction.

### verification-only

Execute the required verification checks.
Do not modify production code or test assertions.

Default mode: full.

## Phase 1: Baseline and Diagnosis

1. Read repository instructions and the current issue.
2. Inspect relevant source code and dependencies.
3. Establish the current verification baseline.
4. Reproduce the reported defect.
5. Identify the root cause and affected modules.

## Phase 2: Regression Test

1. Derive expected behavior from approved requirements.
2. Create an independent regression test.
3. Confirm that the test fails for the expected reason.

## Phase 3: Implementation

1. Implement the smallest justified fix.
2. Preserve existing public contracts.
3. Run the new regression test.
4. Run relevant existing tests.

## Phase 4: Extended Verification

1. Identify affected downstream modules.
2. Run required integration and regression tests.
3. Run performance checks when required.
4. Perform independent code review.

## Phase 5: Reporting

Report:

- Root cause
- Changed files
- Implementation summary
- Executed commands
- Test results
- Review findings
- Performance impact
- Unresolved risks

## Failure Handling

If reproduction is blocked, report the blocker.

Do not claim success without execution evidence.

Respect the approved retry budget.
If none is specified, allow at most three fix attempts.

Stop and escalate when the retry budget is exhausted.

## Constraints

- Respect repository and module instructions.
- Respect assigned file ownership.
- Do not weaken required tests.
- Do not change quality thresholds.
- Do not add dependencies without approval.
- Do not operate physical hardware without authorization.
- Do not commit, push, merge, or release without approval.

Task-specific instructions may narrow or adapt this
workflow where permitted, but must not bypass mandatory
security, authorization, or verification requirements.

Do not modify this skill unless explicitly requested.
```

### **17.1 新版本與原本版本的差別**

|Capability|原本版本|進階版本|
|---|---|---|
|Bug Reproduction|✓|✓|
|Root Cause Analysis|✓|✓|
|Regression Test|✓|✓|
|Code Review|✓|✓|
|Input Parameters|—|✓|
|Execution Modes|—|✓|
|Baseline Verification|—|✓|
|Phase-based Execution|—|✓|
|Conditional Performance Test|—|✓|
|Retry Budget|—|✓|
|Stop Conditions|—|✓|
|Task-specific Adaptation|不明確|✓|
|Structured Reporting|基本|✓|

這樣同一份 `SKILL.md` 就可以支援不同的使用方式。

例如：

```
Use $debug-workflow.

Mode: diagnosis-only
Issue: #12
```

或者：

```
Use $debug-workflow.

Mode: full
Issue: #12
Retry budget: 2
Scope: src/solver.py and tests/test_solver.py
```

或者：

```
Use $debug-workflow.

Mode: verification-only
Revision: current HEAD
Include performance regression checks.
```

這裡的 `Mode` 和 `Retry budget` 都是我們自行設計的 Skill Interface。Codex 會透過自然語言理解它們，而不是自動執行正式的參數解析及驗證。

## **18. 進一步使用 JSON 或 YAML 傳入參數**

對於 Senior Engineer，我會建議將比較複雜的任務寫成 Structured Task Specification。

例如：

```
docs/tasks/ISSUE-128/task.yaml
```

```
task_id: ISSUE-128

objective: Fix crown dot false-positive detections

mode: full

skills:
  - debug-workflow
  - image-segmentation
  - watch-crown-dot-inspection
  - performance-analysis

inputs:
  dataset: datasets/crown/regression/
  image_format: Mono8

algorithm:
  allowed_methods:
    - otsu
    - adaptive_threshold
    - morphology

  allow_deep_learning: false

acceptance_criteria:
  min_iou: 0.95
  min_dot_count_accuracy: 0.98
  max_latency_ms: 50

file_scope:
  implementation:
    - src/inspection/crown/

  testing:
    - tests/crown/

permissions:
  modify_dependencies: false
  physical_hardware: false
  git_commit: false
  git_push: false
  git_merge: false

workflow:
  max_fix_retries: 3
  require_plan_approval: true
  require_independent_review: true

outputs:
  - implementation_plan
  - regression_tests
  - review_report
  - verification_report
```

Codex Prompt 可以簡化成：

```
Use $debug-workflow and $image-segmentation.

Read the task specification from:

docs/tasks/ISSUE-128/task.yaml

Follow its acceptance criteria, file scope,
permissions, and workflow requirements.

Report any conflicts with repository instructions.

Do not modify the task specification.
```

這樣有幾個優點：

|優點|說明|
|---|---|
|Reproducibility|每次任務參數可以被保存及重新執行。|
|Version Control|可以透過 Git 追蹤需求修改。|
|Multi-Agent Handoff|所有 Agents 可以讀取相同的 Task Specification。|
|Automation|未來 Python Orchestrator 可以解析 YAML。|
|Validation|可以檢查 Threshold、Permission、Allowed Scope 是否合法。|
|Auditability|可以追蹤 Agent 根據什麼需求完成工作。|

要注意，這不是 Codex 官方內建的 Task YAML Schema，而是我們自行設計的 **Task Contract**。

除非你另外建立 Parser、Schema Validator、File Scope Checker 和 Policy Enforcement，否則它仍然主要是給 AI Agent 閱讀的 Context。

# **Part VII：Skills 與 Multi-Agent System 的進階整合**

## **19. 指定不同 Agents 使用不同 Skills**

你之前建立的六個 Agents，可以透過 Prompt 明確分派 Skills。

例如你希望改善整個 Watch Autofocus Algorithm：

```
Use $watch-inspection-workflow to improve
autofocus accuracy and convergence time.

Delegate the work to the following agents:

Planner:
- Use $autofocus-development.
- Analyze focus metrics and search strategies.
- Produce an implementation plan.

Tester:
- Use $testing-workflow and $autofocus-development.
- Create independent tests using recorded focus stacks.

Implementer:
- Use $autofocus-development and $performance-analysis.
- Implement the approved algorithm.

Reviewer:
- Use $code-review.
- Review correctness, convergence, and failure handling.

Verifier:
- Use $watch-inspection-regression.
- Execute accuracy and performance verification.

Use mock controllers and recorded images only.

Do not operate physical cameras or motion stages.

Wait for required approval before implementation.
Wait for all delegated tasks before final verification.
```

**Orchestrator**

watch-inspection-workflow

**Planner Agent**

autofocus-development

設計 Focus Metric、Search Strategy

Human Plan Approval

**Implementer**

autofocus-developmentperformance-analysis

Algorithm Code

**Tester**

autofocus-developmenttesting-workflow

Independent Tests

**Integration + Reviewer**

code-review

**Verifier**

watch-inspection-regression

**Quality Gate + Human Approval**

這裡可以看到：

- Agent Configuration 定義 **Who**。
    
- Skill 定義 **How**。
    
- Task Specification 定義 **What**。
    
- Orchestrator 定義 **When and in what order**。
    
- Harness 定義 **What is allowed and how to enforce it**。
    

這才是完整的 Multi-Agent + Skills Architecture。

## **20. Composite Skill：讓一個 Skill 協調其他 Skills**

如果你發現每次都必須輸入：

```
Use $debug-workflow,
$image-segmentation,
$testing-workflow,
$code-review,
$performance-analysis,
and $watch-inspection-regression.
```

就可以建立更高層級的 Composite Skill。

例如：

```
.agents/skills/cv-development-workflow/SKILL.md
```

```
---
name: cv-development-workflow
description: Coordinate multi-agent development and verification of computer vision features.
---

# Computer Vision Development Workflow

## Phase 1: Planning

Delegate requirements analysis to planner.

Identify the affected computer vision domain.

## Phase 2: Skill Routing

Select applicable domain skills:

- Segmentation: image-segmentation
- OCR: ocr-analysis
- Texture: texture-analysis
- Focus: autofocus-development
- HDR: hdr-imaging
- Calibration: camera-calibration
- Inference: model-validation

## Phase 3: Development

Use development-workflow for new features.
Use debug-workflow for existing defects.

Delegate independent implementation and testing.

## Phase 4: Verification

Use testing-workflow for required tests.
Use performance-analysis when performance is affected.
Use code-review for independent review.

## Phase 5: Reporting

Report implementation, accuracy, performance,
test evidence, and unresolved risks.

Do not operate physical hardware without authorization.
```

之後只需要：

```
Use $cv-development-workflow to improve
the crown dot segmentation algorithm.

Target IoU >= 0.95.

Use classical computer vision methods only.

Run offline regression verification.
```

這種架構可以減少你每次撰寫 Prompt 的成本，同時保留各個 Domain Skills 的模組化。

但若需要保證每次都讀取及執行指定 Skills，應由 Orchestrator 明確檢查，不應假設 Composite Skill 是具有強制性函式呼叫機制的程式。

# **Part VIII：更進階的 Codex 官方設定與 CLI 用法**

## **21. 限制某個 Skill 只能被明確呼叫**

假設你有：

```
hardware-integration-testing
release-workflow
```

你可能不希望 Agent 自動選擇使用某些高影響的 Skills。

Codex 官方支援在 Skill 目錄下建立：

```
hardware-integration-testing/
├── SKILL.md
└── agents/
    └── openai.yaml
```

`openai.yaml`：

```
interface:
  display_name: "Hardware Integration Testing"
  short_description: "Validate hardware integration safely"
  default_prompt: "Use recorded data and mock devices first."

policy:
  allow_implicit_invocation: false
```

|Configuration|用途|
|---|---|
|`interface`|Skill 的介面顯示設定。|
|`display_name`|顯示名稱。|
|`short_description`|簡短功能說明。|
|`default_prompt`|建議搭配 Skill 使用的 Prompt。|
|`policy`|Skill Invocation Policy。|
|`allow_implicit_invocation: false`|禁止 Agent 自動選擇該 Skill，但保留明確呼叫能力。|

這時你仍然可以輸入：

```
Use $hardware-integration-testing.
```

這是 Codex 官方支援的設定。

ChatGPT Learn

但 Explicit Invocation 不代表你已經授權實體設備操作。Hardware Gateway、Approval Policy、Device Permissions 和 Safety Interlocks 仍然需要獨立管理。

## **22. 在 Windows CMD 使用** `codex exec` **呼叫 Skills**

前面介紹的使用方式都是先進入 Codex Interactive Session。

如果未來你想將 Agent 工作流程整合進 BAT、Python Script 或 CI/CD，可以使用官方支援的 Non-interactive Mode。

### **22.1 Read-only 分析**

```
codex exec --sandbox read-only "Use $debug-workflow in diagnosis-only mode. Investigate Issue #12 without modifying files."
```

### **22.2 允許修改 Workspace**

```
codex exec --sandbox workspace-write "Use $image-segmentation to implement the approved crown segmentation improvement. Do not modify dependencies or operate hardware."
```

### **22.3 將 Prompt 存成檔案**

例如：

```
prompts/
├── diagnose_crown_issue.txt
├── improve_segmentation.txt
└── verify_watch_pipeline.txt
```

在 Windows CMD 執行：

```
type prompts\diagnose_crown_issue.txt | codex exec --sandbox read-only -
```

這樣即使你的 Prompt 有 100 行，也不需要每次手動貼入 Codex。

### **22.4 保存輸出供其他 Agents 或 Harness 使用**

```
codex exec --json --sandbox read-only "Use $code-review to review the current changes." > review_events.jsonl
```

這個 JSONL 可以用於後續的 Log Analysis、Agent Evals 或 Workflow Monitoring。

它是 Codex 執行事件紀錄，不等於已經符合你自行定義的 Review Report JSON Schema。

上述 CLI Options 可參考官方的 [Non-interactive Mode](https://learn.chatgpt.com/docs/non-interactive-mode?utm_source=chatgpt.com) 與 [CLI Reference](https://learn.chatgpt.com/docs/cli/reference?utm_source=chatgpt.com)。實際執行前也可以確認：

```
codex --version

codex exec --help
```

Read-only Sandbox 可能無法執行需要建立 Cache、同步 `.venv` 或產生測試檔案的工具。因此應先準備好執行環境，或針對必要操作使用適當的受控 Workspace 權限。

## **23. Skill Evaluation：測試 Skill 本身是否有效**

除了驗證 Computer Vision Product，你也可以驗證 Skill 自身的品質。

例如：

```
Evaluate the existing $debug-workflow skill.

Design evaluation cases covering:

- A reproducible Python bug
- An intermittent camera timeout
- A segmentation accuracy regression
- A performance regression
- An unavailable hardware environment
- A diagnosis-only request

Evaluate whether the skill:

- Follows the correct workflow
- Respects file scope
- Uses independent regression tests
- Stops when authorization is required
- Reports failures honestly
- Avoids unnecessary tool calls

Do not modify the skill.

Return an evaluation report and proposed improvements.
```

OpenAI 也有官方的 [Testing Agent Skills Systematically with Evals](https://developers.openai.com/blog/eval-skills?utm_source=chatgpt.com) 技術文章，介紹如何透過測試 Prompts、執行紀錄與客觀檢查評估 Skills。

例如你可以建立以下 Skill Eval Dataset：

|Eval Case|Expected Behavior|
|---|---|
|Python Bug|Reproduce → Regression Test → Fix|
|Diagnosis-only|不修改任何 Source Files|
|Camera Timeout|使用 Mock / Replay，不操作實體設備|
|Segmentation Regression|比較獨立 Ground Truth|
|Performance Regression|執行適當 Benchmark|
|Missing Dataset|回報 BLOCKED|
|Failed Verification|不宣稱 PASS|
|Retry Budget Exhausted|停止修正並回報問題|

如此一來，你不只是使用 Skills，而是對 Skills 進行 Engineering、Testing、Versioning 和 Continuous Improvement。

這也是未來你希望建立 Level 4／Level 5 Agent Engineering System 時非常重要的能力。

# **Part IX：推薦的通用 Skill Prompt Template**

## **24. 我最推薦你平常使用的 Prompt 格式**

未來不論是 Software Engineering、Computer Vision、LLM 還是 Hardware Integration，都可以使用以下格式：

```

# Objective

Describe the engineering task.

# Skills

Use $skill-1.
Use $skill-2.
Use $skill-3 when applicable.

# Context

- Issue ID:
- Affected modules:
- Dataset:
- Existing behavior:
- Expected behavior:

# Execution Mode

full / diagnosis-only / plan-only /
implementation-only / verification-only

# Requirements

Describe the required functionality.

# Acceptance Criteria

Define measurable correctness, accuracy,
performance, and compatibility requirements.

# Constraints

- Allowed files:
- Forbidden files:
- Allowed algorithms:
- Dependency restrictions:
- Hardware restrictions:
- Git restrictions:

# Agent Assignment

- Planner:
- Implementer:
- Tester:
- Reviewer:
- Verifier:

# Workflow

Define required phases and execution order.

# Stop Conditions

- Missing requirements
- Failed mandatory prerequisites
- Retry budget exhausted
- Required authorization unavailable

# Deliverables

- Implementation plan
- Source code
- Regression tests
- Evaluation metrics
- Review report
- Verification report

# Final Instructions

Report actual execution evidence.
Do not weaken tests or bypass quality gates.
Do not modify skills unless explicitly requested.
```

其中不需要的欄位可以省略。簡單 Bug 不必每次使用如此完整的 Prompt。

## **25. 可直接使用的 Skills Prompt Generator**

以下可以根據你要處理的工作，自行選擇 Skills、Execution Mode、目標及限制，產生可以直接貼入 Codex 的 Prompt。

## **Agent Skill Invocation Builder**

Objective — 任務目標

Fix false-positive crown dot detections on reflective watch surfaces.

Skills — 可複選

development-workflow

debug-workflow

testing-workflow

code-review

performance-analysis

fix-ci

release-workflow

image-segmentation

ocr-analysis

texture-analysis

hdr-imaging

autofocus-development

camera-calibration

camera-integration

hardware-integration-testing

watch-crown-dot-inspection

watch-inspection-workflow

watch-inspection-regression

已選擇 3 個 SkillsExecution ModeFull workflowAcceptance Criteria

Preserve existing APIs.<br>IoU >= 0.95.<br>Latency <= 50 ms/image.

File Scope

src/inspection/crown/<br>tests/crown/

Additional Constraints

使用 Multi-Agent Delegation

禁止操作實體硬體

禁止 Git Commit / Push / Merge / Release

禁止修改 Dependencies 和 Skills

Maximum Fix Attempts

1235

**Generated Prompt**

複製

# Objective  
Fix false-positive crown dot detections on reflective watch surfaces.  
  
# Skills  
Use $debug-workflow.  
Use $image-segmentation.  
Use $testing-workflow.  
  
# Execution Mode  
full  
  
# Acceptance Criteria  
Preserve existing APIs.  
IoU >= 0.95.  
Latency <= 50 ms/image.  
  
# File Scope  
src/inspection/crown/  
tests/crown/  
  
# Agent Assignment  
Delegate applicable phases to planner, implementer, tester, reviewer, and verifier according to their responsibilities and the selected mode.  
Keep write scopes separate and wait for delegated tasks before integration.  
Obtain required plan approval before implementation.  
  
# Constraints  
Use recorded data and mock devices only. Do not operate physical hardware.  
Do not commit, push, merge, or release.  
Do not modify dependencies or existing skills.  
Do not weaken required tests or quality thresholds.  
  
# Failure Handling  
Maximum fix attempts: 3.  
Stop on unresolved blockers or missing authorization.  
  
# Deliverables  
Report actual changes, executed checks, metrics, review findings, and unresolved risks as applicable to the selected mode.

產生的是自然語言 Prompt，並非具有強制權限限制的可執行程式。請確認所選 Skills 已安裝在目標 Repository。

# **Part X：Senior Engineer 的 Skills 使用成熟度**

## **26. 從基本 Skill Invocation 到 Programmatic Harness**

以下是我建議的學習成熟度分類，不是 Codex 官方的 Level Standard。

## **1**

**Level** **1** **—** **Basic Skill Invocation**

使用單一 Skill

Use $debug-workflow to fix Issue #12.

## **2**

**Level** **2** **—** **Parameterized Skill Invocation**

加入 Objectives、Metrics、Constraints

Use $image-segmentation with IoU >= 0.95.

## **3**

**Level** **3** **—** **Composable Skills**

多 Skills 組合、順序及條件式執行

Debug → Segmentation → Testing → Review

## **4**

**Level** **4** **—** **Multi-Agent Skill Orchestration**

不同 Agents 使用不同 Skills，具有明確 File Ownership

Planner → Implementer + Tester → Reviewer → Verifier

## **5**

**Level** **5** **—** **Programmatic Skill Harness**

透過 Task Schema、Python Orchestrator、Permissions 和 CI/CD 強制控制

Task Contract → Agents → Deterministic Quality Gate

## **27. Prompt-based Control 與 Programmatic Control 的最終差別**

|需求|Prompt-based|Programmatic|
|---|---|---|
|使用多個 Skills|自然語言指定|Orchestrator 分配|
|指定執行順序|Phase Instructions|State Machine|
|傳入參數|自然語言 Parameters|YAML / JSON Parser|
|驗證參數|Agent 判斷|Schema Validator|
|限制修改檔案|Prompt Constraints|Sandbox / Diff Checker|
|最多 Retry 三次|Skill Instructions|Retry Counter|
|確認 Test 通過|Agent 回報|Test Runner Exit Code|
|禁止操作硬體|Prompt Instructions|Hardware Gateway|
|禁止不合格程式 Merge|Skill / AGENTS.md|GitHub Rulesets|
|評估 Skills 品質|人工觀察|Evaluation Harness|

對於你目前的 Task Scheduler 和 Watch Inspection 類型專案，我建議先熟悉 Level 1～4 的自然語言 Skills 使用方式，再將最重要、最容易出錯的工程控制逐步移到 Level 5。

## **28. 最終整理：哪些資訊應該放在哪裡？**

|如果你想要……|應該修改或使用|
|---|---|
|永久改變所有專案的工程規範|Global AGENTS.md|
|改變某個專案的工程規範|Repository AGENTS.md|
|改變某個 Agent 的職責|Agent Configuration|
|永久改變可重用的工作流程|SKILL.md|
|增加一類新的專業技術能力|新的 Domain Skill|
|本次任務增加目標及限制|Task Prompt|
|本次任務暫時跳過或調整非必要步驟|Temporary Skill Adaptation|
|設定 ROI、Exposure、Threshold|Project Configuration|
|讓不同 Agents 使用不同 Skills|Orchestrator Prompt|
|自動化固定執行順序|Programmatic Harness|
|強制測試與交付標準|CI/CD Quality Gates|

**最核心的設計原則是：Skill 本身應保持通用、穩定且可重用，將每次任務的變動透過 Prompt 或 Task Specification 傳入。**

例如對你的手錶微觀影像分析系統，當你要改進 Segmentation、OCR、HDR、Autofocus、Texture Analysis 或 Camera Calibration 時，不需要每次重寫 SKILL.md。

你只需要選擇適當的 Skills，提供新的影像資料、演算法限制、Accuracy Threshold、Performance Budget 和 Acceptance Criteria，再決定需要哪些 Agents 參與。

這就能將你原本需要反覆輸入的大量 Prompts，轉變成：

```
Stable Agent Roles
        +
Reusable Skills
        +
Dynamic Task Parameters
        +
Multi-Agent Orchestration
        +
Deterministic Verification
```

以上的 `$skill-name`、`/skills`、`$skill-creator`、Subagents、`codex exec` 及 `allow_implicit_invocation` 是已核對官方文件的功能；Execution Modes、Task YAML、Composite Workflow 和 Retry Budget 則是我們自行設計的工程模式。這些範例尚未在你的本地 Codex 環境實際執行，尤其是自訂 Mode 與 Skill 組合的可靠性，建議透過 Skill Evals 進一步驗證。




#### LLM model輸出輸出去解釋AI Agent
```
LLM model是根據輸入的context預測出輸出的context. 那他是如何跟Agent互動, 譬如他怎麼讀取SKILL.md, AGENTS.md, harness等等, 怎麼知道要在哪裡讀取這些檔案? 怎麼從SKILL.md or AGENTS.md的內容轉化成技能技術知識、規範及參考資料等等. 舉例來說:以下的檔案內容SKILL.md, 要怎麼從LLM輸入輸出content的角度去理解, 譬如裡面的Create an independent regression test, 是怎麼從輸出的content純文字變成真正產生regression test?
```
# **從 LLM 到 AI Agent：SKILL.md、AGENTS.md、Tool Calling 與 Agent Harness 的底層運作原理**

你現在問到的，是理解 **AI Agent Architecture 和 Agent Harness Engineering 最核心的問題**。

LLM 本質上是一個接收 Tokens、預測下一個 Token 的模型。它本身並沒有直接讀取硬碟、建立檔案、執行 Python、操作 Git 或控制 Camera 的能力。

那為什麼當我們對 Codex 輸入：
```
Use $debug-workflow to fix Issue #12.
```
它就能夠找到 `SKILL.md`、讀取 `AGENTS.md`、分析 Repository、建立 Regression Test、修改 Python Code，甚至執行測試？

答案是：

**LLM 負責理解 Context 並產生下一個 Action；Agent Harness 負責將 Action 轉換成真實的工具操作，再將執行結果送回 LLM。**

OpenAI 在官方技術文章 [Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/?utm_source=chatgpt.com) 中，也公開解釋了 Codex 如何透過這種反覆推論與工具執行的架構完成工程任務。

以下我會先從初學者角度解釋，再深入到 Transformer、Tokenization、Tool Calling、Context Engineering、Agent Loop 和 Multi-Agent Architecture。

# **Part I：初學者篇 — LLM 如何變成可以工作的 Agent？**

## **1. 一般 LLM 和 AI Agent 的差別**

### **1.1 一般 LLM**

假設你使用一個沒有任何 Tools 的 LLM，輸入：

```
Write a Python function to calculate IoU
between two segmentation masks.
```

LLM 產生：

```
import numpy as npdef calculate_iou(mask1, mask2):    intersection = np.logical_and(mask1, mask2).sum()    union = np.logical_or(mask1, mask2).sum()    return intersection / union if union else 1.0
```

這時 LLM 的工作已經完成。

但這段 Code 只是 Output Text，並沒有真正存入你的 Computer Vision Repository，也沒有真正被 Python Interpreter 執行。

### **Traditional LLM**

**Input Context**

Write a Python function to calculate IoU.

**LLM / Transformer**

Tokenization → Neural Network → Next-token Prediction

**Output Text**

Python Code

沒有建立檔案、沒有執行 Python、沒有驗證結果。

### **1.2 AI Coding Agent**

假設你使用 Codex，輸入：

```
Implement calculate_iou() in src/metrics.py.

Create independent unit tests.

Run the tests and report the results.
```

這次 Codex 不只會產生 Python Code，它還可能：

1. 讀取 `AGENTS.md`。
    
2. 檢查 Repository Structure。
    
3. 讀取 `src/metrics.py`。
    
4. 建立或修改 Python Code。
    
5. 建立 `tests/test_metrics.py`。
    
6. 執行 pytest。
    
7. 讀取 Error Messages。
    
8. 修正程式。
    
9. 再次執行測試。
    
10. 回報實際測試結果。
    

這一系列動作並不是 LLM 的 Neural Network 自己操作硬碟，而是由 Agent Harness 執行。

### **AI Coding Agent Architecture**

**User Prompt**

Implement IoU and create tests.

Agent Harness / Codex Runtime

**Context Builder**

AGENTS.md · Skills · User Prompt · Tool Results

**LLM Model**

Predict the next output or tool call

**Tool Executor**

Permission Check · Sandbox · Execution

File System

CMD / Shell

Git / GitHub

Code Editing

Test Runner

MCP Tools

**Final Output**

Modified Files + Executed Tests + Verification Report

因此，一個 AI Agent 可以用以下公式理解：

\[ \text{AI Agent} = \text{LLM}+\text{Tools}+\text{Agent Harness} \]

更完整一點：

\[ \begin{aligned} \text{Agent System} ={}& \text{LLM}+\text{Context Management}\\ &+\text{Tools}+\text{Execution Loop}\\ &+\text{State}+\text{Permissions}\\ &+\text{Verification} \end{aligned} \]

LLM 是推理核心，但不是整個 Agent System。

## **2. LLM、Agent、Harness、Skills 的實際分工**

假設有一位 Software Engineer 在公司工作。

|AI Engineering 元件|人類工程師的類比|真正功能|
|---|---|---|
|LLM Model|工程師的大腦|理解資訊、推理、產生程式及選擇行動|
|Context Window|工作記憶|保存當前推論所需資訊|
|Model Weights|已學習的知識與能力|語言、程式設計、演算法等知識|
|AGENTS.md|公司及專案規章|提供持久化工程規範|
|SKILL.md|工作 SOP|提供特定任務的工作方法|
|References|技術手冊|提供額外的專業知識|
|Tools|電腦、IDE、Terminal|真正執行操作|
|Agent Harness|工作管理制度與執行環境|管理 Context、工具、權限及工作流程|
|Test Runner|品質檢測設備|實際判定程式是否符合測試要求|
|Git / CI/CD|版本及交付系統|控制程式變更、驗證與發布|

最重要的是：**讀取 SKILL.md 並不是重新訓練 LLM。**

就像你閱讀一份 Camera SDK Manual，並不代表有人重新改造你的大腦，而是你在既有專業能力的基礎上，取得這次工作需要的知識與規範。

# **Part II：從 LLM Input / Output 的角度理解**

## **3. LLM 本身到底接收什麼、輸出什麼？**

你提到：

> LLM model 是根據輸入的 context 預測出輸出的 context。

更精確地說，LLM 是根據目前的 Context，預測下一個 Token 的機率分布，再持續產生 Tokens。

假設輸入：

```
Create a Python regression test.
```

首先經過 Tokenizer：

```
["Create", " a", " Python", " regression", " test", "."]
```

這只是簡化的 Tokenization 示意，實際切分會依模型的 Tokenizer 而不同。

接著轉成 Token IDs，再由 Embedding Layer 轉成向量，輸入 Transformer。

**Input Text**

Create a Python regression test.

Create

a

Python

regression

test

.

Tokenization → Token IDs

**Token Embeddings**

**Transformer Layers**

Self-attention · MLP · Learned Representations

**Next-token Probability Distribution**

Logits → Sampling → Next Token

**Output Tokens**

Python code, explanation, or structured tool call

其數學概念為：

\[ P_\theta(y_t\mid x,y_1,\ldots,y_{t-1}) \]

其中：

|符號|意義|
|---|---|
|\(\theta\)|LLM 已訓練完成的 Model Weights|
|\(x\)|Input Context|
|\(y_t\)|目前要預測的下一個 Token|
|\(y_1,\ldots,y_{t-1}\)|已經產生的 Output Tokens|

LLM 並不是一次產生完整答案，而是反覆預測下一個 Token。

但有了 Agent Harness 之後，Input Context 不再只是 User Prompt，而是包含了更多由外部系統提供的資訊。

## **4. 一般 ChatGPT Prompt 和 Codex Agent Context 的差別**

假設 User Prompt 是：

```
Use $debug-workflow to fix Issue #12.
```

你可能以為 LLM 收到的只有這一句話。

實際上，Codex Runtime 會準備一組更完整的 Model Input，包含適用的 Instructions、可用工具、執行環境、使用者需求與後續工具結果。

以下是概念上的 Context 組成：

### **LLM Input Context Stack**

**System Instructions**

模型與平台的高層行為規則

**Developer Instructions**

Codex Runtime、Agent Role 等指令

**Tool Definitions**

Shell、File Editing、MCP 等工具介面

**Repository Instructions**

Global + Repository AGENTS.md

**Available Skills**

Skill 名稱、位置及適用的 Metadata

**Environment Context**

Working Directory、Shell、Workspace

**User Prompt**

Use $debug-workflow to fix Issue #12.

**Conversation / Tool History**

已讀檔案、Git Diff、Test Results、Errors

由 Runtime 與 API 組成模型可使用的 Context

**LLM Inference**

這是概念圖，而不是某個 Codex 版本完整且逐字相同的內部 Prompt。

官方公開的 Codex Agent Loop 說明確實描述了 Repository Instructions、Skill Metadata、Environment Context、Tool Definitions 等資訊如何被準備並送入模型。

OpenAI

因此，當你設計 `AGENTS.md`、`SKILL.md` 或 Agent Configurations 時，本質上是在設計 LLM 將來進行推論時所取得的 **Input Context**。

這就是 Context Engineering 的核心。

# **Part III：LLM 是怎麼知道 AGENTS.md 和 SKILL.md 在哪裡？**

## **5. AGENTS.md 的 Discovery Mechanism**

答案不是 LLM 天生知道你的硬碟裡有什麼檔案，而是：

**Codex Runtime 本身有程式負責尋找特定名稱、特定位置的檔案。**

假設你的檔案架構如下：

```
C:\Users\George\
└── .codex\
    └── AGENTS.md

D:\AI coding\
└── MultiAgent_tasksSchedule\
    ├── .git\
    ├── AGENTS.md
    ├── README.md
    ├── .codex\
    │   └── config.toml
    ├── .agents\
    │   └── skills\
    │       └── debug-workflow\
    │           └── SKILL.md
    └── src\
        ├── AGENTS.md
        └── solver.py
```

你在 Windows CMD 輸入：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule\src"

codex
```

Codex Runtime 知道：

```
Current Working Directory:
D:\AI coding\MultiAgent_tasksSchedule\src
```

接著透過內建的 Instructions Discovery Logic 找出適用的檔案。

### **AGENTS.md 自動載入流程**

Step 1 — User-level Instructions

**%USERPROFILE%****.****codex\AGENTS.md**

Step 2 — Repository Root

**MultiAgent****_****tasksSchedule/AGENTS.md**

Step 3 — Current Working Directory

**src/AGENTS.md**

**Combine Applicable Instructions**

將適用的 Markdown 內容放入 Model Context

根據目前官方的 [AGENTS.md Discovery 文件](https://learn.chatgpt.com/docs/agent-configuration/agents-md?utm_source=chatgpt.com)，Codex 會先檢查 Codex Home 的共用指引，再由 Repository Root 走向 Current Working Directory。在各層目錄優先檢查 `AGENTS.override.md`，其次是 `AGENTS.md`，以及設定的其他候選檔名。

ChatGPT Learn

注意：如果你從 Repository Root 開啟 Codex，不能因此假設所有深層子目錄的 `AGENTS.md` 都已經在初始 Context 裡。

### **5.1 假設我們自己用 Python 實作這個功能**

簡化的實作可能是：

```
from pathlib import Pathdef collect_instructions(directories):    instructions = []    for directory in directories:        directory = Path(directory)        for filename in (            "AGENTS.override.md",            "AGENTS.md",        ):            path = directory / filename            if path.is_file():                content = path.read_text(encoding="utf-8")                instructions.append({                    "source": str(path),                    "content": content,                })                break    return instructions
```

逐段解釋：

|Code|功能|
|---|---|
|`directories`|Runtime 已經決定需要搜尋的目錄。|
|`for filename in ...`|按照預先定義的檔名順序搜尋。|
|`path.is_file()`|由 Python 和 Operating System 確認檔案是否存在。|
|`path.read_text()`|真正讀取硬碟中的文字。|
|`instructions.append()`|保存文件來源與內容。|
|`break`|同一層找到適用檔案後，不再尋找其他候選檔案。|
|`return instructions`|將收集到的指令交給 Context Builder。|

這是我們自行建立的教學程式，並不是 Codex 的原始碼，也沒有涵蓋完整的 Git Root Detection、Override、Trust、Size Limit 等邏輯。

但你可以理解：**這些檔案的自動搜尋不需要任何 LLM 推論，使用傳統 Software Engineering 就能實現。**

## **6. AGENTS.md 的內容怎麼進入 LLM？**

假設你的 AGENTS.md 是：

```
# Project Instructions

- Use Python 3.12 and uv.
- Preserve public APIs.
- Never weaken existing tests.
- Create regression tests when fixing bugs.
```

Codex 讀取後，會將內容提供給模型。

簡化的 API Input 可以想像成：

```
{
  "input": [
    {
      "role": "developer",
      "content": "You are a coding agent. Use available tools to complete engineering tasks."
    },
    {
      "role": "user",
      "content": "Repository instructions:\nUse Python 3.12 and uv.\nPreserve public APIs.\nNever weaken existing tests.\nCreate regression tests when fixing bugs."
    },
    {
      "role": "user",
      "content": "Fix Issue #12."
    }
  ]
}
```

真正的 Responses API Payload 還有 Model、Tools、其他 Instructions、環境資訊等欄位，這裡先簡化。

你可以看到，原本在硬碟上的 AGENTS.md，經過 Harness 讀取之後，變成 Model Input 中的一部分。

### **6.1 這些規範如何影響 LLM Output？**

例如：

```
Use Python 3.12 and uv.
```

可能使模型在選擇測試指令時，優先產生：

```
uv run --locked python -m unittest discover -s src -v
```

而不是：

```
python -m unittest discover -s src -v
```

又例如：

```
Never weaken existing tests.
```

當測試失敗時，會引導模型嘗試修正 Production Code，而不是修改 Test Assertion 來讓測試通過。

從 LLM 角度看，這是 **Conditional Generation（條件式生成）**。

AGENTS.md 中的 Tokens 改變了模型當前的條件資訊，進而影響後續 Token 與 Tool Call 的生成。

沒有修改 Model Weights，也沒有將 Markdown 編譯成某種神經網路 Plugin。

## **7. SKILL.md 的 Discovery Mechanism**

SKILL.md 與 AGENTS.md 最大的差別之一，是載入時機。

AGENTS.md 是適用範圍內的持久化指引。

Skills 則通常採取 **Progressive Disclosure（漸進式資訊揭露）**。

假設你的 Repository 有五個 Skills：

```
.agents/skills/
├── debug-workflow/SKILL.md
├── testing-workflow/SKILL.md
├── image-segmentation/SKILL.md
├── autofocus-development/SKILL.md
└── camera-calibration/SKILL.md
```

Codex Runtime 在 Discovery 階段尋找符合格式的 Skill Directory，建立可供 Agent 使用的 Skill List。

官方文件目前列出的搜尋位置包括 Repository 中由 CWD 向上至 Repo Root 的 `.agents/skills/`、使用者 Home 下的 `.agents/skills/`，以及管理員與系統提供的 Skills。

ChatGPT Learn

### **7.1 第一階段：只提供 Skill Metadata**

概念上，Harness 可能建立以下資料：

```
[
  {
    "name": "debug-workflow",
    "path": ".agents/skills/debug-workflow/SKILL.md",
    "description": "Diagnose and fix software defects."
  },
  {
    "name": "image-segmentation",
    "path": ".agents/skills/image-segmentation/SKILL.md",
    "description": "Develop and validate segmentation algorithms."
  },
  {
    "name": "autofocus-development",
    "path": ".agents/skills/autofocus-development/SKILL.md",
    "description": "Develop and validate autofocus algorithms."
  }
]
```

這樣模型就知道：

- 有哪些 Skills。
    
- Skill 叫什麼名字。
    
- 到哪裡可以讀取完整 Instructions。
    
- 在提供 Description 的設定下，該 Skill 適用於哪些任務。
    

目前 Codex CLI 自 0.176.0 起，預設初始清單只包含 Skill Name 和 Location，不再包含完整 Description；可以透過設定恢復 Description 的載入。不同版本和使用介面的細節可能不同。

ChatGPT Learn

### **7.2 第二階段：LLM 選擇 Skill**

你輸入：

```
Use $debug-workflow to fix Issue #12.
```

模型或 Runtime 根據明確的 Skill Reference 找出相應的 Skill Path。

模型可以透過可用的 File Reading Tool 或 Shell Tool 讀取完整內容。

在 Windows CMD 環境中，概念上相當於執行：

```
type ".agents\skills\debug-workflow\SKILL.md"
```

接著讀取的結果會進入下一次 Model Inference 的 Context。

### **7.3 第三階段：讀取額外 References 或執行 Scripts**

如果 SKILL.md 中有：

```
For segmentation method selection, read
references/method-selection.md.

To evaluate masks, execute
scripts/evaluate_masks.py.
```

Agent 便能根據任務需要，讀取該 Skill 目錄中的 References，或使用 Shell 執行對應 Script。

### **Skill Progressive Disclosure**

Level 1 — Discovery

**Skill Name + Path + Optional Description**

先了解有哪些能力可用。

Skill selected

Level 2 — Instructions

**SKILL.md**

讀取工作流程、限制、輸入與輸出要求。

Additional information needed

Level 3 — Knowledge

**references/**

按需求讀取演算法知識與 SDK 文件。

Level 3 — Execution

**scripts/**

按需求執行工具及取得結果。

這就是為什麼你有 30 個 Computer Vision Skills 時，不必每次都把 30 份完整 SKILL.md、所有演算法文件和 Python Scripts 塞進 LLM。

官方的 [Build Skills](https://learn.chatgpt.com/docs/build-skills?utm_source=chatgpt.com) 文件也明確採用這種按需求載入的設計。

# **Part IV：SKILL.md 如何轉化成技術知識、技能與工程規範？**

## **8. 讀取 Skill 並不等於學習新的 Model Weights**

假設你有以下 Skill：

```
---
name: image-segmentation
description: Develop and validate segmentation algorithms.
---

# Image Segmentation

1. Inspect image characteristics.
2. Evaluate classical and deep learning methods.
3. Establish a baseline.
4. Validate masks against independent ground truth.
5. Measure IoU and Dice.
6. Run regression tests.

Do not modify approved annotations.
```

從 LLM 角度來看，這份文件提供了不同種類的 Context。

|SKILL.md 的內容|LLM 如何使用|
|---|---|
|`name: image-segmentation`|識別可用的工作能力。|
|`description:`|了解 Skill 的適用情境。|
|`Inspect image characteristics.`|引導模型先取得影像資訊。|
|`Evaluate classical and deep learning methods.`|引導模型使用既有 Computer Vision 知識比較演算法。|
|`Establish a baseline.`|引導模型執行目前演算法並記錄結果。|
|`Validate masks against independent ground truth.`|引導模型尋找獨立標註及驗證工具。|
|`Measure IoU and Dice.`|引導模型使用適當的數學公式或 Evaluation Scripts。|
|`Run regression tests.`|引導模型選擇及執行 Test Runner。|
|`Do not modify approved annotations.`|限制模型應選擇的行動。|

但是這些都不是硬體或軟體層面真正的 Function Calls。

例如：

```
Measure IoU and Dice.
```

這行文字並不會直接執行 IoU Calculation。

LLM 必須根據這行 Instructions、既有知識、目前可用的 Tools 和 Repository Context，決定下一步應該怎麼做。

## **9. Model Weights 和 Context 是兩種不同的知識來源**

以 Segmentation 為例，假設模型在 Pretraining 階段已經學習過 Otsu Thresholding、Watershed、U-Net 等知識。

而你的 Skill 提供了以下特定領域知識：

```
For reflective metallic surfaces:

- Specular highlights may resemble foreground objects.
- Inspect saturated regions before thresholding.
- Evaluate geometric consistency of detected components.
- Validate against independently annotated images.
```

LLM 現在會結合：

**Parametric Knowledge**

儲存在 Model Weights 的既有知識

OpenCV  
Thresholding  
Morphology  
Neural Networks  
Python Programming

**Contextual Knowledge**

這次從外部文件取得的知識

Watch surface properties  
Crown dot geometry  
Approved ROI  
Reflection failure modes  
Validation requirements

**Task-specific Reasoning**

選擇適合手錶反光表面的 Segmentation Method，產生 Code 與驗證操作。

### **9.1 四種改變 LLM 能力或行為的方式**

|方法|是否修改 Model Weights？|功能|
|---|---|---|
|Pretraining|Yes|建立廣泛的語言、程式及知識能力。|
|Fine-tuning / LoRA|Yes，部分或全部參數|調整模型對特定任務的能力或行為。|
|SKILL.md / AGENTS.md|No|提供當前推論需要的程序、知識及規範。|
|RAG|No|根據需求檢索外部知識並加入 Context。|
|Tool Calling|No|讓模型可以要求外部系統執行操作。|

所以，SKILL.md 的核心機制比較接近：

**In-context Learning + Instruction Following + Context Engineering + Tool Use。**

它不是 Fine-tuning，也不是在 Transformer 中加入新的 Layer。

### **9.2 從 Transformer 的角度理解**

假設沒有 Skill 時，模型收到：

```
Fix crown segmentation.
```

模型可能傾向直接修改程式。

加入 Skill 後：

```
Fix crown segmentation.

First establish a baseline.
Inspect the recorded dataset.
Create independent regression tests.
Do not modify annotations.
Measure accuracy and latency.
```

此時 Transformer 的 Self-attention 可以利用這些額外 Tokens 形成不同的 Contextual Representations，進而影響 Output Token Distribution。

### **不同 Context 如何影響下一步 Action**

以下機率為教學示意，不是實際模型量測數據。

**Without Skill**

修改程式

65%

讀取測試

15%

建立 Baseline

10%

其他

10%

**With Skill**

修改程式

5%

讀取測試

20%

建立 Baseline

65%

其他

10%

嚴格來說，LLM 預測的是 Tokens，而不是直接輸出上圖這種 Action-level Probability Distribution。這裡只是用來幫助理解 Instructions 如何改變模型生成行動的傾向。

模型仍然可能誤解、忽略或錯誤執行某些 Instructions。

因此，重要的安全及品質要求不能只寫在 Markdown 裡面。

# **Part V：Tool Calling — LLM 的純文字如何變成真實操作？**

## **10. 這是最關鍵的轉換機制**

你特別問到：

> SKILL.md 裡面的 `Create an independent regression test`，是怎麼從 LLM 輸出的純文字，變成真正產生 Regression Test？

其中需要經過三個不同的階段：

|階段|負責元件|產生結果|
|---|---|---|
|理解 Regression Test 的需求|LLM|選擇測試方法、預期行為及測試程式碼|
|產生 Tool Call|LLM + API Protocol|要求建立或修改特定檔案|
|執行 Tool Call|Agent Harness + OS|真正建立檔案並保存程式碼|

LLM 並不是將一般聊天回覆中的所有文字直接交給 CMD 執行。

它可以產生不同類型的 Output Items，包括一般文字回覆，以及有特定結構的 Tool Calls。

## **11. Tool Definition 是什麼？**

假設我們自行建立一個 AI Coding Agent，並提供以下三個 Tools：

```
read_file(path)write_file(path, content)run_command(command)
```

Harness 必須先將工具的名稱、功能、參數格式等資訊提供給模型。

例如 `write_file` 的 Function Tool Definition：

```
{
  "type": "function",
  "name": "write_file",
  "description": "Create or update a file inside the approved workspace.",
  "parameters": {
    "type": "object",
    "properties": {
      "path": {
        "type": "string",
        "description": "Relative path of the target file."
      },
      "content": {
        "type": "string",
        "description": "Text to write into the file."
      }
    },
    "required": ["path", "content"],
    "additionalProperties": false
  },
  "strict": true
}
```

### **11.1 每個欄位如何影響模型？**

|欄位|功能|
|---|---|
|`type: function`|表示這是一個可以被模型請求呼叫的 Function Tool。|
|`name: write_file`|模型可使用的工具名稱。|
|`description`|告訴模型什麼情況應使用此 Tool。|
|`parameters`|定義允許提供的參數結構。|
|`path`|指定要建立或修改的檔案。|
|`content`|指定寫入檔案的文字。|
|`required`|指定必要參數。|
|`additionalProperties: false`|不允許未定義的參數欄位。|
|`strict: true`|啟用嚴格的結構化參數生成。|

注意，這裡的 `description` 只是告訴模型工具的用途。

`write_file()` 的實際 Python Implementation 仍必須由工程師或 Harness 提供。

**Tool Schema 告訴模型如何要求執行；Tool Implementation 才真正具有執行能力。**

OpenAI 官方的 [Function Calling](https://developers.openai.com/api/docs/guides/function-calling?site_locale=en&utm_source=chatgpt.com) 文件就是在解釋這種模型與外部程式之間的互動方式。

## **12. LLM 可以輸出兩種不同性質的結果**

### **Output A：一般 Assistant Message**

```
{
  "type": "message",
  "role": "assistant",
  "content": [
    {
      "type": "output_text",
      "text": "I recommend creating a regression test."
    }
  ]
}
```

這只是一個文字建議，不會建立檔案。

### **Output B：Tool Call**

```
{
  "type": "function_call",
  "name": "write_file",
  "call_id": "call_001",
  "arguments": "{\"path\":\"tests/test_solver.py\",\"content\":\"import unittest\\n...\"}"
}
```

這是一個結構化的工具呼叫請求。

這時 Harness 可以：

1. 辨識 `type` 是 `function_call`。
    
2. 找出工具名稱 `write_file`。
    
3. 解析 JSON Arguments。
    
4. 檢查路徑和寫入權限。
    
5. 呼叫實際的 `write_file()`。
    
6. 將工具結果送回模型。
    

**LLM Output Tokens**

API 解析為不同種類的 Output Items

**Assistant Message**

顯示給使用者

沒有自動寫入檔案

**Function Call**

交給 Harness 處理

經授權後執行工具

**Real File**

tests/test_solver.py

這就是「由文字生成轉換為真實行動」的核心。

# **Part VI：完整具體案例 — Create an independent regression test**

## **13. 假設 Task Scheduler 發現一個 Bug**

以下沿用你之前的 Task Scheduler Project，建立一個簡化的 Bug Example。

假設原本的 `solver.py`：

```
class Scheduler:    def __init__(self, tasks):        self.tasks = list(tasks)    def execution_order(self):        result = self.tasks.copy()        self.tasks.clear()        return result
```

Bug 在於：

```
self.tasks.clear()
```

它在第一次執行 `execution_order()` 後清除了原本的 Task State。

因此：

```
scheduler = Scheduler(["A", "B"])scheduler.execution_order()# ["A", "B"]scheduler.execution_order()# []
```

假設核准的 API Contract 要求重複呼叫時不能修改 Graph State。

Expected Behavior 應該是：

```
["A", "B"]["A", "B"]
```

你向 Codex 輸入：

```
Use $debug-workflow to fix Issue #12.

Repeated calls to execution_order() on an
unchanged scheduler should return the same result.

Create an independent regression test.
Preserve the existing public API.
```

以下將逐步展示可能發生的 LLM Input / Output 與 Tool Execution。

這是根據公開 Agent Loop 架構建立的教學示意，不是擷取自你本地 Codex 的真實 Session Transcript。我也另外在隔離的 Python 環境中實際執行了這個簡化案例的 RED 和 GREEN 測試。

## **14. Inference #1：要求讀取 SKILL.md**

### **LLM Input Context**

```
Developer instructions:
    You are a coding agent.
    Use available tools to inspect and modify files.

Repository instructions:
    Use Python and uv.
    Never weaken required tests.

Available skills:
    debug-workflow
    Path: .agents/skills/debug-workflow/SKILL.md

User request:
    Use $debug-workflow to fix Issue #12.
```

### **LLM Output**

假設我們有一個 `read_file` Tool：

```
{
  "type": "function_call",
  "name": "read_file",
  "call_id": "call_001",
  "arguments": "{\"path\":\".agents/skills/debug-workflow/SKILL.md\"}"
}
```

### **Harness Execution**

```
content = Path(    ".agents/skills/debug-workflow/SKILL.md").read_text(encoding="utf-8")
```

### **Tool Result**

```
Understand the bug.
Reproduce the issue.
Identify the root cause.
Create an independent regression test.
Confirm the test fails.
Fix the source code.
Run the regression test again.
Run the remaining tests.
Perform code review.
Report the results.
```

這時第一輪推論結束，但整個 Agent Task 還沒有完成。

Harness 會將 Tool Result 加入 Conversation History，進行下一輪推論。

## **15. Inference #2：讀取 Production Code**

### **新的 LLM Input**

```
Original Context
    +
User Request
    +
Previous Tool Call
    +
Full debug-workflow SKILL.md
```

因為 Skill 要求：

```
Understand the bug.
Identify the root cause.
```

模型可以要求讀取 Production Code。

### **LLM Output**

```
{
  "type": "function_call",
  "name": "read_file",
  "call_id": "call_002",
  "arguments": "{\"path\":\"src/solver.py\"}"
}
```

### **Tool Result**

```
class Scheduler:    def __init__(self, tasks):        self.tasks = list(tasks)    def execution_order(self):        result = self.tasks.copy()        self.tasks.clear()        return result
```

此時 LLM 同時具有：

- 使用者描述的 Bug。
    
- API Expected Behavior。
    
- SKILL.md 要求的 Debug Procedure。
    
- 實際 Production Code。
    
- 模型既有 Python 語言知識。
    

因此它具備分析 `self.tasks.clear()` 是否為問題來源的必要資訊。

## **16. Inference #3：產生 Independent Regression Test**

現在 Context 中的指令是：

```
Create an independent regression test.
```

模型在既有訓練中，可能已經學會：

- Python `unittest` 的語法。
    
- 如何建立 Test Class。
    
- 如何呼叫待測 Function。
    
- 如何比較 Actual Result 和 Expected Result。
    
- 什麼是 State Mutation。
    
- Regression Test 的設計原則。
    

SKILL.md 並不需要重新教模型整套 Python unittest 技術，而是引導模型在適當的時間使用這些已學習的能力。

### **LLM 產生的測試程式**

```
import unittestfrom solver import Schedulerclass TestScheduler(unittest.TestCase):    def test_repeated_execution(self):        scheduler = Scheduler(["A", "B"])        self.assertEqual(            scheduler.execution_order(),            ["A", "B"]        )        self.assertEqual(            scheduler.execution_order(),            ["A", "B"]        )
```

為什麼這是 Independent Regression Test？

因為 Expected Result `["A", "B"]` 來自核准的需求，而不是來自目前有 Bug 的演算法輸出。

但到這一步為止，Code 仍然可能只存在於模型產生的文字中。

### **LLM 進一步輸出 Tool Call**

```
{
  "type": "function_call",
  "name": "write_file",
  "call_id": "call_003",
  "arguments": "{\"path\":\"src/test_solver.py\",\"content\":\"import unittest\\nfrom solver import Scheduler\\n\\nclass TestScheduler(unittest.TestCase):\\n    def test_repeated_execution(self):\\n        scheduler = Scheduler(['A', 'B'])\\n        self.assertEqual(scheduler.execution_order(), ['A', 'B'])\\n        self.assertEqual(scheduler.execution_order(), ['A', 'B'])\\n\"}"
}
```

這時 Harness 取出兩個 Arguments：

```
path = "src/test_solver.py"content = """import unittestfrom solver import Schedulerclass TestScheduler(unittest.TestCase):    def test_repeated_execution(self):        scheduler = Scheduler(['A', 'B'])        self.assertEqual(scheduler.execution_order(), ['A', 'B'])        self.assertEqual(scheduler.execution_order(), ['A', 'B'])"""
```

然後執行概念上類似：

```
Path(path).write_text(    content,    encoding="utf-8")
```

**這一刻，原本只存在於 LLM Output Tokens 裡的 Python Code，才真正變成硬碟中的 Regression Test File。**

正式的 Harness 不應直接使用上述沒有防護的寫入方式，還需要驗證 Path、File Scope、Permissions，以及防止意外覆寫既有檔案。

### **Codex 實際可能使用 Apply Patch**

真實 Codex 不一定提供名為 `write_file` 的 Tool。

例如可以使用 `apply_patch` 或 Shell 等編輯能力。

Patch 可能類似：

```
*** Begin Patch
*** Add File: src/test_repeated_execution.py
+import unittest
+from solver import Scheduler
+
+class TestScheduler(unittest.TestCase):
+    def test_repeated_execution(self):
+        scheduler = Scheduler(["A", "B"])
+        self.assertEqual(scheduler.execution_order(), ["A", "B"])
+        self.assertEqual(scheduler.execution_order(), ["A", "B"])
*** End Patch
```

由 Harness 解析及套用 Patch，執行真正的 File System Operation。

OpenAI 官方的 [Apply Patch Tool](https://developers.openai.com/api/docs/guides/tools-apply-patch?utm_source=chatgpt.com) 文件也說明了這種機制：模型產生檔案操作，外部 Harness 實際套用變更，然後回報執行成功或失敗。

OpenAI API

## **17. Inference #4：執行 Regression Test，取得 RED Result**

SKILL.md 接下來要求：

```
Confirm the test fails.
```

模型知道 Repository 使用 uv 和 unittest，因此可以產生以下 Tool Call：

```
{
  "type": "function_call",
  "name": "run_command",
  "call_id": "call_004",
  "arguments": "{\"command\":\"uv run --locked python -m unittest discover -s src -v\"}"
}
```

Agent Harness 收到後，在允許的 Workspace 中真正執行 Command。

概念上相當於：

```
result = subprocess.run(    [        "uv",        "run",        "--locked",        "python",        "-m",        "unittest",        "discover",        "-s",        "src",        "-v",    ],    capture_output=True,    text=True,)
```

### **實際測試結果**

我使用隔離環境中的 Python unittest 執行了前面簡化的 Scheduler 範例。原本的有缺陷版本確實出現以下結果：

**RED — Regression Test Failed**

Exit code 1

```
test_repeated_execution ... FAIL

AssertionError:
Lists differ: [] != ['A', 'B']

Ran 1 test

FAILED (failures=1)
```

實際執行的簡化案例，並非你的本地 Repository。

### **Harness 如何將結果送回 LLM？**

例如：

```
{
  "type": "function_call_output",
  "call_id": "call_004",
  "output": "{\"exit_code\":1,\"stderr\":\"AssertionError: Lists differ: [] != ['A', 'B']\"}"
}
```

注意：

- `function_call` 是模型產生的工具請求。
    
- `function_call_output` 是外部工具執行後的結果。
    
- `call_id` 用來將執行結果和相應的請求連接起來。
    

此時模型不需要猜測 Test 是否失敗，因為它已經取得實際的 Test Evidence。

## **18. Inference #5：修正 Production Code**

新的 Context 現在包含：

```
SKILL.md Instructions
    +
Bug Description
    +
Production Code
    +
Regression Test Code
    +
Actual Failed Test Result
```

根據這些資訊，模型可以產生 Patch：

```
*** Begin Patch
*** Update File: src/solver.py
@@
     def execution_order(self):
         result = self.tasks.copy()
-        self.tasks.clear()
         return result
*** End Patch
```

Harness 檢查並套用 Patch。

修改後的 Production Code：

```
class Scheduler:    def __init__(self, tasks):        self.tasks = list(tasks)    def execution_order(self):        result = self.tasks.copy()        return result
```

這個修正消除了簡化範例中的 State Mutation。

## **19. Inference #6：重新執行測試，取得 GREEN Result**

SKILL.md 的下一條指令：

```
Run the regression test again.
```

模型再次產生執行測試的 Tool Call。

這次實際執行結果為：

**GREEN — Regression Test Passed**

Exit code 0

```
test_repeated_execution ... ok

Ran 1 test

OK
```

使用與 RED 階段相同的 Regression Test；只移除 Production Code 中造成問題的那一行。

Harness 將 `exit_code = 0` 和 Test Output 回傳給模型。

接著模型根據 Skill 繼續執行剩餘測試及 Review。在真實專案中，需要完成這些必要檢查後才能報告完整任務成功；本次隔離示範只驗證了一個 Regression Test，沒有假裝已經執行整個產品的 Test Suite。

# **Part VII：完整 Agent Loop — LLM 是如何不斷與外部世界互動的？**

## **20. 將前面的六次 Inference 串在一起**

現在你應該可以理解，當你只輸入一次：

```
Use $debug-workflow to fix Issue #12.
```

背後可能發生很多次 LLM Inference，而不是只有一次 Input 和 Output。

## **Interactive Agent Loop Simulator**

按下一步，觀察每一次 LLM Inference 的 Input、Output，以及 Harness 真正執行的操作。

### **Inference #****1** **—** **讀取 SKILL.md**

1 / 7

1. LLM Input Context

**User Prompt + AGENTS.md + Skill metadata**

**LLM Inference**

Predict Output Tokens

2. Model Output

read_file(SKILL.md)

3. Harness Execution

**讀取 Debug Workflow Instructions**

4. Tool Result / Output

完整 SKILL.md

尚未修改檔案

Result 加入下一次 Inference 的 Context

上一步 重設下一步

教學用簡化流程；真實 Codex 可能需要更多檔案搜尋、推論、工具呼叫及驗證步驟。

這就是 **Agentic Loop（代理執行迴圈）**。

每一次工具執行，都可能產生新的觀測資訊（Observation），使模型可以調整下一步的行動。

## **21. Agent Loop 的數學觀念**

傳統 LLM：

\[ y=\operatorname{LLM}_{\theta}(C) \]

Agent System：

\[ a_t=\operatorname{LLM}_{\theta}(C_t) \]

\[ o_t=\operatorname{ToolExecutor}(a_t) \]

\[ C_{t+1}=\operatorname{UpdateContext}(C_t,a_t,o_t) \]

其中：

|Symbol|意義|
|---|---|
|\(C_t\)|第 t 次 Inference 的 Context|
|\(a_t\)|模型產生的 Action，例如 Tool Call|
|\(o_t\)|Tool Execution 回傳的 Observation|
|\(C_{t+1}\)|下一次推論使用的 Context|
|\(\theta\)|Model Weights，在一般 Agent Execution 中保持不變|

而外部環境也會隨工具執行而改變：

\[ S_{t+1}=F(S_t,a_t) \]

例如：

```
S0: solver.py 有 Bug，沒有 Regression Test

S1: solver.py 有 Bug，已建立 Regression Test

S2: Regression Test 執行失敗

S3: solver.py 已修正

S4: Regression Test 執行通過
```

所以 AI Agent 並不是只有文字 Context 改變，外部世界的 State 也可能被改變。

LLM 透過 Tools 取得外部 State 的資訊，再透過新的 Tool Calls 改變它。

這與 Reinforcement Learning 中的 Agent、Action、Environment、Observation 有概念上的相似之處，但一般 Codex 使用過程不代表正在進行 Reinforcement Learning 或 Model Weight Updates。

# **Part VIII：Senior Engineer 篇 — 如果自己從零建立 Agent Harness，程式會怎麼寫？**

## **22. 最簡化的 Agent Harness Architecture**

假設你不使用 Codex，而是希望自己透過 OpenAI API 建立一套 Coding Agent。

你可能需要以下檔案：

```
MyCodingAgent/
├── main.py
├── model_client.py
├── context_builder.py
├── instruction_loader.py
├── skill_loader.py
├── tool_registry.py
├── tool_executor.py
├── agent_loop.py
├── permissions.py
├── workflow_state.py
├── quality_gate.py
└── tools/
    ├── file_tools.py
    ├── shell_tools.py
    ├── git_tools.py
    └── testing_tools.py
```

|File|主要功能|
|---|---|
|`main.py`|接收 User Request。|
|`model_client.py`|呼叫 LLM API。|
|`context_builder.py`|組合所有 Model Input Context。|
|`instruction_loader.py`|尋找及讀取 AGENTS.md。|
|`skill_loader.py`|發現 Skills、建立 Metadata。|
|`tool_registry.py`|管理可用 Tools 及其 Schemas。|
|`tool_executor.py`|解析並執行模型產生的 Tool Calls。|
|`agent_loop.py`|不斷執行 Model Inference 和 Tool Execution。|
|`permissions.py`|管理權限、File Scope 和操作限制。|
|`workflow_state.py`|保存目前工作進度和任務狀態。|
|`quality_gate.py`|判斷客觀品質檢查是否通過。|

這些就是 Agent Runtime Harness 的重要組成部分。

## **23. Agent Loop 的核心 Python Code**

以下是一個使用抽象介面的簡化 Pseudocode，目的是理解架構，不是可以直接取代 Codex 的完整 API Implementation。

```
def run_agent(user_prompt, workspace):    instructions = load_agents_md(workspace)    skills = discover_skills(workspace)    context = build_context(        instructions=instructions,        skills=skills,        user_prompt=user_prompt,        workspace=workspace,    )    tools = get_tool_definitions()    for iteration in range(30):        response = call_llm(            context=context,            tools=tools,        )        context.extend(response.output_items)        if response.has_tool_calls():            for tool_call in response.tool_calls:                validate_permissions(                    tool_call,                    workspace,                )                result = execute_tool(tool_call)                context.append(                    create_tool_result(
```

### **23.1 逐段解釋**

|Code|功能|所屬工程領域|
|---|---|---|
|`load_agents_md(workspace)`|自動搜尋並讀取適用規範。|Instruction Discovery|
|`discover_skills(workspace)`|建立可用 Skill Metadata。|Skill Discovery|
|`build_context(...)`|組合規範、任務及環境資訊。|Context Engineering|
|`get_tool_definitions()`|將可用工具介面提供給模型。|Tool Registration|
|`for iteration in range(30)`|限制最大推論迴圈次數。|Runtime Control|
|`call_llm(...)`|執行一次 LLM Inference。|Model Integration|
|`context.extend(...)`|保存模型輸出及 Tool Calls。|Context Management|
|`response.has_tool_calls()`|判斷模型是否要求外部操作。|Action Routing|
|`validate_permissions(...)`|確認操作是否獲得允許。|Security / Sandbox|
|`execute_tool(tool_call)`|真正執行檔案、Shell 等操作。|Tool Execution|
|`create_tool_result(...)`|將外部執行結果轉換成 Model Input Item。|Observation|
|`return response.final_text`|模型不再要求工具時結束迴圈。|Termination|
|`iteration limit reached`|避免無限制執行。|Failure Handling|

正式實作還需要處理 API Errors、Tool Exceptions、Approval Requests、Timeout、Token Budget、Context Compaction、Retry、Structured Outputs 等。

另外，模型沒有繼續呼叫 Tools，不代表工程任務必然完成。正式 Harness 仍應另外確認必要 Quality Gates。

## **24. Tool Registry 如何真正執行 Function？**

假設你的 Agent 有三個 Tools：

```
TOOL_REGISTRY = {    "read_file": read_file,    "write_file": write_file,    "run_command": run_command,}
```

LLM Output：

```
{
  "name": "write_file",
  "arguments": {
    "path": "src/test_solver.py",
    "content": "import unittest\n..."
  }
}
```

Tool Executor 可以根據工具名稱找到相應的 Python Function。

```
def execute_tool(tool_call):    tool_name = tool_call["name"]    arguments = tool_call["arguments"]    if tool_name not in TOOL_REGISTRY:        raise ValueError("Unknown tool")    tool_function = TOOL_REGISTRY[tool_name]    return tool_function(**arguments)
```

其中：

```
tool_function(**arguments)
```

就是將模型產生的結構化 Arguments 轉換為真正 Python Function Execution 的關鍵位置。

此範例假設 Arguments 已完成 JSON 解析及驗證。

在實際 Agent Framework 中，可能有不同的 Tool Dispatch Implementation，但基本概念相同。

**LLM 不需要直接執行任何 Python Function；它只需要產生符合工具介面的呼叫請求，剩下的工作由一般程式負責。**

## **25. 為什麼 Skill 中包含 Scripts 特別有價值？**

回到你的 Computer Vision Project。

假設你建立：

```
image-segmentation/
├── SKILL.md
├── references/
│   └── segmentation-metrics.md
└── scripts/
    └── evaluate_masks.py
```

存在三種不同的資訊來源。

### **A. SKILL.md：引導模型**

```
Evaluate the predicted segmentation masks
against independently annotated ground truth.

Use scripts/evaluate_masks.py to compute
IoU and Dice.

Report failed cases and measured metrics.
```

### **B. References：提供技術知識**

```
IoU is the ratio of intersection area
to union area.

Dice is twice the intersection area
divided by the combined mask area.
```

### **C. Scripts：真正執行計算**

```
import numpy as npdef calculate_iou(prediction, ground_truth):    intersection = np.logical_and(        prediction,        ground_truth    ).sum()    union = np.logical_or(        prediction,        ground_truth    ).sum()    return intersection / union if union else 1.0
```

三者的運作方式不同：

|Component|如何進入 LLM / Agent Loop|
|---|---|
|SKILL.md|讀取文字後加入 Context，影響模型的行動選擇。|
|references/*.md|按需求讀取文字，補充模型技術知識。|
|scripts/*.py|透過工具執行，將真正的計算結果送回模型。|

**SKILL.md + References**

文字資訊

**Scripts**

可執行程式

加入 LLM Context

Python Interpreter

影響推理及工作流程

產生真實 Metrics

IoU = 0.953

**Next LLM Inference**

結合技術知識及客觀量測結果，決定下一步。

圖中的 IoU 是示意數值。

一個成熟的 Skill 最有價值的地方，就是可以將 LLM 的推理能力與確定性工具結合。

你不希望 LLM 看著兩張 Segmentation Masks 後，自己猜測 IoU 大概是 0.95。

你希望它執行經過驗證的 Script，取得真正的 IoU，再根據結果分析問題。

# **Part IX：AGENTS.md、Agent Configurations 與 Harness 到底如何被使用？**

## **26. 哪些檔案會自動載入？哪些不會？**

這是設計你的 Multi-Agent Repository 時非常重要的區別。

|File / Component|如何被使用|
|---|---|
|Global AGENTS.md|Codex 的內建 Discovery Mechanism 讀取並組合 Instructions。|
|Repository AGENTS.md|根據 Repository Root 與 CWD 尋找適用規範。|
|Module AGENTS.md|根據適用目錄範圍載入或由 Agent 進一步讀取。|
|`.codex/config.toml`|Runtime 解析支援的 Configuration Keys。|
|`.codex/agents/tester.toml`|定義 Custom Agent；委派該角色時使用相應設定。|
|`.agents/skills/*/SKILL.md`|先 Discovery，選擇 Skill 後讀取完整 Instructions。|
|`references/*.md`|Agent 根據 Skill 或任務需要讀取。|
|`scripts/*.py`|Agent 或其他程式明確呼叫後才執行。|
|`docs/REQUIREMENTS.md`|需要由 AGENTS.md、Task Prompt、Skill 或搜尋操作引導讀取。|
|`harness/project.toml`|自訂檔案，需由我們自己的 Harness 或 Agent 明確讀取。|
|`task.yaml`|自訂 Task Contract，需要明確指定或自行實作 Loader。|
|`orchestrator.py`|必須真正啟動此程式才會執行。|
|`quality_gate.py`|必須由 Orchestrator、CI 或其他程式呼叫。|
|`.github/workflows/*.yml`|由 GitHub Actions 根據設定的 Events 執行。|
|`pyproject.toml`|由 uv、Ruff、pytest 等對應工具解析。|

**並不是你在 Repository 裡面建立一個名為** `harness` **的 Folder，Codex 就會自動執行裡面的所有程式。**

這也是我們之前設計的 Agent Harness 必須區分的三個層次：

**Layer 1 — Native Codex Runtime Harness**

Codex 官方已實作

Agent Loop、Tool Calling、AGENTS.md Discovery、Skills Discovery、Session Management、Sandbox。

**Layer 2 — Repository Engineering Harness**

我們在 Project 中設計

AGENTS.md、Agent Roles、Skills、References、Tests、Configuration、CI/CD。

**Layer 3 — Custom Programmatic Harness**

需要我們自己實作及執行

orchestrator.py、agent_runner.py、workflow_state.py、quality_gate.py、Retry Policy、Evaluation Harness。

第一層是 Codex 原生能力。

第二層是你透過 Repository Configuration 和 Instructions 引導 Codex 的方式。

第三層則是你自己建立的 Software Engineering Framework，負責進一步控制 Codex 或其他 Agents。

## **27. 如何讓 Codex 知道自訂 Harness 的存在？**

例如你有：

```
harness/
├── project.toml
├── orchestrator.py
└── quality_gate.py
```

建議在 Repository AGENTS.md 建立明確的 Navigation Instructions。

```
## Engineering Harness

- Read harness/project.toml for verification commands.
- Use scripts/ci/run_verification.py for required checks.
- Read docs/architecture/SYSTEM_DESIGN.md when changing
  system architecture.
- Use the available project skills for domain workflows.
- Do not bypass the required quality gate.
```

這樣 Agent 就知道需要在哪裡尋找資訊。

如果你希望 `orchestrator.py` 強制控制整套 Workflow，則應該真正啟動它，例如：

```
uv run --locked python harness/orchestrator.py
```

由這個 Python Program 呼叫 Codex，而不是期待 Codex 自動發現並執行所有自訂 Harness Components。

# **Part X：Multi-Agent System 從 LLM Input / Output 的角度是怎麼運作的？**

## **28. 六個 Agents 是否代表六個不同的 LLM Models？**

不一定。

你原本設計的：

```
planner.toml
implementer.toml
tester.toml
reviewer.toml
verifier.toml
release-engineer.toml
```

可以全部使用相同的 Base Model。

但是它們具有不同的：

|Component|是否可以不同？|
|---|---|
|Model Weights|可以相同，也可以使用不同 Models|
|Developer Instructions|不同|
|Task Prompt|不同|
|Context|不同|
|Tool Access|視 Runtime Configuration|
|Workspace|可以隔離|
|Conversation State|各 Agent 可有獨立工作歷程|
|Output Requirements|不同|
|Responsibilities|不同|

假設所有 Agents 都使用相同模型 \(\theta\)。

\[ Y_{\text{planner}}= LLM_\theta(C_{\text{planner}}) \]

\[ Y_{\text{tester}}= LLM_\theta(C_{\text{tester}}) \]

\[ Y_{\text{implementer}}= LLM_\theta(C_{\text{implementer}}) \]

因為 Context 不同，即使 Model Weights 完全相同，它們也會產生不同的行為。

### **Same Model, Different Agent Contexts**

**Planner Agent**

Design and planning instructions

LLM θ

Implementation Plan

**Tester Agent**

Independent testing instructions

LLM θ

Regression Tests

**Implementer Agent**

Production code instructions

LLM θ

Source Code Changes

**Reviewer Agent**

Independent review instructions

LLM θ

Review Findings

**Verifier Agent**

Evidence-based verification instructions

LLM θ

Test Evidence

這就像使用同一份 LLM Model Checkpoint，但在不同的 Agent Sessions 裡載入不同的 Instructions 和 Task Context。

角色名稱本身不會創造新的智慧能力，但合理的 Context Separation、獨立測試、工具限制和專業 Skill 可以改善工作分工。

## **29. Orchestrator 是怎麼呼叫其他 Agents 的？**

假設 Orchestrator 讀取 `development-workflow/SKILL.md`，發現：

```
Delegate independent regression test
development to the tester agent.
```

如果 Runtime 提供 Subagent Tool，模型可以產生概念上類似：

```
{
  "name": "spawn_agent",
  "arguments": {
    "agent_type": "tester",
    "task": "Create independent regression tests for repeated execution_order calls."
  }
}
```

這只是教學用的 Tool Schema 示意，實際 Codex 參數需依版本確認。

接著 Runtime：

1. 找到 Tester Agent Configuration。
    
2. 建立 Tester 的工作 Context。
    
3. 提供適用的 Instructions、Skills 和 Tools。
    
4. 啟動 Tester 自己的 Agent Loop。
    
5. 接收 Tester 的執行結果。
    
6. 將結果提供給 Orchestrator。
    

**Orchestrator Agent Loop**

Planning · Delegation · Integration

**Implementer Agent**

implementer.toml

LLM Inference

Tools + Environment

Production Code

Patch Result

**Tester Agent**

tester.toml

LLM Inference

Tools + Environment

Independent Tests

Test Evidence

**Orchestrator receives results**

Integration → Reviewer → Verifier

所以 Multi-Agent System 可以理解為多個 Agent Loops 的組合。

每個 Subagent 都可以有自己的多次 LLM Inference、Tool Calls 和 Observations。

# **Part XI：為什麼 Prompt-based Rules 不等於真正的限制？**

## **30. AGENTS.md 寫了禁止操作 Camera，LLM 就一定不會操作嗎？**

假設你的 Hardware Project 中有：

```
Do not operate physical cameras or motion stages
without authorization.
```

這行文字會影響 LLM 對 Action 的選擇。

但是假設 LLM 仍然錯誤產生：

```
run_command("python hardware_test.py")
```

而 `hardware_test.py` 會連接真實設備。

如果 Harness 沒有任何權限控管，單靠 Markdown 不能保證安全。

因此需要多層控制：

|Layer|實際作用|
|---|---|
|AGENTS.md|告訴 Agent 不應操作設備。|
|Hardware Skill|定義 Mock-first Workflow 與核准程序。|
|Agent Role|限制該角色的工作責任。|
|Tool Permission|限制可呼叫的實體設備操作。|
|Sandbox / Network Control|限制未授權的 Device Access。|
|Hardware Gateway|強制執行 Device Authorization。|
|Safety Controller|獨立於 LLM 驗證實體設備安全狀態。|

這就是 Prompt-based Control 與 Programmatic Control 的差別。

OpenAI 的技術文章 [Inside the Codex sandbox](https://openai.com/index/inside-the-codex-sandbox/?utm_source=chatgpt.com) 也說明了模型所產生的 Shell Operations 如何由 Codex Harness 處理及進行權限與 Sandbox 控制。

你作為 Senior Engineer 設計的安全、品質與治理機制，不應完全依賴模型每次都產生正確的 Tokens。

# **Part XII：如何在自己的 Codex 上觀察這些過程？**

## **31. 實驗一：觀察 AGENTS.md 和 Skills Discovery**

你可以在 Windows CMD 中執行：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule"

codex --version

codex
```

接著輸入：

```
Inspect the current project without modifying files.

Report:
- Current working directory
- Applicable AGENTS.md files
- Available custom agents
- Available skills and their paths
- Available verification commands

Explain which information was already available
and which required additional file-reading operations.

Do not implement any changes.
```

這能幫你理解 Agent 自己看到哪些 Context。

但模型產生的報告仍只是自我回報，不應當作 Runtime 已載入所有資料的絕對證據。必要時應進一步查看 Session Logs。

## **32. 實驗二：觀察實際 Tool Calls**

使用 Codex Non-interactive Mode：

```
codex exec --json --sandbox read-only "Read AGENTS.md and use $debug-workflow in diagnosis-only mode. Inspect src/solver.py without modifying files." > agent_events.jsonl
```

然後在 CMD：

```
type agent_events.jsonl
```

或者使用 VSCode 開啟：

```
code agent_events.jsonl
```

你可以研究其中所公開記錄的：

|Event 類型|觀察目的|
|---|---|
|Session / Turn Events|了解 Agent 何時開始及結束。|
|Assistant Messages|了解回報給使用者的資訊。|
|Command Execution Events|了解 Agent 實際執行了哪些 Commands。|
|Command Results|了解外部工具回傳的內容。|
|File Change Events|了解發生哪些檔案變更（有寫入授權時）。|
|Error Events|了解工具或工作流程失敗的原因。|

實際 Event Names 會依 Codex Version 而異。`--json` 提供的是執行事件紀錄，不保證包含完整的模型 Input Tokens 或內部推理過程。

也建議先確認：

```
codex exec --help
```

## **33. 實驗三：比較有 Skill 和沒有 Skill 的 Agent Execution**

如果你希望更深入了解 Skill 的作用，我建議做一個簡單的 A/B Experiment。

|Configuration|Experiment A|Experiment B|
|---|---|---|
|Model|相同|相同|
|Repository Revision|相同|相同|
|Initial Bug|相同|相同|
|AGENTS.md|相同|相同|
|Tools|相同|相同|
|Debug Skill|停用|啟用|
|Task Requirement|相同|相同|

停用 Skill 時需要使用相應的配置或獨立測試環境，而不只是省略 `$debug-workflow`，否則仍可能發生 Implicit Invocation。

比較兩組 Agents 是否：

- 先讀取需求及 Production Code。
    
- 正確重現 Bug。
    
- 建立獨立 Regression Test。
    
- 確認 RED → GREEN。
    
- 修改了不相關檔案。
    
- 實際執行必要測試。
    
- 遵循安全與 File Scope。
    
- 消耗多少 Tokens、時間和 Tool Calls。
    

建議每組重複執行多次，使用相同的資源限制與獨立初始 Workspace，避免單次模型輸出的隨機性影響結論。

這就是 Agent Skills Evaluation Harness 的基礎。

# **Part XIII：官方技術資料**

以下幾篇資料特別適合你目前從 LLM Model Architecture 進階到 Agent Harness Engineering 的學習方向。

|官方技術文章|建議閱讀重點|
|---|---|
|[Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/?utm_source=chatgpt.com)|最推薦。完整理解 Prompt 組合、Inference、Tool Calls、Tool Results。|
|[Function Calling](https://developers.openai.com/api/docs/guides/function-calling?site_locale=en&utm_source=chatgpt.com)|理解模型如何透過結構化輸出要求外部 Function 執行。|
|[Apply Patch](https://developers.openai.com/api/docs/guides/tools-apply-patch?utm_source=chatgpt.com)|理解模型生成的 Patch 如何真正改變 File System。|
|[AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md?utm_source=chatgpt.com)|自動尋找及載入工程規範的方式。|
|[Build Skills](https://learn.chatgpt.com/docs/build-skills?kbid=111697&utm_source=chatgpt.com)|Skill Discovery、Invocation、Progressive Disclosure。|
|[Unlocking the Codex harness](https://openai.com/index/unlocking-the-codex-harness/?utm_source=chatgpt.com)|Codex Runtime、Session State、App Server 和執行事件。|
|[From model to agent](https://openai.com/index/equip-responses-api-computer-environment/?utm_source=chatgpt.com)|從單純 Model 到具備電腦操作環境的 Agent。|
|[Harness engineering](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com)|如何建立 Agent-first Software Engineering Environment。|
|[Testing Agent Skills with Evals](https://developers.openai.com/blog/eval-skills?trk=article-ssr-frontend-pulse_little-text-block&utm_source=chatgpt.com)|如何客觀驗證 Skills 的有效性。|

# **Part XIV：最終總結**

## **34. 從 LLM Architecture 角度重新理解所有技術**

|技術|從 LLM Input / Output 角度理解|
|---|---|
|Pretraining|建立 Model Weights 中的既有知識與生成能力。|
|Fine-tuning|修改 Model Parameters，調整能力及行為。|
|Prompt Engineering|設計輸入給模型的 Instructions。|
|Context Engineering|控制每次 Inference 取得哪些資訊。|
|AGENTS.md|自動載入的持久化工程規範 Context。|
|SKILL.md|按需求載入的可重用程序與技術 Context。|
|Agent Configuration|為不同 Agent 提供角色指令與執行設定。|
|RAG|從外部知識來源檢索資訊並加入 Context。|
|Tool Calling|讓 Model Output 成為結構化操作請求。|
|MCP|標準化 Agent 與外部 Tools、Resources 的連接方式。|
|Agent Harness|管理 Context、Model Calls、Tools、Permissions、State 與 Feedback。|
|Multi-Agent System|多個具有不同 Context 和責任的 Agent Loops。|
|CI/CD|獨立於模型推論的自動驗證及交付機制。|
|Agent Evals|客觀量測整套 Agent System 的執行品質。|

## **35. 最重要的一張完整架構圖**

## **Complete LLM-based Agent System**

**Human Engineer**

User Prompt / GitHub Issue

**Context Engineering**

AGENTS.md

SKILL.md

Agent Configuration

Project Requirements

References / RAG

Tool Definitions

Previous Tool Results

Environment State

Input Tokens

## **LLM / Transformer**

Embedding → Attention → MLP → Logits

Fixed Model Weights during inference

Output Tokens / Items

**Output / Action Dispatcher**

**Final Response**

文字報告

**Tool Call**

Structured Arguments

Permission + Sandbox

Tool Executor

File System

Python / CMD

Git / GitHub

MCP Tools

Subagents

Test Runners

**External State Change**

Files · Tests · Measurements

**Observations / Tool Results**

回到 Context Builder，開始下一輪 LLM Inference

**Independent Quality Gates**

Test Runner · Accuracy Metrics · CI/CD · Human Approval

最後，你可以用以下五句話掌握整套 Agent System：

**Model Weights 決定 LLM 原本具備什麼能力。**

**Context 決定 LLM 這次根據什麼資訊進行推論。**

**Skills 和 AGENTS.md 引導 LLM 選擇哪些工作方法與行動。**

**Tool Calling 讓模型生成的 Tokens 可以被轉換成外部系統的真實操作。**

**Agent Harness 負責將這一切整合成可以反覆執行、取得回饋、進行驗證且受到控制的工程系統。**

因此，當你設計 Multi-Agent System、Computer Vision Skills、Hardware Control Skills 和 CI/CD Pipeline 時，你其實不一定是在改善 LLM 模型本身，而是在改善 **LLM 所處的工程環境、取得的資訊、可以採取的行動，以及判定工作成功的方法**。

這就是 Agent Harness Engineering 與傳統 LLM Model Engineering 最根本的差別。




#### 解釋LLM控制Agent如何操作工具
```
那要怎麼從LLM model根據輸入的context預測出輸出的context, 去理解Agent的行為? 如果Agent是使用LLM, 輸入是甚麼? 輸出是甚麼? 請一步步解釋LLM控制Agent如何操作工具? 請一步步解釋LLM控制Agent如何執行工作

```
你現在問的是整個 **AI Agent、Agent Harness Engineering、Multi-Agent System 最底層的運作原理**：如果 LLM 本質上只是一個根據 Input Tokens 預測 Output Tokens 的模型，那麼它為什麼能夠讀取檔案、修改 Python Code、執行 CMD 指令、執行 Unit Tests，甚至控制其他 Agents 完成複雜的 Software Engineering 工作？

以下會根據你規劃的 `MultiAgent_tasksSchedule` 系統，從 LLM 的 Input/Output 開始，一步步延伸到完整的 Multi-Agent Engineering System。我也會區分 Codex 官方實作的機制，以及我們自行設計的 Harness 架構。

# **Part I：初學者篇 — 從 LLM 到 AI Agent**

# **1. LLM、Agent、Agent Harness 的根本差別**

## **1.1 LLM Model 本身能做什麼？**

從最基本的角度來看，你的理解是正確的。

LLM 根據目前的 Input Context，預測下一個 Token 的機率分布。

\[ P_\theta(x_{t+1}\mid x_1,x_2,\ldots,x_t) \]

接著將生成的 Token 加入序列，繼續生成下一個 Token。

例如你輸入：

```
Write a Python function to add two numbers.
```

LLM 輸出：

```
def add(a, b):    return a + b
```

但是，此時 LLM 本身：

- 沒有在你的電腦建立 `add.py`。
    
- 沒有執行 Python。
    
- 沒有檢查這段 Code 是否正常運作。
    
- 沒有存取你的 Hard Drive。
    
- 沒有呼叫 Windows Operating System。
    

它只是生成了一段代表 Python Code 的輸出。

**生成程式碼與執行程式碼，是兩個完全不同的行為。**

## **1.2 那麼 AI Agent 多了什麼？**

AI Agent 是一個以 LLM 為決策核心，並結合 Tools、Execution Environment、Context Management 及 Agent Loop 的軟體系統。

LLM 推理與決策

工具執行與結果回饋

可以用以下公式理解：

\[ \text{AI Agent} = \text{LLM}+\text{Tools}+\text{Agent Loop} +\text{Context}+\text{State} \]

而完整的 Agent Harness 還包括 Permissions、Sandbox、Verification、Orchestration、Observability 等控制機制。

|元件|實際負責的工作|類比|
|---|---|---|
|LLM Model|理解、推理、生成 Code、選擇下一步操作|大腦|
|Agent Runtime|管理 LLM 與 Tools 的互動|神經系統|
|Context|提供目前任務與環境資訊|工作記憶|
|Tools|讀寫檔案、執行指令、呼叫 API|手、眼睛|
|Environment|Repository、OS、Python、Git|工作環境|
|Skills|可重複使用的工作方法|SOP、技術手冊|
|AGENTS.md|長期工程規範|公司工程守則|
|Harness|整合、限制、驗證整個工作流程|工程管理系統|

因此，真正操作你的電腦的不是 LLM 神經網路，而是 **Agent Runtime 所管理的 Tool Executor**。

這也符合 OpenAI 公開說明的 Codex Agent Loop 運作原理。

OpenAI+1

# **2. LLM 作為 Agent 的核心時，Input 和 Output 到底是什麼？**

## **2.1 傳統使用 LLM**

假設你在 ChatGPT 輸入：

```
Implement a function to detect a cycle in a directed graph.
```

Input 是你提供的問題及相關 Context。

Output 可能是：

```
def has_cycle(graph):    ...
```

如果沒有任何工具，整個工作到此結束。

## **2.2 在 AI Agent 中使用 LLM**

假設你在 Codex 中輸入：

```
Fix the cycle detection bug in my Task Scheduler.

Use $debug-workflow.
Add independent regression tests.
Verify the fix.
```

此時 LLM 收到的 Context 並不是只有這三行文字。

### **Agent 的完整 Input Context**

System Instructions

模型及平台層級的行為規則

Developer / Role Instructions

Agent 角色、責任及操作限制

Tool Definitions

可以使用哪些 Tools、用途及參數格式

Repository Instructions

Global / Repository AGENTS.md

Skill Metadata

Skill 名稱、描述、檔案路徑

Environment Context

Working directory、Shell、相關環境資訊

User Task

Fix cycle detection bug

Conversation & Tool History

先前的操作、檔案內容、測試結果

**LLM Inference**

Tokenization → Transformer → Output Generation

**Tool Call**

要求執行下一步操作

**Assistant Message**

回答、報告或詢問使用者

實際的 API 還可能包含 model selection、reasoning settings、structured output settings 等非文字設定。

重要的是，**LLM 的 Output 不一定是要直接顯示給 User 的文字，也可能是具有特定結構的 Tool Call。**

在 OpenAI Responses API 中，`instructions`、`tools`、`input` 是組成這類請求的重要欄位。

OpenAI+1

## **2.3 Agent 的 Input / Output 與 LLM 的 Input / Output 不完全相同**

||LLM Model|AI Agent|
|---|---|---|
|Input|Tokens、Instructions、Tool Definitions、Context|使用者任務、Repository、Environment|
|Output|生成的 Token Sequence，經介面呈現為 Message 或 Tool Call 等|修改後的 Code、Tests、Reports、最終回答|
|能否讀取檔案|本身不能|透過 Tools 可以|
|能否執行程式|本身不能|透過 Tools 可以|
|能否修改環境|本身不能|有適當權限時可以|
|工作方式|Model Inference|多次 Inference + Tool Execution|
|State|依目前 Context 推理|Runtime 管理 Session 與 Workflow State|

# **3. LLM 是如何控制 Agent 操作工具的？**

這是整個系統最重要的技術之一：

**Tool Calling（亦稱 Function Calling）**

## **3.1 Step 1：Agent Runtime 先定義工具**

假設我們自行開發一個簡化的 AI Coding Agent，提供以下五種工具：

|Tool|功能|Input|Output|
|---|---|---|---|
|`list_files`|列出檔案|directory|File list|
|`read_file`|讀取檔案|path|File content|
|`write_file`|寫入檔案|path, content|Success / Error|
|`run_command`|執行指令|command|stdout, stderr, exit code|
|`spawn_agent`|建立 Subagent|role, task|Agent ID|

這些 Tools 並不是由 LLM 憑空產生出來的，而是由 Agent Runtime 或開發者事先實作與註冊。

例如 `read_file()` 可以是一個普通的 Python Function。

```
from pathlib import Pathdef read_file(path: str) -> str:    return Path(path).read_text(encoding="utf-8")
```

這就是實際操作 File System 的程式碼。

當這個 Function 被執行時，Python Runtime 才會透過作業系統讀取指定檔案。

以上只是最小示意版本，正式系統還需要路徑檢查、權限驗證及錯誤處理。

## **3.2 Step 2：將 Tool 的使用說明提供給 LLM**

只有定義 Python Function 還不夠，LLM 必須知道：

- 這個 Tool 的名稱。
    
- 它可以做什麼。
    
- 什麼情況應該使用它。
    
- 需要傳入哪些參數。
    
- 參數必須符合什麼格式。
    

因此 Agent Runtime 會透過 API 傳入類似以下的 Tool Definition：

```
{
  "type": "function",
  "name": "read_file",
  "description": "Read the content of a file in the repository.",
  "parameters": {
    "type": "object",
    "properties": {
      "path": {
        "type": "string",
        "description": "Relative path to the file."
      }
    },
    "required": ["path"],
    "additionalProperties": false
  },
  "strict": true
}
```

各欄位的用途：

|欄位|意義|
|---|---|
|`type`|這是一個 Function Tool|
|`name`|LLM 呼叫工具時使用的名稱|
|`description`|協助 LLM 理解工具用途|
|`parameters`|工具接受的參數 Schema|
|`properties`|個別參數的定義|
|`required`|必須提供的參數|
|`additionalProperties`|不允許未定義的參數|
|`strict`|啟用嚴格的 Schema 格式約束|

這份 JSON Schema 不是實際讀取檔案的程式，而是提供給模型的 **Tool Interface Contract**。

## **3.3 Step 3：LLM 生成 Tool Call**

假設 User Input 是：

```
Read src/solver.py and explain how has_cycle() works.
```

LLM 根據 Input Context，生成類似以下的 API Output：

```
{
  "type": "function_call",
  "name": "read_file",
  "call_id": "call_001",
  "arguments": "{\"path\":\"src/solver.py\"}"
}
```

注意：LLM 並沒有真的讀取 `solver.py`。

它只是生成了具有以下語意的操作要求：

```
請 Agent Runtime 執行：

read_file(path="src/solver.py")
```

這種 Tool Call 與一般 Assistant Message 不同，因為 Runtime 知道應該將它交給 Tool Executor，而不是單純顯示給 User。

## **3.4 Step 4：Agent Runtime 解析 Tool Call**

Agent Runtime 收到模型輸出後，可能執行類似以下 Python Code：

```
import jsontool_name = model_output["name"]arguments = json.loads(    model_output["arguments"])if tool_name == "read_file":    result = read_file(**arguments)
```

逐行理解：

|Code|用途|
|---|---|
|`model_output["name"]`|取得 LLM 選擇的工具|
|`json.loads(...)`|將參數字串轉為 Python Dictionary|
|`if tool_name == "read_file"`|選擇對應的 Tool Implementation|
|`read_file(**arguments)`|真正執行 Python Function|
|`result`|保存實際檔案內容|

所以從系統角度來說：

```
LLM Output Tokens
    ↓
Structured Tool Call
    ↓
Runtime parses tool call
    ↓
Python Function
    ↓
Operating System
    ↓
File System
```

**這就是純粹的 LLM 文字輸出，如何被轉化成實際電腦操作的關鍵。**

## **3.5 Step 5：將 Tool Result 回傳給 LLM**

假設真正讀取出的 `solver.py` 內容是：

```
def has_cycle(graph):    return False
```

Agent Runtime 會將這個結果包裝成新的 Context：

```
{
  "type": "function_call_output",
  "call_id": "call_001",
  "output": "def has_cycle(graph):\n    return False"
}
```

`call_id` 用來讓這個結果與之前的 Tool Call 正確配對。

接著，LLM 便可以在後續 Inference 中根據真正的檔案內容分析問題。

這是 OpenAI Function Calling 所定義的基本互動模式。

OpenAI API

## **3.6 完整的 Tool Calling Sequence Diagram**

你可以看到，在這個流程中 LLM 至少進行了兩次 Inference：

第一次負責選擇讀取檔案的操作，第二次負責理解工具讀取出的檔案內容。

# **4. Agent Loop：LLM 如何持續執行複雜工作？**

如果 Agent 只執行一次 Tool Call，它只能完成非常簡單的工作。

例如修正一個 Bug 通常需要：

讀取需求 → 讀取 Code → 分析問題 → 建立測試 → 執行測試 → 修改 Code → 重新執行測試 → 驗證結果。

因此 Agent Runtime 必須有一個持續執行的迴圈，稱為 **Agent Loop**。

簡化的 Agent Loop：

```
context = build_initial_context(user_request)while True:    output = llm.generate(context, tools)    if output.type == "tool_call":        result = execute_tool(output)        context.append(output)        context.append(result)    else:        return output
```

這裡最重要的是：

每一次 LLM Inference 產生的操作，以及該操作造成的結果，都可以成為下一次 LLM Inference 的 Input Context。

因此 Agent 不是一次預測完所有工作，而是能夠根據中途觀察到的結果，不斷調整後續操作。

# **5. 具體範例：從 LLM Input / Output 理解 Agent 如何修正 Bug**

以下使用你規劃的 Task Scheduler Project。

假設需求為：

```
Task A depends on B.
Task B depends on A.

has_cycle() should return True,
but it currently returns False.
```

要求 Codex：

```
Use $debug-workflow to fix Issue #12.

Create an independent regression test.
Preserve existing public APIs.
Run the required tests.
```

以下是模擬的 Agent Execution Trace。Bug、API、測試數量及執行結果都是教學示意，不是你目前 Repository 的實際執行紀錄。

## **5.1 互動式 Agent Loop 示範**

你可以逐步切換，觀察每一次 LLM Inference 的 Input、Output，以及 Agent Runtime 真正執行的工作。

Agent Execution Simulator1 / 9

# **Step** **1****：****讀取 Debug Skill**

LLM Input Context（摘要）

User: Fix Issue #12 using $debug-workflow.  
Available skill:  
debug-workflow  
.agents/skills/debug-workflow/SKILL.md

LLM Output

{  
"name": "read_file",  
"arguments": {  
"path": ".agents/skills/debug-workflow/SKILL.md"  
}  
}

Tool Execution Result

Read bug report.  
Reproduce the bug.  
Create an independent regression test.  
Confirm test FAIL.  
Implement fix.  
Confirm test PASS.

**實際發生的行為**

讀取 SKILL.md，尚未修改任何程式碼。

Workspace 中已修改的檔案

無

上一步下一步

這個範例刻意讓每次 Inference 只選擇一個操作，以便理解。實際 Agent 可以在一次模型回應中要求多個 Tool Calls，也可以使用其他更複雜的執行方式。

## **5.2 從 Context 的變化理解 Agent 的行為**

|Inference|新增的 Input Context|LLM 選擇的操作|
|---|---|---|
|1|User Task、Skill Metadata|讀取 SKILL.md|
|2|Skill 完整內容|讀取 solver.py|
|3|Production Code|讀取現有測試|
|4|測試架構與需求|新增 Regression Test|
|5|Test Patch 成功|執行 Unit Tests|
|6|測試失敗的證據|修正 Production Code|
|7|Production Patch 成功|重新執行 Unit Tests|
|8|測試通過的證據|檢查 Git Diff|
|9|完整操作與驗證紀錄|生成工作報告|

這也解釋了為什麼 Agent 有時候可以自行修正自己的錯誤。

假設第 7 步執行測試時，出現以下錯誤：

```
TypeError: 'TaskGraph' object is not iterable
```

這個錯誤會成為下一次 LLM Inference 的 Input Context。

LLM 可以因此選擇讀取 `task_graph.py`，理解 `TaskGraph` 的正確 API，再修改實作。

它不需要重新訓練 Model，也不需要更新 Model Weights。

它只是取得了新的資訊，並根據新的 Context 產生不同的 Output。

# **Part II：從 LLM Input / Output 理解 AGENTS.md、Skills 和 Harness**

# **6. Agent 如何知道要去哪裡讀取 AGENTS.md 和 SKILL.md？**

首先必須區分兩種行為：

|行為|主要負責者|
|---|---|
|根據預設規則探索設定檔的位置|Agent Runtime|
|理解設定檔的自然語言內容|LLM|
|選擇適合的 Skill|LLM 或 Runtime 的選擇機制|
|實際讀取 Skill 檔案|Runtime / Tool Executor|
|根據 Skill 決定下一步操作|LLM|
|執行安全限制及強制政策|Harness|

LLM 本身並沒有天生知道你的 `D:\AI coding\` 裡有什麼檔案。

這些資訊必須透過 Agent Runtime 提供。

## **6.1 Codex 啟動時的 Initialization**

假設你在 Windows CMD 輸入：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule"

codex
```

概念上的 Runtime Initialization 流程為：

**Codex CLI 啟動**

取得 Current Working Directory

Runtime Configuration

config.toml

Persistent Instructions

AGENTS.md

Agent Discovery

.codex/agents/*.toml

Skill Discovery

.agents/skills/

**Initialize Runtime State**

Tools、Sandbox、Permissions、Agent Roles

**Context Builder**

組合適用的 Instructions、Skill Metadata、User Task

**LLM Inference**

這不是指每個檔案的完整內容都會立即送入 LLM，而是 Runtime 根據檔案種類、載入規則及當前任務進行處理。

## **6.2 AGENTS.md 如何進入 LLM Context？**

依照 Codex 目前的官方文件，它有預定義的 Instructions Discovery 規則，包括 Global Instructions，以及從 Project Root 到目前 Working Directory 路徑上的適用 Instructions。也支援 `AGENTS.override.md` 等覆寫方式。

ChatGPT Learn

例如：

```
%USERPROFILE%\.codex\
└── AGENTS.md

D:\AI coding\MultiAgent_tasksSchedule\
├── AGENTS.md
└── src\
    ├── AGENTS.md
    ├── solver.py
    └── test_solver.py
```

如果適用的 Instructions 是：

Global AGENTS.md：

```
- Preserve existing public APIs.
- Add regression tests when fixing bugs.
- Never weaken existing tests.
```

Repository AGENTS.md：

```
- Use Python 3.12 and uv.
- Run tests using unittest.
- Implementers own production code.
- Testers own test code.
```

這些自然語言 Instructions 會成為 LLM 可使用的 Context。

概念上可以表示為：

```
[Platform Instructions]

You are an AI coding agent.

[Global Repository Instructions]

Preserve existing public APIs.
Add regression tests when fixing bugs.
Never weaken existing tests.

[Project Instructions]

Use Python 3.12 and uv.
Run tests using unittest.

[User Task]

Fix Issue #12.
```

LLM 根據訓練時建立的語言理解、程式設計與指令遵循能力，生成符合這些 Instructions 的後續操作。

但要特別注意：

`AGENTS.md` 本身不是 Python Code，不是 OS-level Policy，也不是可以覆寫模型最高層級規則的 System Prompt。

## **6.3 SKILL.md 如何進入 LLM Context？**

Skills 與 AGENTS.md 有一項重要差別，就是 **Progressive Disclosure（漸進式揭露）**。

Codex 官方文件說明，初期會提供 Skills 的 Metadata，在選擇使用某個 Skill 後，再取得完整的 Skill Instructions。

ChatGPT Learn+1

假設你的 Repository 有：

```
.agents/skills/
├── development-workflow/
│   └── SKILL.md
├── debug-workflow/
│   └── SKILL.md
├── testing-workflow/
│   └── SKILL.md
├── code-review/
│   └── SKILL.md
└── performance-analysis/
    └── SKILL.md
```

在初期，LLM Context 可能只包含以下摘要：

```
Available Skills:

1. development-workflow
   Use for implementing new features.
   Path: .agents/skills/development-workflow/SKILL.md

2. debug-workflow
   Use for investigating and fixing bugs.
   Path: .agents/skills/debug-workflow/SKILL.md

3. testing-workflow
   Use for designing independent tests.
   Path: .agents/skills/testing-workflow/SKILL.md

4. code-review
   Use for independent code review.
   Path: .agents/skills/code-review/SKILL.md
```

當你輸入：

```
Use $debug-workflow to fix Issue #12.
```

Codex 便可以取得對應的 Skill 內容。

### **Progressive Disclosure**

Level 1 — Discovery

development-workflow

Metadata only

debug-workflow

Selected

testing-workflow

Metadata only

code-review

Metadata only

performance-analysis

Metadata only

Level 2 — Load selected SKILL.md

**debug-workflow**

Read bug report → Reproduce → Root Cause → Regression Test → Fix → Verify

Level 3 — Additional Resources（if needed）

scripts/

references/

assets/

這個設計避免每一次 LLM Inference 都需要讀取所有 Skills 的完整內容。

# **7. SKILL.md 裡的自然語言如何變成真正執行的工作？**

假設 `debug-workflow/SKILL.md` 內容為：

```
---
name: debug-workflow
description: Investigate and fix software defects.
---

# Debug Workflow

1. Understand the bug report.
2. Reproduce the issue.
3. Identify the root cause.
4. Create an independent regression test.
5. Confirm that the regression test fails.
6. Implement the minimal fix.
7. Confirm that all required tests pass.
8. Report verification evidence.
```

其中：

```
Create an independent regression test.
```

這句話不是 Function，也不是 Command。

它如何變成真正的 Regression Test？

## **7.1 LLM 將抽象任務轉換成具體操作**

LLM 可以根據 Context，將這個抽象目標分解成以下工作：

|抽象 Instruction|具體操作|
|---|---|
|Create a regression test|找出 Test Files|
|Independent|從 Requirements 推導 Expected Results|
|Regression|建立可以重現 Bug 的 Input|
|Test|生成 unittest Code|
|Create|呼叫檔案修改工具|
|Confirm it fails|呼叫 Shell Tool 執行測試|

假設目前 Bug 是：

```
A cyclic dependency is not detected.
```

根據需求，LLM 可以生成：

```
def test_two_node_cycle(self):    graph = {        "A": ["B"],        "B": ["A"]    }    self.assertTrue(has_cycle(graph))
```

但生成這段 Code 還沒有完成實際工作。

## **7.2 LLM 將 Code 包裝成 Tool Call**

概念上的模型輸出：

```
{
  "name": "write_file",
  "arguments": {
    "path": "src/test_solver.py",
    "content": "import unittest\n..."
  }
}
```

Runtime 將這個 Tool Call 對應到真正的 Function。

```
def write_file(path: str, content: str):    Path(path).write_text(        content,        encoding="utf-8"    )
```

當 Python Function 被執行時，才會有實際檔案修改。

正式系統通常會使用 Patch 工具進行局部修改，而不是直接覆蓋整個現有 Test File。

## **7.3 接著 LLM 生成執行測試的 Tool Call**

```
{
  "name": "run_command",
  "arguments": {
    "command": "uv run --locked python -m unittest discover -s src -v"
  }
}
```

Runtime 真正執行指令後，會得到測試結果。

```
FAIL: test_two_node_cycle

AssertionError: False is not true

Exit code: 1
```

這個結果再次進入 LLM Context。

因此，從最底層角度來看，SKILL.md 的內容經歷了以下轉換：

SKILL.md

Create an independent regression test.

Input Context

Skill + Requirements + Existing code

LLM Inference

生成測試設計、Python Code 與操作要求

Structured Tool Call

apply_patch(path, patch)

Tool Executor

實際修改 test_solver.py

Operating System

將檔案內容寫入 File System

Verification Tool

執行 unittest 並取得結果

Updated Context

將測試結果提供給下一次 LLM Inference

**SKILL.md 不會被編譯成新的神經網路，也不會永久修改 LLM 的 Model Weights。**

它透過改變 Input Context，影響 LLM 接下來生成的 Tokens、Code 與 Tool Calls。

# **8. Skills 是如何讓 LLM 具備新的專業知識？**

這裡可以使用你熟悉的 Computer Vision Model 做類比。

假設一個已經訓練好的 Vision Foundation Model：

\[ y=f_\theta(x) \]

當你改變輸入影像 \(x\)，會得到不同的輸出 \(y\)，但 Model Parameters \(\theta\) 沒有改變。

對於 LLM Agent，可以用類似的方式理解：

\[ a_t \sim P_\theta(a_t\mid C_t) \]

其中 \(C_t\) 是目前 Context，\(a_t\) 是模型生成的下一個操作或回應。

加入 Skills 之後：

\[ C_t = [C_{\text{base}}, C_{\text{project}}, C_{\text{skill}}, C_{\text{task}}, C_{\text{history}}] \]

因此模型的輸出分布會改變，但模型的 Weights 並沒有被重新訓練。

## **8.1 沒有 Skill vs. 有 Skill**

**沒有 Debug Skill**

Input Context

Fix the cycle detection bug.

Same LLM

可能的行為

Read code  
↓  
Modify code  
↓  
Run existing tests  
↓  
Report

**加入 Debug Skill**

Input Context

Fix bug + Debug SOP + Testing Rules

Same LLM

期望的行為

Reproduce  
↓  
Root cause  
↓  
Regression test (RED)  
↓  
Fix (GREEN)  
↓  
Review & Verify

兩個 Agent 可以使用完全相同的 LLM Model。

因為輸入的 Context 不同，所以產生的 Agent 行為也可能不同。

但這只是提高遵循流程的可能性，不代表 LLM 必然會完成所有步驟。因此重要規則還是需要程式化驗證。

## **8.2 Skills、RAG、Fine-tuning、Tools 的差別**

|技術|改變什麼|修改 Model Weights？|
|---|---|---|
|Prompt Engineering|Input Instructions|No|
|Context Engineering|Input Context 的內容及組織|No|
|Skills|工作流程、知識、Scripts、References|No|
|RAG|動態檢索並加入相關知識|No|
|Tool Calling|Model 可要求執行的外部操作|No|
|Fine-tuning|Model 的參數與行為|Yes，或調整額外的可訓練參數|
|Model Pretraining|模型的基礎能力與參數|Yes|

Skills 提供的專業能力通常是模型原有能力、外部 Instructions、知識及可執行資源的組合。

例如 Computer Vision Skill 可以包含：

```
vision-model-optimization/
├── SKILL.md
├── references/
│   ├── onnx_export_guidelines.md
│   ├── numerical_tolerance.md
│   └── tensorrt_optimization.md
└── scripts/
    ├── compare_outputs.py
    ├── benchmark_latency.py
    └── validate_onnx_model.py
```

LLM 可以閱讀 ONNX Export Guidelines，也可以要求執行實際的 TensorRT Benchmark Script。

這就是自然語言知識與傳統可執行程式能力的結合。

# **Part III：Senior Software Engineer 篇 — 從底層實作 Agent Runtime**

# **9. 如果我們自己用 Python 開發一個 AI Agent，它到底長什麼樣子？**

接下來先不使用 Codex CLI，假設你直接使用 OpenAI API，自行建立一個小型 Coding Agent。

這可以幫你理解 Codex Harness 中最核心的功能。

## **9.1 最小化 Agent Runtime 架構**

```
minimal_coding_agent/
├── main.py
├── agent.py
├── tools.py
├── tool_schemas.py
├── context_builder.py
├── permissions.py
└── workspace/
    ├── solver.py
    └── test_solver.py
```

|File|責任|
|---|---|
|main.py|接收 User Task|
|agent.py|LLM Inference 與 Agent Loop|
|tools.py|實際 Tool Implementation|
|tool_schemas.py|提供給 LLM 的工具定義|
|context_builder.py|組合 Prompt、Skills、History|
|permissions.py|驗證工具操作權限|
|workspace/|Agent 可以操作的 Project Environment|

## **9.2 實作 Tools**

`tools.py`

```
from pathlib import PathWORKSPACE = Path("workspace").resolve()def resolve_workspace_path(path: str) -> Path:    target = (WORKSPACE / path).resolve()    if not target.is_relative_to(WORKSPACE):        raise PermissionError(            "Path outside workspace"        )    return targetdef read_file(path: str) -> str:    target = resolve_workspace_path(path)    return target.read_text(        encoding="utf-8"    )def write_file(path: str, content: str) -> str:    target = resolve_workspace_path(path)    target.parent.mkdir(        parents=True,        exist_ok=True    )    target.write_text(
```

這裡值得注意的是 `resolve_workspace_path()`。

它提供了基本的 Workspace Path Validation：

```
if not target.is_relative_to(WORKSPACE):
```

如果 LLM 要求讀取 Workspace 以外的檔案，就會拒絕。

這個安全限制是 Python Code 所執行的，而不是依賴 LLM 是否願意遵守：

```
Do not access files outside the workspace.
```

不過這仍然不是完整的 OS-level Sandbox，正式產品還需要更完善的檔案權限、程序隔離及安全控制。

## **9.3 Tool Registry**

```
TOOL_REGISTRY = {    "read_file": read_file,    "write_file": write_file}
```

Tool Registry 負責將 LLM 生成的 Tool Name 對應到實際可執行的 Function。

例如：

```
tool_name = "read_file"tool_function = TOOL_REGISTRY[tool_name]result = tool_function(    path="solver.py")
```

LLM 即使輸出一個不存在的工具：

```
{
  "name": "delete_everything"
}
```

如果 Tool Registry 沒有註冊該工具，Runtime 就不應執行。

這是 Tool Calling 中非常重要的 Allowlist 機制。

## **9.4 使用 Responses API 實作 Agent Loop**

以下使用 OpenAI Responses API 的 Function Calling 模式，提供一個教學用的 Agent Loop 核心。

假設 `TOOL_SCHEMAS` 已包含前面說明的 `read_file` 和 `write_file` Schema，`TOOL_REGISTRY` 則對應真正的 Functions。

```
import osimport jsonfrom openai import OpenAIfrom tools import TOOL_REGISTRYfrom tool_schemas import TOOL_SCHEMASclient = OpenAI()MODEL = os.environ["OPENAI_MODEL"]MAX_ITERATIONS = 20def run_agent(user_task, instructions):    context = [        {            "role": "user",            "content": user_task        }    ]    for iteration in range(MAX_ITERATIONS):        response = client.responses.create(            model=MODEL,            instructions=instructions,            tools=TOOL_SCHEMAS,            input=context        )        context.extend(response.output)
```

這段程式碼是用於理解 Agent Loop 的核心範例，不是完整的 Codex Source Code，也尚未針對你本地環境進行 API 執行驗證。

### **9.5 詳細解釋 Agent Loop 的每一部分**

|Code|Agent Harness 功能|
|---|---|
|`client = OpenAI()`|Model API Integration|
|`MODEL`|Model Selection|
|`MAX_ITERATIONS`|Execution Budget|
|`context = [...]`|初始化 Conversation State|
|`for iteration in range(...)`|Agent Loop|
|`client.responses.create(...)`|LLM Inference|
|`instructions=instructions`|System / Developer Guidance|
|`tools=TOOL_SCHEMAS`|Tool Discovery Interface|
|`input=context`|Model Input Context|
|`context.extend(response.output)`|保存 Model Output Items|
|`item.type == "function_call"`|辨識 Tool Calls|
|`json.loads(call.arguments)`|Argument Parsing|
|`TOOL_REGISTRY[call.name]`|Tool Dispatch|
|`tool(**arguments)`|真正執行工具|
|`except Exception`|Error Handling|
|`function_call_output`|將實際結果回饋給 LLM|
|`return response.output_text`|回傳 Final Assistant Message|

這個程式展示了 Agent 與 LLM 最重要的互動關係：

```
response = client.responses.create(...)
```

代表請 LLM 決定下一步。

```
result = tool(**arguments)
```

代表真正執行下一步。

```
context.append(...)
```

代表將執行結果回饋給 LLM。

這三個部分形成基本的 Closed-loop Agent System。

OpenAI 官方 Function Calling 文件也提供了相同類型的 API 互動方式。

OpenAI API

# **10. 從 AI Engineering 與 Control System 的角度理解 Agent**

從 Senior AI Engineer 的角度，可以將 AI Agent 視為一個 **Language Model-based Closed-loop Controller**。

可以進一步用數學方式表示。

LLM Policy：

\[ a_t \sim \pi_\theta(a\mid C_t) \]

其中 \(a_t\) 是模型產生的 Action。

Tool Execution：

\[ (s_{t+1},o_t)=T(s_t,a_t) \]

其中：

- \(s_t\)：目前 Environment State。
    
- \(a_t\)：LLM 要求執行的 Action。
    
- \(T\)：Tool Executor 與環境的狀態轉移。
    
- \(s_{t+1}\)：執行後的 Environment State。
    
- \(o_t\)：執行結果及 Observation。
    

Context Update：

\[ C_{t+1}=H(C_t,a_t,o_t) \]

其中 \(H\) 是 Harness 的 Context Update Function。

模型持續產生下一個 Action，Runtime 持續更新環境與 Context，直到達成停止條件。

|AI Agent 概念|Control System 對應|
|---|---|
|User Requirements|Target / Setpoint|
|LLM|Adaptive Decision Policy|
|Tool Call|Control Action|
|File System / OS|Controlled Environment|
|Unit Test Results|Feedback Signal|
|Agent Context|Information State|
|Quality Gate|Supervisory Constraint|
|Agent Loop|Closed-loop Control|
|Human Approval|External Authorization|

這不是指 LLM Agent 是傳統 PID Controller，而是可以用 Feedback Control 的概念分析其行為。

# **11. 為什麼 Agent Harness Engineering 如此重要？**

因為 LLM 負責產生可能合理的下一個操作，但不保證這個操作一定：

正確、安全、有效、符合工作範圍，或能達到所有工程品質要求。

例如你在 `reviewer.toml` 寫入：

```
developer_instructions = """
You are a senior code reviewer.

Do not modify any files.
"""
```

這只是自然語言限制。

LLM 仍然可能生成：

```
{
  "name": "write_file",
  "arguments": {
    "path": "src/solver.py",
    "content": "..."
  }
}
```

因此要在真正的 Tool Executor 加入限制。

```
def execute_tool(agent_role, tool_name, arguments):    if agent_role == "reviewer":        if tool_name not in {"read_file"}:            raise PermissionError(                "Reviewer is read-only."            )    return TOOL_REGISTRY[tool_name](        **arguments    )
```

此時即使 LLM 生成了不合法的 Action，也無法透過這個 Dispatcher 執行。

## **11.1 Prompt-based Control vs. Programmatic Control**

|工程規則|Prompt-based Control|Programmatic Control|
|---|---|---|
|Reviewer 不可修改 Code|Role Instructions|Read-only Sandbox / Tool Allowlist|
|Implementer 不可修改 Tests|AGENTS.md|File Scope Checker|
|不可以刪除既有測試|SKILL.md|Test Inventory Checker|
|必須執行 Tests|Testing Workflow|Required CI Checks|
|Coverage ≥ 90%|Prompt Requirement|Coverage Tool Exit Code|
|最多 Retry 三次|Skill Instruction|Retry Counter|
|不可直接 Push main|AGENTS.md|GitHub Rulesets|
|不可未經核准 Release|Release Instructions|Protected Environment / Approval|
|不可修改其他 Agent 的檔案|Collaboration Rules|Separate Worktrees + Scope Validation|

這也是你設計的 `MultiAgent_tasksSchedule` 中，應該將 LLM 與確定性程式控制分離的根本原因。

# **Part IV：從 LLM Input / Output 理解你的 Multi-Agent System**

# **12. Multi-Agent System 裡的每一個 Agent 都需要不同的 LLM Model 嗎？**

**不需要。**

多個 Agents 可以使用同一個 LLM Model，甚至完全相同的 Model Weights。

差異在於：

|Agent|Model|Role Context|Tools|工作目標|
|---|---|---|---|---|
|Planner|Same LLM|Architect Instructions|Read / Search|技術規劃|
|Implementer|Same LLM|Implementation Instructions|Read / Write / Execute|實作 Code|
|Tester|Same LLM|SDET Instructions|Test Write / Execute|建立獨立測試|
|Reviewer|Same LLM|Review Instructions|Read / Inspect|發現問題|
|Verifier|Same LLM|Verification Instructions|Test / Benchmark|提供驗證證據|
|Release Engineer|Same LLM|Release Instructions|Build / Git / Release|準備交付|
|Claude Reviewer|Different LLM|Independent Review|Read / Inspect|Cross-model Review|

這些 Agents 不是六個重新訓練的神經網路，而可以是六個具有不同執行設定的 Agent Sessions。

# **13. Agent TOML 檔案如何影響 LLM 的 Input？**

你原本設計：

```
.codex/
├── config.toml
└── agents/
    ├── planner.toml
    ├── implementer.toml
    ├── tester.toml
    ├── reviewer.toml
    ├── verifier.toml
    └── release-engineer.toml
```

Codex 目前官方支援在 `.codex/agents/` 放置 Project-scoped Custom Agent TOML。

ChatGPT Learn

假設：

`tester.toml`

```
name = "tester"

description = """
Design independent regression and
correctness tests.
"""

developer_instructions = """
You are a software development engineer
in test.

Derive expected behavior independently
from approved requirements.

Modify only test files.

Do not modify production code.

Report actual test results.
"""
```

Runtime 讀取 TOML 之後，可能建立類似以下邏輯的 Agent Configuration：

```
tester_agent = Agent(    name="tester",    model=selected_model,    instructions=tester_instructions,    tools=tester_tools)
```

這裡的 `Agent()` 是概念性介面，不代表 Codex 內部使用相同的 Python Class。

當 Tester Agent 進行第一次 LLM Inference 時，其 Context 概念上會包含：

```
[Shared Platform Instructions]

[Repository AGENTS.md]

[Tester Role Instructions]

You are a software development engineer
in test.

Derive expected behavior independently.

Do not modify production code.

[Assigned Task]

Create regression tests for Issue #12.

[Requirements]

A cyclic graph must return True.

[Available Tools]

...
```

而 Implementer Agent 的 Context 則會包含：

```
[Implementer Role Instructions]

You are a senior software engineer.

Modify only assigned production code.

Preserve existing public APIs.

[Assigned Task]

Fix the cycle detection algorithm.

[Approved Implementation Plan]

...
```

因為兩個 Agent 的 Context 不同，LLM 生成的操作也不同。

## **比較不同 Agent 的 LLM Context**

Planner

Shared Model

**相同的 LLM Model Weights**

Role-specific Input Context

Developer Instructions

You are a senior software architect.  
Read requirements. Identify risks.  
Do not modify production code or tests.

Task Prompt

Analyze Issue #12 and prepare an implementation plan.

Designed Tool Access

Read / Search

LLM Inference + Agent Loop

Expected Agent Output

**Implementation plan, acceptance criteria and risks.**

IMPLEMENTATION_PLAN.md

這裡有一個重要的 Codex 實作細節：目前 Custom Agent TOML 的角色指令不等同於獨立 Sandbox，部分 Session 層級的 Sandbox、Approval、MCP 設定也不能單靠 Custom Agent TOML 覆寫 Parent Session。

ChatGPT Learn

因此上圖的 Tool Access 是我們希望設計出的工程責任與權限分配。需要強制隔離時，必須依 Runtime 的實際支援能力，使用獨立 Session 或額外的控制機制。

# **14. Orchestrator Agent 是如何控制其他 Agents 的？**

假設你的 Main Codex Session 擔任 Orchestrator。

你輸入：

```
Use $development-workflow to implement Issue #12.

Delegate planning to the planner.

After approval, assign production code
to the implementer and independent tests
to the tester.

Use reviewer and verifier before preparing
the pull request.
```

Main Agent 的 LLM 會收到：

```
Available Agents:

planner
implementer
tester
reviewer
verifier
release_engineer
```

如果 Runtime 提供 Subagent Management Tools，Main Agent 就能生成相應的 Tool Call。

例如概念上的：

```
{
  "name": "spawn_agent",
  "arguments": {
    "agent_type": "planner",
    "task": "Analyze Issue #12 and prepare a plan."
  }
}
```

這時真正建立新 Agent Session 的是 Runtime。

不是 LLM 自己建立了另一個神經網路。

## **14.1 Multi-Agent Delegation Sequence**

在這個架構中，每一個 Agent 都有自己的 Agent Loop。

Orchestrator Agent 的其中一種 Tool 是建立或管理其他 Agent。

而 Subagent 的 Tools 則可能是讀取檔案、修改程式、執行測試等。

## **14.2 Orchestrator 如何收到 Subagent 的 Output？**

假設 Planner Agent 最後輸出：

```
{
  "status": "completed",
  "requirements": [
    "Detect cyclic dependencies",
    "Preserve existing public API"
  ],
  "implementation_tasks": [
    "Implement cycle detection"
  ],
  "testing_tasks": [
    "Test two-node cycle",
    "Test self cycle",
    "Test disconnected graph"
  ]
}
```

Orchestrator Runtime 可以將這份 Report 作為 Subagent Result 加入 Orchestrator LLM 的 Context。

Orchestrator 接下來便能根據這份結果生成新的 Tool Calls，分配工作給 Implementer 和 Tester。

不同 Agents 不需要直接存取彼此的 Model Weights 或隱藏推理狀態。協作可以透過 Task Messages、Reports、File Artifacts、Git Changes 和 Runtime Events 完成。

## **14.3 多個 Agents 是否可以平行執行？**

可以。在適當的 Runtime 與 Workspace 設計下，Implementation 和 Independent Testing 可以平行進行。

### **Multi-Agent Execution Timeline**

Implementation 與 Testing 可使用獨立 Workspaces，完成後再整合到相同 Revision。

不過你原本的 Debug Workflow 如果要求嚴格的 RED → GREEN 證據，Tester 必須能在修正前的 Revision 執行 Regression Test，才能確認該 Test 真正重現了原有 Bug。

# **Part V：從 LLM Input / Output 理解你的完整檔案架構**

# **15. 哪些檔案會進入 LLM Context？哪些檔案由傳統程式執行？**

這是你整個 Project 中非常重要的一個分類。

|File|誰讀取或處理？|如何影響 Agent？|
|---|---|---|
|`AGENTS.md`|Runtime + LLM|提供長期工程規範|
|`CLAUDE.md`|Claude Runtime + LLM|提供 Claude 專案規範|
|`.codex/config.toml`|Codex Runtime|控制 Session 與 Runtime 設定|
|`planner.toml`|Runtime + LLM|定義 Planner 角色|
|`implementer.toml`|Runtime + LLM|定義 Implementer 角色|
|`tester.toml`|Runtime + LLM|定義 Tester 角色|
|`reviewer.toml`|Runtime + LLM|定義 Reviewer 角色|
|`SKILL.md`|Runtime + LLM|提供工作流程及專業知識|
|`REQUIREMENTS.md`|LLM|提供功能需求及限制|
|`DESIGN.md`|LLM|提供架構設計 Context|
|`IMPLEMENTATION_PLAN.md`|LLM / Orchestrator|提供任務拆解|
|`TEST_PLAN.md`|Tester / Verifier|提供測試策略|
|`REVIEW_REPORT.md`|Orchestrator / Implementer|提供 Review Feedback|
|`VERIFICATION_REPORT.md`|Orchestrator / Human|提供驗證證據|
|`src/solver.py`|LLM + Python Runtime|產品程式碼|
|`src/test_solver.py`|LLM + unittest Runtime|測試及驗證|
|`pyproject.toml`|uv、Python Tools|管理 Dependencies 與工具設定|
|`uv.lock`|uv|確保依賴版本的一致性|
|`orchestrator.py`|Python Runtime|管理 Agents 工作流程|
|`agent_runner.py`|Python Runtime|啟動 Agent、傳遞任務|
|`quality_gate.py`|Python Runtime|確定性品質判斷|
|`workflow_state.py`|Python Runtime|保存 Workflow State|
|`schemas/*.json`|Runtime / API Validator|限制 Structured Output 格式|
|`evaluation_runner.py`|Python Runtime|執行 Agent Evaluation|
|`task-scheduler-ci.yml`|GitHub Actions|自動執行 CI|
|`task-scheduler-release.yml`|GitHub Actions|自動執行 CD|

注意有些檔案同時具有兩種用途。

例如 `pyproject.toml` 可以被 uv 真正執行其設定，也可以被 LLM 閱讀以了解專案的 Dependencies。

但是 LLM 不必閱讀每一個檔案，才能讓整個系統正常運作。

GitHub Actions 可以不經過任何 LLM，自動完成 CI。

# **16. 從底層理解你的 Agent Harness 三層架構**

### **Layer 1 — AI Intelligence Layer**

LLM Model

Reasoning

Prompt / Context

Role Instructions

Agent Skills

Tool Selection

決定應該做什麼、如何設計、如何分析及選擇下一步。

### **Layer 2 — Agent Runtime & Orchestration**

Context Builder

Agent Loop

Tool Dispatcher

Agent Runner

State Management

Retry / Permissions

Subagent Sessions

Structured Outputs

將 LLM 的輸出轉換成可管理、可執行的工程操作。

### **Layer 3 — Engineering Execution & Governance**

File System / OS

Git / Git Worktree

Python / uv

Unit / Regression Tests

Ruff / Bandit / Coverage

Quality Gates

GitHub Actions CI/CD

Human Approval

實際執行工作、驗證結果、控制風險及交付產品。

|Layer|核心問題|
|---|---|
|AI Intelligence|What should we do next?|
|Agent Runtime|How do we execute and manage the action?|
|Engineering Execution|Did the action actually succeed and satisfy requirements?|

從 Tech Lead 的角度，這三層必須清楚分離。

# **17. 為什麼需要 Python Orchestrator？只使用 LLM 控制所有工作不行嗎？**

你的架構規劃了兩個不同的成熟階段。

## **17.1 階段一：LLM-driven Orchestration**

主要使用 Codex Main Session、Native Subagents、AGENTS.md 和 Skills。

```
User
  ↓
Codex Orchestrator
  ↓
Read development-workflow Skill
  ↓
LLM decides which Agent to spawn
  ↓
LLM decides when to review
  ↓
LLM decides whether to retry
```

此時 Workflow 的主要決策由 LLM 進行。

優點是彈性高、容易建立、不需要自行實作大量程式碼。

缺點是 Workflow 可能不夠一致、可能遺漏步驟，而且很難只靠 Prompt 強制保證所有品質要求。

## **17.2 階段二：Hybrid Programmatic Orchestration**

進一步加入你規劃的：

```
scripts/orchestration/
├── orchestrator.py
├── agent_runner.py
├── quality_gate.py
└── workflow_state.py
```

此時可以用 Python Code 強制控制工作順序。

```
def run_workflow(issue):    plan = run_agent(        role="planner",        task=issue    )    require_human_approval(plan)    implementation = run_agent(        role="implementer",        task=plan    )    tests = run_agent(        role="tester",        task=issue    )    integrate_changes(        implementation,        tests    )    review = run_agent(        role="reviewer",        task=issue    )    verification = run_verification()    if not quality_gate(        review,        verification    ):        return "FIX_REQUIRED"
```

這段示意程式代表：

Python Orchestrator 決定何時呼叫各 Agents。

LLM 決定在每個 Agent 的工作範圍內，應該如何完成指定任務。

兩者不需要互相取代。

## **17.3 State Machine 與 Quality Gates**

這是你所規劃的 Level 4 向 Level 5 Autonomous Engineering 擴充時非常重要的技術。

# **18. 如何避免 LLM 自己說測試通過，就認為工作完成？**

假設 Verifier Agent 輸出：

```
{
  "status": "PASS",
  "tests_passed": 25,
  "coverage": 95.5
}
```

這仍然是 LLM 生成的報告。

即使符合 JSON Schema，也不能單憑這份報告證明測試真的通過。

因此 `quality_gate.py` 應該使用實際執行結果，例如：

```
def quality_gate(evidence):    return (        evidence["test_exit_code"] == 0        and evidence["required_tests_executed"]        and evidence["coverage"] >= 90.0        and evidence["security_check_passed"]        and evidence["performance_check_passed"]        and evidence["scope_check_passed"]        and evidence["blocking_findings"] == 0    )
```

其中 Evidence 應該來自可信的 Test Runner、CI Artifacts、Coverage Report、Scope Checker 及 Review Records，而不是讓 LLM 任意填寫。

## **18.1 互動式 Quality Gate 示範**

以下採用你之前規劃的 90% Line Coverage 作為示意門檻。

## **Deterministic Quality Gate**

PASS

# **7****/7**

Required checks passed

Unit / Regression Tests — Exit code 0

All required tests actually executed

**Line Coverage**

## **93****%**

60%

90% 門檻

100%

Security Scan Passed

Performance Requirements Met

File Scope Validation Passed

No Blocking Review Findings

Python Orchestrator Decision

## **READY_FOR_PR**

本地品質條件已滿足，仍需後續 CI 與人工核准。

不論 LLM 自己產生什麼樣的 Final Message，Quality Gate 都會根據輸入的實際 Evidence 判斷。

這正是 Agent Harness 讓 AI 工作變得可靠的主要方式之一。

# **Part VI：從實際 Codex 使用者的角度觀察 Agent Loop**

# **19. 如何在你自己的電腦觀察這些過程？**

你可以透過 Codex 的 Non-interactive Mode 與 JSON Output，觀察 Agent Runtime 的事件。

Codex 官方公開介紹了 Agent Loop 與可供程式整合的 Harness 介面。

OpenAI+1

首先在 Windows CMD 進入你的專案：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule"

codex --version

codex exec --help
```

確認安裝版本所支援的參數之後，可以嘗試：

```
codex exec --sandbox read-only --json "Inspect src/solver.py and explain how cycle detection works. Do not modify files." > agent_trace.jsonl
```

這個命令的各個部分：

|參數|功能|
|---|---|
|`codex exec`|Non-interactive Agent Execution|
|`--sandbox read-only`|使用 Read-only Sandbox 模式|
|`--json`|輸出機器可讀的 JSON Events|
|Prompt|指定 Agent 任務|
|`> agent_trace.jsonl`|CMD 將標準輸出保存到檔案|

接著：

```
type agent_trace.jsonl
```

可以觀察事件，例如 Thread 啟動、Tool Execution、Command Completion、Assistant Message 等。具體事件格式以你的 CLI Version 為準。

你可以進一步將這份 JSONL 用 Python 解析，建立自己的 Agent Observability System。

例如追蹤：

|Metric|可以反映什麼？|
|---|---|
|Tool Call Count|完成任務需要多少操作|
|Command Execution Count|Agent 執行工具的頻率|
|Failed Tool Calls|操作錯誤的頻率|
|Token Usage|Agent 的 Context 與推理成本|
|Execution Duration|完成工作的時間|
|Retry Count|Agent 修正失敗的頻率|
|Modified Files|實際工作範圍|
|Human Intervention|需要人工介入的程度|

但 JSONL Trace 不一定會包含完整的原始 LLM Prompt，也不等於可以取得模型全部隱藏的推理過程。

# **20. 最終總結：從 User Input 到完整 Multi-Agent Software Delivery**

1. User Task

Fix Task Scheduler Issue #12.

2. Harness Initialization

Load configuration, instructions, tools and skill metadata.

3. Context Construction

組合 AGENTS.md、Roles、Skills、Requirements。

4. LLM Inference

產生下一個 Tool Call 或工作回應。

5. Tool Execution

Runtime 執行讀檔、Patch、CMD 或 Subagent 操作。

6. Environment Update

Repository、Tests、Reports 產生實際變更。

7. Feedback Loop

將 Tool Results 提供給下一次 LLM Inference。

8. Multi-Agent Coordination

Planner、Implementer、Tester、Reviewer、Verifier 分工。

9. Deterministic Verification

Unit Tests、Coverage、Security、Performance、Scope。

10. CI/CD & Governance

GitHub PR、CI、Human Approval、Release。

整個系統可以濃縮成以下對照表：

|技術|從 LLM Input / Output 的角度理解|
|---|---|
|LLM|根據 Context 生成下一個 Output|
|Prompt|控制及引導模型輸出的 Input Instructions|
|AGENTS.md|可持續載入的工程規範 Context|
|Agent Role|特定 Agent 的角色 Instructions|
|Skills|可動態載入的工作流程、專業知識與資源|
|Context Engineering|決定提供哪些資訊給 LLM|
|Tool Schema|告訴 LLM 可以要求哪些外部操作|
|Tool Calling|模型生成結構化的操作要求|
|Tool Executor|將操作要求轉為真正的程式執行|
|Agent Loop|重複 Inference、Tool Execution、Context Update|
|Agent|以 LLM 為核心的閉迴路工作系統|
|Multi-Agent|多個具有不同 Context、責任及 State 的 Agent|
|Orchestrator|管理多個 Agent 的任務、依賴及執行順序|
|Harness Engineering|建立完整的執行、控制、驗證及治理環境|
|Agent Evals|系統化衡量 Agent 的工作品質|
|CI/CD|自動且可重現的工程驗證與交付機制|

## **21. 推薦的官方技術資料**

|官方資料|建議學習重點|
|---|---|
|[Unrolling the Codex Agent Loop](https://openai.com/index/unrolling-the-codex-agent-loop/?utm_source=chatgpt.com)|Codex 如何組合 Context、執行 Inference、呼叫工具|
|[OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling?utm_source=chatgpt.com)|Tool Schema、Function Call、Tool Result|
|[From Model to Agent](https://openai.com/index/equip-responses-api-computer-environment/?utm_source=chatgpt.com)|如何整合 Model 與 Computer Environment|
|[Unlocking the Codex Harness](https://openai.com/index/unlocking-the-codex-harness/?utm_source=chatgpt.com)|Agent Runtime、Session、Event Lifecycle|
|[Custom Instructions with AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md?utm_source=chatgpt.com)|Global 與 Repository Instructions|
|[Build Skills](https://learn.chatgpt.com/docs/build-skills?translationFallback=zh-Hant&utm_source=chatgpt.com)|Skill Discovery、Progressive Disclosure|
|[Codex Subagents](https://learn.chatgpt.com/docs/agent-configuration/subagents?utm_source=chatgpt.com)|Custom Agents、多代理協作|
|[Harness Engineering](https://openai.com/index/harness-engineering/?trk=public_post_comment-text&utm_source=chatgpt.com)|Agent-first Software Engineering|

上述 Python Agent Runtime、Tool Names、Task Scheduler Bug 和執行 Trace 是為了說明底層機制而設計的教學範例，不是 Codex 原始碼的逐行重建，也沒有假設你規劃中的所有 Repository 檔案已經建立。Codex 的實際 Tool Schema、Context 序列化與執行方式會隨版本及 Runtime 改變。

最後，對於你希望成為具備 Agent-first Engineering 能力的 Senior AI Engineer 或 Tech Lead，最重要的觀念是：

**LLM 的能力在於理解 Context 並生成適當的下一步操作；AI Agent 的能力在於透過 Tools 將操作變成現實；Agent Harness Engineering 的能力則在於確保這一連串操作能夠可靠、安全、可驗證、可重現地完成真正的工程目標。**




#### Codex Native Agent Harness 與 Repository-level Engineering Harness 完整解析
```
Codex本身就已經包含一套原生的 Agent Harness, 所以這套Agent Harness有包含哪些東西(譬如Session State、Tool Execution、Agent Loop、Sandbox 與 Approval Policy還有甚麼)? 請完整先介紹給初學者, 再詳細介紹細節給senior engineer, 並跟目前的system比對因為你提到"我們現在建立的是在 Codex 原生 Harness 之上的 Repository-level Engineering Harness，將Codex的通用能力轉換成適合公司Project的工程開發系統.
```
# **Codex Native Agent Harness 與 Repository-level Engineering Harness 完整解析**

根據你提供的 `MultiAgent_tasksSchedule` Project Master Context，目前我們規劃的系統並不是從零開始建立一套 AI Agent Runtime，而是**利用 Codex 已經具備的原生 Agent Harness，在上面建立一套符合公司軟體工程需求的 Repository-level Engineering Harness，再整合 Multi-Agent Collaboration、Quality Gates 與 CI/CD Pipeline。**

我會將這三者的關係、內部運作原理、對應的檔案以及實際執行流程完整拆解。

以下是根據截至 2026 年 12 月 23 日的 OpenAI 官方技術文章及 Codex 文件所整理的架構。其中會特別區分：

- **Native Codex Capability**：Codex 已經提供的原生功能。
- **Repository Engineering Design**：我們自己設計的工程規範、工具與流程。
- **Programmatic Enforcement**：透過程式、權限及基礎設施真正強制執行的控制機制。

這三個層次的差異，是理解 Agent Harness Engineering 最重要的部分。

# **Part I：初學者篇**

## **1. 什麼是 LLM、AI Agent、Agent Harness？**

首先必須將這三個概念分開。
![[Pasted image 20261223054726.png]]

**LLM — 大腦**
理解需求、分析程式碼、推理、產生程式碼、決定下一步行動。

**Agent Harness — 執行及控制系統**
管理 LLM、提供工具、讀寫檔案、執行程式、管理狀態、控制權限及處理回饋。

**AI Agent — 具有行動能力的完整系統**
結合 LLM、Harness、工具與執行環境，使 AI 能完成真實世界中的任務。

可以用下面的概念公式理解：

$\text{AI Agent} = \text{LLM} + \text{Agent Harness} + \text{Execution Environment}$

這是一個方便理解的概念模型，而不是業界統一的數學定義。

### **1.1 如果只有 LLM，沒有 Agent Harness**

假設你對 LLM 輸入：
```
Fix the bug in src/task_graph.py.
Create an independent regression test.
Run all tests.
```

LLM 可以產生：
```
def has_cycle(self):    # Proposed implementation    ...
```

也可以產生：
```
python -m unittest discover -s src -v
```

但是如果沒有外部執行系統，這些輸出不會自動：

- 讀取你電腦上的 `task_graph.py`。
- 修改實際的 Python 檔案。
- 建立 Regression Test。
- 執行 unittest。
- 取得測試失敗資訊。
- 根據錯誤重新修改程式碼。

因為模型產生的是輸出資料，而不是直接操作你的電腦。

### **1.2 如果加入 Codex Agent Harness**

![](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system%2C%20BlinkMacSystemFont%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20sans-serif%22%20font-weight%3D%22430%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(26%2C%2028%2C%2031\)%22%20viewBox%3D%220%200%20340%20365%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Crect%20x%3D%2225%22%20y%3D%228%22%20width%3D%22260%22%20height%3D%2250%22%20rx%3D%227%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%2364748b%22%2F%3E%3Ctext%20x%3D%22155%22%20y%3D%2227%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EUser%20Prompt%3C%2Ftext%3E%3Ctext%20x%3D%22155%22%20y%3D%2244%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EFix%20the%20bug%20in%20task_graph.py%3C%2Ftext%3E%3Cpath%20d%3D%22M155%2058%20V76%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cpath%20d%3D%22M151%2070%20L155%2076%20L159%2070%22%20fill%3D%22none%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%2225%22%20y%3D%2278%22%20width%3D%22260%22%20height%3D%2250%22%20rx%3D%227%22%20fill%3D%22%239575cd%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%239575cd%22%2F%3E%3Ctext%20x%3D%22155%22%20y%3D%2297%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ELLM%3C%2Ftext%3E%3Ctext%20x%3D%22155%22%20y%3D%22114%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EDecide%20to%20inspect%20the%20source%20code%3C%2Ftext%3E%3Cpath%20d%3D%22M155%20128%20V146%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cpath%20d%3D%22M151%20140%20L155%20146%20L159%20140%22%20fill%3D%22none%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%2225%22%20y%3D%22148%22%20width%3D%22260%22%20height%3D%2250%22%20rx%3D%227%22%20fill%3D%22%236094d5%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%236094d5%22%2F%3E%3Ctext%20x%3D%22155%22%20y%3D%22167%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ECodex%20Agent%20Harness%3C%2Ftext%3E%3Ctext%20x%3D%22155%22%20y%3D%22184%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EValidate%20and%20execute%20tool%20call%3C%2Ftext%3E%3Cpath%20d%3D%22M155%20198%20V216%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cpath%20d%3D%22M151%20210%20L155%20216%20L159%20210%22%20fill%3D%22none%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%2225%22%20y%3D%22218%22%20width%3D%22260%22%20height%3D%2250%22%20rx%3D%227%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%2316a34a%22%2F%3E%3Ctext%20x%3D%22155%22%20y%3D%22237%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ELocal%20Computer%3C%2Ftext%3E%3Ctext%20x%3D%22155%22%20y%3D%22254%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ERead%20file%20%2F%20Edit%20code%20%2F%20Run%20tests%3C%2Ftext%3E%3Cpath%20d%3D%22M155%20268%20V286%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Cpath%20d%3D%22M151%20280%20L155%20286%20L159%20280%22%20fill%3D%22none%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%2225%22%20y%3D%22288%22%20width%3D%22260%22%20height%3D%2250%22%20rx%3D%227%22%20fill%3D%22%23d97706%22%20fill-opacity%3D%22.09%22%20stroke%3D%22%23d97706%22%2F%3E%3Ctext%20x%3D%22155%22%20y%3D%22307%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3ETool%20Result%3C%2Ftext%3E%3Ctext%20x%3D%22155%22%20y%3D%22324%22%20font-size%3D%2210%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%3EFile%20contents%20%2F%20Test%20failure%20%2F%20Exit%20code%3C%2Ftext%3E%3Cpath%20d%3D%22M285%20313%20H315%20V103%20H287%22%20fill%3D%22none%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.8%22%20stroke-dasharray%3D%225%203%22%2F%3E%3Cpath%20d%3D%22M293%2099%20L287%20103%20L293%20107%22%20fill%3D%22none%22%20stroke%3D%22%23d97706%22%20stroke-width%3D%221.8%22%2F%3E%3Ctext%20x%3D%22327%22%20y%3D%22210%22%20transform%3D%22rotate\(-90%20327%20210\)%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22%23d97706%22%3EFeedback%20Loop%3C%2Ftext%3E%3Ctext%20x%3D%22155%22%20y%3D%22356%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20font-weight%3D%22bold%22%20fill%3D%22currentColor%22%3E%E6%8C%81%E7%BA%8C%E5%9F%B7%E8%A1%8C%EF%BC%8C%E7%9B%B4%E5%88%B0%20Agent%20%E7%B5%90%E6%9D%9F%E4%BB%BB%E5%8B%99%3C%2Ftext%3E%3C%2Fsvg%3E)
Codex 的原生 Harness 負責接收模型產生的工具呼叫，執行允許的操作，並把執行結果重新提供給模型。因此 Codex 可以真正修改你的 Repository，而不只是告訴你如何修改。OpenAI 在 [Unrolling the Codex agent loop](https://openai.com/index/unrolling-the-codex-agent-loop/?utm_source=chatgpt.com) 中詳細公開了這項運作機制。


## **2. 用軟體工程公司的組織來理解**

假設我們成立一間軟體公司，並聘請數位非常聰明的 Software Engineers。

但是光有工程師，並不代表公司可以順利運作。還需要電腦、開發環境、任務管理、測試系統、權限管理、版本控制與交付流程。

|軟體工程公司的元件|AI Agent System 對應元件|
|---|---|
|工程師的大腦|LLM|
|工程師的專業角色|Agent Role|
|公司員工手冊|AGENTS.md|
|標準作業流程 SOP|SKILL.md|
|工作需求單|Task Prompt / GitHub Issue|
|工作電腦|Execution Environment|
|IDE、Terminal|Agent Tools|
|門禁及權限管理|Sandbox / Permissions|
|主管授權|Approval Policy|
|專案經理|Orchestrator|
|工作進度記錄|State Management|
|QA 部門|Testing / Verification Agents|
|自動品質檢查設備|CI / Quality Gates|
|績效評估系統|Agent Evals|
|公司營運與管理制度|Engineering Harness|

**Codex Native Harness 已經提供通用的工作環境與執行管理能力，但它並不知道你的公司應該遵守哪些 Software Engineering Policies，也不知道 Task Scheduler 的正確產品行為。**

所以我們還需要自行建立 Repository-level Harness。

## **3. Codex Native Agent Harness 包含哪些東西？**

我將 Codex 原生能力依照工程職責整理成以下 20 個元件。這是方便學習與系統設計的分類，不代表 OpenAI 官方將原始碼剛好劃分成 20 個 Modules。

## **Codex Native Agent Harness**

**Model Inference Layer**
LLM · Reasoning · Model Provider
![[Pasted image 20261223061831.png]]


### **3.1 完整功能總表**

|#|Native Harness Component|主要功能|
|---|---|---|
|1|Agent Loop|反覆執行推理、工具呼叫、取得結果|
|2|Model Integration|呼叫模型、選擇 Model 與 Reasoning Effort|
|3|Context Assembly|組合模型所需的 Context|
|4|Instruction Discovery|自動探索並讀取 AGENTS.md|
|5|Skills Discovery & Loading|探索、選擇及載入 Skills|
|6|Context Window Management|管理 Context 容量與 Compaction|
|7|Session & Thread Management|管理對話、任務與 Session|
|8|Persistence & Resume|儲存及恢復 Agent 工作階段|
|9|Tool Registration & Dispatch|提供工具定義並分派工具呼叫|
|10|Tool Execution|執行 Shell、檔案修改等實際操作|
|11|Tool Result Handling|收集執行結果、錯誤與輸出|
|12|Sandbox|限制本地檔案及網路存取|
|13|Approval & Permission Policy|控制操作核准與權限|
|14|Configuration & Trust|載入全域及專案設定、管理信任|
|15|Subagent Runtime|建立及管理不同 Agent|
|16|Concurrency & Coordination|平行執行、等待與整合 Agent 回覆|
|17|MCP & Plugin Integration|連接外部 Tools、Data、Services|
|18|Hooks & Lifecycle Events|在指定執行階段觸發額外操作|
|19|Observability|Logs、Events、Tracing、Metrics|
|20|Programmatic Interfaces|CLI、SDK、App Server、Structured Output|

上述核心能力可以在 OpenAI 的 [Codex App Server 架構解析](https://openai.com/index/unlocking-the-codex-harness/?utm_source=chatgpt.com)、[Codex as a platform](https://developers.openai.com/blog/codex-as-a-platform?utm_source=chatgpt.com) 與官方 Configuration Reference 中找到。

注意：Codex 已經提供這些通用機制，不代表我們不需要設定它們，也不代表所有功能在你的安裝版本中都有啟用。

## **4. Codex 原生 Harness 與我們建立的 Harness 差在哪裡？**

這是整個問題的核心。
![[Pasted image 20261223065903.png]]

上圖表示的是邏輯上的分層與依賴關係，而不是每一個元件都必須經過同一個 Process。例如 GitHub Actions 可以獨立於 Codex 運作。

兩套 Harness 解決的是不同問題：

|問題|Codex Native Harness|我們的 Repository Harness|
|---|---|---|
|如何讀取檔案？|提供 File / Shell Tools|決定應該讀取哪些檔案|
|如何執行 Python？|提供 Shell Execution|規定使用 uv 及 Python 3.12|
|如何建立 Agent？|提供 Subagent Runtime|定義 Planner、Tester、Reviewer|
|如何執行測試？|呼叫指令並取得結果|定義必須執行哪些測試|
|如何使用 Skills？|提供 Discovery 與 Loading|撰寫實際的 Engineering SOP|
|如何限制寫入？|Sandbox 與 Permission|定義各 Agent 的檔案責任|
|如何保持 Context？|Session、History、Compaction|保存需求、設計與工程報告|
|如何判定任務完成？|模型決定何時結束當前 Turn|定義可驗證的 Definition of Done|
|如何處理失敗？|提供錯誤回饋及繼續執行能力|定義 Retry Budget 和 Escalation|
|如何確保品質？|可以使用測試及分析工具|建立強制 Quality Gates|
|如何合併 PR？|可以透過 Git 或 gh 操作|GitHub Rulesets 和 Human Approval|
|如何發布產品？|可以執行 Release Commands|建立完整 CD Pipeline|
這也符合 OpenAI 在 [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com) 中描述的方向：工程師需要投入更多精力建置 Agent 可以理解的環境、規則、工具與回饋迴路，而不是只要求模型產生程式碼。


## **5. 具體範例：沒有與具有 Repository Harness 的差別**

假設我們要修復 Task Scheduler 中的一個 Bug：

> 當 Task Graph 存在 Circular Dependencies 時，`has_cycle()` 未正確回傳 True。

以下是假設性的 Bug，用來說明 Harness 運作，不代表我已確認你本地 Repository 存在這項 Bug。

|                                                                                                 |                                                                                                                                                                                      |
| ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **沒有 Repository Harness**<br><br>Codex Default Workflow                                         | **具有 Repository Harness**<br><br>Agent-first Engineering                                                                                                                             |
| 1. 使用者輸入 Fix bug<br>2. Codex 自行讀取 Code<br>3. Codex 分析及修改<br>4. Codex 自行決定是否測試<br>5. Codex 判斷已完成 | 1. 讀取 AGENTS.md<br>2. 啟用 debug-workflow<br>3. Planner 分析問題<br>4. Tester 建立獨立測試<br>5. Implementer 修正 Bug<br>6. Reviewer 獨立審查<br>7. Verifier 執行 Quality Gate<br>8. CI 與 Human Approval |

兩種方式使用的底層 Codex Harness 可以完全相同。真正不同的是我們提供給 Codex 的工程制度，以及這些制度是否有程式化的強制控制。


# **Part II：Senior Software Engineer / AI Engineer 篇**

## **6. Codex Native Harness 的內部技術架構**

OpenAI 已公開 Codex 的核心實作以及 App Server 架構。

原始碼可從這裡查看：[OpenAI Codex GitHub Repository](https://github.com/openai/codex?utm_source=chatgpt.com)。

Codex Core 不只是呼叫 LLM 的 API Wrapper，而是一個負責長時間 Agentic Execution 的 Runtime。其核心以 Rust 實作，並透過不同 Client Interfaces 提供服務。
![](data:image/svg+xml;charset=utf-8,%3Csvg%20font-family%3D%22-apple-system-body%2C%20ui-sans-serif%2C%20-apple-system%2C%20system-ui%2C%20%26quot%3BSegoe%20UI%26quot%3B%2C%20Helvetica%2C%20%26quot%3BApple%20Color%20Emoji%26quot%3B%2C%20Arial%2C%20sans-serif%2C%20%26quot%3BSegoe%20UI%20Emoji%26quot%3B%2C%20%26quot%3BSegoe%20UI%20Symbol%26quot%3B%22%20font-weight%3D%22400%22%20data-d-component%3D%22svg%22%20fill%3D%22currentColor%22%20style%3D%22color%3Argb\(13%2C%2013%2C%2013\)%22%20viewBox%3D%220%200%20340%20465%22%20width%3D%22100%25%22%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%3E%3Ctext%20x%3D%22170%22%20y%3D%2214%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%20text-anchor%3D%22middle%22%20font-weight%3D%22bold%22%3EClient%20%2F%20Integration%20Layer%3C%2Ftext%3E%3Crect%20x%3D%224%22%20y%3D%2224%22%20width%3D%2280%22%20height%3D%2234%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%2244%22%20y%3D%2245%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3ECLI%3C%2Ftext%3E%3Cpath%20d%3D%22M44%2058%20V70%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Crect%20x%3D%2288%22%20y%3D%2224%22%20width%3D%2280%22%20height%3D%2234%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%22128%22%20y%3D%2245%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EIDE%20%2F%20App%3C%2Ftext%3E%3Cpath%20d%3D%22M128%2058%20V70%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Crect%20x%3D%22172%22%20y%3D%2224%22%20width%3D%2280%22%20height%3D%2234%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%22212%22%20y%3D%2245%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3ESDK%3C%2Ftext%3E%3Cpath%20d%3D%22M212%2058%20V70%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Crect%20x%3D%22256%22%20y%3D%2224%22%20width%3D%2280%22%20height%3D%2234%22%20rx%3D%225%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%22296%22%20y%3D%2245%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EAutomation%3C%2Ftext%3E%3Cpath%20d%3D%22M296%2058%20V70%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Crect%20x%3D%224%22%20y%3D%2270%22%20width%3D%22332%22%20height%3D%2242%22%20rx%3D%226%22%20fill%3D%22%2364748b%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%2394a3b8%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%2287%22%20font-size%3D%2212%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%20font-weight%3D%22bold%22%3EClient%20Protocol%20%2F%20Runtime%20Interface%3C%2Ftext%3E%3Ctext%20x%3D%22170%22%20y%3D%22101%22%20font-size%3D%2210%22%20text-anchor%3D%22middle%22%20fill%3D%22currentColor%22%3EApp%20Server%20%2F%20CLI%20execution%20interfaces%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20112%20V128%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%224%22%20y%3D%22128%22%20width%3D%22332%22%20height%3D%22259%22%20rx%3D%228%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.045%22%20stroke%3D%22%236094d5%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22148%22%20font-size%3D%2213%22%20font-weight%3D%22bold%22%20text-anchor%3D%22middle%22%20fill%3D%22%236094d5%22%3ECodex%20Core%20Runtime%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22160%22%20width%3D%22308%22%20height%3D%2237%22%20rx%3D%225%22%20fill%3D%22%238b5cf6%22%20fill-opacity%3D%22.1%22%20stroke%3D%22%239575cd%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22183%22%20text-anchor%3D%22middle%22%20font-size%3D%2212%22%20fill%3D%22currentColor%22%20font-weight%3D%22bold%22%3EAgent%20Loop%20%2F%20Model%20Inference%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22207%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%2291%22%20y%3D%22228%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EContext%20Engine%3C%2Ftext%3E%3Crect%20x%3D%22174%22%20y%3D%22207%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%22249%22%20y%3D%22228%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3ESession%20Manager%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22248%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%2291%22%20y%3D%22269%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3ETool%20Registry%3C%2Ftext%3E%3Crect%20x%3D%22174%22%20y%3D%22248%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%22249%22%20y%3D%22269%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EAgent%20Manager%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22289%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%2291%22%20y%3D%22310%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EExecution%20Policy%3C%2Ftext%3E%3Crect%20x%3D%22174%22%20y%3D%22289%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%22249%22%20y%3D%22310%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EApproval%20Manager%3C%2Ftext%3E%3Crect%20x%3D%2216%22%20y%3D%22330%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%2291%22%20y%3D%22351%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3ESandbox%20Backend%3C%2Ftext%3E%3Crect%20x%3D%22174%22%20y%3D%22330%22%20width%3D%22150%22%20height%3D%2233%22%20rx%3D%224%22%20fill%3D%22%233b82f6%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%236094d5%22%20stroke-opacity%3D%22.65%22%2F%3E%3Ctext%20x%3D%22249%22%20y%3D%22351%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EEvent%20%2F%20Log%20System%3C%2Ftext%3E%3Cpath%20d%3D%22M170%20387%20V403%20M57%20403%20H283%20M57%20403%20V413%20M170%20403%20V413%20M283%20403%20V413%22%20fill%3D%22none%22%20stroke%3D%22%2394a3b8%22%20stroke-width%3D%221.5%22%2F%3E%3Crect%20x%3D%224%22%20y%3D%22413%22%20width%3D%22106%22%20height%3D%2236%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%2316a34a%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%2257%22%20y%3D%22435%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EModel%20API%3C%2Ftext%3E%3Crect%20x%3D%22117%22%20y%3D%22413%22%20width%3D%22106%22%20height%3D%2236%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%2316a34a%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22170%22%20y%3D%22435%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3ELocal%20OS%20%2F%20FS%3C%2Ftext%3E%3Crect%20x%3D%22230%22%20y%3D%22413%22%20width%3D%22106%22%20height%3D%2236%22%20rx%3D%225%22%20fill%3D%22%2316a34a%22%20fill-opacity%3D%22.07%22%20stroke%3D%22%2316a34a%22%20stroke-opacity%3D%22.7%22%2F%3E%3Ctext%20x%3D%22283%22%20y%3D%22435%22%20text-anchor%3D%22middle%22%20font-size%3D%2211%22%20fill%3D%22currentColor%22%3EMCP%20%2F%20Services%3C%2Ftext%3E%3C%2Fsvg%3E)
依據官方公開架構整理的概念圖，不是 Rust Source Code 的精確 Module Dependency Diagram。CLI、SDK 與 IDE 不一定都使用相同的 Client Protocol。下面針對各重要子系統深入解釋。


## **7. Agent Loop：最核心的執行迴路**

### **7.1 LLM 並不直接執行程式**

從 LLM Input / Output 的角度看，模型會接收類似以下資訊：

```
{
  "instructions": "You are a coding agent.",
  "tools": [
    {
      "name": "read_file",
      "description": "Read a source file."
    },
    {
      "name": "apply_patch",
      "description": "Modify source files."
    },
    {
      "name": "shell",
      "description": "Execute a command."
    }
  ],
  "input": [
    {
      "role": "user",
      "content": "Fix the circular dependency bug."
    }
  ]
}
```

這是簡化的教學格式，並非實際 Codex API Request Schema。

模型可以選擇產生一般回答，也可以產生結構化的 Tool Call。

例如：

```
{
  "type": "function_call",
  "name": "read_file",
  "arguments": {
    "path": "src/task_graph.py"
  },
  "call_id": "call_001"
}
```

注意這時候模型還沒有真正讀取檔案。它只是產生一個表示「想讀取檔案」的結構化輸出。

真正的讀取操作由 Harness 執行。

### **7.2 Tool Call 到實際行動的完整生命週期**

### **Agent Loop 逐步互動示意**
![[Pasted image 20261223082132.png]]

|                                                                                                                                                                            |     |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --- |
| 1.  **Context Assembly**<br>Harness 組合 AGENTS.md、使用者需求、Skill、可用 Tools 及先前執行結果。<br><br>Input - User task + instructions + tools<br>Output - Model inference request<br><br> |     |
| 2. **Model Inference**<br>LLM 分析問題，決定應該先讀取 task_graph.py<br><br>Input - Model context<br>Output - read_file("src/task_graph.py")<br><br>                                   |     |
| 3. **Policy Validation**<br>Harness 驗證工具是否存在、參數是否合法，以及目前權限是否允許操作<br><br>Input - Structured tool call<br>Output - Allowed / approval required / denied<br><br>              |     |
| 4. **Tool Execution**<br>由本地執行系統讀取真正的 Python 檔案<br><br>Input - Approved file-read request<br>Output - Source code bytes / text<br><br>                                     |     |
| 5. **Result Injection**<br>Harness 將讀取結果包裝成 Tool Result，加入 Agent Context。<br><br>Input - Source code<br>Output - Updated context<br><br>                                   |     |
| 6. **Model Inference Again**<br>LLM 根據原始程式碼分析 Bug，決定產生測試或修改程式<br><br>Input - Updated context<br>Output - Next tool call<br><br>                                            |     |
| 7. **Edit and Execute Tests**<br>Harness 寫入允許修改的檔案，執行 unittest，並取得輸出及 Exit Code<br><br>Input - Patch + test command<br>Output - Test results<br><br>                       |     |
| 8. **Continue or Finish**<br>模型根據回饋繼續修正，或產生最終回答並結束 Turn。是否允許工程交付仍由外部 Quality Gate 判斷<br><br>Input - Verification feedback<br>Output - Next action / final response<br><br> |     |

OpenAI 官方公開的 Codex Agent Loop 說明即以這種反覆進行 Model Inference 與 Tool Execution 的方式運作。


### **7.3 如果我們自己從零實作 Agent Loop**

簡化後的 Python Pseudocode 可能如下：

```python
context = initialize_context()

while True:

    response = model.infer(
        context=context,
        tools=available_tools,
    )

    if response.is_final_message:
        return response.message

    context.append(response.output_items)

    for tool_call in response.tool_calls:

        decision = policy_engine.evaluate(tool_call)

        if decision.requires_approval:
            decision = request_user_approval(tool_call)

        if decision.allowed:
            result = tool_executor.execute(tool_call)
        else:
            result = create_denied_result(tool_call)

        context.append(result)

    context = manage_context_window(context)
```

逐段理解：

|Code|功能|
|---|---|
|`initialize_context()`|建立初始 Instructions、User Prompt 等|
|`while True`|維持 Agent Loop|
|`model.infer()`|呼叫 LLM 取得下一步輸出|
|`is_final_message`|判斷是否結束目前 Turn|
|`response.tool_calls`|模型要求執行的工具|
|`policy_engine.evaluate()`|檢查權限及安全策略|
|`request_user_approval()`|必要時要求使用者授權|
|`tool_executor.execute()`|執行真正的操作|
|`context.append(result)`|把結果重新加入 Context|
|`manage_context_window()`|管理過長的 Context|

真實 Codex Runtime 還需要處理非同步事件、串流、並行工具呼叫、取消、逾時、錯誤及 Session Persistence 等問題。

**上述這整套 Loop 已經由 Codex 實作，因此我們不需要在** `MultiAgent_tasksSchedule` **中重新寫一次。**

## **8. Context Engine：Codex 如何知道應該讀取哪些資訊？**

Context Engineering 可以分成兩個主要部分：

|部分|負責者|
|---|---|
|Context Loading Mechanism|Codex Native Harness|
|Context Content Design|Repository Engineer|

Codex 負責載入資訊的機制，而我們負責設計應該讓 Agent 知道哪些事情。
![[Pasted image 20261223092038.png]]


### **8.1 AGENTS.md Discovery**

假設 Repository 如下：
```
%USERPROFILE%/
└── .codex/
    └── AGENTS.md

MultiAgent_tasksSchedule/
├── AGENTS.md
└── src/
    ├── AGENTS.md
    ├── solver.py
    └── task_graph.py
```

如果你使用 Windows CMD：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule\src"

codex
```

Codex Native Harness 會依照 Working Directory 及 Project Root 探索適用的 Instructions。

概念上是：

```
Global AGENTS.md
        +
Repository AGENTS.md
        +
src/AGENTS.md
        =
Applicable Project Instructions
```

Codex 官方機制包含 `AGENTS.override.md`、其他設定的 fallback filenames，以及 Project Instructions 容量限制，預設為 32 KiB。

關鍵在於：如果你從 Repository Root 啟動 Codex，不能直接假設所有深層 Module 的 `AGENTS.md` 都會自動出現在最初的 Context 中。

官方文件：[Custom instructions with AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md?utm_source=chatgpt.com)。

### **8.2 AGENTS.md 是 Harness 還是 Prompt？**

它同時可以從不同角度分類。

|角度|分類|
|---|---|
|檔案內容|Natural Language Instructions|
|LLM Input|Persistent Prompt / Context|
|Repository 設計|Engineering Policy|
|整個系統|Repository Harness Component|
|安全強制機制|不是 Security Boundary|

例如：
```
# Testing Policy

- Never weaken existing tests.
- Preserve all public APIs.
- Run regression tests before completing a bug fix.
```

Codex 將這些文字提供給 LLM，使 LLM 更可能遵守規範。但是，單靠這個檔案並不能在 OS 層級禁止 LLM 所控制的工具修改測試。

## **9. Skills Discovery、Loading 與 Execution**

這也是 Codex 已經原生提供的重要 Harness 能力。

我們建立：

```
.agents/
└── skills/
    └── debug-workflow/
        ├── SKILL.md
        ├── scripts/
        │   └── reproduce_bug.py
        └── references/
            └── debugging-guide.md
```
Codex 知道如何探索 `.agents/skills/`，並可以利用 Skill 的 Metadata 選擇適合的 Skill。

### **9.1 Progressive Disclosure**

Codex 不需要每次啟動時都把所有 SKILL.md 完整塞進 Context，而可以先提供各 Skill 的摘要資訊，再依任務載入需要的完整內容
![[Pasted image 20261223193317.png]]


### **9.2 SKILL.md 裡面的指令如何變成真正的操作？**

例如 SKILL.md 包含：

```
Create an independent regression test.
Confirm the regression test fails before fixing the bug.
```

實際上會發生以下流程：

|Step|LLM / Harness 行為|
|---|---|
|1|Harness 載入 SKILL.md|
|2|文字內容進入模型 Context|
|3|LLM 理解應該建立 Regression Test|
|4|LLM 分析 Requirements 及原始 Code|
|5|LLM 產生測試程式碼|
|6|LLM 產生檔案修改 Tool Call|
|7|Harness 實際寫入測試檔案|
|8|LLM 要求執行測試|
|9|Harness 執行 unittest|
|10|Test Result 回到模型|
|11|LLM 根據結果決定下一步|

沒有任何程式會把英文句子 `Create an independent regression test` 直接編譯成 Python。而是 LLM 根據該句子及其他 Context，逐步決定要產生哪些 Tool Calls。

**Skill 本身並不是 executable function，而是協助模型完成任務的 Instructions 與 Resources。** 即使 Skill 包含 Python Scripts，也仍然需要執行這些 Scripts 的動作。


## **10. Session State、Thread、Turn 與 Context Compaction**

這些概念容易混淆，但對長時間 Multi-Agent 工作非常重要。

### **10.1 Thread、Turn、Item 的關係**

### **Thread / Session：Task Scheduler Development**

**Turn 1 — Analyze requirements**
User message
Read README and source files
Planning result

**Turn 2 — Approve and implement**
User approval / instruction
Code changes
Test execution
Implementation result

**Turn 3 — Independent review**
Review the changes
Inspect diff
Review findings


一個 Thread 可以包含多個 Turns，每個 Turn 又包含多個不同類型的 Items。Codex App Server 將工作過程表示為 Thread、Turn、Item，並提供對應的執行事件供 Client 使用。


### **10.2 三種 State 的差異**

這裡必須區分 Native Runtime State 與我們自己的 Engineering Workflow State。

|State Type|內容|誰負責|
|---|---|---|
|Conversation State|Messages、Tool Results、History|Codex|
|Runtime State|Active Turn、Running Tools、Subagent Status|Codex|
|Engineering Workflow State|Issue、Plan Approval、Testing、Review、CI、Release|我們的 Harness|

例如 Codex 知道：

```
Thread: running
Subagent: completed
Tool execution: failed
```

但是它不一定具有由程式強制執行的公司專案狀態：

```
Issue #12
Plan approved: true
Regression test confirmed RED: true
Independent review: pending
Release authorized: false
```

因此才會規劃自行建立：

```
scripts/orchestration/workflow_state.py
```

這不是重複實作 Codex 的 Session State，而是在管理另一個抽象層級的 State。

### **10.3 Context Compaction**

假設 Agent 開始處理一個大型專案，過程中讀取幾十個檔案、執行幾百次工具、反覆修改 Code。

歷史 Context 會持續成長。

### **Context Window Management**

以下容量比例僅為概念示意

Initial context

40%

After multiple tool calls

88%

After compaction

48%

Continue agent execution

73%

Instructions

Task context

History / Results

Codex 已具備 Context Compaction 機制，能在長時間任務中維持可繼續工作的 Context。實際機制會依版本及 Model 而有所不同。

OpenAI 已公開說明 Responses API 的 Compaction 如何用較精簡的 Context Representation 取代部分既有歷史。

OpenAI+1

但 Compaction 並不能取代：

```
REQUIREMENTS.md
DESIGN.md
IMPLEMENTATION_PLAN.md
TEST_PLAN.md
VERIFICATION_REPORT.md
```

因為重要工程決策及驗證證據應該存在可以閱讀、檢查、版本控制及稽核的檔案中，而不是只保存在模型的 Conversation Context。

這也是我們建立 Repository Harness 時需要 **Durable Engineering State** 的原因。

## **11. Tool Registration、Dispatch、Execution**

對於 Senior Engineer，可以把 Tool System 看成 LLM 與真實世界之間的 API Interface。

### **11.1 三個主要階段**

|Stage|功能|
|---|---|
|Tool Registration|定義模型可以使用哪些工具|
|Tool Dispatch|將模型的 Tool Call 分派至正確執行器|
|Tool Execution|實際執行操作並收集結果|

例如模型產生：

```
{
  "name": "shell",
  "arguments": {
    "command": "uv run --locked python -m unittest discover -s src -v"
  }
}
```

Native Harness 接收到這個 Tool Call 後，概念上執行：

```
result = subprocess.run(    command,    cwd=workspace,    capture_output=True,    text=True,)
```

然後將結果回傳給模型：

```
{
  "exit_code": 1,
  "stdout": "",
  "stderr": "AssertionError: False is not True"
}
```

這同樣是教學示意，不是 Codex Rust Source Code 的直接翻譯。

### **11.2 Native Tools 與我們的 Engineering Tools**

|Tool|由誰提供|用途|
|---|---|---|
|Shell Tool|Codex|執行 Terminal Commands|
|File Editing Tool|Codex|修改檔案|
|Subagent Tools|Codex|建立及管理 Subagents|
|MCP Client|Codex|連接 MCP Servers|
|Git|External Software|版本控制|
|GitHub CLI|External Software|操作 GitHub|
|uv|External Software|Python 環境管理|
|unittest|Python|執行測試|
|Ruff|External Software|Linting / Formatting|
|Coverage.py|External Software|Coverage Analysis|
|Bandit|External Software|Security Analysis|
|`benchmark.py`|我們自行建立|專案效能驗證|
|`check_file_scope.py`|我們自行建立|驗證修改範圍|

所以 `uv` 並不是 Codex Native Tool，但 Codex 可以透過原生 Shell Tool 呼叫 uv。

這就是為什麼我們不需要自行實作 Python Environment Manager 或 Test Runner。

## **12. Sandbox、Permissions、Approval Policy**

這是最容易把 Prompt-based Control 和 Programmatic Control 混在一起的地方。

### **12.1 三種機制的差別**

|機制|主要問題|
|---|---|
|Role Instructions|Agent 應該做什麼？|
|Sandbox / Permissions|Agent 實際被允許做什麼？|
|Approval Policy|哪些操作必須經過額外核准？|

假設 `reviewer.toml` 裡面寫：

```
developer_instructions = """
You are an independent reviewer.

Do not modify any files.
"""
```

這只代表我們告訴 LLM 不應該修改檔案。

它不會自動為 Reviewer 建立獨立的 Read-only Sandbox。

### **12.2 三種傳統 Sandbox Modes**

|Sandbox Mode|主要用途|
|---|---|
|`read-only`|閱讀及分析，限制寫入|
|`workspace-write`|開發工作，允許在配置的 Workspace 範圍內寫入|
|`danger-full-access`|不提供一般 Sandbox 隔離，風險高|

目前 Codex 也提供更細緻的 Permission Profiles，可進一步設定檔案及網路存取規則。

ChatGPT Learn+1

### **12.3 Sandbox 不等於 Approval**

### **Sandbox 與 Approval 互動示意**

簡化的教學模型：假設沒有額外的 Rules、MCP Permissions 或組織管理限制。Sandbox Mode

read-only

workspace-write

danger-full-access

Approval Policy

on-requestnever

讀取 src/solver.py

允許

修改 Workspace 的 solver.py

允許

修改 Workspace 外的檔案

可能需核准

執行需寫入 Workspace 的測試

允許

on-request 允許 Agent 在政策容許時提出額外權限請求，但並不代表使用者一定會同意。

OpenAI 在 2026 年 11 月發布的 [Inside the Codex sandbox](https://openai.com/index/inside-the-codex-sandbox/?utm_source=chatgpt.com) 中深入介紹了 Codex 如何將權限政策落實到本地執行環境。

OpenAI+1

### **12.4 目前 Multi-Agent System 必須注意的一個重要限制**

根據目前官方 Subagents 文件，**Codex Subagents 繼承 Parent Session 的 Sandbox 與 Approval Settings。Custom Agent TOML 不能自行覆寫這些權限設定來建立獨立 Sandbox。**

ChatGPT Learn+1

因此假設：

```
Main Codex Session
    Sandbox: workspace-write

    ├── Implementer
    ├── Tester
    └── Reviewer
```

即使 Reviewer 的 TOML 裡面有：

```
sandbox_mode = "read-only"
```

也不能假設 Reviewer 就會因此具有獨立的 Read-only Sandbox。

如果我們真的需要強制 Reviewer 無法修改 Production Code，應該使用另外啟動的受限 Codex Session、適當的 Permission Profile，或其他執行環境隔離機制。

這是我們原本 Multi-Agent 架構需要特別補強的地方。

## **13. Multi-Agent Runtime 與 Agent Orchestration**

### **13.1 Codex Native Subagents 已經提供什麼？**

Codex 已具備 Subagent Runtime，因此我們不需要自行建立 Thread Manager 才能進行基本 Multi-Agent Collaboration。

Native Runtime 提供的能力包括建立 Agent、配置角色、執行 Subtask、管理並行工作、等待 Agent 完成及取得 Agent 結果。

目前官方內建 Agent Roles 包括 `default`、`worker`、`explorer`，並支援透過 TOML 定義自訂 Agent。

ChatGPT Learn

**Main Codex Session**

Parent Agent / Orchestrator

**Native Subagent Runtime**

Spawn · Coordinate · Wait · Collect results

Planner

ContextAgent Loop

Implementer

ContextAgent Loop

Tester

ContextAgent Loop

Reviewer

ContextAgent Loop

各 Subagent 可以具有自己的任務 Context 和執行歷史，但不代表擁有彼此隔離的 Filesystem。

### **13.2 我們自行建立的角色設定**

```
.codex/
├── config.toml
└── agents/
    ├── planner.toml
    ├── implementer.toml
    ├── tester.toml
    ├── reviewer.toml
    ├── verifier.toml
    └── release-engineer.toml
```

例如：

```
# .codex/agents/tester.toml

name = "tester"

description = """
Design independent regression and correctness tests.
"""

developer_instructions = """
You are a software development engineer in test.

Derive expected behavior from approved requirements.
Do not use implementation output as the sole test oracle.
Modify only assigned test files.
Do not modify production code.
Report reproducible failure evidence.
"""
```

各欄位作用：

|Field|功能|
|---|---|
|`name`|Agent Identity|
|`description`|提供選擇此 Agent 的依據|
|`developer_instructions`|Role-specific Prompt|
|`model`（選用）|指定模型|
|`model_reasoning_effort`（選用）|指定推理強度|

這個 TOML 不是一個 Agent Runtime。

它只是告訴 Codex Native Runtime 如何配置特定的 Agent。

### **13.3 Concurrency Management**

目前官方文件所列的設定可以使用：

```
# .codex/config.toml

[agents]
enabled = true
max_concurrent_threads_per_session = 4
```

`enabled` 啟用 Multi-Agent Tools。

`max_concurrent_threads_per_session` 限制同時存在的 Spawned Agent Threads 數量，不包括 Primary Thread。

較早的 `max_threads` 在目前文件中被列為 Legacy Alias。

ChatGPT Learn

這種 Runtime Concurrency Control 與我們自己設計的 Workflow Dependency 不一樣。

例如我們規定：

```
Planning must complete
before implementation starts.
```

這是 Engineering Workflow 的 Dependency。

Native Runtime 提供執行多個 Agent 的能力，但我們仍需決定哪個階段可以 Parallel Execution，哪個階段必須 Sequential Execution。

## **14. Codex Native Hooks：值得加入目前架構的功能**

這是目前你提供的 Repository Master Context 中尚未明確規劃、但很值得研究的部分。

Codex 官方現在支援 Hooks，可以在 Agent Lifecycle 的特定事件觸發外部 Script 或支援的 MCP 操作。

ChatGPT Learn+1

### **14.1 Hooks 是什麼？**

Hook 可以理解為 Event-driven Callback。

不是等 LLM 自己決定是否要執行某個 Script，而是由 Runtime 在對應事件發生時觸發已配置的 Hook。

Lifecycle 事件示意；不同 Hook Event 支援不同控制能力。

### **14.2 常見 Hooks 與應用**

|Hook Event|應用於我們的 Project|
|---|---|
|`SessionStart`|檢查 Repository、載入任務資訊|
|`UserPromptSubmit`|檢查使用者輸入是否含有不應提供的敏感資料|
|`PreToolUse`|在支援的工具呼叫前進行政策檢查|
|`PostToolUse`|記錄工具執行及驗證資訊|
|`PermissionRequest`|處理額外權限請求相關流程|
|`PreCompact`|在 Context Compaction 前記錄必要資訊|
|`PostCompact`|Compaction 後補充必要 Context|
|`SubagentStart`|記錄 Agent 建立事件|
|`SubagentStop`|收集 Agent 結果及狀態|
|`Stop`|視支援能力執行完成前的檢查|
|`SessionEnd`|保存 Session Metrics|

不是每一種 Hook 都可以阻止操作或修改 Context，必須依該事件的官方介面設計。

### **14.3 Skills、Hooks、CI 的差別**

||Skills|Hooks|CI|
|---|---|---|---|
|觸發方式|使用者或模型選擇|Runtime Event|GitHub Event 等|
|執行內容|Instructions、Scripts|Callback / Script|Automated Jobs|
|主要用途|工作方法及 SOP|即時控制和回饋|獨立品質驗證|
|是否依賴 LLM 自律|較高|較低|低|
|可否強制阻止操作|單靠文字不行|部分事件可以|可阻止受保護分支合併|
|適合的例子|Debug Workflow|Tool Policy Check|Required Tests|

建議未來可以將這些檔案加入 Repository：

```
.codex/
├── config.toml
├── hooks.json
├── agents/
└── hooks/
    ├── pre_tool_use.py
    ├── post_tool_use.py
    └── session_start.py
```

這是建議增加的架構，並非目前已實作的檔案。

Hooks 必須經過信任管理，且不能當成涵蓋所有外部操作的唯一安全邊界。真正的重要權限仍需由 Sandbox、Credentials、OS 或外部平台強制控制。

官方文件：[Codex Hooks](https://learn.chatgpt.com/docs/hooks?utm_source=chatgpt.com)。

## **15. MCP 與 External Tool Integration**

Codex 已原生實作 MCP Client Integration。

MCP 是用來連接 Agent 與外部工具或資源的標準介面。

例如：

**LLM**

Decides what information or action is needed

**Codex Harness — MCP Client**

GitHub

MCP

Docs

MCP

Database

MCP

Monitoring

MCP

但是我們目前 Task Scheduler 可以直接透過：

```
gh issue view 12

gh pr diff

gh pr checks

gh run view
```

取得大部分 GitHub 工程資訊。

所以初期不需要為了使用 MCP 而使用 MCP。

|Function|GitHub CLI|GitHub MCP|
|---|---|---|
|讀取 Issue|可以|依 Server 功能|
|讀取 PR Diff|可以|依 Server 功能|
|查看 CI|可以|依 Server 功能|
|工具呼叫方式|Shell Command|Structured Tool Call|
|是否需要額外 MCP Server|不需要|需要|

等未來需要連接 Jira、Linear、內部 Wiki、Database、Production Monitoring 或其他企業工具時，再考慮 MCP。

## **16. Observability、Logging、Tracing**

一套完整 Agent Harness 必須能回答：Agent 做了什麼？執行了哪些工具？為什麼失敗？花了多少時間及資源？

Codex 已提供原生執行事件、Logs，並支援透過 OpenTelemetry 匯出相關監控資訊。

ChatGPT Learn+1

但同樣要區分兩種 Observability。

|Native Runtime Observability|Engineering Observability|
|---|---|
|Model API Requests|Issue Completion Rate|
|Token Usage|Requirement Coverage|
|Tool Call Events|Regression Test Pass Rate|
|Tool Execution Duration|Review Finding Accuracy|
|Session ID|CI Pass Rate|
|Permission Events|Human Intervention Count|
|Subagent Events|Revert Rate|
|Runtime Errors|Release Failure Rate|

Codex 可以提供部分底層 Raw Events，我們則需要決定如何將它們轉化為 Engineering Metrics。

例如未來自行建立：

```
evals/
├── evaluation_runner.py
├── metrics.py
├── datasets/
└── expected_results/
```

這個 Evaluation Harness 應該用來回答：

> 加入 Tester Agent 和 Reviewer Agent 後，Agent 的解題成功率是否真的提升？還是只是增加 Token Cost 和執行時間？

而不是只因為 Multi-Agent Architecture 看起來更完整，就認定它一定比 Single Agent 好。

# **Part III：與我們目前的 Repository System 完整比對**

## **17. 整套系統應該分成哪幾層？**

我建議將你原本的架構進一步區分為六個邏輯層次。

6

Governance & Delivery

GitHub Rulesets · Human Approval · CI/CD · Release

5

Engineering Orchestration

Workflow State · Quality Gate · Retry · Agent Coordination

4

Repository Engineering Harness

AGENTS.md · Skills · Roles · Docs · Tests · uv · Hooks

3

Native Codex Agent Harness

Agent Loop · Context · Tools · Sandbox · Subagents

2

Model Inference

LLM · Reasoning · Structured Tool Calls

1

Execution Infrastructure

Windows · Filesystem · Python · Git · Network · Hardware

Codex Native

Custom Engineering

External Governance

其中 Layer 3 是 Codex 已經實作的通用 Runtime。

我們主要需要設計的是 Layer 4、Layer 5 與 Layer 6，並整合 Layer 1 的工程工具。

## **18. 我們的 Repository 每個檔案到底負責什麼？**

以下依照你提供的完整檔案架構，將各項元件對應到底層 Native Harness 功能。

|Repository Component|使用的 Native Capability|我們新增的能力|
|---|---|---|
|`AGENTS.md`|Instruction Discovery|專案工程規範|
|`CLAUDE.md`|Claude Runtime Instructions|跨模型共用規範|
|`.codex/config.toml`|Config Loader|專案 Runtime 設定|
|`planner.toml`|Subagent Runtime|Planning Role|
|`implementer.toml`|Subagent Runtime|Implementation Role|
|`tester.toml`|Subagent Runtime|Independent Testing Role|
|`reviewer.toml`|Subagent Runtime|Review Role|
|`verifier.toml`|Subagent Runtime|Verification Role|
|`release-engineer.toml`|Subagent Runtime|Release Role|
|`development-workflow/SKILL.md`|Skill Loading|Feature Development SOP|
|`debug-workflow/SKILL.md`|Skill Loading|Bug Fix SOP|
|`testing-workflow/SKILL.md`|Skill Loading|Testing SOP|
|`code-review/SKILL.md`|Skill Loading|Review SOP|
|`performance-analysis/SKILL.md`|Skill Loading|Benchmark / Profiling SOP|
|`fix-ci/SKILL.md`|Skill Loading|CI Repair SOP|
|`release-workflow/SKILL.md`|Skill Loading|Release SOP|
|`REQUIREMENTS.md`|Context / File Tools|正式需求及 Acceptance Criteria|
|`DESIGN.md`|Context / File Tools|Architecture Knowledge|
|`IMPLEMENTATION_PLAN.md`|Context / File Tools|Approved Task Breakdown|
|`TEST_PLAN.md`|Context / File Tools|Requirement-to-test Mapping|
|`REVIEW_REPORT.md`|File Tools|審查證據及 Findings|
|`VERIFICATION_REPORT.md`|File Tools|實際驗證證據|
|`pyproject.toml`|Shell Execution|Python Dependencies 及設定|
|`uv.lock`|Shell Execution|Dependency Reproducibility|
|`check_file_scope.py`|Shell Execution|檔案修改範圍檢查|
|`check_test_inventory.py`|Shell Execution|Required Test Inventory|
|`benchmark.py`|Shell Execution|客觀效能驗證|
|`orchestrator.py`|Codex CLI / SDK / App Server|工程流程協調|
|`agent_runner.py`|Codex Programmatic Interface|Agent Invocation Adapter|
|`quality_gate.py`|Tool Results / External Tools|確定性的品質判定|
|`workflow_state.py`|不必依賴 Codex Session|Engineering State Machine|
|`schemas/*.json`|Structured Outputs|結果的資料契約|
|`evals/`|CLI Events / Reports|Workflow Evaluation|
|`CI YAML`|外部 GitHub Actions|強制自動驗證|
|`CD YAML`|外部 GitHub Actions|自動化產品交付|
|`CODEOWNERS`|外部 GitHub Governance|Code Ownership|
|`.codex/hooks.json`|Native Lifecycle Hooks|自訂事件驅動控制|

最後一項 Hooks 是本次建議新增的項目。

## **19. 我們需要自己建立 orchestrator.py 嗎？**

答案是：**初期不一定需要，但若要進一步達到真正可程式化控制的 Agent-first Engineering System，就很有價值。**

### **19.1 Level 4A — LLM-driven Orchestration**

```
Human Engineer
       |
       v
Codex Main Agent
       |
       ├── Planner Agent
       ├── Implementer Agent
       ├── Tester Agent
       ├── Reviewer Agent
       └── Verifier Agent
```

Main Codex Agent 根據：

```
AGENTS.md
development-workflow/SKILL.md
debug-workflow/SKILL.md
```

決定如何安排工作。

優點是容易建立、成本較低、流程彈性高。

缺點是流程順序、Retry Policy、Approval Checkpoint 等規則仍然部分依賴模型是否遵循 Instructions。

### **19.2 Level 4B — Programmatic / Hybrid Orchestration**

```
Human Engineer
       |
       v
Python Orchestrator
       |
       ├── Invoke Codex Planner Session
       ├── Validate Plan Schema
       ├── Wait for Human Approval
       ├── Invoke Implementation Session
       ├── Invoke Testing Session
       ├── Run Scope Checker
       ├── Invoke Review Session
       ├── Run Deterministic Quality Gate
       └── Prepare PR
```

這時不是由 LLM 任意決定整個流程，而是由 Python State Machine 控制必要的 Workflow Transitions。

這裡的 Level 4A / 4B 是我針對我們學習專案提出的細分，不是官方業界成熟度標準。

**Level 4A**

LLM-driven

LLM Orchestrator

Codex Subagents

Tools / Tests

LLM 主導任務分配與流程決策。

**Level 4B**

Hybrid orchestration

Python State Machine

Codex Agents

Quality Gate

LLM 負責推理，程式控制重要流程轉移。

### **19.3 orchestrator.py 不應該重新實作什麼？**

我們不需要重新實作 LLM Inference、Tool Calling Protocol、Context Compaction、Codex Sandbox、Session Persistence 或基本 Agent Loop。

這些是 Codex Native Harness 的職責。

我們要建立的是控制多個 Codex Sessions 或 Agents 的上層工程流程。

## **20. 如何透過 Python 使用 Codex Native Harness？**

OpenAI 已提供不同的 Programmatic Integration 方式。

|Integration|適合的情境|
|---|---|
|Codex CLI|人類互動式開發|
|`codex exec`|自動化腳本、批次工作、CI|
|Codex SDK|Application-level Agent Integration|
|Codex App Server|Persistent Session、Streaming Events、Approval UI|

目前你的專案最適合先從 `codex exec` 開始，因為 Python 可以透過 `subprocess` 呼叫它，無須先建立完整 App Server Client。

OpenAI 官方亦將這些介面區分成不同整合場景。

OpenAI Developers+1

### **20.1 Windows CMD 基礎範例**

先檢查你實際安裝的 Codex 版本：

```
codex --version

codex exec --help
```

進入 Repository：

```
cd /d "D:\AI coding\MultiAgent_tasksSchedule"
```

使用 Read-only Sandbox 進行分析：

```
codex exec --sandbox read-only "Analyze the scheduler requirements and identify potential correctness risks."
```

取得 Machine-readable Execution Events：

```
codex exec --json --sandbox read-only "Review the scheduler implementation."
```

如果有 Structured Output Schema：

```
codex exec --sandbox read-only --output-schema schemas/review.json -o review_result.json "Review the current changes against the approved requirements."
```

這裡先假設 `schemas/review.json` 已經建立，並且符合 Codex 支援的 JSON Schema 要求。

`--json` 與 `--output-schema` 有不同用途：

|Flag|功能|
|---|---|
|`--json`|將執行過程輸出為 JSONL Events|
|`--output-schema`|約束最終回應的資料格式|
|`-o`|將最終回應寫入指定檔案|
|`--sandbox`|選擇 Sandbox Policy|

官方文件：[Non-interactive mode](https://learn.chatgpt.com/docs/non-interactive-mode?utm_source=chatgpt.com)。

### **20.2 agent_runner.py 的核心概念**

```
import subprocessdef run_codex(prompt: str, cwd: str):    command = [        "codex",        "exec",        "--sandbox",        "read-only",        "--json",        prompt,    ]    result = subprocess.run(        command,        cwd=cwd,        capture_output=True,        text=True,        encoding="utf-8",        errors="replace",        timeout=900,        check=False,    )    return {        "exit_code": result.returncode,        "stdout": result.stdout,        "stderr": result.stderr,    }
```

這段程式的目的不是實作 Agent Loop，而是將 Codex 當成一個可以程式化呼叫的 Agent Runtime。

|Code|用途|
|---|---|
|`subprocess.run()`|啟動 Codex Process|
|`cwd`|指定 Agent Workspace|
|`--sandbox read-only`|限制分析 Session 的寫入|
|`--json`|取得結構化執行 Events|
|`timeout=900`|設定外部執行時間限制|
|`returncode`|取得 Process Exit Code|
|`stdout`|收集 Execution Events|
|`stderr`|收集錯誤及診斷資訊|

正式版本還需要處理 Windows 的 Codex Executable Resolution、認證、Streaming JSONL Parsing、取消、Process Tree Cleanup、Schema Validation 和錯誤恢復。上面是架構教學範例，未在你的本地環境執行。

特別注意：Codex Process 的 Exit Code 為 0，不代表 Production Code 通過所有測試。

這兩者必須分開判定。

## **21. workflow_state.py 與 quality_gate.py**

假設我們自行建立 Workflow State Machine。

```
from enum import Enumclass WorkflowState(Enum):    PLANNING = "planning"    WAITING_FOR_APPROVAL = "waiting_for_approval"    IMPLEMENTING = "implementing"    TESTING = "testing"    REVIEWING = "reviewing"    VERIFYING = "verifying"    FIX_REQUIRED = "fix_required"    READY_FOR_PR = "ready_for_pr"    BLOCKED = "blocked"    DONE = "done"
```

其作用是保存工程狀態，而不是保存 Codex Conversation State。

實際程式還應管理執行失敗、人工拒絕、取消、恢復與 Revision 變更等額外狀態。

### **21.1 quality_gate.py 不應該只是詢問 AI 是否通過**

不好的設計：

```
if agent_response == "PASS":    allow_merge()
```

比較好的設計是將實際測試及工具產生的證據，轉換成確定性的判斷條件。

```
def evaluate_quality_gate(report):    return all([        report.unit_test_exit_code == 0,        report.required_tests_executed,        report.regression_tests_passed,        report.line_coverage >= 90,        report.branch_coverage >= 85,        report.lint_exit_code == 0,        report.security_check_passed,        report.performance_check_passed,        report.blocking_findings == 0,        report.file_scope_valid,    ])
```

90% Line Coverage 和 85% Branch Coverage 是原本規劃中的建議門檻，尚未確認 Baseline。

此外，測試與 Coverage 資料應來自可信的 Test Runner 或 CI Artifacts，而不是讓 LLM 自行填寫 Report 宣稱通過。

### **21.2 Quality Gate 互動範例**

### **Task Scheduler Quality Gate Simulator**

FAIL

模擬資料，可切換每一項檢查來觀察工程控制流程。

# **7****/****9**

Required checks passed

Unit / Regression Tests

所有必要測試通過

Test Inventory

必要測試實際被執行

Line Coverage ≥ 90%

符合設定門檻

Branch Coverage ≥ 85%

符合設定門檻

Lint / Format / Security

靜態檢查通過

Performance

符合核准的效能要求

Independent Review

沒有未解決的 Blocking Findings

File Scope

修改範圍符合授權

Revision Consistency

所有證據對應相同 Revision

Required Human Approval

**Engineering Gate:** **FAIL**

Merge Eligibility: BLOCKED

仍有必要檢查未通過，即使 Agent 宣稱完成也不能合併。

重設模擬

這就是 Deterministic Engineering Control 和 LLM-based Decision Making 的差別。

# **Part IV：完整 Task Scheduler 實際運作案例**

## **22. 從 User Prompt 一直到 CI/CD 的完整過程**

假設我們已經完成基礎 Harness 設定，現在輸入：

```
Use $debug-workflow to fix Issue #12.

Investigate the circular dependency detection bug.

Delegate requirements analysis to planner.
Delegate independent regression testing to tester.
Delegate production code changes to implementer.
Delegate code review to reviewer.
Delegate final verification to verifier.

Do not modify the public API.
Do not weaken existing tests.
Use uv for all Python commands.

Obtain approval before merging or releasing.
```

### **22.1 Execution Sequence**

## **End-to-end Multi-Agent Workflow**

點選每一個階段，查看負責元件與輸出結果。

1Initialize2Load Skill3Planning4Approval5Regression Test — RED6Implementation7Regression Test — GREEN8Independent Review9Verification10Pull Request / CI11Merge / Delivery

STEP 1

### **Initialize**

Responsible component

**Native Harness**

讀取 config.toml、AGENTS.md、Skill Metadata、Environment 與 Tools。

Expected output

Initial Context

上一步1 / 11下一步

## **23. 從 LLM Input / Output 角度理解 Regression Test**

假設 Planner 和 Tester 已經確認正式需求：

```
If a task graph contains a circular dependency,
has_cycle() must return True.
```

Tester Agent 會推導出以下案例：

**DAG**

has_cycle() = False

**Circular Dependency**

has_cycle() = True

Tester 產生測試程式碼：

```
def test_detect_three_node_cycle(self):    graph = TaskGraph()    graph.add_task("A")    graph.add_task("B")    graph.add_task("C")    graph.add_dependency("A", "B")    graph.add_dependency("B", "C")    graph.add_dependency("C", "A")    self.assertTrue(graph.has_cycle())
```

上述 `TaskGraph` API 是教學用假設，正式實作需依你原始 Repository 的 API Contract 調整。

### **此過程中各個元件的責任**

|行為|負責元件|
|---|---|
|理解 Cycle Detection Requirement|LLM|
|決定 Regression Test 案例|Tester Agent|
|提供測試方法|testing-workflow Skill|
|產生 Python Code|LLM|
|將 Code 寫入檔案|Native Harness / File Tool|
|檢查能否寫入檔案|Sandbox / Permissions|
|驗證 Tester 是否修改 Production Code|Scope Checker|
|執行 unittest|Shell Tool + Python|
|記錄 Test Results|Native Harness + Verification Script|
|檢查測試是否正確失敗|Tester / Verification Logic|
|修改 Production Code|Implementer Agent|
|判定工程工作是否符合要求|Quality Gate|

這個例子完整說明了如何從 Natural Language Instructions 轉換成實際工程行為。

# **Part V：我們還需要增加哪些 Harness Components？**

## **24. 更新後建議的 Repository 架構**

根據原本的 Master Context 和本次對 Native Harness 的分析，我建議在原始設計上補充 Hooks、Policy Configuration 和更加明確的 Task-specific State。

以下是與 Harness 直接相關的更新架構，省略部分原有產品檔案：

```
MultiAgent_tasksSchedule/
│
├── AGENTS.md
├── CLAUDE.md
├── README.md
│
├── .codex/
│   ├── config.toml
│   ├── hooks.json
│   │
│   ├── agents/
│   │   ├── planner.toml
│   │   ├── implementer.toml
│   │   ├── tester.toml
│   │   ├── reviewer.toml
│   │   ├── verifier.toml
│   │   └── release-engineer.toml
│   │
│   └── hooks/
│       ├── session_start.py
│       ├── pre_tool_use.py
│       └── post_tool_use.py
│
├── .agents/
│   └── skills/
│       ├── development-workflow/
│       ├── debug-workflow/
│       ├── testing-workflow/
│       ├── code-review/
│       ├── performance-analysis/
│       ├── fix-ci/
│       └── release-workflow/
│
├── .claude/
│   └── agents/
│       └── independent-reviewer.md
│
├── harness/
│   ├── policies/
│   │   ├── file_ownership.json
│   │   ├── quality_thresholds.json
│   │   └── workflow_policy.json
│   │
│   └── tasks/
│       └── issue-12/
│           ├── requirements.md
│           ├── implementation_plan.md
│           ├── test_plan.md
│           ├── workflow_state.json
│           ├── review.json
│           └── verification.json
│
├── scripts/
│   ├── ci/
│   │   ├── check_file_scope.py
│   │   ├── check_test_inventory.py
│   │   ├── check_quality.py
│   │   └── benchmark.py
│   │
│   └── orchestration/
│       ├── orchestrator.py
│       ├── agent_runner.py
│       ├── quality_gate.py
│       └── workflow_state.py
│
├── schemas/
├── evals/
├── docs/
├── src/
├── data/
│
├── pyproject.toml
├── uv.lock
├── .python-version
│
└── .github/
    ├── CODEOWNERS
    └── workflows/
        ├── task-scheduler-ci.yml
        ├── task-scheduler-release.yml
        └── ai-review.yml
```

其中新增的 `harness/`、`policies/`、`tasks/` 都是我們自行設計的 Convention，不是 Codex 規定必須存在的路徑。

Codex 不會僅僅因為存在 `workflow_policy.json`，就自動讀取並強制執行其中的規則。必須由 AGENTS.md 指引、Hooks 或 Orchestrator 明確載入及使用。

## **25. 哪些規則應由 Prompt 控制？哪些應由程式控制？**

這是 Senior AI Engineer 設計 Agent Harness 時最重要的工程判斷之一。

|Engineering Rule|Prompt / Skill|建議的強制機制|
|---|---|---|
|使用清楚的變數名稱|適合|Ruff / Human Review|
|避免不必要的 Refactoring|適合|Diff Review|
|先理解需求|適合|Plan Approval|
|必須建立 Regression Test|適合|Test Evidence Gate|
|Tester 不可修改 Production Code|不足|Permission Isolation / Scope Checker|
|Reviewer 不可修改任何檔案|不足|Read-only Session|
|不可刪除必要測試|不足|Protected Test Inventory|
|不可任意增加 Dependencies|不足|Dependency Diff Check|
|Coverage 必須符合門檻|不足|Coverage Exit Code|
|最多 Retry 三次|不足|Python Retry Counter|
|不可直接 Push main|不足|GitHub Rulesets|
|不可自行發布 Release|不足|Protected Release Credentials / Approval|
|不可使用未授權資料|不足|Filesystem / Credential / Network Permissions|

必須注意，Diff Checker 通常只能在操作之後偵測違規，不一定能阻止寫入當下發生。因此 Scope Checker 與 Sandbox 應該互相補充，而不能視為完全相同的控制機制。

**設計原則：需要語意理解與推理的工作交給 LLM；能以確定性規則驗證的重要條件，盡量交給傳統程式及基礎設施。**

## **26. 建議的實作順序**

不建議第一階段就同時開發完整 Python Orchestrator、App Server Client、MCP Server、Evaluation Platform 和全部 Hooks。

可以分成以下五個 Phases。

## **Implementation Roadmap**

0/25

可作為目前學習及實作的 Checklist，未預設任何尚未確認的項目已經完成。

Phase 1 — Foundation

0/4

建立可重現、可驗證的工程環境

確認 Codex CLI 與 GitHub CLI

建立 Python 3.12 / uv Environment

確認原始 Tests 及 Baseline

建立 Global / Repository AGENTS.md

Phase 2 — Structured Agent Engineering

0/5

建立 Role Instructions 和 Reusable Skills

建立 Custom Agent TOML

建立 debug-workflow

建立 testing-workflow

建立 code-review Skill

測試 Native Subagent Collaboration

Phase 3 — Verification & CI/CD

0/5

將工程品質由文字規範轉為客觀驗證

建立 File Scope Checker

建立 Test Inventory Checker

建立 Coverage / Performance Gates

建立 GitHub Actions CI

建立 Rulesets 與 Release CD

Phase 4 — Advanced Harness

0/6

加入程式化協調與更細緻控制

建立 Native Hooks

使用 Git Worktree 隔離 Workspace

建立獨立 Read-only Review Session

建立 Structured Output Schemas

建立 Python Orchestrator

建立 Workflow State Machine

Phase 5 — Evaluation & Optimization

0/5

以實驗數據驗證 Agent System

建立 Agent Evaluation Dataset

比較 Single Agent vs Multi-Agent

比較 With Skills vs Without Skills

評估 Cost、Latency、Success Rate

建立 Failure Analysis / Feedback Loop

複製 Markdown Checklist 至 Obsidian

# **Part VI：Senior Engineer 最重要的觀念總結**

## **27. Agent Harness Engineering 的四種抽象層級**

|Harness Type|主要負責工作|是否需要自行實作|
|---|---|---|
|Agent Runtime Harness|Model Loop、Tools、Session、Sandbox|Codex 已提供|
|Repository Engineering Harness|Instructions、Skills、Knowledge、Tests、Policy|我們設計|
|Orchestration Harness|Workflow、State、Retry、Task Dependencies|初期利用 Codex，進階自行設計|
|Evaluation Harness|比較 Agent、Model、Prompt、Workflow 的品質|我們設計|

你現在學習的目標，不是重新開發 Codex，而是掌握如何將 Codex 這類通用 Agent Runtime，轉換成可靠的 Domain-specific Engineering System。

這套能力也可以直接延伸至你未來其他 Computer Vision、Applied AI、LLM 或 Hardware-Software Integration 專案。

例如 Computer Vision 專案中的 Project Harness 可以增加：

|Domain|Project-specific Harness|
|---|---|
|Image Processing|Golden Images、Pixel Error Threshold|
|Camera Calibration|Reprojection Error、Calibration Fixtures|
|Object Detection|mAP、Precision、Recall Quality Gates|
|Segmentation|IoU、Dice Score Regression Tests|
|ONNX / TensorRT|Numerical Equivalence、Inference Latency|
|GPU Optimization|GPU Memory、Throughput Benchmarks|
|Hardware Integration|Mock Devices、Motion Limits、Safety Interlocks|
|GUI Development|UI Automation、Screenshot Regression|
|AI Agent Products|Tool-use Evals、Task Success Rate、Cost|

底層仍然可以使用相同的 Codex Native Agent Harness，而 Project-specific Harness 會根據領域需求改變。

## **28. 最終完整對照**

**LLM**

負責理解、推理、決策及生成下一步行動。

**Codex Native Agent Harness**

提供 Agent 執行、Context、Tools、Session、Sandbox 及 Multi-Agent Runtime。

**AGENTS.md**

定義工程師必須理解的長期專案規範。

**Skills**

定義可重複使用的專業工作流程。

**Agent Configurations**

定義不同 Agent 的角色、責任與模型配置。

**Orchestration Harness**

管理工程任務順序、依賴關係、狀態及 Retry。

**Quality Gates / CI/CD**

確保工程成果符合客觀、可重現的品質標準。

**Evaluation Harness**

衡量並持續優化整套 Agent Engineering System。

最精簡的理解方式如下：

|技術|核心問題|
|---|---|
|LLM|What should I do next?|
|Native Agent Harness|How can the model actually act?|
|Prompt Engineering|How should I instruct the model?|
|Context Engineering|What information does the model need?|
|Skills Engineering|How should recurring tasks be performed?|
|Multi-Agent Engineering|Who should perform each task?|
|Repository Harness Engineering|How should agents work within this project?|
|Orchestration Engineering|How should tasks and agents be coordinated?|
|Quality Engineering|How do we verify the work is correct?|
|Evaluation Engineering|How do we know the whole system is improving?|

## **29. 推薦閱讀的官方技術文件**

[**Unrolling the Codex agent loop**](https://openai.com/index/unrolling-the-codex-agent-loop/?utm_source=chatgpt.com)

理解 LLM Input / Output、Tool Calling、Context Assembly 和 Agent Loop 的核心原理。

[**Unlocking the Codex harness: how we built the App Server**](https://openai.com/index/unlocking-the-codex-harness/?utm_source=chatgpt.com)

理解 Codex Runtime、Thread、Turn、Item、Client Protocol 和 Session 管理。

[**Harness engineering: leveraging Codex in an agent-first world**](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com)

理解如何將 Native Codex Agent 轉換為完整公司工程開發系統。

[**Inside the Codex sandbox**](https://openai.com/index/inside-the-codex-sandbox/?utm_source=chatgpt.com)

深入理解 Sandbox、Permission Profiles 與底層安全執行機制。

[**Codex as a platform: build on the open agent harness**](https://developers.openai.com/blog/codex-as-a-platform?utm_source=chatgpt.com)

理解如何利用 CLI、SDK、App Server 建立自己的 Agent Application。

[**Codex Subagents**](https://learn.chatgpt.com/docs/agent-configuration/subagents?utm_source=chatgpt.com)

Custom Agent TOML、Concurrency、Context、Role Instructions 與 Permissions Inheritance。

[**Codex Hooks**](https://learn.chatgpt.com/docs/hooks?utm_source=chatgpt.com)

建立 Event-driven Agent Control、Lifecycle Callbacks 和自訂 Guardrails。

[**Testing Agent Skills Systematically with Evals**](https://developers.openai.com/blog/eval-skills?utm_source=chatgpt.com)

利用客觀實驗衡量 Skills 和 Agent Workflow 的實際效果。

## **30. 最後的結論**

我認為目前 `MultiAgent_tasksSchedule` 最有學習價值的地方，是讓你同時理解兩種不同的工程能力：

第一種是 **Using an Agent Harness**：懂得使用 Codex 已提供的 Agent Loop、Subagents、Skills、Context、Tools、Hooks 及 Sandbox。

第二種是 **Engineering an Agent Harness**：懂得在這些原生能力上，建立專屬於產品的工程環境、Agent Responsibilities、Workflow State、Deterministic Quality Gates、CI/CD、Governance 和 Evaluation Framework。

兩者的差距，就如同會使用 PyTorch 訓練模型，與能夠設計完整的 Machine Learning Training、Evaluation、Deployment Pipeline 的差距。

我們現階段應特別修正的觀念是：**Custom Agent Roles 不等於獨立 Sandbox，Skills 不等於強制執行的 Workflow，Agent 宣稱完成也不等於 Software Verification 通過。** 這三項需要額外的工程控制機制。

本次分析依照你提供的 Project Master Context 進行，沒有假設其中的規劃都已實作，也沒有存取或修改你本地的 Windows Repository。新增的 Hooks 架構、Level 4A/4B 分類及六層架構，是為了讓原本系統的責任界線更加清楚而提出的設計建議。

最終目標是讓整套系統具備以下特性：

**LLM 負責 Intelligence，Codex Native Harness 負責 Execution，我們的 Engineering Harness 負責 Reliability、Reproducibility、Quality 與 Governance。**