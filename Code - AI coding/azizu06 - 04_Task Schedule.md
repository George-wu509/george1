
|                                                       |     |
| ----------------------------------------------------- | --- |
| [[#### 實作Level4 Multi-Agent CI/CD在04_Task Scheduler]] |     |
| [[#### summary利用Codex建立Level 4多代理工程]]                 |     |
|                                                       |     |
|                                                       |     |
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