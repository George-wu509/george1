
|                                                                      |     |
| -------------------------------------------------------------------- | --- |
| [[#### Harness engineering apply to simplify Moonlight system repo]] |     |
|                                                                      |     |

#### Harness engineering apply to simplify Moonlight system repo
```
這一份是我最新的resume, 在我的professional experience的lead software engineer的四個bullets跟Selected AI & Engineering projects的Multi-agent software engineering framework for production ai systems.是同一份project. 這個repo有在我的github(https://github.com/George-wu509/ImagingLibWatch.git), 也有放在這個筆電的D:\Provenance Project\ImagingLibWatch. 

我希望以這個對repo的描述, 以及repo的簡化版repo. 希望能以Harness engineering: leveraging Codex in an agent-first world(https://openai.com/index/harness-engineering/?utm_source=chatgpt.com)這篇opanai的po文的方式去解釋如果我也想建立並發布一個類似我的repo軟體產品，該產品沒有使用任何手動編寫的程式碼. 

首先請先詳細解釋並用圖輔助解釋Harness engineering: leveraging Codex in an agent-first world的重點跟詳細步驟, 以及這方法的貢獻或特點(先以介紹給初學者的方式介紹, 再以介紹給senior engineer詳細介紹技術). 接著就詳細介紹如果要用這樣的流程用在我的repo, 請一步步列出每一步驟要怎麼做, 包括譬如agent.md, skills等的內容.
```
George，我詳細閱讀了你最新的 **2026.12.28 Resume**，以及 OpenAI 的 [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com)。

我認為你的 ImagingLibWatch 非常適合發展成一個完整的 **Agent-first Software Engineering 與 Harness Engineering 實作案例**，尤其你的產品本身具有 Computer Vision、AI、GPU、Hardware Automation、Distributed System、AWS 等多種技術整合需求，可以展示比一般 Web Application 更複雜的工程問題。

你可以同時展示兩個層面的能力：

- **Product Engineering**：如何建立一套自動化 AI 視覺檢測產品。
    
- **Agent-first Engineering**：如何建立一套讓 AI Agents 自主開發、測試、審查、維護與發布這個產品的工程系統。
    

這正好對應你履歷的 Professional Experience 和 Selected AI & Engineering Projects。

## **本次提供的實作檔案**

我另外建立了一份可以實際執行的簡化版 Repository，方便你一邊閱讀以下教學，一邊使用 Codex 練習。

**WatchLite — Agent-first Engineering**

Python · Codex · Multi-Agent · GitHub Actions
專案檔案

# **17**

本機測試

# **7 / 7 Passed**

Specialized Agents

# **3**

Reusable Skills

# **2**

WatchLite.zip

包含 AGENTS.md、SKILL.md、Agent TOML、影像演算法、測試、CI、打包程式及練習任務。

**關於原始 Repo 的存取限制**：你的 [ImagingLibWatch GitHub](https://github.com/George-wu509/ImagingLibWatch?utm_source=chatgpt.com) 在目前未登入的環境中回傳 404，我也無法直接存取你筆電的 `D:\Provenance Project\ImagingLibWatch`。

因此以下設計根據你的最新履歷、先前提供的專案技術資訊及 OpenAI 原文建立。WatchLite 是獨立建立的教學版本，沒有複製你的原始程式碼。以下也會區分 OpenAI 實際使用的方法與我針對你的產品提出的架構建議。

# **第一部分：OpenAI Harness Engineering 完整解析（初學者版本）**

# **1. OpenAI 這篇文章到底做了什麼？**

OpenAI 在 2026 年 2 月發表這篇文章，介紹他們進行的一個實驗。

他們從一個空白 Git Repository 開始，讓 Codex 負責產生產品的程式碼、測試、CI、文件、開發工具及監控系統，最後成功推出具有實際內部使用者和外部 Alpha 測試者的產品。

OpenAI

### **OpenAI 的工程實驗成果**

## **0**

人工編寫的程式碼行數

## **約 100 萬**

Repository 程式碼及相關內容行數

## **約 1,500**

已建立並合併的 Pull Requests

## **5 個月**

實驗開發期間

## **3 → 7 人**

工程師團隊規模

## **3.5 PR**

平均每位工程師每天的 PR 數

**估計開發時間比較**

傳統人工開發
Codex Agent-first 開發

**約 10%**

資料來自 OpenAI 原文。開發時間為團隊自行估算，並非受控實驗所證明的通用加速倍率。
OpenAI

這篇文章最重要的一句話是：

> Humans steer. Agents execute.

人類決定方向，Agents 執行工作。

但這裡有一個非常重要的問題。

**如果工程師完全不寫程式碼，那工程師每天在做什麼？**

這就是整篇文章最值得學習的地方。

# **2. 從傳統 Software Engineering 到 Agent-first Engineering**

我先將 AI Coding 的演進分成四個階段，方便理解。這是我的教學分類，並非 OpenAI 官方分級。

|工作內容|傳統開發|AI-assisted|Agent-first|
|---|---|---|---|
|定義產品需求|人|人|人|
|架構設計|人|人＋AI|人主導＋Agent|
|撰寫程式碼|人|人＋AI|Agent|
|撰寫測試|人|人＋AI|Agent|
|執行測試|人／CI|人／CI|Agent／CI|
|Debug|人|人＋AI|Agent|
|Code Review|人|人＋AI|Agent＋人|
|文件維護|人|人＋AI|Agent|
|CI/CD 建立|人|人＋AI|Agent|
|品質標準制定|人|人|人|
|重大風險決策|人|人|人|

Agent-first Engineering 的核心變化是工程師將更多時間投入到**設計開發系統本身**。

# **3. 什麼是 Harness Engineering？**

可以先使用你熟悉的自動化影像檢測設備來理解。

假設你要建立一台自動檢測手錶的機器。

你有一個非常強大的 GPU 和 AI Model，但只有 AI Model 並不能完成整個產品。

你還需要：

- Camera
    
- Motion Controller
    
- Lighting Controller
    
- Laser Sensor
    
- Calibration
    
- Image Acquisition Pipeline
    
- Error Handling
    
- Quality Control
    
- Logging
    
- Safety Interlock
    

這些系統共同讓 AI Model 能夠可靠地執行工作。

同樣的概念也可以應用在 Coding Agent。

### **對應到你的專業領域**

|自動化檢測設備|AI Coding System|
|---|---|
|AI Vision Model|GPT／LLM|
|自動化設備控制系統|Agent Runtime|
|標準操作程序 SOP|Skills|
|設備操作規範|AGENTS.md|
|Camera／Sensor|Tools／MCP|
|Calibration|Evaluation／Benchmark|
|Quality Control|Automated Testing|
|Safety Interlock|Permissions／Policy|
|Inspection Report|Test Report／PR Report|
|整體設備工程設計|Harness Engineering|

所以我會將 Harness Engineering 定義為：

**設計、建立與持續改善 AI Agent 的執行環境、專案知識、工具、限制、驗證機制及回饋迴路，使 Agent 可以可靠且可重複地完成工程任務。**

# **4. 用一個具體例子理解 Harness Engineering**

假設你的 ImagingLibWatch 目前有一個問題。

> 當手錶錶面具有強烈反光時，Autofocus 演算法會選擇錯誤的焦距位置。

## **4.1 傳統 AI Coding**

你可能會輸入：

```
Please fix the autofocus algorithm.
It sometimes selects an incorrect focus position
when the watch dial has strong reflections.
```

AI 可能產生一份修改過的程式碼。

接著你需要自己：

1. 查看修改。
    
2. 準備測試圖片。
    
3. 執行程式。
    
4. 分析焦距。
    
5. 檢查是否影響其他圖片。
    
6. 再告訴 AI 哪裡有問題。
    
7. 重複以上流程。
    

## **4.2 Agent-first Engineering**

你可以輸入：

```
Resolve Issue FOCUS-012.

The autofocus pipeline selects incorrect frames
under specular reflections.

Follow the repository engineering workflow.
Reproduce the failure, implement a fix, run
independent regression tests, request code review,
and prepare a pull request with evidence.

Use offline replay only.
```

接著 Agent 自己完成以下流程。

工程師定義問題讀取 AGENTS.md讀取 Autofocus 文件與 Skills載入歷史影像與標註重現錯誤建立 Regression Test修改 Autofocus 演算法執行測試與 Benchmark符合驗收標準？分析失敗原因Independent Code Review發現問題？建立 PR 與驗證報告人類審核重要變更否是有無

你要負責的事情變成：

- 如何定義正確的焦距？
    
- 可以容許多少誤差？
    
- 哪些 Dataset 可以作為驗證依據？
    
- 是否允許 Agent 操作實體設備？
    
- 哪些條件下可以 Merge？
    
- 哪些條件下可以 Release？
    

而這些決策需要你原本的 Computer Vision、Hardware、System Design 經驗。

# **5. OpenAI 原文最重要的十個工程方法**

以下按照原文的工程觀點整理。

## **5.1 從空白 Git Repository 開始**

OpenAI 在 2025 年 8 月底從空白 Repository 開始，第一批專案架構和開發設定就由 Codex 建立，包括最初的 `AGENTS.md`。

OpenAI

例如你可以直接要求 Codex：

```
Initialize a new Python software repository for
an automated visual inspection platform.

Create the repository structure, development
environment, testing framework, CI workflow,
architecture documentation and AGENTS.md.

Do not implement production hardware control yet.
```

Codex 自己建立所有檔案。

即使是指導 Codex 如何工作的檔案，也可以由 Codex 自己產生。

## **5.2 工程師重新定義自己的角色**

當 Agent 無法完成任務時，工程師需要分析失敗的工程原因。

例如：

|Agent 遇到的問題|工程師應改善的地方|
|---|---|
|不知道 Autofocus 如何運作|補充架構及演算法文件|
|找不到測試圖片|建立 Dataset Registry|
|無法執行 Camera API|建立 Simulator|
|不知道修改是否正確|建立 Evaluation Pipeline|
|經常違反模組依賴|建立 Architecture Test|
|重複犯相同錯誤|建立 Regression Test|
|不知道如何部署|建立 Release Skill|
|環境經常出錯|建立可重現的開發環境|

每一次失敗，都可能成為改善 Harness 的機會。

## **5.3 讓 Agent 可以觀察產品本身**

OpenAI 讓 Codex 可以直接操作其應用程式、查看 UI、DOM、Screenshots、Logs、Metrics 和 Traces。每個 Git Worktree 可以有獨立的應用程式與觀測環境。

OpenAI

對你的產品而言，Agent 應該能夠取得：

- 原始影像。
    
- Processed Image。
    
- OCR Detection Bounding Boxes。
    
- Autofocus Score Curve。
    
- Segmentation Masks。
    
- Geometric Measurement。
    
- CPU／GPU 使用率。
    
- Pipeline Latency。
    
- Error Logs。
    
- UI Screenshots。
    

舉例來說，以下是一組模擬的 Autofocus 測試資料。

### **Autofocus Debugging Example**

示意資料，非你的產品實測結果
修正前修正後
正確位置

# **0**

演算法選擇

# **+3**

驗證結果
FAIL

當 Agent 可以自己取得這些資料，就能夠建立假設、修改演算法，再執行驗證。

這對 Computer Vision Agent 特別重要，因為程式可以正常執行，影像分析結果卻可能完全錯誤。

## **5.4 將 Repository 變成完整的知識來源**

OpenAI 曾嘗試將所有規範都寫進一份巨大的 `AGENTS.md`，後來發現這會造成 Context 過度消耗、規則難以維護，以及重要資訊難以被找到。

因此他們改用精簡的 `AGENTS.md` 作為專案知識的索引。

OpenAI

例如：

```
AGENTS.md
ARCHITECTURE.md

docs/
    design-docs/
        autofocus.md
        ocr.md
        hardware.md

    product-specs/
        inspection.md
        reporting.md

    exec-plans/
        active/
        completed/

    references/
        camera-sdk.md
        motion-controller.md

    QUALITY_SCORE.md
    RELIABILITY.md
    SECURITY.md
```

Agent 收到 Autofocus 任務時，只需要讀取與 Autofocus 有關的文件。

這種方法稱為 **Progressive Disclosure**，逐步提供必要資訊。

## **5.5 讓專案對 Agent 容易理解**

如果你在公司內部知道：

- 為什麼使用某一個 Camera。
    
- 為什麼 Autofocus 需要 Laser Sensor。
    
- 為什麼 HDR 需要多個曝光值。
    
- 為什麼某個 AWS Table 使用特定的 Partition Key。
    

但這些資訊只存在你的腦中，Agent 就很難正確理解你的設計。

因此需要將這些知識轉成可被 Agent 查詢的工程資產。

|隱含知識|Repository 內的形式|
|---|---|
|系統架構|ARCHITECTURE.md|
|設計決策|Architecture Decision Records|
|演算法限制|Algorithm Specification|
|硬體限制|Hardware Contract|
|已知 Bug|Regression Tests|
|操作流程|SKILL.md|
|品質要求|Evaluation Specification|
|開發進度|Execution Plan|

這也是 Context Engineering 的重要應用。

## **5.6 使用程式強制執行架構規範**

假設你在 `AGENTS.md` 告訴 Codex：

```
The UI must not directly access hardware drivers.
```

Agent 有可能遵守，也有可能在某次修改時違反。

因此更好的方式是建立一個自動化測試，檢查 UI 是否 Import Hardware Driver。

Agent 產生 CodeArchitecture TestUI 是否直接引用 Driver？CI Failed提供違規檔案與修正方法Architecture Passed是否

OpenAI 使用自訂 Linters、結構測試及 CI 強制執行這些規範，甚至讓錯誤訊息直接提供修正方向。

OpenAI

這是 Harness Engineering 很重要的特點。

**可以自動檢查的規則，盡量轉換成機器可以執行的驗證。**

## **5.7 改變 Pull Request 與 Merge 策略**

OpenAI 發現當 Agent 可以快速產生大量修改時，過長的等待時間會成為瓶頸，因此他們採用短生命週期 PR 及較少的阻塞式 Merge Gates。原文也特別提醒這種取捨依賴其開發環境。

OpenAI

但我不建議你的產品完全照搬。

因為你的產品包含真實運動設備、光學設備與雲端資料。

我建議依照風險分級。

|修改內容|建議 Merge 策略|
|---|---|
|文件與註解|可自動 Merge|
|單元測試|通過驗證後可自動 Merge|
|UI 排版|自動測試＋Agent Review|
|OCR 演算法|Dataset Regression＋Review|
|Autofocus 演算法|Benchmark＋人工審核|
|Motion Control|人工審核＋受控硬體測試|
|Safety Interlock|獨立安全驗證＋人工核准|
|AWS IAM／Production Deployment|人工核准|

## **5.8 讓 Agent 產生整套工程系統**

OpenAI 的實驗中，Agent 負責的範圍包含產品功能之外的整體工程工作。

OpenAI

應用在你的產品，可以包含：

- Python／C++ Source Code
    
- Unit Tests
    
- Integration Tests
    
- Hardware Simulator
    
- Dataset Evaluation
    
- Benchmark
    
- CI/CD YAML
    
- Dockerfile
    
- Infrastructure as Code
    
- Monitoring
    
- Architecture Documentation
    
- AGENTS.md
    
- Skills
    
- Release Notes
    
- Debugging Tools
    

所以即使你要求自己完全不手動編寫程式碼，你依然可以負責整個系統的架構與交付品質。

## **5.9 逐步提高 Agent 的自主性**

OpenAI 在完善開發環境之後，Agent 已能完成從 Bug 重現、修正、驗證、PR 建立到處理部分 Review 回饋的完整工作。

OpenAI

我建議你的產品依照以下順序發展：

**01**

**Code Generation**

根據 Prompt 產生指定函式

**02**

**Tool Execution**

自行讀取檔案、執行命令與測試

**03**

**Self-correction**

根據測試失敗結果自行修正

**04**

**Multi-Agent Collaboration**

分離實作、獨立測試和審查

**05**

**Issue-to-PR Automation**

從 Issue 執行到建立可審核的 PR

**06**

**Continuous Maintenance**

自動發現技術債、文件過期與回歸問題
建議的能力建設順序，長條代表階段進展，並非實測自主化百分比。

## **5.10 自動處理技術債與系統退化**

OpenAI 使用背景 Agent 定期檢查程式碼是否逐漸偏離工程規範，並提出小型修正 PR。原文稱這個過程為 Entropy and Garbage Collection。

OpenAI

對你的 Repo，可以安排：

|頻率|Agent 任務|
|---|---|
|每次 PR|檢查架構與測試|
|每日|檢查失敗測試及不穩定測試|
|每週|檢查過期文件|
|每週|檢查重複程式碼|
|每週|比較影像演算法 Benchmark|
|每月|檢查 Dependency 更新|
|每月|更新技術債與品質評分|

這樣 Harness 本身就具有持續改善的能力。

# **第二部分：Senior Engineer 技術解析**

接著我們從工程架構、Agent Runtime、Context、Validation 和 System Design 的角度深入分析。

# **6. 理解完整的 Agent System Architecture**

首先要區分兩個層次。

這也延續你之前問過的 Codex Native Agent Harness 與 Repository-level Engineering Harness 的差異。

## **6.1 Codex Native Agent Harness**

這一層主要由 Codex 提供。

包括：

- LLM Invocation
    
- Context Assembly
    
- Tool Calling
    
- File Editing
    
- Terminal Execution
    
- Agent Loop
    
- Sandbox
    
- Approval Management
    
- Subagent Orchestration
    

概念上可以理解成以下 Pseudocode。

```
while not task_completed:

    context = assemble_context(
        user_request,
        repository_instructions,
        relevant_skills,
        tool_results,
        conversation_history,
    )

    response = llm.generate(context)

    if response.requires_tool:

        result = execute_tool(
            response.tool_call
        )

        tool_results.append(result)

    else:
        return response.final_answer
```

這是用來解釋運作原理的簡化模型，並非 Codex 內部原始碼。

## **6.2 Repository-level Engineering Harness**

這一層才是你作為 Lead Software Engineer 主要設計的部分。

包括：

```
AGENTS.md
SKILL.md
Agent configurations
Architecture contracts
Development environment
Simulation framework
Test framework
Evaluation framework
CI/CD pipeline
Observability tools
Release procedures
```

你不需要重新實作 Codex Runtime，就可以建立非常完整的 Repository-level Harness。

# **7. 核心技術：Closed-loop Agent Execution**

傳統 LLM 可以被理解成：

\[ Y = f_\theta(X) \]

其中：

- \(X\)：輸入 Context。
    
- \(Y\)：模型輸出。
    
- \(\theta\)：模型參數。
    

但是 Agent System 會反覆執行多次推理與工具操作。

\[ a_t = \pi_\theta(C_t) \]
\[ o_{t+1} = Environment(a_t) \]
\[ C_{t+1} = Update(C_t,a_t,o_{t+1}) \]

例如：

|變數|ImagingLibWatch 範例|
|---|---|
|Context|Autofocus Issue、規格及程式碼|
|Action|修改 focus.py|
|Environment|Python Runtime|
|Observation|3 個 Regression Tests Failed|
|Updated Context|原有資訊＋失敗結果|
|Next Action|重新修改演算法|

LLM 推理Tool Call執行環境Observation更新 Context

Harness Engineering 的技術價值在於提高每一輪 Observation 的品質。

例如：

### **品質較差的 Observation**

```
Test Failed.
```

### **品質較好的 Observation**

```
Test: test_reflective_dial_focus
Dataset: reflective_dial_v2
Sample: watch_031

Expected focus position: 1.250 mm
Predicted focus position: 1.400 mm
Absolute error: 0.150 mm
Allowed error: 0.025 mm

Detected saturation ratio: 42%

Diagnostic image:
artifacts/focus/watch_031.png
```

第二種 Observation 能讓 Agent 判斷下一步應該做什麼。

以上數值為教學示例。

# **8. Context Engineering、Skills、Harness Engineering 的關係**

|技術|解決的問題|你的 Repo 範例|
|---|---|---|
|Prompt Engineering|這次 Agent 要做什麼|Fix FOCUS-012|
|Context Engineering|Agent 應該知道什麼|載入 Autofocus Spec|
|AGENTS.md|專案要遵守哪些規範|禁止 UI 直接存取 Driver|
|Skills|特定任務應如何執行|Autofocus Debug Workflow|
|MCP|如何連接外部能力|查詢測試資料或日誌|
|RAG|如何找到相關知識|從 SDK 文件檢索資訊|
|Multi-Agent|如何分工及獨立驗證|Implementation／Review／Testing|
|Evaluation|如何衡量結果|OCR Accuracy|
|Harness Engineering|如何讓以上機制共同可靠運作|整體工程環境|
|CI/CD|如何持續驗證及交付|GitHub Actions|

其中 Skills、AGENTS.md、MCP、RAG 都可以成為 Harness 的組成部分。

你不需要一開始就全部使用。

如果 Repository 只有數十份 Markdown 文件，讓 Codex 直接搜尋及讀取文件通常就足夠了。

# **9. OpenAI 的架構約束如何應用到你的產品？**

OpenAI 原文使用固定的分層架構，並嚴格限制各層的依賴關係。

OpenAI

針對 ImagingLibWatch，我建議採用 **Clean Architecture + Ports and Adapters**。

PySide6 UI / CLIApplication ServicesInspection WorkflowDomain Models & AlgorithmsHardware / Storage InterfacesReal Hardware AdaptersSimulation AdaptersAWS AdaptersLocal Storage Adapters

上圖箭頭表示程式依賴方向。

### **我建議的分層**

|Layer|負責內容|
|---|---|
|Domain|Image、InspectionResult、FocusResult|
|Algorithms|OCR、Texture、Geometry、Focus|
|Ports|Camera、Motion、Storage Interface|
|Application|Inspection Use Cases|
|Adapters|Camera SDK、Zaber、AWS|
|Presentation|PySide6、CLI|
|Infrastructure|Logging、Configuration、Deployment|

這樣設計最大的優點是 Agent 可以在沒有實體設備的情況下開發完整工作流程。

例如 Camera Interface。

```
from typing import Protocol
import numpy as np


class CameraPort(Protocol):

    def capture(self) -> np.ndarray:
        ...

    def set_exposure(
        self,
        exposure_us: float
    ) -> None:
        ...
```

正式環境可以使用：

```
camera = IndustrialCameraAdapter()
```

Agent 開發環境可以使用：

```
camera = ReplayCameraAdapter(
    dataset="synthetic_watch_v1"
)
```

Application Layer 可以保持相同的操作方式。

這也是我認為 ImagingLibWatch 要實現 Agent-first Engineering 最重要的架構設計之一。

# **第三部分：如何將這套工程方法應用在 ImagingLibWatch？**

# **10. 先定義你的產品與工程系統**

根據你最新履歷的四個 Lead Software Engineer Bullets，我將你的系統整理如下。

|Resume Bullet|對應工程能力|
|---|---|
|Bullet 1|End-to-End System Architecture|
|Bullet 2|Vision、AI、GPU、Hardware Integration|
|Bullet 3|Workflow Orchestration、AWS、Data Management|
|Bullet 4|Multi-Agent Engineering、CI/CD|
|Selected Project|對第四點的完整 Harness Engineering 技術展開|

這些能力可以整合成以下架構。

這裡需要特別區分兩種 Agent：

- **Development Agent**：協助開發 ImagingLibWatch 的 Codex Agents。
    
- **Product AI Model**：ImagingLibWatch 內部執行 OCR、Inspection、Segmentation 的 AI 模型。
    

你的產品不需要在 Runtime 使用 LLM，也可以是一個完整的 Agent-first 開發產品。

# **11. 如何設計簡化版 ImagingLibWatch？**

我建議建立一個全新且獨立的 Repository，例如：

```
D:\AI-Projects\WatchInspection-AgentFirst
```

或 GitHub Repository：

```
George-wu509/WatchInspection-AgentFirst
```

名稱為建議，尚未建立或發布。

將原始產品與展示版本分離，可以降低公司智慧財產、商業機密、客戶圖片和設備設定外洩的風險。

## **11.1 原始產品與簡化產品比較**

|模組|原始產品方向|簡化版設計|
|---|---|---|
|Camera|Industrial Camera|Replay Camera|
|Motion|Zaber Motion|Simulated Stage|
|Laser|Keyence|Simulated Distance Sensor|
|Illumination|Programmable Lighting|Synthetic Exposure|
|Autofocus|Hardware-assisted|Image Stack Selection|
|HDR|Hardware Capture|Offline Exposure Fusion|
|OCR|Production OCR|公開或合成文字影像|
|Texture|專有檢測演算法|LBP／Gradient|
|Geometry|微米量測|Synthetic Circle Measurement|
|GPU|Production GPU Pipeline|Optional CUDA|
|Database|DynamoDB|SQLite|
|AWS|Cloud Infrastructure|Local Storage Adapter|
|UI|PySide6|PySide6 Lite|
|Report|Inspection PDF|JSON／HTML|
|CI/CD|Production Pipeline|GitHub Actions|

這份表是最終簡化版產品的建議範圍。本次 ZIP 實作的是其中第一個可執行階段，即離線 Focus Selection 及基本 Engineering Harness。

# **12. 如果從零建立，完整 Repository 應該長什麼樣？**

以下是我建議你最終逐步建立的架構。

```
WatchInspection-AgentFirst/
│
├── AGENTS.md
├── ARCHITECTURE.md
├── README.md
├── CONTRIBUTING.md
├── pyproject.toml
├── uv.lock
├── .gitignore
│
├── .codex/
│   ├── config.toml
│   └── agents/
│       ├── architect.toml
│       ├── implementer.toml
│       ├── reviewer.toml
│       ├── tester.toml
│       ├── vision_evaluator.toml
│       └── release_manager.toml
│
├── .agents/
│   └── skills/
│       ├── implement-feature/
│       │   └── SKILL.md
│       ├── debug-workflow/
│       │   └── SKILL.md
│       ├── verify-focus/
│       │   └── SKILL.md
│       ├── evaluate-vision/
│       │   ├── SKILL.md
│       │   ├── scripts/
│       │   └── references/
│       ├── review-code/
│       │   └── SKILL.md
│       ├── run-regression/
│       │   └── SKILL.md
│       ├── prepare-pr/
│       │   └── SKILL.md
│       └── release-product/
│           └── SKILL.md
│
├── docs/
│   ├── product-specs/
│   ├── design-docs/
│   ├── adr/
│   ├── exec-plans/
│   │   ├── active/
│   │   └── completed/
│   ├── references/
│   ├── QUALITY_SCORE.md
│   ├── RELIABILITY.md
│   └── SECURITY.md
│
├── src/
│   └── watch_inspection/
│       ├── domain/
│       ├── algorithms/
│       │   ├── autofocus/
│       │   ├── ocr/
│       │   ├── geometry/
│       │   ├── texture/
│       │   └── hdr/
│       ├── application/
│       ├── ports/
│       ├── adapters/
│       │   ├── hardware/
│       │   ├── simulation/
│       │   └── storage/
│       ├── orchestration/
│       ├── observability/
│       ├── ui/
│       └── cli/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── regression/
│   ├── architecture/
│   ├── simulation/
│   ├── performance/
│   └── hardware/
│
├── evaluations/
│   ├── datasets/
│   ├── manifests/
│   ├── baselines/
│   ├── metrics/
│   └── reports/
│
├── tools/
│   ├── generate_dataset.py
│   ├── run_simulation.py
│   ├── run_evaluation.py
│   ├── check_architecture.py
│   ├── check_documentation.py
│   └── build_release.py
│
├── .github/
│   ├── workflows/
│   │   ├── ci.yml
│   │   ├── vision-evaluation.yml
│   │   ├── nightly.yml
│   │   └── release.yml
│   └── pull_request_template.md
│
└── artifacts/
```

其中：

|目錄|所屬類型|
|---|---|
|`src/`|Product Engineering|
|`.codex/agents/`|Multi-Agent Configuration|
|`.agents/skills/`|Agent Skills|
|`AGENTS.md`|Agent Instructions|
|`docs/`|Context Engineering|
|`tests/`|Validation Harness|
|`evaluations/`|AI Evaluation Harness|
|`tools/`|Engineering Tooling|
|`.github/workflows/`|CI/CD Harness|
|`artifacts/`|Execution Evidence|

# **第四部分：從零開始建立，不手動編寫任何程式碼**

以下是我會建議你真正操作的順序。

# **Step 0：建立實驗規則**

首先定義這個專案的開發規則。

```
Project Experiment:

All repository source code, tests, configuration,
documentation, CI/CD workflows, build scripts,
and engineering tools must be generated by
AI coding agents.

Human engineers are responsible for:

- Product requirements
- Architecture decisions
- Acceptance criteria
- Risk assessment
- Technical feedback
- Release approvals

Human engineers must not manually edit
repository implementation files.

All corrections should be performed through
agent instructions and feedback.
```

你可以手動輸入 Prompt、執行命令、查看程式碼、執行驗收並做決策。

如果你自己修改 Python、YAML 或測試程式碼，就需要如實記錄例外情況。

# **Step 1：建立空白 Repository**

使用你習慣的 Windows CMD。

```
cd /d D:\

mkdir AI-Projects

cd AI-Projects

mkdir WatchInspection-AgentFirst

cd WatchInspection-AgentFirst

git init -b main

codex
```

以上假設你已安裝 Git 和 Codex CLI。

這時候你的 Repository 是空的。

你甚至不用手動建立 README.md。

# **Step 2：讓 Codex 建立第一版 Engineering Harness**

這是整個專案的第一個 Prompt。

## **Prompt 01 — Bootstrap Repository**

```
You are the founding software architect and
engineering agent for a new project named
WatchInspection-AgentFirst.

The goal is to develop an automated visual
inspection platform using an agent-first
software engineering methodology.

Development constraint:

All source code, tests, documentation,
configuration, infrastructure, CI/CD workflows
and engineering tools must be generated by AI
agents.

The human engineer provides requirements,
architecture guidance, acceptance criteria,
feedback and approval.

Product scope:

1. Multi-camera image acquisition abstraction.
2. Offline image replay.
3. Autofocus evaluation.
4. HDR image processing.
5. OCR inspection.
6. Texture analysis.
7. Geometric measurement.
8. Inspection workflow orchestration.
9. Local structured storage.
10. Inspection reporting.

Technology:

- Python 3.11
- uv
- NumPy
- OpenCV
- pytest
- Ruff
- mypy
- GitHub Actions

Architecture:

- Clean Architecture
- Ports and Adapters
- Dependency Injection
- Deterministic simulation
- Structured logging

Your first task:

1. Initialize the repository structure.
2. Generate AGENTS.md.
3. Generate ARCHITECTURE.md.
4. Generate README.md.
5. Configure pyproject.toml.
6. Create the development environment.
7. Create a minimal executable application.
8. Create initial automated tests.
9. Create basic CI configuration.
10. Verify the application and tests.

Do not implement all product features yet.

Do not connect to real hardware.
Do not connect to production AWS resources.
Do not use proprietary source code or data.

Return the created file tree, executed commands,
test results and remaining limitations.
```

### **這一步的驗收條件**

- Repository 可以初始化。
    
- Python Environment 可以建立。
    
- Application 可以執行。
    
- 至少存在有效的 Smoke Test。
    
- CI Configuration 已建立。
    
- AGENTS.md 能引導後續開發。
    
- 沒有直接使用任何真實硬體。
    

# **Step 3：建立 AGENTS.md**

Codex 正式使用的檔名是 `AGENTS.md`，為複數。

Codex 啟動時會依照專案根目錄到目前工作目錄的路徑收集適用的指令文件，也支援更特定範圍的 `AGENTS.override.md`。

ChatGPT Learn

這是我建議你的完整第一版內容。

```
# AGENTS.md

## Project Mission

Build a reliable automated visual inspection
platform using agent-first software engineering.

All repository changes must be generated by
coding agents.

## Repository Map

- Architecture: ARCHITECTURE.md
- Product requirements: docs/product-specs/
- Design decisions: docs/adr/
- Technical design: docs/design-docs/
- Execution plans: docs/exec-plans/
- Source code: src/
- Tests: tests/
- Evaluation: evaluations/
- Engineering tools: tools/

## Development Environment

Use Python 3.11 and uv.

Setup:
uv sync --frozen

Testing:
uv run pytest

Lint:
uv run ruff check .

Formatting:
uv run ruff format --check .

Type checking:
uv run mypy src

## Architecture Rules

1. Domain logic must remain independent of
   hardware drivers, UI frameworks and AWS.

2. Hardware access must use defined interfaces.

3. UI components must use application services.

4. Algorithms must support offline evaluation.

5. External dependencies must be injected.

6. Production configuration must remain separate
   from simulation configuration.

## Engineering Workflow

1. Understand the task.
2. Read relevant architecture documents.
3. Identify acceptance criteria.
4. Reproduce bugs before implementing fixes.
5. Create regression tests.
6. Implement the smallest complete change.
7. Run applicable validation.
8. Request independent review when required.
9. Update affected documentation.
10. Report evidence and limitations.

## Safety Rules

- Default to simulation mode.
- Do not operate physical equipment.
- Do not modify production cloud resources.
- Do not commit credentials.
- Do not expose proprietary datasets.
- Do not bypass existing safety mechanisms.

## Testing Rules

- Never remove a valid failing test to pass CI.
- Never modify ground truth to match predictions.
- Never lower quality thresholds without approval.
- Preserve existing regression coverage.
- Use deterministic test fixtures where possible.

## Completion Criteria

A task is complete when:

- Acceptance criteria are satisfied.
- Relevant tests pass.
- Architectural constraints are satisfied.
- Documentation is current.
- Remaining risks are reported.
- Required reviews are complete.

## Reporting

Return:

- Summary
- Changed files
- Commands executed
- Testing evidence
- Evaluation results
- Remaining risks
- Suggested follow-up work
```

注意其中的命令要與專案實際建立的工具保持一致。

例如 `uv sync --frozen` 需要已經建立並提交有效的 `uv.lock`。

# **Step 4：建立完整的 Architecture Knowledge**

接下來要求 Codex：

```
Read AGENTS.md and the current repository.

Create an architecture knowledge base for this
visual inspection platform.

Generate:

1. ARCHITECTURE.md
2. docs/design-docs/autofocus.md
3. docs/design-docs/image-acquisition.md
4. docs/design-docs/ocr.md
5. docs/design-docs/geometry.md
6. docs/design-docs/inspection-workflow.md
7. docs/design-docs/storage.md
8. docs/adr/0001-ports-and-adapters.md
9. docs/adr/0002-simulation-first.md

Include:

- Responsibilities
- Dependency boundaries
- Public interfaces
- Data contracts
- Failure handling
- Testing strategy
- Open questions

Distinguish implemented behavior from planned
behavior.

Do not invent device specifications or measured
performance.
```

## **例如：autofocus.md 的內容**

```
# Autofocus Design

## Purpose

Select an appropriate focus position from an
ordered image stack.

## Inputs

- Image stack
- Corresponding Z positions
- Region of interest
- Configuration

## Outputs

- Selected frame index
- Selected Z position
- Focus scores
- Confidence
- Diagnostic information
- Status

## Candidate Metrics

- Variance of Laplacian
- Tenengrad
- Gradient energy

## Failure Conditions

- Empty image stack
- Invalid image dimensions
- Excessive saturation
- Insufficient texture
- Ambiguous peak
- Missing position metadata

## Evaluation

- Focus selection accuracy
- Absolute position error
- Failure detection rate
- Processing latency

## Validation

Use synthetic and independently labeled image
stacks.

Do not assume the highest sharpness score always
corresponds to the correct physical focus.
```

這份文件就是之後 Agent 開發 Autofocus 模組時使用的 Context。

# **Step 5：建立 Specialized Agents**

Codex 支援使用專案內的 `.codex/agents/` 存放自訂 Agent TOML 設定。

目前官方文件要求自訂角色具備 `name`、`description` 和 `developer_instructions`。

ChatGPT Learn

我建議你先使用四個核心角色。

GeorgeTechnical LeadCoordinator AgentImplementation AgentTesting AgentReview AgentIntegration & Evidence

Coordinator 可以直接使用主要 Codex Session。

## **5.1 Implementation Agent**

檔案：

```
.codex/agents/implementer.toml
```

```
name = "implementer"

description = """
Implements approved software changes.
"""

developer_instructions = """
You are a senior Python and computer vision
software engineer.

Read AGENTS.md and relevant design documents.

Implement the requested behavior while
preserving architecture boundaries.

Responsibilities:

- Implement production code.
- Preserve public interfaces.
- Handle expected failures.
- Maintain readability.
- Run applicable tests.

Restrictions:

- Do not modify independent acceptance tests.
- Do not change evaluation thresholds.
- Do not change ground truth.
- Do not operate real hardware.
- Do not modify CI gates to hide failures.

Return changed files, implementation decisions,
validation evidence and remaining risks.
"""
```

## **5.2 Testing Agent**

```
.codex/agents/tester.toml
```

```
name = "tester"

description = """
Creates independent tests and validates
software behavior.
"""

developer_instructions = """
You are an independent software test engineer.

Derive expected behavior from requirements,
specifications and approved reference data.

Responsibilities:

- Create unit tests.
- Create integration tests.
- Create regression tests.
- Test boundary conditions.
- Test invalid inputs.
- Test deterministic behavior.
- Test failure handling.

For bug fixes, demonstrate that the regression
test fails against the original implementation
and passes against the corrected one.

Do not derive expected values from the
implementation under test.

Do not modify production source code.

Report exact commands, expected results,
actual results and coverage limitations.
"""
```

## **5.3 Review Agent**

```
.codex/agents/reviewer.toml
```

```
name = "reviewer"

description = """
Independently reviews code changes for
correctness and engineering risks.
"""

developer_instructions = """
You are a staff-level software engineer
performing independent code review.

Inspect the complete change.

Review:

- Correctness
- Regressions
- Architecture violations
- Error handling
- Resource management
- Concurrency
- Numerical stability
- Data integrity
- Test independence
- Hardware safety boundaries

Do not edit files.

Report actionable findings with:

- Severity
- File and line
- Failure scenario
- Technical impact
- Recommended correction

If no issues are found, explicitly report
remaining validation gaps.
"""
```

## **5.4 Vision Evaluation Agent**

這是針對你 Computer Vision 專業特別建議增加的角色。

```
.codex/agents/vision_evaluator.toml
```

```
name = "vision_evaluator"

description = """
Evaluates computer vision algorithm changes
against approved datasets and baselines.
"""

developer_instructions = """
You are a computer vision evaluation engineer.

Evaluate algorithm changes using versioned
datasets, independent annotations and
approved metrics.

Check:

- Detection accuracy
- OCR accuracy
- Measurement error
- Focus selection accuracy
- Robustness under illumination changes
- Runtime latency
- Memory consumption
- Performance regressions

Report aggregate results and worst cases.

Do not modify production code, ground truth,
baseline values or acceptance thresholds.

Distinguish synthetic evaluation from
real-world validation.
"""
```

### **Senior Engineer 特別注意**

Agent TOML 裡面的：

```
Do not edit files.
```

屬於行為指令，無法單獨保證真正的權限隔離。

Codex 官方也說明，部分 Session 層級設定無法透過自訂 Agent 檔案覆寫父 Session。

ChatGPT Learn

真正需要強制隔離時，應使用：

- Git Worktree。
    
- 獨立執行環境。
    
- Read-only Filesystem。
    
- 不同 CI Runner。
    
- 不同 Credentials。
    
- Repository Branch Protection。
    

# **Step 6：建立 Reusable Skills**

Codex 官方的 Repository Skills 使用：

```
.agents/skills/<skill-name>/SKILL.md
```

Skills 可以包含操作說明、Scripts、References 和其他資源，也可以在 Prompt 中明確指定使用。

ChatGPT Learn

## **6.1 Debug Workflow Skill**

```
.agents/skills/debug-workflow/SKILL.md
```

```
---
name: debug-workflow
description: Diagnose and resolve software defects using reproducible evidence and regression tests.
---

# Debug Workflow

## Step 1 — Understand

Read the issue, relevant documentation and
affected code.

Identify the intended behavior.

## Step 2 — Reproduce

Create a minimal reproducible example.

Record:

- Input
- Expected output
- Actual output
- Environment
- Error messages

## Step 3 — Regression Test

Create an independent regression test.

Verify that it fails before the fix.

## Step 4 — Root Cause

Identify the underlying technical cause.

Avoid speculative changes.

## Step 5 — Implement

Implement the smallest complete correction.

## Step 6 — Verify

Run targeted tests and relevant regression
suites.

Compare behavior against the baseline.

## Step 7 — Review

Request independent review when available.

## Step 8 — Report

Return the root cause, correction,
test evidence and remaining risks.
```

使用方式：

```
Use $debug-workflow to resolve FOCUS-012.

Use offline image replay only.
```

## **6.2 Computer Vision Evaluation Skill**

```
.agents/skills/evaluate-vision/SKILL.md
```

```
---
name: evaluate-vision
description: Evaluate computer vision algorithm changes against versioned datasets and approved performance baselines.
---

# Vision Evaluation

1. Identify the affected algorithm.

2. Read the approved evaluation specification.

3. Resolve the dataset manifest.

4. Verify dataset version and integrity.

5. Record:

   - Git commit
   - Model version
   - Dataset version
   - Configuration
   - Hardware environment
   - Random seed

6. Execute baseline evaluation.

7. Execute candidate evaluation.

8. Compare approved metrics.

9. Analyze worst-performing samples.

10. Generate diagnostic artifacts.

11. Produce a structured evaluation report.

Never update baseline thresholds or ground
truth to make a candidate pass.

If evaluation data is unavailable, report
the result as unverified.
```

使用方式：

```
Use $evaluate-vision to compare the existing
autofocus algorithm with the new candidate.

Evaluate reflective surfaces, low contrast
images and overexposed images.

Report worst-case errors and latency.
```

## **6.3 Multi-Agent Feature Development Skill**

這是我最建議你建立的 Skill。

```
.agents/skills/implement-feature/SKILL.md
```

```
---
name: implement-feature
description: Coordinate implementation, independent testing, review and validation of an approved feature.
---

# Feature Implementation Workflow

## 1. Analyze

Read the requirements, AGENTS.md and
relevant architecture documents.

Identify:

- Scope
- Acceptance criteria
- Dependencies
- Risk level

## 2. Plan

Create a short implementation plan.

For complex changes, save the plan under
docs/exec-plans/active/.

## 3. Independent Testing

When delegated, assign the tester agent to
create acceptance tests.

Collect baseline evidence.

## 4. Implementation

Assign the implementer agent to implement
the approved change.

Do not allow the implementation agent to
weaken independent tests.

## 5. Verification

Run unit, integration and regression tests.

For vision changes, use the evaluate-vision
skill.

## 6. Independent Review

Request the reviewer agent to inspect the
complete change.

## 7. Correction Loop

Return actionable findings to the responsible
agent.

Repeat verification after corrections.

Escalate unresolved conflicts to the human
engineer.

## 8. Completion

Update documentation.

Produce a PR summary with evidence,
remaining risks and rollback instructions.
```

## **6.4 同時使用多個 Skills**

你之後可以輸入：

```
Use $implement-feature and $evaluate-vision
to implement Issue OCR-021.

Explicitly delegate to:

- tester
- implementer
- reviewer
- vision_evaluator

Requirements:

- Preserve the existing OCR interface.
- Improve recognition on low-contrast images.
- Do not introduce a new model dependency.
- Do not modify approved ground truth.
- Use offline datasets only.

Return independent evaluation evidence
and a proposed pull request.
```

這樣就可以將 Skills 和 Specialized Agents 結合使用。

# **Step 7：建立 Simulators 與 Replay Framework**

這是你的專案與 OpenAI 原文一般軟體產品最大的一個差異。

一般 Web Application 可以直接在 Localhost 啟動。

但是你的產品可能需要：

- Industrial Camera。
    
- Zaber Motion Controller。
    
- Laser Sensor。
    
- Lighting Controller。
    
- GPU。
    
- AWS Resources。
    

如果缺少這些設備，Agent 的自主性就會受到限制。

因此需要建立三種執行環境。

|Environment|Simulation|Replay|Hardware|
|---|---|---|---|
|真實設備|不需要|不需要|需要|
|真實圖片|不需要|可使用已授權資料|有|
|Agent 自動執行|可以|可以|受限制|
|Deterministic|高|高|較低|
|適合 CI|非常適合|適合|專用 Runner|
|可以驗證實體動作|否|否|可以|

### **給 Codex 的 Prompt**

```
Implement a simulation-first hardware
abstraction framework.

Create interfaces for:

- Camera
- Motion stage
- Illumination
- Distance sensor

Create simulation adapters that support:

- Deterministic synthetic images
- Configurable blur
- Exposure variation
- Sensor noise
- Capture timeout
- Device disconnection
- Invalid measurements

Create a replay adapter that reads offline
image sequences and metadata.

Do not import production hardware SDKs
from domain or application layers.

Create contract tests for all simulation
adapters.

Do not operate physical equipment.
```

接下來即使你不在公司，沒有真實檢測設備，Codex 仍然能進行大部分開發工作。

# **Step 8：建立自動化測試與 Evaluation Harness**

我建議你的產品建立七個層級的驗證。

|測試類型|驗證內容|範例|
|---|---|---|
|Unit Test|單一函式|Focus Score|
|Integration Test|模組合作|Capture → OCR|
|Regression Test|舊問題是否復發|反光造成焦距錯誤|
|Architecture Test|依賴規範|UI 禁止直接控制 Camera|
|Simulation Test|設備異常|Camera Timeout|
|AI Evaluation|演算法品質|OCR Accuracy|
|Hardware-in-the-loop|真實設備|Motion Repeatability|

## **8.1 Computer Vision 特有的品質驗證**

普通軟體測試與 AI Evaluation 有一個重要差異。

```
assert result is not None
```

即使這個 Test 通過，也無法證明 OCR 辨識結果正確。

因此你的 Harness 需要比較真正的演算法品質。

### **建議的 Evaluation Metrics**

|Module|Metrics|
|---|---|
|Autofocus|Selection Accuracy、Z Error|
|OCR|Character Error Rate、Exact Match|
|Detection|Precision、Recall、mAP|
|Segmentation|IoU、Dice|
|Geometry|MAE、RMSE|
|Texture|ROC-AUC、False Accept Rate|
|HDR|Saturation Ratio、Detail Retention|
|Pipeline|P50／P95／P99 Latency|
|GPU|Peak VRAM、Throughput|
|System|Failure Rate、Recovery Rate|

## **8.2 建立自動化 Quality Gate**

以下可以互動調整，模擬開發不同 OCR 演算法之後，CI 如何判斷是否允許合併。

### **Vision Quality Gate**

PASS
教學用假設門檻，可拖曳調整候選版本結果。

**OCR Accuracy**

## **97.8****%**

驗收標準 ≥ 97%

**P95 Latency**

## **145** **ms**

驗收標準 ≤ 150 ms

**Regression Failures**

## **0**

驗收標準為 0 個已知回歸失敗
OCR Accuracy

Passed

Performance

Passed

Regression

Passed

品質驗證通過，可進入下一階段審核。

重設示例

實際產品需要基於已核准的 Benchmark、資料分布以及業務風險決定門檻。

# **Step 9：建立 Architecture Enforcement**

例如你希望以下規範永遠成立：

```
Domain cannot import PySide6.
Domain cannot import boto3.
Algorithms cannot directly import hardware SDKs.
UI cannot directly access motion controllers.
```

可以讓 Codex 建立 Architecture Test。

```
import ast
from pathlib import Path


FORBIDDEN = {
    "boto3",
    "PySide6",
    "zaber_motion",
    "harvesters",
}


def test_domain_dependencies():

    root = Path(
        "src/watch_inspection/domain"
    )

    files = list(root.rglob("*.py"))

    assert files, "Domain source files missing"

    for path in files:

        tree = ast.parse(
            path.read_text(encoding="utf-8")
        )

        for node in ast.walk(tree):

            if isinstance(node, ast.Import):

                modules = [
                    item.name for item in node.names
                ]

            elif isinstance(node, ast.ImportFrom):

                modules = [node.module or ""]

            else:
                continue

            for module in modules:

                package = module.split(".")[0]

                assert package not in FORBIDDEN, (
                    f"{path}: forbidden dependency "
                    f"{package}. Use an injected port."
                )
```

這是一個基礎範例，後續可以再加入 Import Graph Analysis、跨模組依賴檢查及循環依賴驗證。

當 Agent 違反規範時，會直接收到：

```
Architecture Test Failed

domain/inspection.py:
forbidden dependency boto3.

Use an injected storage port.
```

Agent 就能根據這個訊息自行修正。

# **Step 10：建立完整的 CI/CD Pipeline**

我建議你的正式產品採用以下流程。

GitHub IssueCodex PlanningFeature BranchIndependent Test DesignImplementationLocal ValidationPull RequestGitHub Actions CILint / Type CheckUnit / IntegrationVision EvaluationArchitecture TestsQuality GatesIndependent Agent ReviewReview 通過？必要的人工審核Merge to mainBuild Release ArtifactStaging / Simulation受控硬體驗證Production ApprovalRelease / DeploymentMonitoring / RollbackFailedPassed否是

## **10.1 GitHub Actions 基本 CI**

```
name: CI

on:
  pull_request:
  push:
    branches:
      - main

permissions:
  contents: read

jobs:

  validate:

    runs-on: ubuntu-latest

    steps:

      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Install uv
        run: python -m pip install uv

      - name: Setup environment
        run: uv sync --frozen

      - name: Lint
        run: uv run ruff check .

      - name: Formatting
        run: uv run ruff format --check .

      - name: Type checking
        run: uv run mypy src

      - name: Unit tests
        run: uv run pytest tests/unit

      - name: Integration tests
        run: uv run pytest tests/integration

      - name: Regression tests
        run: uv run pytest tests/regression

      - name: Architecture tests
        run: uv run pytest tests/architecture
```

這是完整產品的基礎範本，依賴前面建立的 `pyproject.toml`、`uv.lock` 和測試目錄。

ZIP 裡面則提供另一份適用於目前簡化範例的 CI，使用 Python Standard Library，降低初次操作的安裝成本。

## **10.2 CI 與 Multi-Agent 是不同的機制**

這點非常重要。

建立以下三個檔案：

```
implementer.toml
tester.toml
reviewer.toml
```

並不代表每次 Git Push，GitHub Actions 就會自動啟動三個 Codex Agents。

你需要分別建立：

|系統|責任|
|---|---|
|Codex Session|發起與協調 Agent 任務|
|Agent Configuration|定義角色|
|Skills|定義操作程序|
|GitHub Actions|執行自動化驗證|
|Agent Automation|在指定事件後呼叫模型|
|GitHub Branch Rules|強制合併要求|

初期我建議先讓 Codex 在本機執行 Multi-Agent Workflow，再由 GitHub Actions 獨立驗證結果。

這樣比較容易 Debug、衡量成本及辨識失敗原因。

# **Step 11：建立完整的 Issue-to-PR 開發流程**

以下用一個真實感較高的需求，展示你往後每天可能如何工作。

## **Issue FOCUS-012**

```
# Incorrect focus selection under reflections

## Problem

Reflective watch surfaces produce localized
high-frequency responses.

The current focus metric occasionally selects
an incorrect frame.

## Expected Behavior

The focus selector should choose a valid
focus position or return a review status.

## Acceptance Criteria

- Preserve existing public interfaces.
- No regression on approved normal samples.
- Improve reflective-surface performance.
- Handle invalid image stacks.
- Provide diagnostic focus scores.
- Pass approved latency requirements.

## Constraints

- Offline replay only.
- No physical hardware operations.
- No changes to approved ground truth.
- No unauthorized baseline updates.
```

接著你在 CMD：

```
cd /d D:\AI-Projects\WatchInspection-AgentFirst

git switch main

git pull --ff-only

git switch -c feature/focus-012

codex
```

輸入：

```
Resolve Issue FOCUS-012.

Use $implement-feature,
$debug-workflow and $evaluate-vision.

Explicitly coordinate the following agents:

1. tester
2. implementer
3. reviewer
4. vision_evaluator

Start by reproducing the issue and collecting
baseline evidence.

The tester must derive expected behavior from
the approved specification.

The implementer must not modify independent
tests or evaluation thresholds.

After implementation, request independent
review and visual evaluation.

Resolve actionable findings and rerun all
applicable checks.

Prepare a PR summary with evidence.

Do not push, merge, publish or operate
physical equipment.
```

## **Agent 實際工作順序**

ReviewerImplementerTesterCoordinatorGeorgeReviewerImplementerTesterCoordinatorGeorgepar[獨立驗證][獨立審查]Resolve FOCUS-012建立獨立回歸測試原始版本測試失敗根據規格修正提交修改與測試結果執行完整 Regression回傳結果檢查完整 Diff回報風險修正 Review Findings更新實作重新驗證回傳最終證據PR Summary 與風險報告

Vision Evaluator 可以在實作完成後與 Tester、Reviewer 並行執行。

有共同檔案修改需求的 Agent 應安排順序或使用隔離的 Worktree，避免同時修改造成衝突。

# **Step 12：建立 Release 與 Deployment Harness**

以你的 Windows Imaging Product，正式交付可能包含：

```
WatchInspection-1.0.0/
    WatchInspection.exe
    configuration/
    models/
    resources/
    release-manifest.json
    checksums.txt
    release-notes.md
```

Release Agent 應該負責：

1. 確認 Git Commit。
    
2. 確認測試與 Evaluation 結果。
    
3. 確認 Model Version。
    
4. 確認 Dependency Lock。
    
5. 建立安裝包。
    
6. 在乾淨環境執行 Smoke Test。
    
7. 產生 Checksum。
    
8. 建立 Release Notes。
    
9. 建立 Rollback Instructions。
    
10. 等待必要的發布核准。
    

### **Release Manifest 範例**

```
{
  "product": "WatchInspection",
  "version": "1.0.0",
  "git_commit": "<commit-sha>",
  "python_version": "3.11",
  "model_version": "<model-version>",
  "dataset_version": "<dataset-version>",
  "evaluation_status": "pending",
  "hardware_validation": "pending",
  "approval_status": "pending"
}
```

如果你的目標是完全沒有人工編寫程式碼，以上打包程式、Release Workflow 和 Manifest Generator 也應該讓 Codex 建立。

# **Step 13：建立持續維護與自動化技術債管理**

當產品功能逐漸完整，可以建立更多 Skills。

```
.agents/skills/
    audit-architecture/
    audit-documentation/
    identify-tech-debt/
    analyze-flaky-tests/
    benchmark-performance/
    review-dependencies/
    update-quality-score/
```

例如：

```
Perform a repository engineering health audit.

Inspect:

- Architecture violations
- Outdated documentation
- Missing regression tests
- Duplicate implementations
- Unused modules
- Inconsistent error handling
- Performance regressions
- Unverified assumptions

Create a prioritized engineering debt report.

Propose small, independent remediation tasks.

Do not modify production behavior during
the audit.
```

這個階段開始接近 OpenAI 原文所描述的持續性 Repository 維護。

# **第五部分：實際操作我幫你建立的 WatchLite**

# **13. WatchLite 已經包含哪些內容？**

你可以直接下載前面的 ZIP。

解壓縮後結構如下：

```
WatchLite/
│
├── AGENTS.md
├── README.md
├── .gitignore
├── build.py
│
├── .codex/
│   └── agents/
│       ├── implementer.toml
│       ├── reviewer.toml
│       └── tester.toml
│
├── .agents/
│   └── skills/
│       ├── deliver-change/
│       │   └── SKILL.md
│       └── verify-focus/
│           └── SKILL.md
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── docs/
│   ├── contract.md
│   └── FOCUS-002.md
│
├── watchlite/
│   ├── __init__.py
│   ├── __main__.py
│   └── focus.py
│
└── tests/
    ├── __init__.py
    └── test_focus.py
```

## **13.1 目前實作的產品功能**

使用簡化版的 Variance of Laplacian 選擇影像。

\[ L(x,y)=4I(x,y)-I(x-1,y)-I(x+1,y) -I(x,y-1)-I(x,y+1) \]
\[ FocusScore = Var(L) \]

程式會比較多張影像，選擇具有唯一最高正分數的 Frame。

如果沒有足夠資訊判斷，就回傳 `REVIEW`。

### **WatchLite 執行結果**

內建合成影像及本機實測分數

Frame 0

160,000

Frame 1

640,000

Frame 2

0

SELECTED

**Frame Index = 1**

此處使用不同對比度的棋盤影像展示評分行為，無法據此證明真實光學對焦準確度。

## **13.2 在 Windows CMD 執行**

假設解壓縮到：

```
D:\AI-Projects\WatchLite
```

執行：

```
cd /d D:\AI-Projects\WatchLite

python --version

python -m watchlite
```

預期結果：

```
{
  "status": "SELECTED",
  "index": 1,
  "scores": [
    160000,
    640000,
    0
  ]
}
```

執行測試：

```
python -m unittest discover -v
```

我已經在目前環境實際執行以下測試。

|Test|結果|
|---|---|
|test_bad_input|PASS|
|test_core_imports|PASS|
|test_demo|PASS|
|test_empty|PASS|
|test_flat|PASS|
|test_manual_oracle|PASS|
|test_tie|PASS|

打包：

```
python build.py
```

執行打包後的產品：

```
python watchlite.pyz
```

目前的打包方式為 Python ZipApp，需要已安裝 Python。

我已確認本機測試和打包後的執行結果。Windows GitHub Actions、實際 Codex 子代理協作、雲端發布及硬體驗證尚未執行。

# **14. 你的第一個 Multi-Agent 實作練習**

我特別保留了一個可重現的功能缺口，讓你可以練習完整 Harness。

## **FOCUS-002：不同尺寸影像應拒絕比較**

假設輸入：

```
frame_a = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
]

frame_b = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
]
```

目前程式會接受尺寸不同的 Frames，仍然執行評分。

我已重現目前的輸出：

```
{
  "status": "REVIEW",
  "index": null,
  "scores": [0, 0]
}
```

新的需求是遇到不同尺寸時，必須回報輸入錯誤。

這份任務已經寫在：

```
docs/FOCUS-002.md
```

## **第一步：建立 Git Baseline**

```
cd /d D:\AI-Projects\WatchLite

git init -b main

git add .

git commit -m "Initial agent-generated baseline"

git switch -c feature/focus-002
```

## **第二步：啟動 Codex**

```
codex
```

## **第三步：直接貼上以下 Prompt**

```
Read AGENTS.md and docs/FOCUS-002.md.

Use $deliver-change to complete FOCUS-002.

Explicitly delegate to three specialized
agents:

1. tester
2. implementer
3. reviewer

Execution requirements:

First, ask the tester to create independent
regression tests and verify that they fail
against the current implementation.

Next, ask the implementer to correct the
production code without modifying tests.

Then ask the reviewer to independently
inspect the complete change.

Ask the tester to use $verify-focus and
execute all applicable validation.

Resolve actionable findings.

Update the documentation.

Build and verify the release artifact.

Provide:

- Root cause
- Agent responsibilities
- Before-fix test evidence
- After-fix test evidence
- Review findings
- Changed files
- Release artifact verification
- Remaining limitations

Do not push or publish.
```

## **第四步：檢查 Agent 的工作**

```
git status

git diff

python -m unittest discover -v

python build.py

python watchlite.pyz
```

你要觀察的重點：

- Tester 是否真的先建立測試？
    
- 測試是否在修正前失敗？
    
- Implementer 是否只修改產品？
    
- Reviewer 是否獨立提出問題？
    
- 測試是否在修正後通過？
    
- Agent 是否更新文件？
    
- 打包後的產品是否能夠執行？
    

這個練習完成後，你就實際走過了一次小型的 Agent-first Software Development Lifecycle。

# **第六部分：如何證明產品真的沒有人工編寫程式碼？**

這對未來你要在面試或公開技術文章展示這個專案非常重要。

單純 Git Commit Author 顯示 Codex，並不足以證明所有程式碼都來自 Agent。

我建議建立：

```
engineering-evidence/
    prompts/
    execution-plans/
    agent-reports/
    test-results/
    review-reports/
    release-manifests/
    human-decisions/
```

每一個 Issue 保存一份簡化紀錄。

```
{
  "issue": "FOCUS-002",
  "development_mode": "agent-first",
  "human_role": [
    "requirements",
    "acceptance",
    "review"
  ],
  "agents": [
    "tester",
    "implementer",
    "reviewer"
  ],
  "manual_code_edits": false,
  "base_commit": "<sha>",
  "result_commit": "<sha>",
  "regression_before": "failed",
  "regression_after": "passed",
  "independent_review": "completed"
}
```

這是格式示例，狀態應依照真正執行結果填入。

同時保留：

- Git History。
    
- Agent Session 紀錄。
    
- Pull Request。
    
- CI Execution Logs。
    
- Review Findings。
    
- Before／After Benchmark。
    
- 人工驗收紀錄。
    

這些資料可以提供可稽核的開發證據，但仍應誠實揭露手動修改和無法驗證的部分。

# **第七部分：這個專案真正值得展示的技術貢獻**

如果你最終建立完整版本，我認為你可以將技術貢獻整理成以下八個項目。

01

**Repository-aware Agent Engineering**

讓 Agent 根據專案架構、規格、歷史決策及測試資產執行工作。

02

**Multi-Agent Orchestration**

分離 Implementation、Testing、Review、Vision Evaluation 的責任。

03

**Simulation-first Development**

透過硬體抽象與影像重播，解除實體設備對開發的限制。

04

**Computer Vision Evaluation Harness**

將影像演算法品質、精度和效能納入自動化驗證。

05

**Architecture Enforcement**

透過結構測試和自訂規則避免架構逐漸退化。

06

**Closed-loop Autonomous Debugging**

讓 Agent 根據測試、影像及監控結果自行修正。

07

**Risk-based CI/CD**

針對一般程式、AI 模型和實體設備設計不同交付門檻。

08

**Continuous Engineering Maintenance**

持續偵測技術債、文件過期和效能退化。

其中我認為對你最有差異化價值的是：

**Simulation-first Development + Computer Vision Evaluation Harness + Multi-Agent Engineering。**

這三個技術結合，能直接反映你過去多年累積的影像處理和軟硬體整合經驗。

# **第八部分：如何對應到你的 Resume 與面試？**

你目前履歷第四個 Bullet 是：

> Designed and integrated a multi-agent software engineering workflow into CI/CD pipelines, orchestrating specialized AI agents for implementation, independent code review, and automated testing.

目前 Selected Project 也已經提到 Repository-aware Agentic Engineering Harness。

方向是合理的，而且這兩段描述可以互相補充。

如果你完成上述獨立專案並保留完整證據，未來可以考慮將它描述為：

## **Agent-First Engineering Framework for Automated Visual Inspection**

> Architected an agent-first software engineering framework for an automated visual inspection platform, integrating repository-aware AI agents, reusable engineering skills, simulation-based hardware abstraction, independent regression testing, and automated computer vision evaluation.
> 
> Developed closed-loop implementation, review, and validation workflows with architecture enforcement, CI/CD quality gates, and human-supervised release processes.

如果你確實完成了從空白 Repository 開始、全程沒有手動修改程式碼的獨立實驗，才進一步加入：

> Built and shipped an AI-generated software prototype with zero manually authored application code, tests, and CI/CD configuration, directing development through engineering specifications, agent orchestration, and automated validation.

目前不應將這個新實驗的成果追溯套用到舊的公司產品。

# **第九部分：我建議你的實際學習與開發 Roadmap**

### **10 週 Agent-first Engineering 計畫**

0/9

**Foundation**

Week 1
Repository、AGENTS.md、Python Environment、Git、CI

**Agent Engineering**

Week 2
Skills、Implementation、Testing、Review Agents

**Simulation Framework**

Week 3
Camera、Motion、Lighting、Replay、Fault Injection

**Computer Vision Modules**

Weeks 4–5
Autofocus、OCR、Texture、Geometry、HDR

**Evaluation Harness**

Week 6
Dataset、Ground Truth、Benchmark、Quality Gates

**Product Integration**

Week 7
PySide6、Workflow、Storage、Reporting

**Full CI/CD**

Week 8
Integration Tests、Packaging、Release、Rollback

**Autonomous Maintenance**

Week 9
Issue-to-PR、Documentation Audit、Technical Debt

**Portfolio & Publication**

Week 10
架構圖、實驗數據、展示影片、GitHub 技術文章
此為建議開發時程，實際時間取決於投入時數、需求範圍和資料可用性。重設學習進度

# **最後總結**

以你目前的經歷，以及你希望應徵的 Senior／Staff Software Engineer、Applied AI Engineer、Computer Vision Engineer 和 AI Agent Engineer 職位，我會建議你將這個專案發展成一個具有兩層架構的完整作品。

|第一層|第二層|
|---|---|
|Automated AI Vision Inspection Platform|Agent-first Engineering Platform|
|Computer Vision|Multi-Agent Orchestration|
|GPU Inference|Context Engineering|
|Camera Integration|Skills|
|Hardware Automation|Simulation Harness|
|Distributed Workflows|Automated Testing|
|AWS Infrastructure|Evaluation Harness|
|Production Deployment|Autonomous CI/CD Workflow|

OpenAI 這篇文章最值得學習的觀念，是讓工程師有能力建立一個可以持續產出、驗證與改善軟體的工程環境。

**對你而言，最有價值的目標是讓 AI Agent 能夠在沒有真實手錶、相機、Motion Stage 與 Production AWS 權限的環境下，依然獨立完成大部分產品開發與驗證工作，最後再透過受控環境完成真正的產品驗收。**

這會是一個非常適合你現有技術背景，也能深入展示 Senior／Staff-level System Design 能力的專案。
