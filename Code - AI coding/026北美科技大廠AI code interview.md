
|                                                |     |
| ---------------------------------------------- | --- |
| [[#### 解釋2026北美科技大廠AI coding interview流程]]     |     |
| [[#### AI tool協助的code interview的github或工具或網站]] |     |
|                                                |     |
|                                                |     |

#### 解釋2026北美科技大廠AI coding interview流程
```
現在2026北美科技大廠(Google, meta, apple, nvidia...)是否有考可以使用Claude, codex..AI tool協助的code interview. 請詳細解釋interview流程, 是否有規定用甚麼tool?
```
# **2026 北美科技大廠 AI-Assisted Coding Interview 完整分析**

**截至 2026 年 11 月 14 日，答案是：有，而且 Google、Meta 已經開始採用允許 AI 輔助的 Coding Interview，但不同公司的規則差異很大。**

最重要的變化是：部分公司不再只要求工程師在沒有工具的情況下完成 LeetCode，而是開始評估候選人能否利用 Claude、ChatGPT、Gemini 等 AI 工具，完成真實軟體開發工作。

不過，**允許 AI 的面試，不代表可以任意開啟自己的 Claude Code、OpenAI Codex 或 Cursor。** 有些公司會提供指定的 AI 助手，有些允許候選人使用熟悉的工具，也有公司仍然禁止未經授權的 AI 輔助。

## **一、Google、Meta、Apple、NVIDIA 的最新狀況**

以下區分公司正式公布的規則、媒體取得的內部資訊，以及候選人面試經驗。

|公司|2026 年 AI Coding Interview 狀況|允許的工具|資訊確認程度|
|---|---|---|---|
|**Google**|已擴大 AI-assisted 面試試點，但尚未全面取代傳統 Coding Interview|指定的 Gemini|Google 招募主管向媒體確認|
|**Meta**|已導入 AI-enabled Coding Interview，部分職位的面試會使用 AI|CoderPad 內建 AI，提供 Claude、ChatGPT、Gemini、Meta 模型等選擇|公司與面試平台資訊、候選人經驗|
|**Apple**|未查到適用於所有 SWE 職位的公開 AI-assisted 面試政策|未確認|應依職位及 Recruiter 指示|
|**NVIDIA**|官方明確禁止面試中使用未經核准的外部工具|指定面試環境；例外需核准|NVIDIA 官方招聘說明|
|**Canva**|明確要求部分工程職位在技術面試中使用 AI|Copilot、Cursor、Claude 等|公司官方工程部落格|
|**Google DeepMind**|預設禁止在即時面試和考核中使用 AI，除非另外許可|僅限明確核准的工具|官方面試指南|

特別注意三個已確認的重要變化：

- **Google：** 2026 年 10 月 20 日，Business Insider 報導 Google 擴大了 AI Fluency 與 Code Comprehension 面試試點。Google 招募副總裁 Brian Ong 確認這項調整仍屬試點，並非所有 SWE 面試都開放 AI。
    
    Business Insider
    
- **Meta：** 從 2025 年下半年開始測試新的 AI-enabled Coding Interview。CoderPad 於 2025 年 10 月 30 日公開確認與 Meta 的合作。
    
    CoderPad+1
    
- **NVIDIA：** 官方明確表示，面試中使用未經核准的外部工具，例如 ChatGPT，可能直接導致取消應徵資格。
    
    NVIDIA
    

這代表 2026 年的 Software Engineer 面試正在形成兩種並存的模式：

**傳統 Coding Interview**

AI 通常不允許

題目 → 自行選演算法 → Coding → 測試 → Complexity Analysis

評估：DSA、Coding、Problem Solving、Communication

**AI-Assisted Coding Interview**

指定 AI 可使用

需求分析 → AI 協作 → 實作 → Debug → Testing → Code Review

評估：Engineering Judgment、AI Collaboration、Verification、Code Quality

新型面試不是單純考 Prompt Engineering。**候選人仍然需要具備獨立設計、理解程式碼、測試和修復問題的能力。**

## **二、Google、Meta、Apple、NVIDIA：各公司的詳細面試流程**

### **1.** **Google****：Gemini Code Comprehension Interview**

Google 是 2026 年值得特別注意的公司之一。

2026 年 5 月，Business Insider 首次披露新面試試點；10 月 20 日進一步報導試點已擴大到更多團隊，但仍未成為全公司統一流程。Google 同時表示，AI Fluency 已成為所有 Software Engineering 職位的能力要求，對多數非入門級職位還會評估 AI Product Integration。

Business Insider+1

**典型流程（實際輪數依職位調整）：**

**Resume Screening / Recruiter Call**

背景、職位適配、技術經驗

**Technical Screening**

Algorithm / Coding；預設不能使用 AI

**Onsite / Virtual Onsite**

Traditional Coding

DSA、演算法、複雜度

System Design

架構、Scaling、Trade-offs

Leadership / Behavioral

合作、問題解決、經驗

AI Code Comprehension

特定試點，Gemini 輔助

**Hiring Review / Offer**

綜合各面試評估結果

此圖為常見流程示意，AI Code Comprehension 並非每個職位都有，也不代表一定增加一輪。

**新的 Code Comprehension 面試怎麼考？**

假設面試官提供一個已經存在的 Python 專案，例如一套 Log Processing System。

|步驟|面試官要求|AI 可以提供的協助|
|---|---|---|
|1. Read Code|理解多個檔案與資料流|Gemini 解釋程式碼|
|2. Identify Bugs|找出錯誤或不合理邏輯|輔助尋找可疑位置|
|3. Debug|修改 Bug、分析原因|提出修正建議|
|4. Optimize|改善時間或記憶體複雜度|提出替代演算法|
|5. Verification|確認修正沒有 Regression|協助設計測試|
|6. Explanation|向面試官解釋設計決策|答案由候選人負責|

這是符合 Google 已報導考核方向的**模擬題型**，不是取得的真實考題。

**工具規定：** 試點已確認的核准助手是 Gemini，不等於可以自由使用 Claude Code、Codex CLI 或 Cursor。Google 一般面試規則仍禁止 AI，只有招聘方明確指定的 AI-enabled round 才是例外。

Business Insider+1

Google DeepMind 則有獨立招聘流程，官方明確表示，除了事先獲得許可，Live Interview 和 Interview Tasks 都不能使用 AI。

Google Cloud Storage

### **2.** **Meta****：CoderPad AI-Native Coding Interview**

Meta 的制度與 Google 不同，已經有實際執行的新型面試。

公開招聘資訊及面試紀錄指出，Meta 的部分 SWE Full Loop 已導入 AI-enabled coding。2026 年更新的招聘說明要求適用的候選人使用面試平台內建 AI，且不授權外部 AI 工具。

Prept+2

**Meta 的完整面試架構：**

|階段|常見時間|內容|
|---|---|---|
|Recruiter Screen|約 30 分鐘|經歷、職等、團隊|
|Technical Screen|約 45 分鐘|傳統 DSA / LeetCode|
|Onsite Coding|通常 45 分鐘|傳統 Coding，視職位配置|
|AI-enabled Coding|約 60 分鐘|多檔案專案、除錯、開發、最佳化|
|System / Product Design|約 45 分鐘|系統架構或產品設計|
|Behavioral|約 45 分鐘|Ownership、Collaboration、Impact|
|Hiring / Team Matching|不固定|招聘決策與團隊媒合|

Meta 一般 Full Loop 官方準備文件描述為約 4–6 場、每場 45 分鐘。早期 AI round 主要用來替換其中一場 Coding，而非單純額外增加一場；不同職等的最新配置仍要由 Recruiter 確認。

CloudFront+1

**Meta 指定的 AI 工具與環境**

**CoderPad 面試環境示意**

AI-enabled round

Files

src/  
main.py  
parser.py  
tests/  
test_parser.py

Editor

def process(x):  
...  
  
# edit code  
# run tests

AI Assistant

Claude / GPT / Gemini / Meta models

根據候選人描述重建的概念示意，並非正式 CoderPad 介面截圖。

2026 年招聘資訊列出的模型家族包括 Claude、ChatGPT、Gemini 與 Meta 自家的模型。實際版本及能否直接修改檔案會隨平台配置變更：早期候選人描述的是只能在 Chat 回覆、需要手動套用修改；較新的 AI-Native 格式已有不同工具行為的報告。

Nyrion+2

重要區別：

|想使用的工具|Meta AI round|
|---|---|
|CoderPad 內建 Claude|可以，若該場次提供|
|CoderPad 內建 GPT / ChatGPT 模型|可以，若該場次提供|
|CoderPad 內建 Gemini|可以，若該場次提供|
|自己另外開 Claude Code CLI|不可，除非另行授權|
|自己另外開 OpenAI Codex|不可，除非另行授權|
|自己的 Cursor Agent|不可，除非另行授權|

使用 CoderPad 內的 GPT 模型，**不等於擁有使用 OpenAI Codex Agent 的許可。**

### **Meta AI 面試的三個主要階段**

根據 2025–2026 年候選人回報，常見的 60 分鐘考題具有三階段結構：

Hello Interview

**Phase 1：Bug Fixing**

先提供一套已有 Bug 的專案，可能要求候選人讀測試、找原因並修正。有些面試官會要求第一部分先不使用 AI。

**Phase 2：Core Implementation**

在既有 Codebase 加入功能。候選人可以運用內建 AI，但必須主導演算法、架構與程式碼檢查。

**Phase 3：Optimization**

面試官提高資料量或新增限制，要求你分析瓶頸，甚至改變演算法和資料結構。

不是完成三個 Phase 才一定會通過。候選人回報顯示，面試官同樣在意你是否真正理解前兩階段、測試是否充分，以及能否說明尚未完成的部分。

### **3.** **Apple****：依團隊而異**

Apple 與 Meta 最大的差別，是面試標準化程度較低。

2026 年候選人資訊顯示，Apple Software Engineer 常見流程是 Recruiter / Hiring Manager Call、Technical Screen，再進入約 4–6 場或更多的 Final Interviews，內容可包括 Coding、Debugging、System Design 與 Behavioral。

Aced (formerly Exponent)

有些 2026 年候選人確實回報 AI-focused round。例如某硬體部門候選人在 2026 年 8 月分享，招募人員事先表示可以準備自己偏好的 AI 工具，但實際面試更接近討論如何設計 AI Agents 改善測試、處理 Hallucination，以及維持系統可靠性，沒有真正要求當場用 Agent 寫程式。這是**單一候選人經驗，不是 Apple 全公司的政策**。

Aced (formerly Exponent)

對 Apple 的 Software、Imaging、Core OS、ML 等職位，建議預設傳統 Coding 不可使用 AI。若招聘方提到「AI interview」，還需要確認它究竟是 Live AI Coding、AI System Design，還是討論 AI Tool Usage 的技術問答。

### **4.** **NVIDIA****：目前以傳統 Coding 為主**

NVIDIA 的官方招聘說明相對明確。

通常先有電話面試，再進行 Virtual 或 In-Person Interview；全職候選人在錄用決策前需要完成一次現場面試。技術面試一般約 30–60 分鐘，Coding Exercise 可能使用 HackerRank、白板或公司提供的筆電。

NVIDIA

**不能假設使用 AI 是合法的。** NVIDIA 官方規定未經批准的外部工具（例如 ChatGPT）不能在面試中使用，違規可被取消資格。這也適用於你想使用的 Claude Code 或 Codex：必須取得明確許可才可以使用。

對 C++、CUDA、TensorRT、Computer Vision 等職位，應優先準備獨立 Coding、記憶體管理、效能最佳化、並行處理和 Domain-Specific Design，而不是把 AI Agent 當成現場解題工具。

## **三、哪些公司真的允許 Claude Code / Codex 直接幫忙寫程式？**

這個部分最直接回答你對工具的問題。

### **DoorDash****：明確允許 Claude Code、Codex 和 Cursor**

DoorDash 在 2026 年 3 月 19 日官方宣布，正在用 60 分鐘的 AI-Assisted Engineering Working Session 取代傳統 Coding Rounds。

這項新制度最特殊的地方，是候選人使用**自己的電腦、自己的 IDE，以及自己的 AI Coding Agent**，並分享畫面供面試官觀察。

DoorDash

**DoorDash AI Engineering Session**

正式允許

面試長度

# **60 分鐘**

工作環境

## **自己的 IDE**

**官方明確舉例的 AI 工具**

Claude Code

Codex

Cursor

**官方允許的操作**

Chat、Inline Completion、Planning、Agent / Autopilot Mode、透過 Agent 執行 Commands、修改程式與執行測試。DoorDash 說明免費方案的主流 AI Agent 已足夠進行該輪面試。

這代表：

- 你可以用 VS Code + Codex 或 Claude Code 讀取專案、修改程式碼、執行 pytest。
    
- 也可以使用 Cursor Agent 模式實作部分功能，而不是只能向聊天視窗提問。
    
- 但你必須清楚說明 AI 做了什麼、自己檢查了什麼，以及為何接受或拒絕建議。
    

DoorDash 也說明，這不是所有面試輪次通用的許可。非 AI-specific interviews 仍依其既有禁用 AI 規則執行。

DoorDash

### **其他公司比較**

|公司|AI-assisted Coding 面試|工具規定與特色|
|---|---|---|
|**Canva**|正式採用|Backend、ML、Frontend 候選人預期使用 AI；官方舉例 Copilot、Cursor、Claude。<br><br>Canva Engineering Blog|
|**Coinbase**|已正式導入|2026 年擴大 Repo-Based Coding 與 AI Fluency 評估，工具依場次規定。<br><br>Coinbase|
|**Datadog**|特定工程職位採用|部分 Coding Rounds 預期使用 AI，官方舉例 Claude；其他輪次禁用。<br><br>Datadog Careers|
|**OpenAI**|視面試格式而定|官方明確表示部分面試允許 AI、部分要求獨立解題；不代表 Codex 一律可用。<br><br>OpenAI|
|**Microsoft**|預設不允許|面試與評估須獨立作答，除非事先明確許可。<br><br>Microsoft Careers|
|**Anthropic**|預設不允許|即使公司開發 Claude，Live Interview 和 Take-home 預設也不能使用 AI，除非指定允許。<br><br>Anthropic|

Coinbase 還有一項值得注意的 2026 年變化：官方表示 2026 年 1 月將 AI-assisted Repo-Based Coding 擴展至 Backend，3 月進一步在工程招聘流程中導入 AI Fluency 訊號；評估 AI Usage、Application，以及是否理解 AI 的限制。這是比單純「讓面試者開 ChatGPT」更完整的制度設計。

Coinbase

## **四、實際 AI Coding Interview 會如何進行？完整模擬案例**

以下以 DoorDash 公開描述的工作方式作為基礎，設計一場模擬面試。**題目內容與時間分配是教學示範，不是 DoorDash 洩露的考題或官方計分標準。**

### **範例：60 分鐘完成 Order Dispatch Service**

面試官提供一個 Python Repository：

```
order-dispatch/
├── app/
│   ├── order.py
│   ├── dispatcher.py
│   ├── driver.py
│   └── api.py
├── tests/
│   ├── test_order.py
│   └── test_dispatcher.py
├── requirements.txt
└── README.md
```

題目要求：新增一套 Driver Assignment 機制，根據司機距離分派訂單，避免同一張訂單重複派送，並且能夠處理沒有可用司機的情況。

模擬時間分配

0 min

60 min

|   |   |
|---|---|
|0–5 分鐘|Clarification / Planning|
|5–15 分鐘|Read Code / Identify Constraints|
|15–40 分鐘|Implement with AI Agent|
|40–55 分鐘|Test / Debug / Optimize|
|55–60 分鐘|Review / Explain Trade-offs|

#### **Step 1：先向面試官確認需求**

你應先問清楚：

「Driver 距離使用 Euclidean Distance 還是路線距離？是否要求同時處理多張訂單？一位 Driver 可否同時被指派多張訂單？沒有 Driver 時，應回傳錯誤還是進入等待佇列？」

這些決策會影響整體架構，不能直接交給 AI 自行決定。

#### **Step 2：讓 Agent 理解 Codebase**

使用 Claude Code 或 Codex 給出具體指示：

```
Inspect the existing order dispatch codebase.

1. Summarize the main classes and responsibilities.
2. Trace the order-to-driver assignment flow.
3. Identify existing tests and important invariants.
4. Propose a minimal implementation plan.

Do not modify any files yet.
```

Agent 會讀取相關 Python 檔案並提出實作計畫。你的工作是確認它理解既有介面，而不是立即接受整份計畫。

#### **Step 3：控制 AI 完成 Core Implementation**

確認設計後，再下達範圍明確的實作指示。

```
Implement driver assignment with these rules:

- Assign the nearest available driver.
- A driver must not be assigned twice concurrently.
- Return NO_DRIVER_AVAILABLE when no driver is eligible.
- Preserve existing public APIs.
- Do not introduce new dependencies.
- Add unit tests for duplicate assignments,
  empty driver pools, and equal-distance ties.

Make the smallest necessary changes.
Run the relevant tests and report the results.
```

面試官可能觀察你有沒有把模糊需求轉成可執行的規格，以及是否正確管理 Agent 的修改範圍。

#### **Step 4：檢查 AI 寫出的 Code**

假設 Agent 寫出以下邏輯：

```
def assign_driver(order, drivers):    available = [d for d in drivers if d.available]    if not available:        return None    driver = min(        available,        key=lambda d: distance(order, d)    )    driver.available = False    return driver
```

這段程式在單執行緒情境下看似可行，但你應立即指出：如果兩個 Requests 同時讀到 `driver.available == True`，就可能發生 Race Condition，造成同一位 Driver 被重複指派。

Senior Engineer 應進一步討論：

- 原子性：應在鎖定或交易中完成狀態變更。
    
- Idempotency：重複送來的訂單不得產生第二次指派。
    
- Scale：當訂單、司機數量增加，線性掃描的成本是否可接受。
    
- Reliability：分派成功但資料庫寫入失敗時如何恢復。
    

#### **Step 5：測試與驗證**

你不應只看 Agent 回覆「All tests passed」，而應查看實際測試結果，增加有辨識力的測試。

例如確認兩個 Concurrent Requests、空司機清單、所有司機不可用、距離相同、重複訂單 ID 等情境。若有壓力測試，再分析是否需要空間索引、快取或更有效的候選司機搜尋。

#### **Step 6：向面試官說明成果**

最後你應能清楚解釋目前完成的功能、測試證據、已知限制，以及若進入 Production 下一步會做什麼。

**這正是 AI-Assisted Interview 的核心：AI 能加速實作，但候選人仍須主導需求、正確性、效能和風險。**

## **五、面試官現在主要評估哪些能力？**

各公司 Rubric 不完全一樣，但從 Google、Canva、DoorDash、Meta 和 Coinbase 的公開資料，可以整理出以下常見面向。

|評估面向|面試官想確認什麼|常見失分方式|
|---|---|---|
|Requirement Analysis|能否釐清模糊需求|不問需求就直接生成|
|Problem Solving|能否選擇合理的演算法或架構|完全依賴 AI 決定|
|AI Tool Usage|是否能將工作切成適當子任務|無目的地反覆 Prompt|
|Code Comprehension|是否理解產生的程式碼|無法解釋關鍵邏輯|
|Verification|是否驗證正確性與 Edge Cases|只看 AI 說成功|
|Debugging|能否找到 Root Cause|反覆叫 AI 重寫整個檔案|
|Optimization|是否理解 Time / Space / Latency|只要求 AI「make it faster」|
|Engineering Judgment|能否辨識風險和取捨|忽略 Race Condition、安全性、相容性|
|Communication|是否能說明決策與進度|長時間和 AI 對話，卻不與面試官溝通|

其中 **Verification、Code Comprehension 和 Engineering Judgment** 特別值得加強。

值得注意的是，部分公司把 AI 使用效率當成明確考核重點；Meta 的候選人經驗則顯示，使用 AI 的頻率本身未必是主要分數來源，程式正確性、驗證與解釋能力仍然非常重要。

IGotAnOffer+2

## **六、面試前如何確認工具使用規則？**

不要只問 Recruiter：「Can I use AI?」

因為這個問題太籠統。你要確認的是**哪一輪、哪個工具、哪些權限**。

我建議一次詢問以下六件事：

|需要確認|英文問題|
|---|---|
|1. 哪些輪次可用 AI|Which interview rounds permit AI assistance?|
|2. 使用自己的工具嗎|Can I use my own AI coding tools, such as Claude Code, Codex, or Cursor?|
|3. 有沒有指定平台|Will the interview use a company-provided environment such as CoderPad or HackerRank?|
|4. Agent Mode 是否允許|Are agent mode, file editing, terminal commands, and automated test execution permitted?|
|5. 是否要求共享畫面|Is full-screen sharing required, and will AI interactions be reviewed?|
|6. 是否提供練習環境|Will I receive a practice repository or sample interview environment in advance?|

如果公司允許使用 AI 但沒有說能否使用 Agent Mode，**不應自行推論 ChatGPT Chat Mode 的許可也涵蓋 Claude Code 的 Shell Commands、檔案編輯和自主執行。**

另外，即使工具獲准，也應留意面試題目和 Repository 的保密要求；不要擅自傳送到其他 AI 服務、公開 GitHub，或使用未授權的背景 Agents。

## **七、針對 Senior SWE / AI Engineer / Computer Vision Engineer 的準備策略**

以 Senior 等級的職位來看，我建議採用兩條平行的準備路線：不使用 AI 的 Coding 能力，以及使用 AI 完成工程工作的能力。

**建議練習時間分配**

Traditional Coding

LeetCode、DSA、Time/Space Complexity

40%

AI-Assisted Coding

Claude Code / Codex、Repo Debugging、Testing

35%

System Design

Architecture、ML/AI Production、Reliability

25%

這是針對同時投遞傳統大廠與 AI-native 工程職位的個人化準備建議，不是企業官方考試比例。

具體可以依照四週規劃練習：

|週次|Traditional Coding|AI-Assisted Engineering|
|---|---|---|
|Week 1|Array、Hash Map、Two Pointers、Binary Search|用 Claude Code / Codex 讀取陌生 Repo，找 Bug|
|Week 2|Tree、Graph、BFS、DFS、Heap|在現有 Python / C++ Repo 加入功能與 Unit Tests|
|Week 3|DP、Monotonic Stack、Prefix Sum|練習 Agent Plan → Implementation → Code Review → Debug|
|Week 4|45 分鐘模擬 Coding|60 分鐘完整 AI-assisted Interview，加上 System Design|

對你準備的 Senior Applied AI、Computer Vision、Imaging 相關職位，我會另外增加一個專業領域練習：

假設面試官給你一套已有多相機影像擷取、OpenCV 前處理、PyTorch Inference 與結果輸出的 Python Codebase，要求在 60 分鐘內改善 Parallel Processing、加入 Missing Frame Handling，以及寫 Regression Tests。

這種題目非常適合練習如何利用 Codex 或 Claude Code 協助修改現有程式，同時展示你對並行處理、影像品質、GPU 效能與 Production Reliability 的理解。這些是 AI Agent 不能替候選人承擔的工程決策。

## **八、建議使用的面試練習資源**

[Introduction to AI-Enabled Coding Interviews | Hello Interview](https://images.openai.com/static-rsc-4/8_CDOW5KBcng3jI76IM-iDdvNCzdTkFYDLi4GIxCuM7vTYfSyam1vKfGxAuUtxjQzHrhVC8lf5jbLOZdjkXdJLEM_i6rciWlozUmhsGPXgMZH1IbAD0c-9TXxezpaSuJOPfdPvoNb3rl1ss8EKu0LuLd8g1a0VyjisxFOlnd7Q8?purpose=inline)

[**CoderPad**](https://coderpad.io/?utm_source=chatgpt.com)

熟悉線上 Coding Editor、執行程式與測試流程，尤其適合準備 Meta。AI 功能是否可用取決於練習平台和面試設定。

[Meta's AI-Enabled Coding Interview: How to Prepare | Hello Interview](https://images.openai.com/static-rsc-4/Ne9f09JchGoPsbhbcdMDN1EZit0tU-NjFrzxEEhXVEJJz-iXxlFareDIM1o9yBOaiW39CLCcTMpHCagVf8wjN0Ii-O66_0q_OL39DujhQf1wPi-1Ui2KMTcotG4EHx20YLlXmUVnbQ-8wCflfIgtoy7W3PghbhmHEIpHk2ITNlk?purpose=inline)

[**Hello Interview — Meta AI Coding Guide**](https://www.hellointerview.com/blog/meta-ai-enabled-coding?utm_source=chatgpt.com)

有 Meta AI-enabled 面試環境、分階段實作方式、候選人常見錯誤與練習介紹。部分功能可能需要付費。

[Supercharge VSCode GitHub Copilot using Model Context Protocol (MCP) - Easy Setup Guide - DEV Community](https://images.openai.com/static-rsc-4/8-rtvz4oNh7VnU1LNz9AhZ1VEWzHp_yP0yXFCU3KrtRb-o9wcplYRz-Dks9Ghm5xW77aV_MnicYrp-wsXMUgQlgGITAnsHe7_63WPeTGs8iEYiJfY4ftTAiWghKkryuUiNnrbf33llagFh3ER5WueZoldhzbml18Diyltt6LHIc?purpose=inline)

[**VS Code**](https://code.visualstudio.com/?utm_source=chatgpt.com) **+ Claude Code / Codex**

適合 DoorDash 形式：用真實小型 Repository 練習 AI Agent 讀檔、修改、多檔案測試與 Debugging。

## **最後結論**

2026 年已經不只是「面試會不會問你平常如何使用 AI」，而是部分公司**真的讓 AI 進入技術面試，並藉此觀察工程師的實際工作能力**。

如果你的問題是「我是否可以在 Coding Interview 直接開 Claude Code 或 Codex，讓它讀取 Repository 並協助寫程式？」答案可以整理為：

- **DoorDash：明確可以**，但限定適用的 AI-assisted working session。
    
- **Canva：允許並鼓勵使用熟悉的 AI 工具**，具體 Agent 權限仍要核實。
    
- **Meta：可以使用 AI，但通常必須使用 CoderPad 內建助手。**
    
- **Google：部分試點允許 Gemini，其他面試預設禁止。**
    
- **Apple：看團隊，沒有查到全公司統一許可。**
    
- **NVIDIA：未經批准不能使用外部 AI 工具。**
    

因此，**最值得準備的是兩種能力都具備：沒有 AI 時能獨立解題，有 AI 時能快速完成可靠且可維護的工程工作。** 對 Senior Engineer 而言，後者逐漸重要，但前者在 2026 年還不能放棄。

如果要最直接理解新制度，我建議優先讀三篇第一手資料：[DoorDash 2026 AI Engineering Interview](https://careersatdoordash.com/blog/doordash-is-rebuilding-its-engineering-interviews-around-ai/?utm_source=chatgpt.com)、[Canva AI-Assisted Interview](https://www.canva.dev/blog/engineering/yes-you-can-use-ai-in-our-interviews/?trk=article-ssr-frontend-pulse_little-text-block&utm_source=chatgpt.com)、[Coinbase 2026 Engineering Hiring Changes](https://www.coinbase.com/en-nl/blog/interviewing-engineers-in-the-ai-era-lessons-from-a-year-of-rebuilding?utm_source=chatgpt.com)。這三篇對工具、流程及考核理念的說明，比單靠一般面經更有參考價值。



#### AI tool協助的code interview的github或工具或網站
```
那有沒有專門練習或準備: 可以使用Claude, codex..AI tool協助的code interview的github或工具或網站?
```
# **2026 AI-Assisted Coding Interview：GitHub、練習平台與模擬面試工具推薦**

**有，而且我找到幾個專門針對 2026 年 AI-assisted Coding Interview 設計的 GitHub Repository 和線上練習平台。** 這些資源不只是傳統 LeetCode 加上 ChatGPT，而是讓你在限時環境下，使用 Claude Code、Codex 或 Cursor 完成既有程式碼的理解、Debugging、Feature Implementation、Optimization 與 Testing。

我特別挑選了能練習 Meta、Google、DoorDash 這幾種不同面試形式的資源。

## **一、最值得推薦的平台與 GitHub Repository**

|推薦|名稱|主要特色|Claude / Codex|費用|
|---|---|---|---|---|
|1|**Hello Interview — AI Coding**|模擬 Meta 的多階段 AI Coding 面試|平台內練習／本地工具模式|有免費入口，部分付費|
|2|**AI Coding Interview Practice**|10 題 Python，50 分鐘計時、Debug、Optimization、評分|兩者均可|GitHub 免費|
|3|**Placed — Meta Practice**|多階段題目、刻意加入 AI 錯誤，練習 AI Code Review|內建模擬助手|網頁練習，依方案|
|4|**Aurora Forge**|10 題暖身、8 個 Bug、16 題 Coding|可搭配兩者|GitHub 免費|
|5|**CoderPad Sandbox**|熟悉真正面試用的 AI IDE、Ask / Edit / Plan|內建 Claude，Codex 整合依設定|有免費試用|
|6|**Open Book**|3 場 60 分鐘完整實作，隱藏檢查和評分規則|自己的工具|免費|
|7|**interview-drills**|Claude Code 自動建立題目，根據職位調整難度並評分|Claude Code|Repo 免費，模型另計|
|8|**interview-my-project**|針對自己的專案、AI 開發紀錄模擬 Senior 面試|Claude Code / Codex|Repo 免費，模型另計|

來源包括各平台網站和 GitHub README。尤其 Hello Interview、AI Coding Interview Practice、Aurora Forge 和 CoderPad 已有直接針對 AI-enabled Interview 的內容。

Hello Interview+7

這裡的「GitHub 免費」指題庫與程式碼免費，不代表 Claude Code、Codex 或其他模型一定無使用費。

**我最推薦你先試兩個：**

[Introduction to AI-Enabled Coding Interviews | Hello Interview](https://images.openai.com/static-rsc-4/8_CDOW5KBcng3jI76IM-iDdvNCzdTkFYDLi4GIxCuM7vTYfSyam1vKfGxAuUtxjQzHrhVC8lf5jbLOZdjkXdJLEM_i6rciWlozUmhsGPXgMZH1IbAD0c-9TXxezpaSuJOPfdPvoNb3rl1ss8EKu0LuLd8g1a0VyjisxFOlnd7Q8?purpose=inline)

1. [Hello Interview — AI Coding](https://www.hellointerview.com/practice/ai-coding?utm_source=chatgpt.com)

最適合先熟悉 Meta 類型的 AI-enabled Coding Interview，包含閱讀既有 Codebase、修 Bug、實作功能和效能優化。

[Testkube MCP Server + GitHub Copilot Guide](https://images.openai.com/static-rsc-4/PJr__12UqyA-CqiaZqy34YbdD39_rOBzCtPZWjdiEmSYiu0YTxF_HYJfhrd07NNNLebfA0tcPeaEyGhzE4bNELL_5KOOd6g6NuXgOrd1_OVg8whucrMhZ1xMPA3WUhb02UwNketaE5_8H_TQoSjRZ_HHftjrfjzJPMoXx2-_-Y8?purpose=inline)

2. [AI Coding Interview Practice — GitHub](https://github.com/azizu06/ai-coding-interview-practice?utm_source=chatgpt.com)

最適合 Windows + VS Code + Claude Code／Codex。本地可運行、具備計時器、測試、解答和評分規則。

## **二、針對 Meta / Google 的練習平台**

### **1. Hello Interview：最接近 Meta 的 Structured Coding Round**

[Introduction to AI-Enabled Coding Interviews | Hello Interview](https://images.openai.com/static-rsc-4/8_CDOW5KBcng3jI76IM-iDdvNCzdTkFYDLi4GIxCuM7vTYfSyam1vKfGxAuUtxjQzHrhVC8lf5jbLOZdjkXdJLEM_i6rciWlozUmhsGPXgMZH1IbAD0c-9TXxezpaSuJOPfdPvoNb3rl1ss8EKu0LuLd8g1a0VyjisxFOlnd7Q8?purpose=inline)

[Meta's AI-Enabled Coding Interview: How to Prepare | Hello Interview](https://images.openai.com/static-rsc-4/Ne9f09JchGoPsbhbcdMDN1EZit0tU-NjFrzxEEhXVEJJz-iXxlFareDIM1o9yBOaiW39CLCcTMpHCagVf8wjN0Ii-O66_0q_OL39DujhQf1wPi-1Ui2KMTcotG4EHx20YLlXmUVnbQ-8wCflfIgtoy7W3PghbhmHEIpHk2ITNlk?purpose=inline)

[Maze Solver with Path Printing | Hello Interview](https://images.openai.com/static-rsc-4/EVbh156nqJeMlkerRL4NWoaK44xxAzvRZuWASqC5nld1Es9VXHg6R9-xs6PEpZA7ovMlC93ONR6RCMjEZm_iXLyIeJrCf8dBXetRKRkvUpa7gz8c-c9TQRmpd35R410IQ9C9D-xYXXtO68S2uHat98vuLYEafew3MHRk6rnQG5k?purpose=inline)

官方網站：[AI Coding Guided Practice](https://www.hellointerview.com/practice/ai-coding?utm_source=chatgpt.com)

Hello Interview 目前提供 13 道 Structured AI Coding 題目，重點在多階段的程式設計任務，而非單一 LeetCode 函式。

其中有幾題很值得練：

|題目|難度|主要考核|
|---|---|---|
|Inventory Packer|Easy|Greedy、Optimization|
|Spell Checker|Easy|String、Debugging|
|Route Planner|Medium|Graph、Pathfinding|
|Task Scheduler|Medium|Graph、Topological Sort|
|Friend Recommender|Medium|Hash Map、Graph|
|Maze Solver|Medium|BFS、State Representation|
|Word Container|Medium|String Matching、Optimization|
|Connect Four|Hard|Game Logic、Search|

它不只是檢查最後答案，還訓練你如何先理解既有程式、處理刻意埋入的 Bug、選擇演算法，再對較大的測試資料進行最佳化。

Hello Interview+1

**適合：** 準備 Meta E4–E6、Google 的 Code Comprehension 類面試，以及需要使用指定線上 AI 助手的考核。

Hello Interview 有免費教學與練習入口，完整 Guided Practice 和回饋則涉及 Premium 權限。官方價格頁目前顯示一個月方案優惠價約 US$47，價格可能變動。

Hello Interview

### **2. Placed：Meta 多階段模擬面試**

網站：[Placed — Meta AI Coding Pack](https://placed.dev/packs/meta?utm_source=chatgpt.com)

Placed 的 Meta Pack 共有 7 個練習 Round，包含 Maze、Graph、Debugging 和 AI-generated Code Review。

這個平台有一個很有價值的特色：**部分練習會刻意讓 AI Assistant 給出錯誤的建議，檢查你能不能發現。**

例如 Robot Routes 題目會要求先修 Bug，再實作路徑搜尋，接著處理鑰匙和門的規則，最後進行效能最佳化。你必須判斷 AI 生成的程式碼是否真的涵蓋所有狀態。

Placed

其免費方案目前包含：

|內容|免費方案|
|---|---|
|模擬面試|每月 3 場|
|AI-assisted Coding|支援|
|評分|有整體與技能得分|
|完整評估報告|第一場提供|
|費用|US$0|
|Pro|約 US$19／月|

部分練習可以無帳號開始。

Placed

### **3. CoderPad：熟悉真實面試平台**

官方練習：[CoderPad Candidate Preparation](https://coderpad.io/resources/docs/for-candidates/?utm_source=chatgpt.com)

CoderPad 本身不是專門給求職者的完整 AI 面試題庫，但是值得練習真正的面試 IDE。

截至 2026 年 10 月的官方文件，CoderPad 提供：

|AI Mode|作用|
|---|---|
|Ask Mode|詢問 AI，不直接修改程式|
|Plan Mode|先檢視 AI 計畫再執行|
|Edit Mode|允許 AI 修改程式檔案與結構|
|Model Selection|支援 GPT、Claude、Gemini、Llama 等|
|Multi-file|支援多檔案專案與 Claude / Codex 整合|

CoderPad 官方提供 Sandbox 與免費試用方式，但 AI Assist 在正式面試中是否開啟，由招聘方控制。

CoderPad Docs+2

我建議至少練習一次 Ask-only 與 Edit-enabled 兩種情境，因為你習慣的 Claude Code Agent Mode，不一定與 Meta 實際提供的功能完全一樣。

## **三、針對 DoorDash、Canva 類型：使用自己的 AI Coding Agent**

### **1. AI Coding Interview Practice：最值得先 Clone 的 GitHub**

Repository：[azizu06/ai-coding-interview-practice](https://github.com/azizu06/ai-coding-interview-practice?utm_source=chatgpt.com)

這個 Repository 的核心設計非常符合你要的功能：

|功能|是否支援|
|---|---|
|Python 題目與既有 Codebase|是|
|Claude Code / Codex / Cursor|是|
|故意埋入 Bug|是|
|Unit Tests|是|
|Performance Tests|是|
|50 分鐘 Timer|是|
|標準解答與複雜度分析|是|
|AI 使用方式評估|是|
|自動生成無限新題|否，內建 10 題|
|本地使用|是|
|GitHub 開源免費|是|

這個 Repo 有兩種模式。**Practice Mode** 讓你的 Agent 做開發助手；**Interview Mode** 則把 Agent 設定成較嚴格的面試官，在你尚未說明計畫前不會直接交出解答。

GitHub

它的六項評估標準很實用：

|維度|評分重點|
|---|---|
|Code Comprehension|是否理解現有程式|
|Debugging|是否利用測試找到 Root Cause|
|Implementation|是否先有計畫，再執行|
|Optimization|是否理解複雜度與瓶頸|
|AI Usage|是否有效使用 AI，並且能識別錯誤|
|Communication|是否能向面試官解釋技術決策|

每項以 1–4 分評估，評分來自練習時的對話證據，而非正式企業面試的官方評分。

GitHub

### **2. Open Book：免費練完整 60 分鐘**

網站：[Open Book — AI Allowed Interview Practice](https://demos.cognitionsync.com/openbook/?utm_source=chatgpt.com)

Open Book 提供 3 套可下載的 Python 練習題，使用 Standard Library，不需要複雜環境。

|練習|任務|
|---|---|
|Rate Limiting|在既有 API 中新增每個 API Key 的限流|
|Billing Report|修正帳單統計錯誤|
|Notes Sharing|加入唯讀／可編輯的分享權限|

每套包含 Requirement、測試，以及練習結束後才檢查的額外 Test Cases。

你可以用自己的 Claude Code、Codex、Cursor 執行 60 分鐘練習，再根據 `REVIEW.md` 檢查 Agent 的工作過程。

demos.cognitionsync.com

### **3. Arclab：把 AI Coding、GitHub PR、CI 和 Code Review 放在一起**

網站：[Arclab — AI-Assisted Interview Practice](https://arclab.app/?utm_source=chatgpt.com)

如果想要的不只是寫出程式，而是模擬真實工程開發流程，Arclab 值得試。

**Jira-style Ticket / Requirement**

**VS Code + AI Assistant**

**GitHub PR + Tests + CI**

**AI Code Review + Hidden Tests**

**Skill Scorecard**

官方列出 10 場、10–70 分鐘的練習，從單一 Bug、Feature、Performance 到 Security Fix。使用的是 Next.js / TypeScript 專案，而非 Python。第一場可以免帳號試用。

Arclab

特別適合想同時準備 **AI Coding Interview + GitHub Collaboration + CI/CD** 的工程師。

### **4. Aurora Forge：針對不同公司常見的 AI Coding 題型**

Repository：[Aurora Forge — GitHub](https://github.com/kenny2077/Aurora-Forge?utm_source=chatgpt.com)

Aurora Forge 的內容有 10 題 AI 工具使用暖身測驗、8 個 Debugging Cases，以及 16 道 Python / TypeScript Coding 題目。

我會特別推薦其中的 Concurrency Race、Multi-File Feature、Dependency Resolver、Gated Maze 與 Sliding Window Maximum。

它還有 CLI 模擬面試功能；題目對應的公司標籤是作者整理的面經與報告，不應當成該公司的官方題庫。

GitHub

## **四、其他值得關注的 GitHub 專案**

|專案|用途|重要差異|
|---|---|---|
|[AI Interview Simulator](https://github.com/jepeda/ai-interview-simulator?utm_source=chatgpt.com)|有網頁 Dashboard、計時、Prompt Logs、測試結果與評分的本地練習|支援 Windows `.cmd` 安裝，偏 Python / FastAPI，與 Claude Code 整合|
|[interview-drills](https://github.com/sebmartin/interview-drills?utm_source=chatgpt.com)|根據 Job Description 自動建立練習題與評分|Claude Code 是考官／教練，預設不替你寫程式|
|[interview-my-project](https://github.com/WarlCang/interview-my-project?utm_source=chatgpt.com)|讀自己的 GitHub Repo、AI Session Logs，追問設計和技術決策|適合 Senior SWE / Staff Technical Deep Dive|
|[AI Coding Interview Mocks](https://github.com/Kadivendi/ai-coding-interview-mocks?utm_source=chatgpt.com)|三套 Java 專案，每套五個 Bug，模擬 Google Code Comprehension|適合準備 Java / Concurrency|
|[SWE-bench](https://github.com/SWE-bench/SWE-bench?utm_source=chatgpt.com)|真實 GitHub Issues、修正 Patch 與測試|適合進階 AI Agent Engineering，但不是現成 60 分鐘模擬面試|

這些專案都有公開原始碼或資料。部分個人 Repo 很新、使用者與獨立驗證較少，適合當作練習素材，但不能把它們的得分直接視為 Meta 或 Google 的錄取預測。

GitHub+4

## **五、如何在 Windows + VS Code 開始練習（完整步驟）**

以下使用我推薦的 `ai-coding-interview-practice`，直接以 Windows CMD 操作，不需要 PowerShell，也不需要 Docker。

### **Step 1：Clone Repository**

先確認已安裝 Python、Git 和 VS Code。

開啟 CMD：

```
python --version
git --version
code --version
```

建立練習資料夾並 Clone：

```
mkdir D:\AI_Interview
cd /d D:\AI_Interview

git clone https://github.com/azizu06/ai-coding-interview-practice.git

cd ai-coding-interview-practice
code .
```

Repository 使用 Python Standard Library 的 `unittest`，基本題目不需要額外安裝 pytest。

### **Step 2：選第一題**

我建議從 `03_inventory_packer` 開始，而不是直接選 Hard。

**建議第一週的題目順序**

|   |   |   |
|---|---|---|
|Day 1|03 — Inventory Packer|Easy|
|Day 2|02 — Spell Checker|Easy|
|Day 3|05 — Route Planner|Medium|
|Day 4|04 — Task Scheduler|Medium|
|Day 5|07 — Friend Recommender|Medium|
|Day 6|09 — Log Analyzer|Medium-Hard|
|Day 7|完整 Mock Interview|50–60 min|

### **Step 3：開始 50 分鐘計時**

在第一個 CMD 視窗執行：

```
python tools/session.py start 03 --minutes 50
```

程式會建立一份工作複本，例如：

`workspace/03_inventory_packer/`

計時結束會執行測試，留下 Session Log。

### **Step 4：啟動 Claude Code 或 Codex**

再開啟一個 CMD 或 VS Code Terminal，保持在 Repository 根目錄。

如果已安裝並登入 Claude Code：

```
claude
```

或者使用已安裝的 Codex CLI：

```
codex
```

先讓 Agent 閱讀 Repository 的 `AGENTS.md` 規則，再指定目前的 `workspace/03_inventory_packer`，避免修改原始題庫或偷看 `solutions/`。

可以先給 Agent 這個 Prompt：

```
We are conducting a timed AI-assisted coding
interview.

Read AGENTS.md and follow its rules.

Work only inside workspace/03_inventory_packer.

Act as my coding assistant. Do not reveal the
solution or implement anything without my approval.

Start in ASK mode.

Help me inspect the codebase, understand the
requirements, and identify possible approaches.

When I explicitly request EDIT mode, you may
modify the permitted files.

I will make all final engineering decisions.
```

### **Step 5：執行測試**

在另一個 CMD 或 VS Code Terminal，從 Repository 根目錄執行：

```
python tools/run.py 03 main
python tools/run.py 03 domain
python tools/run.py 03 solver
```

這些指令分別執行 Demo、Domain Tests 和 Solver Tests。最初出現部分 Fail 是正常的，因為題目就是要你修正。

當正確性測試通過，再逐步開啟 Performance Tests：

```
python tools/run.py 03 timed
```

你應該確認 Agent 產生的每項修改，避免只看測試通過就接受整份程式碼。

### **Step 6：取得模擬評分**

計時結束，開啟：

`RUBRIC.md`

將最後的評分 Prompt 貼回**剛剛實際協作的同一個 Agent Session**。

它會根據你當時的操作與對話，評估程式理解、Debugging、Implementation、Optimization、AI Usage 與 Communication。

需要注意：AI 給的分數是自我練習參考，測試通過與程式行為才是可客觀驗證的部分。

## **六、2026 年 HackerRank 和 CodeSignal 也值得了解**

這兩個是企業真正使用的面試平台，而不只是個人練習網站。

|平台|2026 年新增的 Agent 功能|個人練習限制|
|---|---|---|
|[HackerRank ADE](https://support.hackerrank.com/articles/9093711123-october-2026-release-notes?utm_source=chatgpt.com)|Code Repository 問題可使用 Claude Code、Codex、Plan / Agent Mode，進行多檔案修改和測試|完整企業 Agentic Interview 環境不能直接等同免費個人題庫|
|[CodeSignal Agentic Interviewing](https://support.codesignal.com/hc/en-us/articles/38841637349015-How-can-I-use-Agentic-Interviewing-in-my-recruiting-process?utm_source=chatgpt.com)|可在面試中選擇 Claude Code、Codex、Cursor 等 Agent|需要招聘公司訂閱 AI-assisted 面試內容|
|[HackerRank Mock Interviews](https://www.hackerrank.com/mock-interviews?utm_source=chatgpt.com)|AI 面試官、Coding、System Design、AI Fluency 模擬|免費提供各一次指定 Coding 和 Technical Screen 模擬，其他需 Credits|

HackerRank 在 2026 年 10 月正式更新 Agentic Development Environment，能觀察候選人的 Planning、Implementation、Testing 和 Code Review。CodeSignal 同月也更新了對 Claude Code、Codex 與 Cursor 的面試支援。

HackerRank Knowledge Base+2

不過，**AI Interviewer 與 AI-Assisted Coding 是兩回事**。前者是 AI 出題、追問、評分；後者才是你在解題過程中用 AI Agent 協助寫程式。選擇練習平台時，一定要確認提供哪種能力。

## **七、我最推薦你的準備組合**

對於準備 Senior Software Engineer、Applied AI、Computer Vision / Imaging Engineer 職位，我會這樣安排：

|目標|推薦工具|重點|
|---|---|---|
|Meta AI Coding|Hello Interview + Placed|Structured、Ask Mode、多階段解題|
|Google Code Comprehension|Aurora Forge + Google Java Mock（可選）|Debugging、Code Understanding|
|DoorDash / Canva|AI Coding Interview Practice + Open Book|Claude Code / Codex 實際開發|
|Senior Production Engineering|Arclab + AI Interview Simulator|Feature、Testing、PR、CI、Code Review|
|Senior / Staff 專案深度問答|interview-my-project|專案架構、取捨、技術決策|
|進階 AI Agent Engineering|SWE-bench|真實 GitHub Issues、Agent 修復與驗證|

我建議先使用**免費的 GitHub 題庫，每天完成一場限時練習**。熟悉 AI 協作流程後，再到 Hello Interview 或 Placed 練習面試平台限制與面試官追問。

對你尤其重要的是：不要只準備 Python Coding，也可以利用自己的 Computer Vision / Image Processing 經驗，自行建立一些專業題目，例如 Multi-camera Pipeline Race Condition、OpenCV Memory Leak、Inference Batching Optimization、Missing Frame Recovery、PyTorch/TensorRT Regression Testing。

這樣既能準備一般 AI-assisted Coding Round，也能提高 Senior AI / Imaging 系統設計面試的技術深度。

**最終選擇：如果現在只安裝一個工具，我推薦** `azizu06/ai-coding-interview-practice`**；如果想要有完整網頁介面、AI 對話與自動評分，接著試 Placed 和** `jepeda/ai-interview-simulator`**。**