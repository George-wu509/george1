
|                                                |     |
| ---------------------------------------------- | --- |
| [[#### 解釋2026北美科技大廠AI coding interview流程]]     |     |
| [[#### AI tool協助的code interview的github或工具或網站]] |     |
| [[#### 03_inventory_packer用Codex求解]]           |     |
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
- **Meta：** 從 2025 年下半年開始測試新的 AI-enabled Coding Interview。CoderPad 於 2025 年 10 月 30 日公開確認與 Meta 的合作。
- **NVIDIA：** 官方明確表示，面試中使用未經核准的外部工具，例如 ChatGPT，可能直接導致取消應徵資格。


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

**典型流程（實際輪數依職位調整）：**
![[Pasted image 20261208011641.png|593]]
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
Google DeepMind 則有獨立招聘流程，官方明確表示，除了事先獲得許可，Live Interview 和 Interview Tasks 都不能使用 AI。



### **2.** **Meta****：CoderPad AI-Native Coding Interview**

Meta 的制度與 Google 不同，已經有實際執行的新型面試。

公開招聘資訊及面試紀錄指出，Meta 的部分 SWE Full Loop 已導入 AI-enabled coding。2026 年更新的招聘說明要求適用的候選人使用面試平台內建 AI，且不授權外部 AI 工具。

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


**Meta 指定的 AI 工具與環境**

CoderPad 面試環境示意 https://coderpad.io/features/

2026 年招聘資訊列出的模型家族包括 Claude、ChatGPT、Gemini 與 Meta 自家的模型。實際版本及能否直接修改檔案會隨平台配置變更：早期候選人描述的是只能在 Chat 回覆、需要手動套用修改；較新的 AI-Native 格式已有不同工具行為的報告。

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

**Phase 1：Bug Fixing**
先提供一套已有 Bug 的專案，可能要求候選人讀測試、找原因並修正。有些面試官會要求第一部分先不使用 AI。

**Phase 2：Core Implementation**
在既有 Codebase 加入功能。候選人可以運用內建 AI，但必須主導演算法、架構與程式碼檢查。

**Phase 3：Optimization**
面試官提高資料量或新增限制，要求你分析瓶頸，甚至改變演算法和資料結構。

不是完成三個 Phase 才一定會通過。候選人回報顯示，面試官同樣在意你是否真正理解前兩階段、測試是否充分，以及能否說明尚未完成的部分。




### **3.** **Apple****：依團隊而異

Apple 與 Meta 最大的差別，是面試標準化程度較低。

2026 年候選人資訊顯示，Apple Software Engineer 常見流程是 Recruiter / Hiring Manager Call、Technical Screen，再進入約 4–6 場或更多的 Final Interviews，內容可包括 Coding、Debugging、System Design 與 Behavioral。

有些 2026 年候選人確實回報 AI-focused round。例如某硬體部門候選人在 2026 年 8 月分享，招募人員事先表示可以準備自己偏好的 AI 工具，但實際面試更接近討論如何設計 AI Agents 改善測試、處理 Hallucination，以及維持系統可靠性，沒有真正要求當場用 Agent 寫程式。這是**單一候選人經驗，不是 Apple 全公司的政策**。

對 Apple 的 Software、Imaging、Core OS、ML 等職位，建議預設傳統 Coding 不可使用 AI。若招聘方提到「AI interview」，還需要確認它究竟是 Live AI Coding、AI System Design，還是討論 AI Tool Usage 的技術問答。




### **4.** **NVIDIA****：目前以傳統 Coding 為主

NVIDIA 的官方招聘說明相對明確。

通常先有電話面試，再進行 Virtual 或 In-Person Interview；全職候選人在錄用決策前需要完成一次現場面試。技術面試一般約 30–60 分鐘，Coding Exercise 可能使用 HackerRank、白板或公司提供的筆電。

**不能假設使用 AI 是合法的。** NVIDIA 官方規定未經批准的外部工具（例如 ChatGPT）不能在面試中使用，違規可被取消資格。這也適用於你想使用的 Claude Code 或 Codex：必須取得明確許可才可以使用。

對 C++、CUDA、TensorRT、Computer Vision 等職位，應優先準備獨立 Coding、記憶體管理、效能最佳化、並行處理和 Domain-Specific Design，而不是把 AI Agent 當成現場解題工具。


## **三、哪些公司真的允許 Claude Code / Codex 直接幫忙寫程式？**

這個部分最直接回答你對工具的問題。

### **DoorDash****：明確允許 Claude Code、Codex 和 Cursor**

DoorDash 在 2026 年 3 月 19 日官方宣布，正在用 60 分鐘的 AI-Assisted Engineering Working Session 取代傳統 Coding Rounds。

這項新制度最特殊的地方，是候選人使用**自己的電腦、自己的 IDE，以及自己的 AI Coding Agent**，並分享畫面供面試官觀察。

**官方允許的操作**
Chat、Inline Completion、Planning、Agent / Autopilot Mode、透過 Agent 執行 Commands、修改程式與執行測試。DoorDash 說明免費方案的主流 AI Agent 已足夠進行該輪面試。

這代表：
- 你可以用 VS Code + Codex 或 Claude Code 讀取專案、修改程式碼、執行 pytest。
- 也可以使用 Cursor Agent 模式實作部分功能，而不是只能向聊天視窗提問。
- 但你必須清楚說明 AI 做了什麼、自己檢查了什麼，以及為何接受或拒絕建議。

DoorDash 也說明，這不是所有面試輪次通用的許可。非 AI-specific interviews 仍依其既有禁用 AI 規則執行。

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

| 模擬時間分配   |                                  |
| -------- | -------------------------------- |
| 0–5 分鐘   | Clarification / Planning         |
| 5–15 分鐘  | Read Code / Identify Constraints |
| 15–40 分鐘 | Implement with AI Agent          |
| 40–55 分鐘 | Test / Debug / Optimize          |
| 55–60 分鐘 | Review / Explain Trade-offs      |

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
```python
def assign_driver(order, drivers):
    available = [d for d in drivers if d.available]
    if not available:
        return None

    driver = min(
        available,
        key=lambda d: distance(order, d)
    )
    driver.available = False
    return driver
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

最後你應能清楚解釋目前完成的功能、測試證據、已知限制，以及若進入 Production 下一步會做什麼。**這正是 AI-Assisted Interview 的核心：AI 能加速實作，但候選人仍須主導需求、正確性、效能和風險。**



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


## **六、面試前如何確認工具使用規則？**

不要只問 Recruiter：「Can I use AI?」因為這個問題太籠統。你要確認的是**哪一輪、哪個工具、哪些權限**。我建議一次詢問以下六件事：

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


[**CoderPad**](https://coderpad.io/?utm_source=chatgpt.com)
熟悉線上 Coding Editor、執行程式與測試流程，尤其適合準備 Meta。AI 功能是否可用取決於練習平台和面試設定。

[**Hello Interview — Meta AI Coding Guide**](https://www.hellointerview.com/blog/meta-ai-enabled-coding?utm_source=chatgpt.com)
有 Meta AI-enabled 面試環境、分階段實作方式、候選人常見錯誤與練習介紹。部分功能可能需要付費。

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

| 推薦  | 名稱                               | 主要特色                                      | Claude / Codex        | 費用           |
| --- | -------------------------------- | ----------------------------------------- | --------------------- | ------------ |
| 1   | **Hello Interview — AI Coding**  | 模擬 Meta 的多階段 AI Coding 面試                 | 平台內練習／本地工具模式          | 有免費入口，部分付費   |
| 2   | **AI Coding Interview Practice** | 10 題 Python，50 分鐘計時、Debug、Optimization、評分 | 兩者均可                  | GitHub 免費    |
| 3   | **Placed — Meta Practice**       | 多階段題目、刻意加入 AI 錯誤，練習 AI Code Review        | 內建模擬助手                | 網頁練習，依方案     |
| 4   | **Aurora Forge**                 | 10 題暖身、8 個 Bug、16 題 Coding                | 可搭配兩者                 | GitHub 免費    |
| 5   | **CoderPad Sandbox**             | 熟悉真正面試用的 AI IDE、Ask / Edit / Plan         | 內建 Claude，Codex 整合依設定 | 有免費試用        |
| 6   | **Open Book**                    | 3 場 60 分鐘完整實作，隱藏檢查和評分規則                   | 自己的工具                 | 免費           |
| 7   | **interview-drills**             | Claude Code 自動建立題目，根據職位調整難度並評分            | Claude Code           | Repo 免費，模型另計 |
| 8   | **interview-my-project**         | 針對自己的專案、AI 開發紀錄模擬 Senior 面試               | Claude Code / Codex   | Repo 免費，模型另計 |

來源包括各平台網站和 GitHub README。尤其 Hello Interview、AI Coding Interview Practice、Aurora Forge 和 CoderPad 已有直接針對 AI-enabled Interview 的內容。

這裡的「GitHub 免費」指題庫與程式碼免費，不代表 Claude Code、Codex 或其他模型一定無使用費。

**我最推薦你先試兩個：**

1. [Hello Interview — AI Coding](https://www.hellointerview.com/practice/ai-coding?utm_source=chatgpt.com)
最適合先熟悉 Meta 類型的 AI-enabled Coding Interview，包含閱讀既有 Codebase、修 Bug、實作功能和效能優化。

2. [AI Coding Interview Practice — GitHub](https://github.com/azizu06/ai-coding-interview-practice?utm_source=chatgpt.com)
最適合 Windows + VS Code + Claude Code／Codex。本地可運行、具備計時器、測試、解答和評分規則。

## **二、針對 Meta / Google 的練習平台**

### **1. Hello Interview：最接近 Meta 的 Structured Coding Round**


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

**適合：** 準備 Meta E4–E6、Google 的 Code Comprehension 類面試，以及需要使用指定線上 AI 助手的考核。

Hello Interview 有免費教學與練習入口，完整 Guided Practice 和回饋則涉及 Premium 權限。官方價格頁目前顯示一個月方案優惠價約 US$47，價格可能變動。

### **2. Placed：Meta 多階段模擬面試**

網站：[Placed — Meta AI Coding Pack](https://placed.dev/packs/meta?utm_source=chatgpt.com)

Placed 的 Meta Pack 共有 7 個練習 Round，包含 Maze、Graph、Debugging 和 AI-generated Code Review。

這個平台有一個很有價值的特色：**部分練習會刻意讓 AI Assistant 給出錯誤的建議，檢查你能不能發現。**

例如 Robot Routes 題目會要求先修 Bug，再實作路徑搜尋，接著處理鑰匙和門的規則，最後進行效能最佳化。你必須判斷 AI 生成的程式碼是否真的涵蓋所有狀態。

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


### **2. Open Book：免費練完整 60 分鐘**

網站：[Open Book — AI Allowed Interview Practice](https://demos.cognitionsync.com/openbook/?utm_source=chatgpt.com)

Open Book 提供 3 套可下載的 Python 練習題，使用 Standard Library，不需要複雜環境。

|練習|任務|
|---|---|
|Rate Limiting|在既有 API 中新增每個 API Key 的限流|
|Billing Report|修正帳單統計錯誤|
|Notes Sharing|加入唯讀／可編輯的分享權限|

每套包含 Requirement、測試，以及練習結束後才檢查的額外 Test Cases。你可以用自己的 Claude Code、Codex、Cursor 執行 60 分鐘練習，再根據 `REVIEW.md` 檢查 Agent 的工作過程。



### **3. Arclab：把 AI Coding、GitHub PR、CI 和 Code Review 放在一起**

網站：[Arclab — AI-Assisted Interview Practice](https://arclab.app/?utm_source=chatgpt.com)

如果想要的不只是寫出程式，而是模擬真實工程開發流程，Arclab 值得試。

**(step1) Jira-style Ticket / Requirement**
**(step2) VS Code + AI Assistant**
**(step3) GitHub PR + Tests + CI**
**(step4) AI Code Review + Hidden Tests**
**(step5) Skill Scorecard**

官方列出 10 場、10–70 分鐘的練習，從單一 Bug、Feature、Performance 到 Security Fix。使用的是 Next.js / TypeScript 專案，而非 Python。第一場可以免帳號試用。

特別適合想同時準備 **AI Coding Interview + GitHub Collaboration + CI/CD** 的工程師。


### **4. Aurora Forge：針對不同公司常見的 AI Coding 題型**

Repository：[Aurora Forge — GitHub](https://github.com/kenny2077/Aurora-Forge?utm_source=chatgpt.com)

Aurora Forge 的內容有 10 題 AI 工具使用暖身測驗、8 個 Debugging Cases，以及 16 道 Python / TypeScript Coding 題目。

我會特別推薦其中的 Concurrency Race、Multi-File Feature、Dependency Resolver、Gated Maze 與 Sliding Window Maximum。

它還有 CLI 模擬面試功能；題目對應的公司標籤是作者整理的面經與報告，不應當成該公司的官方題庫。


## **四、其他值得關注的 GitHub 專案**

|專案|用途|重要差異|
|---|---|---|
|[AI Interview Simulator](https://github.com/jepeda/ai-interview-simulator?utm_source=chatgpt.com)|有網頁 Dashboard、計時、Prompt Logs、測試結果與評分的本地練習|支援 Windows `.cmd` 安裝，偏 Python / FastAPI，與 Claude Code 整合|
|[interview-drills](https://github.com/sebmartin/interview-drills?utm_source=chatgpt.com)|根據 Job Description 自動建立練習題與評分|Claude Code 是考官／教練，預設不替你寫程式|
|[interview-my-project](https://github.com/WarlCang/interview-my-project?utm_source=chatgpt.com)|讀自己的 GitHub Repo、AI Session Logs，追問設計和技術決策|適合 Senior SWE / Staff Technical Deep Dive|
|[AI Coding Interview Mocks](https://github.com/Kadivendi/ai-coding-interview-mocks?utm_source=chatgpt.com)|三套 Java 專案，每套五個 Bug，模擬 Google Code Comprehension|適合準備 Java / Concurrency|
|[SWE-bench](https://github.com/SWE-bench/SWE-bench?utm_source=chatgpt.com)|真實 GitHub Issues、修正 Patch 與測試|適合進階 AI Agent Engineering，但不是現成 60 分鐘模擬面試|

這些專案都有公開原始碼或資料。部分個人 Repo 很新、使用者與獨立驗證較少，適合當作練習素材，但不能把它們的得分直接視為 Meta 或 Google 的錄取預測。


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




#### 03_inventory_packer用Codex求解
```
所以假設我現在就是AI coding interview的受試者, 而AI coding interview的題目就是ai-coding-interview-practice github的03_inventory_packer題目. 我已經clone repo到我筆電的D:\others\[ AI coding ]\ai-coding-interview-practice, 然後03題目就是在D:\others\[ AI coding ]\ai-coding-interview-practice\problems\03_inventory_packer下面有data folder跟src folder. 我的筆電也安裝了coldex, python, git等.

假設我是初學者請幫我非常詳細一步步的用中文教我怎麼利用Codex以及需要的工具完成這一題
```
# **Codex AI Coding Interview 實戰教學：03 Inventory Packer**

這次我們直接模擬你正在參加一場 **50 分鐘的 AI-Assisted Coding Interview**，你是受試者，Codex 是獲准使用的 AI Coding Assistant，而你需要主導整個問題的解決過程。

我已經查閱這個 GitHub Repository 的公開原始碼，包括 `inventory.py`、`solver.py`、`main.py`、`items.py`、兩個測試檔案，以及 `AGENTS.md` 的面試規則。因此以下會根據實際程式內容教學，而不只是根據 README 猜測如何解題。

我沒有直接存取你筆電上的檔案，因此以下以 GitHub 公開版本為基準；若你的本地版本不同，請以本地程式碼與測試為準。

這次教學也會包含完整解法，所以如果你之後想要正式模擬面試，可以重置題目，或選擇另一道還沒有看過答案的題目。

# **Part 1. 了解整個 AI Coding Interview 的流程**

這道題不是傳統的 LeetCode 題目。面試官提供一套已經存在的 Codebase，裡面有兩個故意留下的 Bug、一個尚未實作的 Solver，以及一系列功能測試和效能測試。

你需要完成四個階段。

**Phase 1 — Code Comprehension**
0–8 分鐘
閱讀需求、理解 Codebase、執行 Demo、執行初始測試。

**Phase 2 — Debugging**
8–18 分鐘
啟用被註解的 Inventory Tests、填寫預期結果、重現並修正兩個 Bug。

**Phase 3 — Implementation**
18–30 分鐘
設計 Bin Packing Algorithm，實作 Solver，讓正確性測試全部通過。

**Phase 4 — Optimization**
30–45 分鐘
啟用 Performance Tests、分析瓶頸、選擇更有效率的資料結構。

**Final Verification & Review**
45–50 分鐘
執行完整測試、Review Code Changes、分析複雜度、向面試官解釋。

這是我建議的時間分配。Repository 本身規定四個主要階段與 50 分鐘時限，但沒有要求每個階段必須使用上述分鐘數。

GitHub

## **1.1 這一題會考核你的哪些能力？**

|能力|實際考核內容|
|---|---|
|Code Comprehension|能否快速理解別人寫的 Python Codebase|
|Debugging|能否透過 Unit Tests 定位 Bug|
|Algorithm|能否理解 Bin Packing、Greedy Algorithm|
|Data Structure|能否使用 List、Dictionary、Segment Tree 等資料結構|
|Complexity Analysis|能否從平方級成本改善到近似線性對數成本|
|AI Collaboration|能否有效指揮 Codex、限制修改範圍|
|Testing|能否設計 Test Cases、檢查 Regression|
|Code Review|能否發現 Codex 產生的錯誤或不合理設計|
|Communication|能否向面試官說明你的決策|

最重要的觀念是：**你是負責這項工作的 Engineer，Codex 是你的協作工具，而不是替你參加面試的 Engineer。**

# **Part 2. 建立本地 Interview 工作環境**

## **Step 0：了解需要使用的工具**

你已經安裝 Codex、Python、Git，因此不需要再安裝其他 AI Framework。

|工具|用途|必要性|
|---|---|---|
|Windows CMD|執行 Python、Git 和 Codex 指令|必要|
|VS Code|閱讀、修改與 Review 程式碼|建議|
|Codex CLI|AI Coding Agent|必要|
|Python|執行程式碼|必要|
|unittest|執行 Unit Tests|Python 內建|
|Git|檢查程式碼變更|建議|
|session.py|50 分鐘計時與 Session Log|建議|
|run.py|執行不同類型的測試|選用|

這道題不需要 Docker、Conda、PyTorch 或其他第三方套件。

## **Step 1：開啟 CMD，進入 Repository**

在 Windows 搜尋列輸入 `cmd`，開啟 Command Prompt。

執行：
```
cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice"
```
因為你的資料夾名稱包含空白，所以需要使用雙引號。

接著確認工具都已安裝成功：
```
python --version
git --version
codex --version
code --version
```
預期會看到各工具的版本號。

如果 `code` 指令無法使用，但你已經安裝 VS Code，可以直接從 VS Code 的 File → Open Folder 開啟資料夾。

確認目前位置與 Git 狀態：
```
cd
dir
git status --short
git log -1 --oneline
```
`git status --short` 如果沒有任何輸出，通常代表目前沒有尚未提交的變更。

## **Step 2：了解 Repository 資料夾**

你的 Repo 結構大致如下：

**ai-coding-interview-practice/**

**problems/**

**03****_****inventory****_****packer/**

data/

src/

README.md

solutions/ 面試期間禁止讀取

tools/

session.py

run.py

AGENTS.md

RUBRIC.md

INTERVIEWER_PROMPT.md

README.md

有一個很重要的地方：**建議不要直接修改** `problems/03_inventory_packer` **裡面的原始題目。**

Repository 已經提供 `session.py`，會建立一份新的工作複本到 `workspace/03_inventory_packer`。這樣即使 Codex 修改錯誤，你仍然可以重新開始，而不用重新 Clone Repository。

## **Step 3：選擇 Practice Mode，而不是 Interview Mode**

Repository 提供兩種模式。

|模式|Codex 的角色|適合情境|
|---|---|---|
|Practice Mode|你的 AI Coding Assistant|初學者、練習 AI 協作|
|Interview Mode|AI 面試官，限制提示、追問與評分|已經熟悉流程後的正式模擬|

這次我們使用 **Practice Mode**，而且會練習在 ASK MODE 和 EDIT MODE 之間切換。

Repository 的 `AGENTS.md` 規定，Agent 一開始只提供分析與建議，直到候選人明確說 `edit mode`，才可以修改指定的題目檔案。

GitHub

## **Step 4：開始 Interview Session**

從 Repository 根目錄執行：

```
python tools/session.py start 03 --minutes 50
```

預期會看到類似以下的訊息（實際格式可能略有不同）：

```
session: 03_inventory_packer, 50 minutes
working copy: workspace/03_inventory_packer
read this first: workspace/03_inventory_packer/README.md
log: workspace/03_inventory_packer/SESSION_LOG.md

Your agent starts in ASK MODE...

The clock starts now.
```

程式開始計時，並建立工作複本。

第一次學習時，可以不用強制限制自己在 50 分鐘內完成；這個時限主要是模擬正式考試。

## **Step 5：安排三個工作視窗**

我建議你同時開啟三個 Terminal，另外搭配 VS Code。

建議的工作環境配置示意，不是實際 Codex 或 VS Code 的介面截圖。

|視窗|用途|
|---|---|
|Terminal 1|執行 session.py、顯示計時|
|Terminal 2|與 Codex 互動|
|Terminal 3|自己執行 Python、Unit Tests、Git|
|VS Code|閱讀與 Review Code Changes|

Terminal 1 保持原本的 Session，不要關閉。

在 Terminal 2 和 Terminal 3 分別執行：

```
cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice\workspace\03_inventory_packer"
```

然後可以在 Terminal 3 執行：

```
code .
```

這樣 VS Code 開啟的就只有目前題目的工作複本。

## **Step 6：啟動 Codex**

在 Terminal 2 執行：

```
codex
```

如果希望明確限制 Agent 的檔案寫入權限，可以使用：

```
codex --sandbox workspace-write
```

這讓 Codex 可以在工作範圍內執行開發操作，而不是給予整台電腦的完整存取權限。

不建議使用 `--dangerously-bypass-approvals-and-sandbox`。這道題完全不需要這種權限。Codex 的 Sandbox 與 Approval 設定是不同的安全機制，實際介面與權限提示可能隨安裝版本改變。

ChatGPT Learn+2

## **Step 7：向 Codex 提供第一個 Prompt**

以下所有 Prompt 都是要貼到 **Codex 的互動輸入欄位**，不是 Windows CMD。

先設定規則：

```
We are conducting a 50-minute AI-assisted coding
interview for problem 03_inventory_packer.

I am the candidate. You are my coding assistant,
not the interviewer.

Read and follow ../../AGENTS.md.

Rules:
1. Stay inside the current problem workspace.
2. Never read the solutions directory or answer keys.
3. Do not use tools/verify.py.
4. Start in ASK MODE.
5. Do not modify files until I explicitly say
   "edit mode".
6. Do not fill in expected test values or enable
   timed tests without my specific approval.
7. Let me make the final algorithm and design decisions.
8. Keep your responses concise.

Confirm these rules and wait for my next instruction.
```

這段 Prompt 的目的不是請 Codex 開始解題，而是先建立 **AI Collaboration Contract（AI 協作規範）**。

注意 `ASK MODE` 和 `EDIT MODE` 在這個 Repository 中是透過指令約定的工作模式，不是 Codex Sandbox 的實際安全權限。即使你說 ASK MODE，仍應檢查 Agent 是否遵守不修改檔案的規則。

# **Part 3. Phase 1 — Code Comprehension（理解現有程式碼）**

**目標時間：第 0–8 分鐘**

這個階段不要急著讓 Codex 寫 Solver，也不要急著修 Bug。你必須先理解面試官提供的 Codebase。

## **Step 8：閱讀 README 與理解題目**

這是一個經典的 **Bin Packing Problem（裝箱問題）**。

假設：

- Warehouse 裡面有 n 個物品。
    
- 每個物品有自己的名稱與重量。
    
- 每個 Box 都有相同的最大容量 Capacity。
    
- 每個物品必須且只能放進一個 Box。
    
- 每個 Box 的總重量不能超過 Capacity。
    
- 希望使用盡可能少的 Box。
    

原始範例：

|Item|Weight|
|---|---|
|anvil|9|
|book|3|
|cup|3|
|dish|4|
|egg|1|
|fan|6|
|globe|5|
|**Total**|**31**|

假設 Capacity = 10，理論上的最低箱數是：

\[ \left\lceil\frac{31}{10}\right\rceil=4 \]

一個合法的 Packing Result：

**Box** **1**

10 / 10

anvil

9

1

**Box** **2**

10 / 10

fan

6

dish

4

**Box** **3**

8 / 10

globe

5

book

3

剩餘 2

**Box** **4**

3 / 10

cup

3

剩餘 7

使用箱數

# **4**

總重量

# **31**

容量利用率

# **77.5%**

Solver 預期的 Output 不是 Box 數量，也不是每個 Box 的重量，而是：

```
[    ["anvil", "egg"],    ["fan", "dish"],    ["globe", "book"],    ["cup"]]
```

每個 Box 是一個 `List[str]`，整體是 `List[List[str]]`。

要注意：Bin Packing 的最佳解是 NP-hard Problem，但這題沒有要求一定找到數學上的最佳解，只要符合 Packing Constraints 和測試設定的箱數限制即可。

這就是為什麼我們之後可以使用 Greedy Algorithm，而不需要使用 DFS + Backtracking 搜尋所有排列組合。

## **Step 9：讓 Codex 協助閱讀 Codebase**

在 Codex 輸入以下 Prompt。

**Prompt 01 — Understand the codebase**

複製

```
Stay in ASK MODE.

Read README.md and the source files under src/.

Explain the role of inventory.py, items.py,
solver.py, main.py, test_inventory.py, and
test_solver.py.

Describe the data flow, public interfaces,
and expected solver output.

Do not fix any bugs, implement the solver,
or suggest an optimal algorithm yet.
```

Codex 應該開始讀取檔案，接著提供 Codebase Summary。

你應該理解到以下架構：

**data/*********.txt**

原始物品名稱及重量

**items.py**

Load / Generate Items

`List[Tuple[str, int]]`

**inventory.py**

驗證、儲存、排序物品

`Inventory`

test_inventory.py

Domain Tests

**solver.py**

Bin Packing Algorithm

`Solver.pack(capacity)`

test_solver.py

Correctness / Speed

**Packed Boxes**  
`List[List[str]]`

main.py 負責呼叫上述各個模組，並顯示 Demo 結果。

## **Step 10：自己閱讀 Inventory Class**

在 VS Code 打開 `src/inventory.py`。

先了解每個 Function 的責任，不需要逐行背誦。

|Function / Variable|用途|
|---|---|
|`Item`|保存物品名稱與重量的 Named Tuple|
|`self._items`|使用 List 儲存物品|
|`self._names`|使用 Set 檢查重複名稱|
|`__init__()`|從輸入資料建立 Inventory|
|`add_item()`|驗證並新增物品|
|`total_weight()`|計算所有物品重量|
|`items()`|回傳物品列表的複本|
|`items_by_weight()`|回傳排序後的物品|
|`heaviest()`|回傳最重的物品|
|`__len__()`|回傳物品數量|
|`__contains__()`|判斷某個名稱是否存在|

這些介面可以從公開版本的 `inventory.py` 確認。

GitHub

值得向面試官解釋的是為何同時使用 List 和 Set：

- List 保留物品及其加入順序。
    
- Set 讓重複名稱檢查的平均時間複雜度為 O(1)。
    
- 如果只使用 List 檢查名稱，每次新增物品可能需要 O(n)。
    

這個觀察可以展示你理解現有 Codebase 的設計，而不只是知道它在做什麼。

## **Step 11：執行原始 Demo**

切換到 Terminal 3。

目前的位置應該是：

```
D:\others\[ AI coding ]\ai-coding-interview-practice\workspace\03_inventory_packer
```

執行：

```
python src/main.py
```

根據公開原始碼，尚未修正的 Demo 應該會產生以下結果：

Command Prompt — Initial Demo

BEGIN inventory packer demo  
added 7 items, total weight 31

rejected: True False False

heaviest first:  
anvil 9  
fan 6  
globe 5  
dish 4

cup 3  
book 3  
egg 1  
ghost 0

capacity 10, lower bound on boxes: 4

packed into None boxes:

END inventory packer demo

依據公開原始碼推導的預期輸出，紅色標示值得調查的地方，並非你的電腦實際執行截圖。

你可以看到幾個可疑地方：

第一，重量為 0 的 `ghost` 居然被加入 Inventory。

第二，重量相同的 `cup` 和 `book` 的排序似乎值得檢查。

第三，Solver 回傳 `None`，因為目前還沒完成實作。

這三個地方之中，前兩個屬於 Bug Investigation，第三個屬於 Implementation。

## **Step 12：執行初始 Unit Tests**

在 Terminal 3 執行：

```
python -m unittest discover -s src -v
```

指令的意思：

|指令|作用|
|---|---|
|`python -m unittest`|執行 Python 內建測試框架|
|`discover`|自動尋找測試|
|`-s src`|從 src 資料夾尋找|
|`-v`|Verbose，顯示每個測試結果|

根據目前的公開版本，啟用中的 Inventory Tests 有 8 個，Solver Correctness Tests 有 5 個。

**Inventory Tests**

8 / 8 PASS

**Solver Tests**

0 / 5 PASS

預期初始狀態：13 個啟用的測試，8 個通過、3 個 Assertion Failures、2 個 Errors。

為什麼 Inventory Tests 全部通過，但 Inventory 仍然有 Bug？

因為現有啟用的 Tests 沒有涵蓋所有 Edge Cases。有四個可以抓出 Bug 的測試被 Comment Out。

這也是實際 Software Engineering 中非常重要的觀念：

**All tests passed 不代表程式沒有 Bug，只代表目前執行的測試沒有發現 Bug。**

## **Step 13：向面試官說明目前理解的結果**

你可以在真實面試中用英文說：

> I've reviewed the codebase and established a baseline by running the demo and the existing tests. The Inventory class handles item validation and ordering, while Solver.pack is responsible for bin packing. The existing inventory tests pass, but the demo suggests issues with zero-weight validation and tie-breaking. The solver failures are expected because pack is not implemented yet.

這樣面試官知道你不是單純讓 AI 讀完程式，而是真的理解目前的程式狀態。

# **Part 4. Phase 2 — Debugging（找出並修正兩個 Bug）**

**目標時間：第 8–18 分鐘**

這個階段我們使用：

\[ \text{Reproduce}\rightarrow\text{Diagnose} \rightarrow\text{Fix}\rightarrow\text{Verify} \]

也就是先重現 Bug，再分析 Root Cause，而不是直接請 Codex 改掉所有程式。

## **Step 14：打開原本被註解的測試**

在 VS Code 開啟：

```
src/test_inventory.py
```

你會看到四個被註解的測試。

|Test|自己應該推導的 Expected Value|
|---|---|
|`test_rejects_zero_weight`|`False`|
|`test_constructor_skips_invalid_pairs`|`1`|
|`test_equal_weights_are_ordered_by_name`|`["anvil", "ant", "book", "cup"]`|
|`test_heaviest_breaks_ties_by_name`|`"apple"`|

這四個 Expected Values 是根據測試名稱、測試資料與其他程式行為推導的結果。公開測試原本使用 `????` 讓候選人自行填寫。

GitHub

### **第一個 Test 為什麼是 False？**

```
inventory.add_item("feather", 0)
```

雖然 README 只說 Integer Weight，但 `test_rejects_zero_weight` 明確表示重量為 0 的物品應被拒絕。

所以預期 `add_item()` 回傳 `False`，Inventory 裡也不應該有該物品。

### **第二個 Test 為什麼是 1？**

輸入資料：

```
[    ("anvil", 9),    ("ghost", 0),    ("hat", -2),    ("anvil", 1)]
```

|Item|是否接受|原因|
|---|---|---|
|anvil, 9|Yes|合法|
|ghost, 0|No|重量為 0|
|hat, -2|No|負重量|
|anvil, 1|No|重複名稱|

因此最後只有一個 Item。

### **第三、第四個 Test 為什麼要按名稱遞增排序？**

物品首先按照 Weight Descending 排序。

如果重量相同，根據這題的測試意圖，應再按照 Name Ascending，也就是 Alphabetical Order 排序。

例如：

修正前

anvil

9

cup

3

book

3

ant

3

重量遞減、名稱也遞減

修正後

anvil

9

ant

3

book

3

cup

3

重量遞減、名稱遞增

## **Step 15：請 Codex 檢查你的 Expected Values**

輸入：

**Prompt 02 — Validate test expectations**

```
Stay in ASK MODE.

I inspected the four commented-out inventory
tests and derived these expected values:

test_rejects_zero_weight: False
test_constructor_skips_invalid_pairs: 1
test_equal_weights_are_ordered_by_name:
["anvil", "ant", "book", "cup"]
test_heaviest_breaks_ties_by_name: "apple"

Please review my reasoning against the test
intent and existing interfaces.

Do not modify any files yet.
```

你不應該只問 Codex：「幫我填完所有 `????`。」

更好的方法是先自己推導 Expected Values，再請 Codex 做 Review。

## **Step 16：啟用這四個 Tests**

你有兩種方式。

**方法 A：自己在 VS Code 修改。**

選取一個被註解的 Test Function，按下 `Ctrl + /`，取消註解，接著手動修改 `????`。

注意 Expected Value 的資料型態：

```
expected = False
```

而不是：

```
expected = "False"
```

前者是 Boolean，後者是 String。

**方法 B：讓 Codex 進入 EDIT MODE 修改。**

首先單獨輸入：

```
edit mode
```

接著指定要修改的測試，例如：

**Prompt 03 — Enable a specific test**

```
In src/test_inventory.py, uncomment only
test_rejects_zero_weight.

Set its expected value to the Boolean False.

Do not modify inventory.py or any other test.
Show me the changes.
```

接著對其他三個 Test 分別給出同樣的明確指示。

這樣做符合該 Repository 的練習規則：候選人必須指定哪一個 Test 和哪一個 Expected Value 才能由 AI 修改。

GitHub

## **Step 17：執行新增的 Inventory Tests**

在 Terminal 3：

```
python -m unittest discover -s src -p "test_inventory.py" -v
```

現在只執行 Inventory Tests，不需要同時處理 Solver 的錯誤。

預期結果：

**Inventory：12 Tests**

8 PASS / 4 FAIL

test_rejects_zero_weight

FAIL

test_constructor_skips_invalid_pairs

FAIL

test_equal_weights_are_ordered_by_name

FAIL

test_heaviest_breaks_ties_by_name

FAIL

這裡特別值得注意：**雖然有四個測試失敗，但並不代表有四個 Bug。**

事實上，四個測試失敗是由兩個 Root Causes 所造成。

## **Step 18：修正 Bug 1 — Zero Weight Validation**

原始 `inventory.py` 裡面這行：

```
if not isinstance(weight, int) or weight < 0:
```

問題在於它只拒絕負數，沒有拒絕 0。

應該修改為：

```
if not isinstance(weight, int) or weight <= 0:
```

你可以給 Codex：

**Prompt 04 — Fix the first root cause**

```
The zero-weight and constructor tests fail.

I traced the issue to Inventory.add_item().
Its validation rejects negative weights but
incorrectly accepts zero.

My proposed fix is to replace weight < 0
with weight <= 0.

Apply only this minimal fix in src/inventory.py.
Preserve all other behavior.

Run the inventory tests and report which
tests still fail.
```

你應該預期剩下兩個排序相關的 Tests 仍然失敗。

## **Step 19：修正 Bug 2 — Sorting Tie-breaker**

原始程式使用：

```
key=lambda item: (item.weight, item.name)
```

並且設定：

```
reverse=True
```

問題在於 `reverse=True` 會同時反轉 Weight 和 Name 的排序順序，而不是只反轉 Weight。

我們真正需要的是：

```
key=lambda item: (-item.weight, item.name)
```

並移除 `reverse=True`。

例如：

|Item|Sorting Key|
|---|---|
|anvil, 9|`(-9, "anvil")`|
|ant, 3|`(-3, "ant")`|
|book, 3|`(-3, "book")`|
|cup, 3|`(-3, "cup")`|

Python 對 Tuple 進行遞增排序時，`-9` 會排在 `-3` 之前。如果第一個值相同，再比較第二個值。

請 Codex 修改：

**Prompt 05 — Fix sorting**

```
The remaining failures are caused by the
tie-breaking behavior in items_by_weight().

The current reverse=True reverses both weight
and name.

My proposed sorting key is:

(-item.weight, item.name)

Use ascending tuple sorting to achieve
descending weight and ascending name.

Apply this minimal change only.
Run all inventory tests afterward.
```

## **Step 20：確認修改結果**

你最後只需要修正 Inventory 裡面兩個地方。

inventory.py — 預期 Code Diff

- weight < 0

+ weight <= 0

- key=lambda item: (item.weight, item.name), reverse=True

+ key=lambda item: (-item.weight, item.name)

在 Terminal 3 再次執行：

```
python -m unittest discover -s src -p "test_inventory.py" -v
```

預期：

```
Ran 12 tests in ...s

OK
```

**Phase 2 完成條件**

12 個 Inventory Tests 全部通過，兩個 Root Causes 已確認，原始功能沒有 Regression。

最後你應向面試官說明：這四個 Test Failure 來自兩個 Root Causes，而修正採用 Minimal Patch，沒有重寫無關的程式。

# **Part 5. Phase 3 — Implementation（完成 Bin Packing Solver）**

**目標時間：第 18–30 分鐘**

現在 Inventory 已經正常運作，接下來要完成真正的裝箱演算法。

這個階段先追求 Correctness，再追求 Performance。不要一開始就要求 Codex 使用最複雜的資料結構。

## **Step 21：閱讀 Solver Interface**

開啟 `src/solver.py`。

目前 `Solver` 的建構函式已經提供 `Inventory`，而 `pack()` 尚未實作。

我們需要完成的介面是：

```
class Solver:    def __init__(self, inventory: Inventory):        self.inventory = inventory    def pack(self, capacity):        pass
```

`pack()` 必須滿足以下條件：

|條件|說明|
|---|---|
|Input|每個 Box 的 Capacity|
|Output|List of Lists of item names|
|Empty Inventory|回傳 `[]`|
|Overweight Item|Raise `ValueError`|
|Completeness|所有物品都必須被放入 Box|
|Uniqueness|不可以重複放入物品|
|Capacity|不可超過箱子最大重量|
|Efficiency|箱數必須符合測試要求|
|Side Effect|建議不要修改原始 Inventory|

最後一項是良好的工程設計，而不是 README 明文要求。

## **Step 22：詢問 Codex 有哪些可行演算法**

先切換回 ASK MODE：

```
ask mode
```

**Prompt 06 — Compare possible algorithms**

```
The inventory tests now pass.

We need to implement Solver.pack(capacity).

Please compare the following algorithms for
this bin packing problem:

1. Brute force / backtracking
2. Next Fit
3. First Fit
4. First Fit Decreasing
5. Best Fit Decreasing

For each, briefly explain:
- How it works
- Time and space complexity
- Packing quality
- Whether it is appropriate for this problem

Do not modify any files.
Let me choose the algorithm.
```

你應該能從 Codex 的回答得到類似以下的比較。

|演算法|方法|時間複雜度|裝箱品質|
|---|---|---|---|
|Brute Force|嘗試所有可能裝箱方式|指數級或更高|可求最佳解|
|Next Fit|只檢查目前使用中的箱子|O(n)|較差|
|First Fit|從第一個箱子開始找能放入的箱子|O(n²)|較好|
|First Fit Decreasing|先將重量由大到小排序，再做 First Fit|O(n log n + n²)|通常很好|
|Best Fit Decreasing|先排序，再選放入後剩餘空間最小的箱子|直接搜尋為 O(n²)|通常很好|
|Optimized FFD|使用 Segment Tree 找第一個可用箱子|O(n log n)|與 FFD 相同|

其中 n 代表物品數量，平方級成本是指最差情況。

**我們先選擇 First Fit Decreasing（FFD）作為 Baseline Solution。**

原因是 Inventory 已經提供 `items_by_weight()`，可以直接取得由重到輕的物品順序。

## **Step 23：了解為什麼需要先排序**

假設 Capacity = 10：

```
weights = [4, 4, 4, 6, 6, 6]
```

如果直接使用 First Fit：

**First Fit — 不排序**

Box 18 / 10

4

4

Box 210 / 10

4

6

Box 36 / 10

6

Box 46 / 10

6

需要 4 個箱子

**First Fit Decreasing — 先排序**

處理順序：6, 6, 6, 4, 4, 4

Box 110 / 10

6

4

Box 210 / 10

6

4

Box 310 / 10

6

4

只需要 3 個箱子

小物品如果太早放在一起，可能導致後面的大物品無法有效利用箱子的剩餘容量。

先處理大物品，再用小物品填補剩餘空間，就是 FFD 的主要觀念。

## **Step 24：啟用其他 Correctness Tests**

開啟 `src/test_solver.py`。

除了原本五個測試之外，還有四個尚未啟用的 Correctness Tests。

|Test|Expected Count|推導方式|
|---|---|---|
|`test_example_box_count`|4|總重量 31，Capacity 10|
|`test_decreasing_order_matters`|3|三組 6 + 4|
|`test_exact_fit_boxes`|2|四個 5，每箱可放兩個|
|`test_small_file`|6|總重量 58，Capacity 10，存在合法的六箱裝法|

其中 `test_small_file` 的資料來自 `data/items_small.txt`。我查閱了公開資料檔，12 個物品的重量如下：

GitHub

```
[3, 2, 5, 2, 8, 8, 8, 7, 4, 2, 8, 1]
```

總重量是 58，因此至少需要六個箱子。一個合法的裝法是：

|Box|物品重量|Total|
|---|---|---|
|1|8 + 2|10|
|2|8 + 2|10|
|3|8 + 2|10|
|4|8 + 1|9|
|5|7 + 3|10|
|6|5 + 4|9|

在 VS Code 中依序取消這四個 Tests 的註解，將 `????` 分別替換成 `4`、`3`、`2`、`6`。

**暫時不要啟用** `TestSolverSpeed` **裡面的 Timed Tests。**

## **Step 25：向面試官與 Codex 說明你的 Implementation Plan**

你應該先用自己的語言提出設計，而不是請 Codex 完全自行決定。

我的設計是使用兩個 List：

```
boxes = []remaining = []
```

其中：

- `boxes[i]` 儲存第 i 個箱子裡面的物品名稱。
    
- `remaining[i]` 儲存第 i 個箱子的剩餘容量。
    

例如：

```
boxes = [    ["anvil", "egg"],    ["fan", "dish"],    ["globe", "book"]]remaining = [0, 0, 2]
```

這樣就不需要每次重新計算箱子裡面所有物品的重量。

### **Prompt 07 — Implement the baseline solution**

先輸入 `edit mode`，確認 Codex 切換模式，再輸入：

**完整 Implementation Prompt**

複製 Prompt

```
Implement a baseline First Fit Decreasing
algorithm in Solver.pack() in src/solver.py only.

My design:
1. Obtain items using
   self.inventory.items_by_weight().
2. Maintain boxes as a list of item-name lists.
3. Maintain remaining capacities in a separate list.
4. For each item, find the first existing box
   with sufficient remaining capacity.
5. If no existing box can fit the item,
   create a new box.
6. Raise ValueError for overweight items.
7. Return [] for an empty inventory.

Preserve the existing public interface and
do not mutate Inventory.

Use only the Python standard library.

Do not modify any tests or enable timed tests.

Show the implementation, explain its time and
space complexity, and run the currently
enabled correctness tests.
```

這是一個好的 AI Coding Prompt，因為你已經提供：

|Prompt Component|內容|
|---|---|
|Task|實作 Solver.pack|
|Scope|只能修改 solver.py|
|Algorithm|First Fit Decreasing|
|Data Structure|boxes + remaining|
|Constraints|不使用第三方套件|
|Error Handling|ValueError|
|Verification|執行 Correctness Tests|
|Protection|禁止修改測試|

這種結構也非常適合日常使用 Codex 開發 Production Code。

## **Step 26：檢查 Codex 產生的程式碼**

Codex 可能產生不同的寫法，但合理的 Baseline Solution 可以如下：

```
from inventory import Inventoryclass Solver:    def __init__(self, inventory: Inventory):        self.inventory = inventory    def pack(self, capacity):        items = self.inventory.items_by_weight()        boxes = []        remaining = []        for item in items:            if item.weight > capacity:                raise ValueError(                    f"{item.name} exceeds box capacity"                )            placed = False            for i in range(len(boxes)):                if remaining[i] >= item.weight:                    boxes[i].append(item.name)                    remaining[i] -= item.weight                    placed = True                    break            if not placed:                boxes.append([item.name])                remaining.append(                    capacity - item.weight                )        return boxes
```

### **Step-by-step 解釋**

首先取得排序後的物品：

```
items = self.inventory.items_by_weight()
```

因此範例的處理順序會是：

```
[    ("anvil", 9),    ("fan", 6),    ("globe", 5),    ("dish", 4),    ("book", 3),    ("cup", 3),    ("egg", 1)]
```

接下來每個物品都從第一個箱子開始搜尋。

```
for i in range(len(boxes)):    if remaining[i] >= item.weight:
```

找到第一個有足夠空間的箱子就放進去，並更新剩餘容量。

如果所有箱子都不能放入這個物品，就新增一個箱子。

## **Step 27：互動式演算法模擬**

你可以按下面的「下一步」，觀察 FFD 如何逐一處理七個物品，以及每個 Box 的剩餘容量如何改變。

**First Fit Decreasing Simulator**

Step 0 / 7

已排序的 Items

anvil

## **9**

fan

## **6**

globe

## **5**

dish

## **4**

book

## **3**

cup

## **3**

egg

## **1**

尚未開始裝箱

下一個物品：anvil，重量 9。目前沒有箱子，所以需要建立 Box 1。

上一步下一步

## **Step 28：執行 Solver Correctness Tests**

在 Terminal 3 執行：

```
python -m unittest discover -s src -p "test_solver.py" -v
```

因為目前沒有啟用 Timed Tests，所以只需要執行九個 Solver Correctness Tests。

預期：

```
Ran 9 tests in ...s

OK
```

再執行所有目前啟用的測試：

```
python -m unittest discover -s src -v
```

Inventory Tests

12 / 12 PASS

Solver Correctness

9 / 9 PASS

**Total**

# **21 / 21**

Phase 3 的預期完成狀態

重新執行 Demo：

```
python src/main.py
```

預期輸出：

```
BEGIN inventory packer demo
added 7 items, total weight 31
rejected: False False False
heaviest first:
  anvil  9
  fan    6
  globe  5
  dish   4
  book   3
  cup    3
  egg    1
capacity 10, lower bound on boxes: 4
packed into 4 boxes:
  box 1: ['anvil', 'egg'] (weight 10)
  box 2: ['fan', 'dish'] (weight 10)
  box 3: ['globe', 'book'] (weight 8)
  box 4: ['cup'] (weight 3)
END inventory packer demo
```

## **Step 29：分析目前的時間複雜度**

假設：

- n = Number of Items
    
- b = Number of Boxes
    

排序：

\[ O(n\log n) \]

每個 Item 最多需要搜尋 b 個 Boxes：

\[ O(n b) \]

整體時間複雜度：

\[ O(n\log n+nb) \]

最差情況每個物品都需要一個 Box，因此 b = n：

\[ O(n^2) \]

空間複雜度為 O(n)，包含排序後的物品、箱子與剩餘容量資訊。

你應該已經能預測：這個版本可以通過小型測試，但當資料量達到 200,000 Items 時，就可能嚴重超時。

# **Part 6. Phase 4 — Optimization（效能最佳化）**

**目標時間：第 30–45 分鐘**

這是整場面試最能展現 Algorithm、Data Structure 與 AI Collaboration 能力的階段。

因為前面只是把問題做對，現在需要把問題做快。

## **Step 30：閱讀 Timed Tests**

打開 `src/test_solver.py`，找到：

```
class TestSolverSpeed(unittest.TestCase):
```

公開版本提供四個效能測試，要求如下：

GitHub

|Test|Items|Capacity|最大箱數|時間限制|
|---|---|---|---|---|
|Medium|2,000|100|618|1 秒|
|Large|40,000|100|12,211|1 秒|
|Huge|200,000|100|60,999|1 秒|
|Wide|20,000|100,000|7,044|1 秒|

這四個測試除了檢查執行時間，也會檢查：

- 所有物品是否都被放入。
    
- 是否存在重複物品。
    
- 每個箱子是否超過 Capacity。
    
- 箱數是否符合要求。
    

**不能為了加快速度而犧牲正確性。**

## **Step 31：逐步啟用 Performance Tests**

這個 Repository 提供一個非常方便的工具 `tools/run.py`。

在目前的 Workspace 資料夾，執行：

```
python ..\..\tools\run.py 03 --list
```

可以看到目前哪些 Timed Tests 已經啟用。

接著執行：

```
python ..\..\tools\run.py 03 timed
```

這會啟用下一個尚未啟用的 Timed Test，再執行 Solver Tests。每執行一次，只會啟用一個新的 Timed Test，而不是一次全部啟用。

GitHub

順序為：

```
第 1 次 → Medium (2,000)
第 2 次 → Large (40,000)
第 3 次 → Huge (200,000)
第 4 次 → Wide (20,000)
```

原本的 FFD Baseline 很可能可以通過 Medium，但無法在時間限制內完成 Large 或 Huge。

如果 Large 已經明顯超時，就可以停止測試並開始最佳化，不需要讓平方級演算法繼續跑完 Huge Test。

## **Step 32：讓 Codex 分析 Performance Bottleneck**

先切換回 ASK MODE。

```
ask mode
```

**Prompt 08 — Analyze performance bottlenecks**

```
The First Fit Decreasing implementation
passes the correctness tests.

However, its performance is insufficient
for the larger timed tests.

Analyze the current solver.py implementation.

Please identify:
1. The dominant performance bottleneck.
2. The time complexity in terms of items and boxes.
3. Whether sorting is the main bottleneck.
4. Which operation needs a better data structure.

Compare possible optimizations using:
- Heap
- Remaining-capacity buckets
- Binary search
- Segment tree

Do not modify any files.
```

你需要確認 Codex 的回答是否指出真正的瓶頸。

我們真正的問題並不是：

```
items = self.inventory.items_by_weight()
```

而是：

```
for item in items:    for i in range(len(boxes)):
```

也就是每個物品都要線性搜尋已有的箱子。

**物品增加時的搜尋成本**

以 O(n²) 與 O(n log₂n) 的成長量級比較；並非實測指令數。

|   |   |   |
|---|---|---|
|Items|n²|n log₂ n|
|2,000|4,000,000|21,932|
|40,000|1,600,000,000|611,508|
|200,000|40,000,000,000|3,521,928|

## **Step 33：比較可以使用的資料結構**

真正需要解決的是：

> 給定一個物品的重量 w，快速找到第一個剩餘容量大於等於 w 的箱子。

|Data Structure|查找方式|Search Complexity|問題|
|---|---|---|---|
|List|從頭掃描|O(b)|太慢|
|Max Heap|找剩餘容量最大的箱子|O(1) 查看，O(log b) 更新|不等同 First Fit|
|Min Heap|找剩餘容量最小的箱子|O(1) 查看|不一定能有效找到大於等於 w 的最小值|
|Sorted List + Binary Search|尋找最小且足夠的剩餘容量|O(log b)|Python List 插入與刪除可能是 O(b)|
|Capacity Buckets|依剩餘容量分類|直接搜尋為 O(C)|Capacity 很大時不利|
|Segment Tree|快速找到第一個符合條件的箱子|O(log b)，或預分配版本 O(log n)|實作較複雜|

其中 C 是 Capacity。

這裡特別容易出現 AI 產生錯誤答案的情況。

例如，Codex 可能建議：

```
heapq.heappop(heap)
```

並宣稱 Heap 可以直接將 First Fit 改善到 O(n log n)。

但如果 Heap 選擇的是剩餘容量最大的箱子，就已經變成另一種 Greedy Policy，而不是 First Fit Decreasing。箱數可能因此改變。

**改善資料結構不一定等於保留原本演算法的行為。**

這是你在面試中需要注意的地方。

# **Part 7. 使用 Segment Tree 完成 O(n log n) Solver**

## **Step 34：理解 Segment Tree 為什麼適合這題**

假設目前已經有八個箱子，剩餘容量如下：

```
remaining = [2, 1, 6, 0, 8, 3, 5, 0]
```

現在有一個重量 5 的物品。

使用 List，需要從頭開始逐一檢查，直到找到 Box 3。

但是 Segment Tree 可以在每個 Node 儲存所屬區間的 Maximum Remaining Capacity。

搜尋路徑

整個區間都不符合

當需要放入重量 5 的物品時：

1. Root = 8，表示至少存在一個可以放入該物品的箱子。
    
2. 左子樹 Maximum = 6，因此左邊有可用的箱子。
    
3. 再往左搜尋，發現 Maximum = 2，不足以放入重量 5 的物品。
    
4. 改走右子樹，Maximum = 6。
    
5. 找到 Box 3，剩餘容量為 6。
    
6. 放入物品後，Box 3 的剩餘容量變成 1。
    
7. 更新從該 Leaf 到 Root 的 Maximum Values。
    

由於每次搜尋都優先檢查左子樹，因此可以找到**第一個符合條件的箱子**，保持 First Fit 的行為。

## **Step 35：互動式 Segment Tree 模擬**

拖曳 Item Weight，觀察不同重量的物品如何沿著 Segment Tree 搜尋。

**搜尋第一個可用箱子**

## **Weight =** **5**

1

5

10

找到 Box 3

搜尋路徑：8 → 6 → 6 → 6

剩餘容量更新

## **6** **→** **1**

此模擬使用固定的八個箱子，每次拖曳都是獨立搜尋，不會永久改變箱子狀態。

## **Step 36：向 Codex 提供完整的 Optimization Plan**

你應該先自行決定設計：

|Component|Design|
|---|---|
|Leaf Nodes|每個箱子的剩餘容量|
|Internal Nodes|所屬區間的最大剩餘容量|
|Search|優先搜尋符合要求的左子樹|
|Update|裝入物品後更新 Leaf 與 Ancestors|
|New Box|當 Root Maximum 不足時，新增箱子|
|Tree Size|依物品數量預先分配|
|Time Complexity|O(n log n)|
|Space Complexity|O(n)|

因為最多只會有 n 個箱子，所以可以預先配置一棵足夠容納 n 個 Leaf Nodes 的 Segment Tree。

不需要每次新增箱子時重新建立整棵 Tree。

接著輸入：

```
edit mode
```

**Prompt 09 — Implement Segment Tree optimization**

**完整 Codex Prompt**

複製 Prompt

```
Optimize Solver.pack() while preserving
First Fit Decreasing behavior.

My design is an iterative maximum segment tree:

- Each leaf represents a box's remaining capacity.
- Each internal node stores the maximum remaining
  capacity of its children.
- For each item, if the root maximum is insufficient,
  create a new box.
- Otherwise descend left first to find the first
  box that can fit the item.
- Update the leaf after insertion and propagate
  maximum values upward.
- Preallocate enough leaves for at most n boxes.
- Use an iterative implementation instead of recursion.
- Stop propagating upward when a parent's maximum
  is unchanged.

Preserve empty inventory and ValueError behavior.
Do not mutate Inventory.

Do not change the packing rules, tests, thresholds,
datasets, or public interfaces.

Use only the Python standard library.

Modify src/solver.py only.

Explain the invariants and complexity, and run the
currently enabled tests.
```

注意這個 Prompt 的一個重要特色：我們不只告訴 Codex 使用 Segment Tree，還提供了完整的 Data Structure Invariants。

這可以大幅降低 Agent 自行猜測需求，產生錯誤實作的可能性。

## **Step 37：最終的 Segment Tree Solution**

以下是我獨立撰寫的參考版本，沒有讀取 Repository 的 `solutions/` 答案。

```
from inventory import Inventoryclass Solver:    def __init__(self, inventory: Inventory):        self.inventory = inventory    def pack(self, capacity):        # Step 1: Sort items by descending weight.        items = self.inventory.items_by_weight()        if not items:            return []        # Since items are sorted, the first item        # has the maximum weight.        if items[0].weight > capacity:            raise ValueError("Item exceeds box capacity")        # Step 2: Initialize the segment tree.        n = len(items)        size = 1 << (n - 1).bit_length()        tree = [0] * (2 * size)        boxes = []        # Step 3: Pack each item.        for item in items:            w = item.weight            # Step 4: Create a new box if no            # existing box can accommodate the item.
```

## **Step 38：詳細解釋 Segment Tree Code**

### **38.1 為什麼 Tree Size 要使用 2 的次方？**

```
size = 1 << (n - 1).bit_length()
```

這行會取得大於等於 n 的最小 2 的次方。

|Items n|Tree Leaf Capacity|
|---|---|
|1|1|
|3|4|
|7|8|
|12|16|
|2,000|2,048|
|40,000|65,536|
|200,000|262,144|

這樣可以建立規則的 Complete Binary Tree。

Tree 使用 Array 儲存：

```
tree = [0] * (2 * size)
```

其 Index 關係為：

```
parent = node // 2left_child = node * 2right_child = node * 2 + 1
```

假設 size = 8：

```
tree[1]     : Root
tree[2:8]   : Other internal nodes
tree[8:16]  : Leaf nodes
```

第 i 個箱子對應的 Leaf：

```
node = size + i
```

### **38.2 為什麼可以直接檢查 Root？**

```
if tree[1] < w:
```

Root 代表所有已建立箱子的最大剩餘容量。

如果最大的剩餘容量都不能容納該物品，那麼其他箱子也一定不能容納。

因此不需要搜尋任何 Leaf，直接建立新的箱子即可。

尚未使用的 Leaf 初始化為 0。由於 Inventory 已經拒絕零重量和負重量的物品，因此這些 Leaf 不會被誤認為可用箱子。

### **38.3 為什麼總是優先搜尋左邊？**

```
if tree[left] >= w:    node = leftelse:    node = left + 1
```

因為 First Fit 要求找到 Index 最小的合法箱子。

如果左子樹存在可以容納物品的箱子，就不需要查看右子樹。

每次只選擇一個方向，所以搜尋複雜度為：

\[ O(\log n) \]

### **38.4 為什麼 Parent Maximum 沒改變，就可以停止更新？**

假設某個 Parent 的兩個子節點原本是：

```
left = 6right = 8
```

因此：

```
parent = 8
```

現在左邊箱子的剩餘容量從 6 變成 1：

```
left = 1right = 8
```

Parent 仍然是 8。

這代表 Parent 提供給更上層的 Maximum Value 沒有變化，因此其 Ancestors 也不需要更新。

```
if tree[node] == new_max:    break
```

這是一個實際有助於 Python 執行速度的 Early Termination Optimization。

### **38.5 最終 Complexity Analysis**

|Operation|Complexity|
|---|---|
|Sorting|O(n log n)|
|Initialize Tree|O(n)|
|Find First Available Box|O(log n)|
|Update Tree|O(log n)|
|Process All Items|O(n log n)|
|Total Time|**O(n log n)**|
|Total Space|**O(n)**|

# **Part 8. 執行效能測試並確認最佳化結果**

## **Step 39：重新執行已啟用的 Timed Tests**

在 Terminal 3：

```
python -m unittest discover -s src -p "test_solver.py" -v
```

如果之前的 Large Test 超時，現在應該可以看到明顯改善。

接著用以下指令逐一啟用剩餘測試：

```
python ..\..\tools\run.py 03 timed
```

直到全部四個 Timed Tests 被啟用。

確認狀態：

```
python ..\..\tools\run.py 03 --list
```

應該顯示四個測試均為 revealed。

最後執行：

```
python -m unittest discover -s src -v
```

## **Step 40：實際驗證參考演算法的效能**

我根據公開 Repository 中的資料產生程式與固定 Random Seeds，重新建立了 Small、Medium、Large、Huge 和 Wide 的測試資料，並實際執行上面的 Segment Tree Solver。

這不是純粹理論估計。

**Segment Tree Solver — 實測執行時間**

獨立 Python 執行環境，包含物品排序與 Packing，不包含資料生成和 Inventory 建構。

Medium · 2,000

0.0048 s

Large · 40,000

0.1149 s

Huge · 200,000

0.7869 s

Wide · 20,000

0.0738 s

0 秒1 秒測試限制

|Test|Items|箱數限制|實測箱數|結果|
|---|---|---|---|---|
|Small|12|6|6|PASS|
|Medium|2,000|618|618|PASS|
|Large|40,000|12,211|12,211|PASS|
|Huge|200,000|60,999|60,999|PASS|
|Wide|20,000|7,044|7,044|PASS|

我也驗證了每個物品只出現一次、沒有空箱，以及每個箱子都不超過 Capacity。資料產生方式與 Seeds 來自公開的 `gen_data.py` 和 `items.py`。

GitHub+1

**但需要注意：** 這是我在獨立環境執行重建測試資料得到的結果，不是直接在你的 Windows 筆電執行整套原始 unittest。你的 CPU、Python 版本及其他背景程式都可能影響結果，尤其 Huge Test 距離一秒限制已經比較近。

## **Step 41：如果你的筆電仍無法通過 Huge Test 怎麼辦？**

假設在你的電腦得到：

```
FAIL: test_huge_200000_items

AssertionError:
1.35 not less than 1.0
```

不要請 Codex 把 `expected_time` 從 1.0 改成 2.0。那不是最佳化，而是降低驗收標準。

應該繼續分析。

**Prompt 10 — Further performance tuning**

```
The segment tree implementation passes
all correctness and box-count requirements.

However, the huge dataset exceeds the
one-second runtime limit on my laptop.

Do not change the tests or time limits.

Analyze the performance of:
- Inventory sorting
- Segment tree searches
- Ancestor updates
- Python function-call overhead

Suggest lower-overhead alternatives,
especially for integer capacities of 100.

Compare a bucket-based implementation and
a bitset-based Best Fit Decreasing approach.

Explain their trade-offs before editing.
```

這道題的測試資料其實有一個重要特性：

|Dataset|Capacity|
|---|---|
|Medium|100|
|Large|100|
|Huge|100|
|Wide|100,000|

對 Capacity 只有 100 的情況，可以利用 Remaining Capacity Buckets，避免每次都進行 Segment Tree 搜尋。

例如：

```
buckets = {    2: [0, 3],    5: [1],    8: [2]}
```

意思是：

- Box 0、Box 3 剩餘容量為 2。
    
- Box 1 剩餘容量為 5。
    
- Box 2 剩餘容量為 8。
    

如果現在有重量 4 的物品，Best Fit Decreasing 會選擇剩餘容量為 5 的 Box 1。

### **進階替代方案：Capacity Buckets + Bitset**

可以使用 Python Integer 的 Binary Bitset 記錄哪些 Remaining Capacity 有可用箱子。

以下是另一個可替換 `pack()` 的參考版本：

```
def pack(self, capacity):    items = self.inventory.items_by_weight()    boxes = []    buckets = {}    # Bit r indicates whether there is a box    # with remaining capacity r.    mask = 0    for item in items:        w = item.weight        if w > capacity:            raise ValueError("Item exceeds box capacity")        # Remove capacities smaller than w.        eligible = mask >> w        if eligible:            # Find the smallest available capacity.            offset = (                (eligible & -eligible).bit_length() - 1            )            remaining = w + offset            group = buckets[remaining]            idx = group.pop()            if not group:                del buckets[remaining]
```

它使用的是 Best Fit Decreasing，而不是 First Fit Decreasing。

其核心概念是利用 Bit Operations 快速找到大於等於物品重量的最小可用容量。

我也在相同的重建資料上測試了這個方法，四個效能資料集都通過箱數要求。

Segment Tree FFD

Bitset BFD

0 s0.25 s0.5 s0.75 s1 sMediumLargeHugeWide

兩種參考實作的單次執行時間。小型測試容易受到環境波動影響，不能當成嚴謹的效能 Benchmark。

但是 Bitset 方法也有 Trade-off：

|方法|優點|缺點|
|---|---|---|
|Segment Tree|一般化、保留 FFD 行為、複雜度穩定|Python Tree Traversal 有額外成本|
|Capacity Buckets|Capacity 小時非常有效率|Capacity 很大時直接掃描可能很慢|
|Bitset + Buckets|Python Bit Operations 效率很好|成本會隨 Capacity 的位元數增加，並非一般情況下嚴格 O(1)|

Bitset 最差情況需要處理與 Capacity 成比例的位元數，因此不能宣稱整個演算法在任意 Capacity 下都是 O(n)。

**如果 Segment Tree 已經通過全部測試，我建議保留 Segment Tree，不需要為了展示更多演算法而引入額外複雜度。** 如果 Huge Test 仍超時，才考慮切換到 Bitset BFD，並重新執行全部測試。

# **Part 9. Final Verification、Code Review 與 Git**

**目標時間：第 45–50 分鐘**

這個階段不要再大幅修改演算法，而是確認交付品質。

## **Step 42：執行完整測試**

```
python -m unittest discover -s src -v
```

如果你按照前面的步驟啟用所有測試，最終應該有：

Inventory

# **12/12**

Correctness

# **9/9**

Performance

# **4/4**

**Expected Final Result**

# **25 / 25**

這是完整成功時應達到的測試數，不是你的電腦已經完成測試的紀錄。

預期 Terminal 最後顯示：

```
Ran 25 tests in ...s

OK
```

整套測試總時間可以超過一秒。因為一秒限制是分別針對每個 Timed Test 內的 `pack()` 呼叫，而不是整個 unittest Suite。

## **Step 43：使用 Codex 進行 Code Review**

再次切換回：

```
ask mode
```

接著輸入：

**Prompt 11 — Final independent code review**

```
Perform a final code review of the current
implementation in src/inventory.py and src/solver.py.

Do not edit any files.

Review the code for:

1. Functional correctness.
2. Algorithm invariants.
3. Boundary conditions and edge cases.
4. Time and space complexity.
5. Unexpected mutation of Inventory.
6. Duplicate or missing items.
7. Invalid or empty boxes.
8. Performance bottlenecks.
9. Unnecessary complexity.
10. Readability and maintainability.

Classify findings as:
- Critical
- Major
- Minor

For each issue, explain the evidence and
recommend a minimal fix.

Do not report speculative issues as confirmed bugs.
```

這一步的重點是訓練你建立 AI Code Review Workflow。

Codex 生成程式碼之後，不代表你應該直接接受它的所有修改。

如果 Codex 提出新的問題，要先自己確認是不是實際問題，再決定要不要修正。

## **Step 44：使用 Git 比較程式碼**

因為這個 Repository 的 `workspace/` 是 Git Ignored Folder，所以普通的 `git diff` 可能不會顯示你的 Workspace 修改。

可以使用 `git diff --no-index`，將原始題目和工作複本直接比較。

在 Terminal 3（目前位於 Workspace 題目根目錄）：

```
git diff --no-index "../../problems/03_inventory_packer/src/inventory.py" "src/inventory.py"
```

比較 Solver：

```
git diff --no-index "../../problems/03_inventory_packer/src/solver.py" "src/solver.py"
```

比較 Inventory Tests：

```
git diff --no-index "../../problems/03_inventory_packer/src/test_inventory.py" "src/test_inventory.py"
```

比較 Solver Tests：

```
git diff --no-index "../../problems/03_inventory_packer/src/test_solver.py" "src/test_solver.py"
```

注意 `git diff --no-index` 在發現差異時會回傳 Exit Code 1，這不代表執行失敗。

也可以使用 VS Code 的圖形化 Diff Tool：

```
code --diff "../../problems/03_inventory_packer/src/solver.py" "src/solver.py"
```

檢查完畢後，你應該只看到四個有預期修改的檔案：

|File|預期修改|
|---|---|
|`inventory.py`|兩個 Bug Fix|
|`solver.py`|FFD + Segment Tree Implementation|
|`test_inventory.py`|啟用四個 Tests、補上 Expected Values|
|`test_solver.py`|啟用四個 Correctness 和四個 Timed Tests|
|`items.py`|不應修改|
|`main.py`|不應修改|
|`data/`|不應修改|
|`tools/`|不應修改|

面試不一定要求 Git Commit 或 Pull Request。除非面試官明確要求，否則不需要 Push 到 GitHub。

## **Step 45：請 Codex 針對最終結果進行 Review**

**Prompt 12 — Summarize the final engineering result**

```
Review the final code changes against the
original problem requirements.

Confirm:
- Both Inventory bugs were fixed.
- All expected test values are correct.
- All correctness and timed tests are enabled.
- No performance threshold or dataset was modified.
- Solver.pack() preserves the required interface.
- The final algorithm's time complexity is
  O(n log n), if using the segment tree.

Summarize the implementation, test results,
algorithm invariants, and known limitations.

Use actual test evidence.
Do not claim a test passed unless it was executed.
Do not modify any files.
```

最後這句很重要：

```
Do not claim a test passed unless it was executed.
```

在 AI-assisted Engineering 中，你不能只依賴 Agent 說「已完成」或「所有測試應該通過」，而要確認實際 Evidence。

# **Part 10. 真實面試最後應該如何向面試官解釋？**

假設你已經完成上述工作，而且所有測試通過，你可以使用以下英文作為 Final Presentation。

## **10.1 一個約兩分鐘的 Senior Engineer 回答**

> I started by establishing a baseline through the demo and the existing unit tests.
> 
> During debugging, I identified two independent root causes in the Inventory class: zero-weight items were incorrectly accepted, and the sorting implementation reversed both the weight and the alphabetical tie-breaker.
> 
> I fixed these issues with minimal changes and verified the fixes using the previously disabled tests.
> 
> For the packing algorithm, I initially implemented First Fit Decreasing using a list of boxes and their remaining capacities. This established correctness, but its worst-case time complexity was quadratic.
> 
> The timed tests revealed that linear scanning of existing boxes was the primary scalability bottleneck.
> 
> I optimized this operation using an iterative maximum segment tree. Each leaf represents a box's remaining capacity, while each internal node stores the maximum remaining capacity within its subtree.
> 
> By searching the left subtree first whenever sufficient capacity exists, I preserve the First Fit policy while reducing the search and update operations to logarithmic time.
> 
> The final solution achieves O(n log n) time complexity and O(n) space complexity.
> 
> I used Codex to assist with implementation, debugging, and code review, but I independently selected the algorithm, verified the invariants, reviewed the changes, and executed the tests.

如果所有 25 個測試確實通過，可以加上：

> All 25 tests pass, including the 200,000-item performance test and the wide-capacity dataset.

## **10.2 面試官可能會追問的技術問題**

|Interview Question|應該回答的重點|
|---|---|
|Why not brute force?|Bin Packing 是 NP-hard，題目接受近似解|
|Why sort first?|先放大物品，提高後續空間利用率|
|Why use a segment tree?|快速找到第一個有足夠容量的箱子|
|Why not a max heap?|Max Heap 選最大剩餘空間，不保留 First Fit|
|Why does left-first search work?|左子樹代表較早建立的箱子|
|Why is unused capacity initialized to zero?|因為合法物品重量必須大於零|
|Why stop updating ancestors early?|Parent Maximum 不變，上層資訊也不變|
|Is your solution always optimal?|否，FFD 是近似演算法|
|What's your time complexity?|O(n log n)|
|What's your memory complexity?|O(n)|
|How did you verify the AI-generated code?|Code Review、Unit Tests、Invariants、Performance Tests|
|What would you improve in production?|更完整的輸入契約、測試、Benchmark、記憶體和效能監控|

最後一個問題值得準備，因為 Senior Engineer 面試通常不只在乎測試通過，也在乎你是否知道系統還有哪些限制。

# **Part 11. 如何讓 Codex 自動評估你的面試表現？**

Repository 根目錄有：

```
RUBRIC.md
```

當 50 分鐘結束後，請停止修改程式。

在 Terminal 3 執行：

```
type ..\..\RUBRIC.md
```

找到檔案下半部的評分 Prompt，複製到**原本與你協作的同一個 Codex Session**。

不要另外開一個新的 Codex Session 評分，因為新的 Session 不一定知道你在前 50 分鐘如何分析、決策和使用 AI。

Repository 的評估主要包含六個維度，每項最高四分。

GitHub

**AI Coding Interview 自我評分表**

Total Score

# **6** **/ 24**

Average

# **1.0** **/ 4**

Code Comprehension

能否理解現有架構

1234

Debugging

能否定位 Root Cause

1234

Implementation

能否實作正確功能

1234

Optimization

能否改善演算法複雜度

1234

AI Usage

能否有效使用並驗證 AI

1234

Communication

能否說明自己的技術決策

1234

複製評分結果可以在 Codex 評分後填入六項結果。這是練習用評分，不是 Google、Meta 或 DoorDash 的正式錄取標準。

# **Part 12. 好的 Codex 使用方式 vs 不好的使用方式**

這個部分是你準備 2026 AI Coding Interview 時特別應該訓練的。

|階段|不好的 Prompt|好的 Prompt|
|---|---|---|
|Understanding|Read everything and solve it.|Explain the existing interfaces and data flow without editing.|
|Debugging|Fix all bugs.|Explain why this specific zero-weight test fails.|
|Implementation|Implement the best solution.|Implement FFD using these two data structures and constraints.|
|Optimization|Make it faster.|Identify the O(n²) bottleneck and compare alternative data structures.|
|Testing|Make all tests pass.|Run the existing tests without modifying assertions.|
|Code Review|Is the code good?|Review correctness, invariants, edge cases and complexity.|
|Final Report|Are we done?|Summarize actual test evidence and known limitations.|

## **12.1 AI Coding Agent 的標準工作循環**

你負責需求、技術決策與最終驗證，Codex 負責加速分析與實作。

這套流程其實和你未來在科技公司使用 AI Agent 開發 Production Software 非常相似，只是正式面試把時間壓縮成 50–60 分鐘。

# **Part 13. 完整 50 分鐘 Interview Checklist**

你可以將下面的 Checklist 當成未來練習其他九道題目的通用 Template。

**Interview Progress**

## **0** **/ 25**

Comprehension

00–08 min

0/5

閱讀 README 與 Requirements

請 Codex 說明 Codebase

執行 Demo

執行 Baseline Tests

說明目前已知問題

Debugging

08–18 min

0/5

自己推導 Expected Values

啟用相關 Unit Tests

重現 Bug

分析 Root Causes

執行 Minimal Fix 並驗證

Implementation

18–30 min

0/5

比較可能的演算法

提出自己的 Implementation Plan

使用 Codex 實作 Baseline

Review 產生的程式碼

通過所有 Correctness Tests

Optimization

30–45 min

0/5

逐一啟用 Timed Tests

定位 Performance Bottleneck

選擇適當的 Data Structure

實作並驗證最佳化演算法

通過全部 Performance Tests

Final Review

45–50 min

0/5

執行完整 Test Suite

使用 Git Diff 檢查修改

確認 Complexity Analysis

向面試官說明成果

停止修改並取得評分

重置 Checklist

# **Part 14. 完整 Windows CMD Command Cheat Sheet**

以下是整個流程使用的指令整理，之後練習其他題目時也可以使用。

|操作|Windows CMD|
|---|---|
|進入 Repository|`cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice"`|
|開始 50 分鐘 Session|`python tools/session.py start 03 --minutes 50`|
|進入工作複本（從根目錄）|`cd workspace\03_inventory_packer`|
|啟動 Codex|`codex`|
|啟動 VS Code|`code .`|
|執行 Demo|`python src/main.py`|
|執行全部測試|`python -m unittest discover -s src -v`|
|只測試 Inventory|`python -m unittest discover -s src -p "test_inventory.py" -v`|
|只測試 Solver|`python -m unittest discover -s src -p "test_solver.py" -v`|
|查看 Timed Tests|`python ..\..\tools\run.py 03 --list`|
|啟用下一個 Timed Test|`python ..\..\tools\run.py 03 timed`|
|查看剩餘時間|`python ..\..\tools\session.py status`|
|查看評分標準|`type ..\..\RUBRIC.md`|

如果想重新練習這道題，先結束原本的 Session、關閉該 Workspace 的 Codex，並備份想保留的程式碼和 Session Log。

回到 Repository 根目錄：

```
cd /d "D:\others\[ AI coding ]\ai-coding-interview-practice"

python tools/session.py reset 03
```

這個指令會在確認後刪除工作複本，所以要先保留自己需要的資料。

再開始新的 Session：

```
python tools/session.py start 03 --minutes 50
```

# **Part 15. 建議你如何重複練習 AI Coding Interview**

我不建議第一次就要求自己 50 分鐘內完成，也不建議每次都讓 Codex 自動完成整道題目。

可以將練習分成四個不同等級。

|Level|練習方式|目標時間|訓練能力|
|---|---|---|---|
|Level 1|按照這篇教學操作 Codex|不限時|熟悉完整 Workflow|
|Level 2|不看教學，使用 Codex ASK + EDIT Mode|75 分鐘|自己主導 AI|
|Level 3|只允許 ASK MODE，所有 Code 自己輸入|50 分鐘|模擬受限 AI 面試|
|Level 4|使用 INTERVIEWER_PROMPT.md 練習未看過的題目|50 分鐘|完整模擬面試|

對應不同公司的準備方向：

|公司面試類型|建議練習模式|
|---|---|
|Meta|ASK MODE、自己輸入程式、多階段解題|
|Google Code Comprehension|強化閱讀既有 Code、Debugging 與 Complexity|
|DoorDash|EDIT MODE、Agentic Coding、Testing、Code Review|
|Canva|自己選擇工具、有效管理 AI Agent|
|傳統 Google / Apple / NVIDIA Coding|完全不使用 AI，獨立解題|

實際面試仍以 Recruiter 指定的工具與權限為準。

## **最後總結**

這一題你不只學到如何使用 Codex 完成一道 Bin Packing Problem，而是同時練習了：

**Code Comprehension**

理解陌生 Repository

**Debugging**

透過測試定位 Root Cause

**Algorithm Design**

Greedy / FFD / BFD

**Data Structures**

Segment Tree / Buckets / Bitset

**AI Collaboration**

Prompt、ASK、EDIT Mode

**Optimization**

O(n²) → O(n log n)

**Testing**

Correctness / Performance

**Code Review**

Git Diff / Verification

以你原本正在準備 Blind 75、NeetCode 150，以及 Senior Software Engineer、AI Engineer、Computer Vision Engineer 面試的方向來說，這個 Repository 很適合補足傳統 LeetCode 沒有涵蓋的工程實作能力。

我建議你將這次 `03_inventory_packer` 視為建立 AI-assisted Coding Workflow 的第一個完整練習。之後用同樣的方法練習 Task Scheduler（Graph / Topological Sort）、Route Planner（Graph / Pathfinding）、Log Analyzer 等其他題目。

**最終目標不是記住這十二個 Prompt，而是培養一種能力：當面試官交給你任何陌生的 Codebase，你都能在有限時間內，有系統地利用 AI 工具理解、實作、最佳化、驗證並交付可靠的程式碼。**