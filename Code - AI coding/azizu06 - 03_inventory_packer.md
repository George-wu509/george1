
|                                             |     |
| ------------------------------------------- | --- |
| [[#### 03_inventory_packer code structure]] |     |
| [[#### AI coding流程何時手動何時Codex]]             |     |
| [[#### 現代 AI 開發環境的操作細節(gemini)]]            |     |
| [[#### 現代 AI 開發環境的操作細節(chatgpt)]]           |     |
| [[#### 03_inventory_packer用Codex求解]]        |     |
| [[#### readme.md等也都算是hardness的一部分?]]        |     |
| [[#### 甚麼叫做建立完整的 Code RAG System]]          |     |
| [[#### AI Code Review：讓另一個 Agent 檢查實作?]]    |     |
| [[#### 四個 AI Coding 成熟度等級]]                 |     |
|                                             |     |
|                                             |     |
#### 03_inventory_packer code structure
```
所以假設我現在就是AI coding interview的受試者, 而AI coding interview的題目就是ai-coding-interview-practice github(https://github.com/azizu06/ai-coding-interview-practice)的03_inventory_packer題目. 請幫我詳細分析這個repo裡面/problems/03_inventory_packer/, /solutions/03_inventory_packer/, tools/, 以及root foolder所有檔案是甚麼? 作用是甚麼對我們解solution有甚麼功用
```
在 `azizu06/ai-coding-interview-practice`（`03_inventory_packer` 屬於 Easy 難度題目之一）的模擬情境中，你是 **50** **分鐘** **AI** **輔助程式面試的受試者**，核心挑戰不只是寫出能跑的程式，還要**在有限時間內主導** **AI** **助手**，完成除錯（2 個預設 Bug）、實作 `solver` stub，並通過對暴力解不友善的計時效能測試（例如搜尋片段中提到的 `TestSolverSpeed` / `test_medium_2000_items`）。

以下依 `AGENTS.md` 與 `INTERVIEWER_PROMPT.md` 等搜尋確認的 repo 規範，說明各目錄與檔案的定位與對解題的功用（個別子資料夾內的確切檔名未在搜尋結果中逐一列出，以下按 repo 公布的結構說明）：

### 1. Root Folder 檔案與作用

|**檔案 / 目錄**|**角色與內容**|**對解 `03_inventory_packer` 的功用**|
|---|---|---|
|`**README.md**`|Repo 總覽、使用方式與題目清單／流程說明。|快速確認環境啟動方式（如 `python tools/run.py 03`）與整體練習規則。|
|`**AGENTS.md**`|給 AI Agent 的行為準則與目錄規範，明確列出題目結構、禁區與防劇透規則。|決定 AI 助手在你旁邊該怎麼配合你（例如不直接代寫整題、嚴禁讀取 `solutions/`），幫你維持「真實面試感」。|
|`**INTERVIEWER_PROMPT.md**`|將 AI 切換為「面試官模式」的提示詞（包含 50 分鐘計時、每 10 分鐘階段提醒、6 項評分維度與結尾講評）。|如果你想練**嚴格受控的模擬面試**（而不是自由發問），可將其貼給 AI 扮演考官，逼自己先講思路再動手。|
|`**RUBRIC.md**`|六個評分維度與結束後的評分標準（在 `INTERVIEWER_PROMPT.md` 中對應為 code comprehension、debugging、implementation、optimization、AI usage、communication，每項 1–4 分）。|明確告訴你面試官看重什麼：不只是 AC，還包括先看懂程式再改、用測試抓 Bug、說出時間/空間複雜度與優化階梯、主導 AI 並抓出 AI 錯誤。|
|`**workspace/**` _(git_ _ignored)_|每次 session 工作的草稿複本目錄（如 `workspace/03_inventory_packer`）。|讓你安全地改扣、跑測試與實驗，避免直接污染原始題目檔。|
|`**LICENSE**`|儲存庫開源授權條款。|確認程式碼使用與重用規範（與解題邏輯無關）。|

### 2. `tools/` 目錄檔案與作用

搜尋結果確認 `tools/` 包含三個核心腳本：

- `**tools/session.py**`：管理 **50** **分鐘計時器**與 **session** **log**，並負責將題目複製到工作區（`workspace/`）。
    
    - **解題功用**：掌握作答節奏與時間分配，並留下操作軌跡供覆盤檢討。
        
    
- `**tools/run.py**`：執行主程式、domain tests、solver tests 與 timed tests（例如 `python tools/run.py 03` 或 `python tools/run.py 03 timed 03_inventory_packer`）。
    
    - **解題功用**：這是你驗證進度最重要的指令工具——先跑基礎與 domain/solver 測試定位問題，修好邏輯與演算法後再跑 `timed` 測試確認效能是否達標（避免在 2,000 筆等規模測資上超時）。
        
    
- `**tools/verify.py**`：儲存庫維護腳本（非 session 作戰工具；`AGENTS.md` 指出它會涉及複製參考解答等維護行為）。
    
    - **解題功用**：**面試練習期間不要執行**，避免破壞練習真實性或提前接觸參考解答。
        
    

### 3. `/problems/03_inventory_packer/` 目錄與作用

根據 repo 公布的 `problems/NN_slug/` 結構，`/problems/03_inventory_packer/` 是你作答時**真正要讀與解的題目區**：

- `**problems/03_inventory_packer/README.md**`：`03_inventory_packer` 的題目敘述與六項任務（six tasks）。
    
    - **解題功用**：第一時間必讀。釐清庫存打包（inventory packer）的輸入規格、限制條件、邊界情況與六個子任務的交付要求。
        
    
- `**problems/03_inventory_packer/src/**`：包含領域類別（domain class）、`solver` 函式/類別 stub，以及測試檔（含一般測試與計時效能測試）。
    
    - **解題功用**：
        
        1. **修掉 2 個預設 Bug**：先讀懂 domain class 與既有測試，用測試輸出縮小 Bug 範圍，向 AI 說明你的推論後再修改。
            
        2. **實作 Solver**：把 stub 補齊，並針對大資料量／計時測試（如 `TestSolverSpeed`）將時間複雜度從暴力解優化到合理水準。
            
        
    
- `**problems/03_inventory_packer/data/**`：測試會載入的 fixture 資料檔。
    
    - **解題功用**：提供固定的測試輸入樣本，幫助你在本地穩定重現問題與驗證邏輯。
        
    

### 4. `/solutions/03_inventory_packer/` 目錄與作用

- **內容**：存放 `03_inventory_packer` 的參考解答（reference solvers）與答案鍵／預期輸出（如 `expected.json` 等）。
    
- **面試與解題功用**：
    
    - **作答階段（禁區）**：依 `AGENTS.md` 規範，練習過程中**不要開啟、****搜尋、****摘要或讓** **AI** **偷看** `solutions/` 與任何 `expected.json`，否則會失去訓練「自己分析複雜度、設計演算法與除錯」的意義。
        
    - **結束後的復盤階段**：50 分鐘結束、完成自評或考官講評後，再打開對照自己的實作與複雜度取捨，找出盲點。
        
    

### 實戰解題建議節奏（50 分鐘內）

1. **先讀題與看架構**：讀 `problems/03_inventory_packer/README.md` 與 `src/` 結構，先用口頭或簡短筆記說出你對資料流與複雜度的理解。
    
2. **先抓 Bug、再寫 Solver**：跑測試定位 domain class 的 2 個預設 Bug 並修正；接著規劃 `solver` 的資料結構與演算法（先求正確性與邊界，再看 `timed` 測試瓶頸做優化）。
    
3. **主導 AI 助手**：讓 AI 幫你解釋函式、列出可行策略或檢查複雜度盲點，但**不要直接叫** **AI** **整題代寫**；若採用 AI 產生的片段，自己能用一兩句話講清楚它為什麼對。




#### AI coding流程何時手動何時Codex
```
所以tools/session.py跟tools/run.py的差別是甚麼? 是不是session.py會將題目複製到workspace並不會執行主程式, 而run.py主要就是執行主程式. 所以解題流程裡應該先閱讀這個03題目的readme, 然後要開始解題時先執行python tools/run.py 03把這個03複製到workspace, 並create session並計時50min(請解釋session是甚麼). 下一步驟python tools/run.py 03就會開始主程式. run.py就等於在這個src folder執行main.py, 接著執行python -m unittest discover -s src -v做unit test, src/test_solver.py做optimization? 那在interview間當我執行python tools/run.py 03之後我才開始在codex裡面下prompt去進行code的修改及debug跟optimization, 然後當修改得差不多時可以我執行python -m unittest去檢查unit test, 然後當優化的差不多時可以我執行python src/test_solver.py去檢查optimization結果? 所以我的問題就類似在執行這個03這個project有哪些指令是需要我自己啟動(session.py, run.py, unittest...), 然後甚麼時候我用codex去修改code, 我想了解這流程. 以及那AGENTS.md是怎麼貢獻到這流程, 是每次codex執行會讀取AGENTS.md按照這規則去做事?
```
你的整體直覺方向很接近，但有幾個**執行細節與指令角色**需要校準，避免在實戰或練習時把工具職責搞混。以下逐點拆解：

### 1. `tools/session.py` vs `tools/run.py` 的差別，以及 `session` 是什麼？

- `**session**` **是什麼？** 在這個練習框架中，`session` 代表**一次完整的** **50** **分鐘模擬面試作答回合**。它不只是一個倒數計時器，通常還負責：
    1. 把目標題目（例如 `03_inventory_packer`）從 `problems/` 複製一份乾淨的副本到 `workspace/`，讓你直接在 `workspace/` 裡改扣、不弄髒原始題目。
    2. 記錄這次練習的開始時間、剩餘／經過時間（50 分鐘時限），以及作答過程的 **session** **log**（方便結束後覆盤自己花多少時間看題、除錯、優化與問 AI）。
    
- `**tools/session.py**` **與** `**tools/run.py**` **的分工差異：**
    - `**tools/session.py**`：偏向「場地與計時管理」——建立 session、初始化 `workspace/` 中的題目副本、管理 50 分鐘計時與紀錄 log。
    - `**tools/run.py**`：偏向「跑程式與跑測試的入口」——依你傳入的參數（例如題號 `03`、測試模式或 `workspace` 目標）去執行對應的程式或測試套件。
    - **澄清你的假設**：`python tools/run.py 03` **不一定**會自動幫你建好 `session` 並啟動 50 分鐘計時（這通常是 `session.py` 的工作）；反過來，若你是在 `workspace/` 裡開發，跑測試或主程式時通常也會指定或對應到 `workspace` 下的題目目錄，而不是單純等同於「在 `src/` 下直接跑 `main.py`」。

> **實務建議**：先看一次 `python tools/session.py --help` 與 `python tools/run.py --help`（或直接看兩個腳本前幾十行），就能 100% 確認它們各自支援的子指令與參數，不靠猜測。

### 2. 哪些指令通常由你自己啟動？

在本地開發與測試時，常見由你親自下達的指令主要有四類：

1. **Session / 環境準備（**`**session.py**`**）**：建立 50 分鐘作答 session，將 `problems/03_inventory_packer` 複製到 `workspace/03_inventory_packer`。
    
2. **主程式與整合／計時執行（**`**run.py**`**）**：透過 `python tools/run.py ...` 啟動題目主流程或專案內建的測試／計時模式（例如 `timed` 效能測試）。
    
3. **單元測試（**`**unittest**`**）**：例如在對應題目目錄下執行 `python -m unittest discover -s src -v`，用來快速驗證 domain 邏輯與一般功能測試（修 Bug 與補齊 `solver` 基礎功能時最常用）。
    
4. **效能／優化測試（**`**test_solver.py**` **或** `**run.py**` **的 timed 模式）**：當基礎測試通過後，針對較大規模測資（如幾千筆 items）跑效能測試，確認執行時間與複雜度是否達標，避免暴力解超時。

### 3. 什麼時候用 Codex 改扣？建議的互動節奏

不要一上來就對 Codex 說「幫我把 `03_inventory_packer` 寫完並優化」，這會讓你失去評分中最看重的 **code** **comprehension、****debugging、****optimization** **與主導權**。建議照以下節奏搭配你自己的測試指令：

1. **讀題與看結構（先不急著讓 Codex 改檔）**
    
    - 先讀 `problems/03_inventory_packer/README.md` 與 `src/` 裡的檔案。
    - 可以請 Codex 幫你**解釋某個類別或函式的資料流**，但你自己先講出理解與推測。
    
2. **先修 Bug，再用** `**unittest**` **驗證**
    
    - 先跑測試看到失敗輸出，自己找出可能是哪兩個預設 Bug 的原因。
    - 在 Codex 下明確指令（例如只針對特定檔案／函式修改、先講修改計畫），改完後自己跑 `python -m unittest ...` 驗證。
    
3. **實作** `**solver**` **核心邏輯，再用** `**unittest**` **測邊界**
    
    - 自己先定好演算法與資料結構（以及邊界條件，如空輸入、容量不足、重複項目等），讓 Codex 協助實作或重構。
    - 用 `unittest` 確認正確性。
    
4. **看效能瓶頸做優化，再用效能測試驗證**
    
    - 跑效能測試觀察哪裡慢（例如時間複雜度過高、重複掃描、不必要的排序或物件建立）。
    - 自己提出優化方向，請 Codex 協助改寫，再跑效能測試對比前後耗時。

### 4. `AGENTS.md` 是怎麼貢獻到這個流程的？

- **Codex 會自動讀取嗎？** **會。** OpenAI Codex 在啟動與執行任務時，會自動尋找並讀取工作目錄／專案根目錄下的 `AGENTS.md`（以及子目錄中更貼近目前檔案的 `AGENTS.md`），把它當作專案層級的行為規範來遵循。
    
- **它在解題流程中的具體貢獻：**
    
    - **守住防劇透與禁區**：例如規範 AI 助手不要直接替考生整題代寫、不要去偷看 `solutions/` 或預期答案檔，避免練習變成「叫 AI 抄答案」。
        
    - **對齊工作方式與邊界**：引導 AI 配合你的解題節奏（先分析再改、保持改動聚焦、尊重 `workspace/` 與測試規則）。
        
    - **提醒**：`AGENTS.md` 是**行為引導規則**，不是硬性的作業系統沙盒鎖——在本地練習時，你自己也要有紀律不去翻 `solutions/`、不把整題丟給 Codex 一鍵代寫，這樣 50 分鐘的訓練效果才會真實。



#### 現代 AI 開發環境的操作細節(gemini)
```
所以在"建議照以下節奏搭配你自己的測試指令"中, 第二步先修 Bug，再用 unittest 驗證. 所以可以在還沒寫出solver.py的pack()就可以用unittest 驗證? 是因為unit test沒有涵蓋到pack(), 或者已知bugs是出在inventory.py中? 可以後續當solver.py補完之後是否應加入相關的unit test不然就沒有測到這部分functions. 

那CLAUDE.md跟AGENTS.md的作用差別在哪裡? 那如果我是用Codex那claude.md是否就無效? 那有類似功能的md file是對應codex的?

另外在做AI coding時常聽到有skills, harness, MCP, RAG, AI code review這些是甚麼? 請解釋如果用在我目前解題為例是有相關嗎或建議使用這些或沒有相關? 

在這次03處理的流程是否比較像傳統 AI Coding使用方式: Developer → Prompt → AI 產生 Code → Developer 自行檢查. 那跟最新的2026 AI coding系統化工程流程差別在哪裡要多哪些步驟譬如:
Requirements / GitHub Issue / Acceptance Criteria,
Context Engineering / Repo Instructions / Skills,
Codex Agent,
Claude Agent,
Copilot Agent,
Implementation / Unit Tests / Integration Tests,
AI Review + Human Review + Security Checks,
CI/CD → Staging → Approval → Production → Monitoring,

我是否可以用AI agent幫忙去解題. 如果這題目不限制可不可以用AI agent而是日常工作, 如果我要用AI agent去處理應該怎麼做流程是甚麼?
```
你問到了現代 AI 開發環境非常核心的操作細節！從面試流程的微觀層次（如何測 Bug 與 Solver），到現代 AI 開發架構的宏觀層次（MCP、RAG、Agent 怎麼用），我們一層一層來拆解。

### 1. 關於 Bug 修正與單元測試順序

**問：可以在還沒寫出** `**solver.py**` **的** `**pack()**` **之前，就先用** `**unittest**` **驗證 Bug 嗎？**

**可以，而且這是正規的解題策略。** 這類系統設計型的 Coding 面試題，架構通常會拆分成 **Domain** **Models**（例如 `inventory.py` 裡的 Item、Bin 類別）與 **Business** **Logic** **/** **Solver**（例如 `solver.py` 裡的 `pack()`）。

- **預設 Bug 在哪裡？** 題目設定的 2 個預設 Bug，通常是藏在 Domain Models（`inventory.py`）的基礎操作裡（例如：計算總重量邏輯寫錯、或是放入物品時的邊界條件沒處理好）。
    
- **為什麼能先測？** 良好的測試檔案也會解耦。通常會有 `test_inventory.py` 專門測 Domain Models，以及 `test_solver.py` 專門測 `pack()` 邏輯。
    
- **流程建議：**
    1. 你先針對 Domain Models 跑測試（例如只跑 `test_inventory.py`），把那兩個潛在的 Bug 抓出來修掉。
    2. 接著實作 `solver.py` 的 `pack()`。
    3. 實作完 `pack()` 後，再跑 `test_solver.py` 來驗證打包邏輯與優化效能。如果題目一開始沒附 `test_solver.py`，你當然應該自己（或請 AI）加上對應的單元測試，來確認你的邏輯覆蓋率。

### 2. `CLAUDE.md` 與 `AGENTS.md` 的差別與作用

**問：它們的差別在哪？如果用 Codex，**`**CLAUDE.md**` **還有效嗎？有對應 Codex 的檔案嗎？**

- `**AGENTS.md**`：這是一個泛用型、專案級別的「AI 行為準則」。只要有支援讀取專案文件的 AI 助手（無論是 Claude、Codex、Cursor 等），都能藉由這份文件了解專案的特殊規則（例如：不要看解答、目錄架構是什麼）。
    
- `**CLAUDE.md**`：這是專門寫給 Anthropic Claude（特別是 Claude 桌面版或 Claude Code 終端機工具）看的設定檔。如果你今天是用 Claude 來輔助，它會優先讀取並嚴格遵守裡面的系統提示與禁區設定。
    
- **Codex 有對應的嗎？**：Codex 早期作為 GitHub Copilot 的底層，通常依賴編輯器（如 VS Code）傳遞上下文。如果你是在 Cursor 這樣的現代編輯器中使用各種模型，它對應的專屬設定檔是 `**.cursorrules**`。如果你目前使用的是這個練習專案，專案作者準備 `AGENTS.md` 就是為了盡可能泛用，讓你在下 Prompt 時，可以叫 Codex 先去讀 `AGENTS.md` 裡的規則

### 3. 解釋現代 AI 開發名詞（Skills, Harness, MCP, RAG, AI Code Review）

你提到的這些概念，正是這兩年 AI 開發流程從「純聊天」進化到「系統化工程」的關鍵。針對你目前的「03_inventory_packer 解題」情境：

- **Skills (技能)**：
    - **概念**：讓 AI 具備執行特定任務的預定流程或工具箱。
    - **在解題中**：你不需要特別建立「Skill」，但你使用 `tools/run.py` 其實就像是你給 AI 的一個「檢驗技能」。
    
- **Harness (測試框架/線束)**：
    - **概念**：自動化執行大量測試、捕捉結果並整理報表的系統。
    - **在解題中**：這專案提供的 `tools/session.py` 和 `tools/run.py` 就是一套迷你的 Harness，用來控制你的計時環境與自動跑測試。
    
- **MCP (Model Context Protocol / 模型上下文協定)**：
    - **概念**：Anthropic 推出的一種開源標準，讓 AI 可以安全、標準化地連接本地檔案系統、資料庫或 API，不用再把資料複製貼上給 AI。
    - **在解題中**：無直接關聯。除非你的開發環境（如 Claude Desktop）有實作 MCP 讓你直接讀寫 `workspace/`，但一般面試練習不需要架到這麼複雜。
    
- **RAG (Retrieval-Augmented Generation / 檢索增強生成)**：
    - **概念**：AI 回答前，先去資料庫（或龐大的程式碼庫）把相關的文件找出來，加上 Prompt 一起餵給 AI。
    - **在解題中**：解題範圍很小，整個目錄 AI 都讀得完，不需要用到 RAG。但如果是在你公司龐大的 Moonlight 專案中，RAG 就很重要，能幫 AI 找到分散各處的內部 API 怎麼用。
    
- **AI Code Review**：
    - **概念**：把寫好的 PR 丟給 AI 檢查安全性與邏輯盲點。
    - **在解題中**：非常建議！當你寫完 `solver.py`，跑測試也過了，你可以請 AI 扮演 Senior Engineer 幫你 Review：「測試過了，但你覺得這個解法在時間複雜度或 Python 記憶體管理上，還有什麼潛在風險嗎？」

### 4. 日常工作 vs. 這次 03 解題的流程差異

你總結得很精準。這次的 **03** **題面試流程**，確實比較接近傳統的：「Developer → Prompt → AI 產生 Code → Developer 自行檢查」。因為這是**面試**，要考驗的是「你本人的判斷力與控制力」。

如果這**不是面試**，而是你的日常工作（例如要把這個庫存打包邏輯實作到你們公司的專案中），流程會更自動化、更依賴 Agent，差異如下：

|**步驟比較**|**傳統 AI 面試/解題流程 (目前 03 題)**|**2026 現代 AI Agent 日常工作流程**|
|---|---|---|
|**需求來源**|讀題 `README.md`。|從 Jira / GitHub Issue 自動載入 Acceptance Criteria。|
|**上下文**|人工選取檔案，或叫 AI 看一下目錄。|Agent 透過 MCP/RAG 自動讀取 `.cursorrules`、跨 Repo 依賴與架構圖。|
|**實作與除錯**|人工思考邏輯 → 下 Prompt → 人工跑測試驗證。|**Agent 自治迴圈**：Agent 自己想計畫 → 寫 Code → 自己觸發 Test Harness → 看到失敗自己修 → 直到綠燈才停。|
|**驗證與交付**|人工跑計時測試，人工決定是否優化完畢。|進入 CI/CD pipeline，AI 自動執行靜態分析、效能壓力測試與資安掃描，並產出 Review 報告供你核准。|

**如果這題完全交給 AI Agent 處理（日常工作模式），流程會是：**

1. **下達高階指令**：你在 Terminal 啟動 Agent（例如用 Claude Code 或類似 AutoGPT 工具），輸入：「請解決 `03_inventory_packer` 的 Issue。找出 domain class 的 2 個 bug 並修復，然後實作 `solver.py`，最後確保能通過所有的 timed test 且時間複雜度不能是 $O(N^2)$。」
    
2. **Agent 獨立作業**：
    - Agent 會自己讀 `README.md` 與 `AGENTS.md`。
    - Agent 會自己下指令跑單元測試，發現有兩個失敗。
    - Agent 自己分析錯誤訊息，打開 `inventory.py` 修改程式碼。
    - Agent 再次跑測試，確認綠燈。
    - Agent 繼續實作 `solver.py`，寫完後自己跑效能測試，發現太慢，自己重構為更佳的演算法。
    
3. **人類介入（Approval）**：Agent 告訴你：「已全數完成並通過測試，請審閱 diff」。你只需要審查它的思路與程式碼品質是否符合團隊標準即可，不需親自參與 Debug 迴圈。

在面試練習中，考官就是想看你「如何自己扮演上面步驟 2 裡的那個決策大腦」。





#### 現代 AI 開發環境的操作細節(chatgpt)
```
所以在解題流程先修 Bug，再用 unittest 驗證. 所以可以在還沒寫出solver.py的pack()就可以用unittest 驗證? 是因為unit test沒有涵蓋到pack(), 或者已知bugs是出在inventory.py中? 可以後續當solver.py補完之後是否應加入相關的unit test不然就沒有測到這部分functions. 

那CLAUDE.md跟AGENTS.md的作用差別在哪裡? 那如果我是用Codex那claude.md是否就無效? 那有類似功能的md file是對應codex的?

另外在做AI coding時常聽到有skills, harness, MCP, RAG, AI code review這些是甚麼? 請解釋如果用在我目前解題為例是有相關嗎或建議使用這些或沒有相關? 

在這次03處理的流程是否比較像傳統 AI Coding使用方式: Developer → Prompt → AI 產生 Code → Developer 自行檢查. 那跟最新的2026 AI coding系統化工程流程差別在哪裡要多哪些步驟譬如:
Requirements / GitHub Issue / Acceptance Criteria,
Context Engineering / Repo Instructions / Skills,
Codex Agent,
Claude Agent,
Copilot Agent,
Implementation / Unit Tests / Integration Tests,
AI Review + Human Review + Security Checks,
CI/CD → Staging → Approval → Production → Monitoring,

我是否可以用AI agent幫忙去解題. 如果這題目不限制可不可以用AI agent而是日常工作, 如果我要用AI agent去處理應該怎麼做流程是甚麼?
```
# **2026 AI Coding Agent 與系統化軟體工程開發流程**

你的理解方向是正確的。不過，這次的 `03_inventory_packer` 其實已經不只是傳統的 AI Coding，而是**由人類主導的 Agentic Coding（Human-led Agentic Coding）**，因為 Codex 可以直接閱讀 Repository、修改檔案、執行指令、分析測試結果，以及進行多步驟的除錯。

只是目前還沒有把整個流程系統化、自動化，也還沒有引入多 Agent 協作、持續性的 Context Management、CI/CD Quality Gates 等機制。

以下我會使用同一個 Inventory Packer 專案，從初學者的角度逐步深入到 Senior Software Engineer、AI Engineer 應該掌握的工程化流程。

# **Part 1. 為什麼 Solver 還沒完成，就可以使用 unittest？**

## **1.1 Unit Test 不需要等待整套程式完成**

你提出的兩個原因其實都與這題有關：

- 已知兩個 Bug 都在 `inventory.py` 中。
- `test_inventory.py` 不需要呼叫尚未完成的 `Solver.pack()`。

但不是整個 Repository 沒有測試 `pack()`。這個 Repository 從一開始就已經有 `test_solver.py`，只是因為 Solver 尚未實作，所以相關測試預期會失敗。這是非常標準的軟體工程開發方式。

## **1.2 這一題的程式與測試架構**

Inventory 可以獨立測試；Solver 使用 Inventory 提供的物品資料，因此 Solver 的測試也可能受到 Inventory Bug 影響。

`test_inventory.py` 主要測試：

|Function|測試項目|
|---|---|
|`add_item()`|合法重量、零重量、負重量、重複名稱|
|`__init__()`|是否正確處理無效輸入|
|`total_weight()`|總重量是否正確|
|`items_by_weight()`|排序是否正確|
|`heaviest()`|最大重量及同重量的排序規則|
|`__len__()`|物品數量|
這些 Function 全部都不需要 `pack()`。

而 `test_solver.py` 則負責測試：

|Function|測試項目|
|---|---|
|`Solver.pack()`|空 Inventory|
|`Solver.pack()`|物品是否全部裝入|
|`Solver.pack()`|是否有重複物品|
|`Solver.pack()`|箱子重量是否超過 Capacity|
|`Solver.pack()`|過重物品是否產生 ValueError|
|`Solver.pack()`|使用箱數是否符合要求|
|`Solver.pack()`|大量物品的執行速度|
原始 Repository 已經提供兩組測試檔案，並刻意停用部分測試，讓候選人逐步補齊測試情境。


## **1.3 可以指定 unittest 只測試某個 Module 嗎？**

可以，而且實際工程中非常常見。假設你目前位於題目根目錄。
**指令 A：只測試 Inventory**
```python
python -m unittest discover -s src -p "test_inventory.py" -v
```

即使 `solver.py` 的 `pack()` 完全沒有實作，也可以執行這個指令。
**指令 B：只測試 Solver**
```python
python -m unittest discover -s src -p "test_solver.py" -v
```
**指令 C：測試整個專案**
```python
python -m unittest discover -s src -v
```
**指令 D：只測試某一個 Test Function**
先進入 `src`：
```
cd src
```
例如：
```python
python -m unittest test_inventory.TestInventory.test_rejects_zero_weight -v
```

測試名稱及 Class Name 必須與你本地檔案一致，而且該 Test 必須已取消註解。這種方式在大型專案特別重要。假設公司 Repository 有 30,000 個測試，你不會每修改一行程式就立即執行所有測試。通常先執行受影響的 Unit Tests，完成後再執行更完整的 Test Suite。

## **1.4 這題其實已經使用了類似 TDD 的開發方式**

Test-Driven Development（TDD）是先定義測試與預期行為，再完成實作的方法。核心是 Red → Green → Refactor。使用你目前的 Inventory Packer 舉例：

|階段|Red|Green|Refactor|
|---|---|---|---|
|Bug 1|啟用零重量測試，確認失敗|將 `weight < 0` 改為 `weight <= 0`|檢查驗證邏輯是否清楚|
|Bug 2|啟用排序測試，確認失敗|修改 Sorting Key|保持程式簡潔|
|Solver|`pack()` 測試失敗|實作 FFD|移除重複邏輯|
|Optimization|效能測試超時|使用 Segment Tree|改善可讀性及降低執行成本|

嚴格來說，Bug Fix 部分也稱為 Regression-test-first Development，而效能測試則是 Performance-driven Optimization；它們與 TDD 的核心精神相同，但不必把所有測試先行的活動都稱為完整 TDD。


## **1.5 Solver 寫完之後，是否還需要新增 Unit Tests？**

**是，但應先確認已有測試涵蓋哪些行為，再補充不足的部分。**
這道題已經提供 Solver Tests，因此你不必從零建立所有測試。但是如果這是日常公司開發，我會額外增加以下測試：

|新增測試|目的|
|---|---|
|Single Item|只有一個物品|
|All Items Exact Capacity|每個物品都剛好等於容量|
|Empty Inventory|空資料處理|
|Repeat Pack|同一個 Solver 呼叫兩次是否正常|
|Inventory Immutability|Solver 是否意外修改原始 Inventory|
|Deterministic Output|相同輸入是否產生一致結果（若有此要求）|
|Randomized Packing|隨機產生大量不同的物品|
|Segment Tree vs Baseline|確認最佳化前後 FFD 結果一致|
|Invalid Capacity|確認零容量、負容量等輸入的契約|
|Wide Capacity|確保不只針對容量 100 進行特殊最佳化|

其中部分情境可能已有測試，應避免重複新增。Invalid Capacity 的具體行為也應先定義，不應直接假定原本規格。

特別推薦 **Differential Testing（差異測試）**。

假設你有兩個 Solver：

```
baseline = pack_ffd_baseline(items, capacity)optimized = pack_ffd_segment_tree(items, capacity)self.assertEqual(baseline, optimized)
```

只要兩者使用相同的 First Fit Decreasing Policy 和 Tie-breaker，就可以利用比較簡單、容易理解的 Baseline Implementation，驗證複雜的 Segment Tree Implementation。

如果你將演算法改為 Best Fit Decreasing，就不能要求兩者裝箱結果完全相同，而應改為驗證容量、物品完整性、箱數等要求。

這也是很好的 AI-generated Code Verification 方法。


# **Part 2. CLAUDE.md、AGENTS.md 的差別是什麼？**

這兩個檔案是目前 **Context Engineering（上下文工程）** 中非常基本且重要的一環。

它們的作用是讓 AI Coding Agent 在開始工作前，就知道這個 Repository 的架構、開發規範、測試方式、限制及團隊要求，而不需要 Developer 在每次開啟新的 AI Session 時重新輸入所有規則。

## **2.1 不同 AI Coding Agent 對應的設定檔**

截至 2026 年 12 月，主要工具的設定方式如下：

|設定檔|Codex|Claude Code|GitHub Copilot|
|---|---|---|---|
|`AGENTS.md`|原生支援|新版支援，受設定影響|支援的 Agent 場景可讀取|
|`CLAUDE.md`|預設不自動讀取|原生支援|部分 Agent／Review 場景支援|
|`AGENTS.override.md`|原生支援，優先於同目錄 AGENTS.md|非主要設定檔|依工具而定|
|`.github/copilot-instructions.md`|不會自動載入|不會自動載入|原生支援|
|`.codex/config.toml`|Codex 專案設定|不適用|不適用|
|`.claude/settings.json`|不適用|Claude Code 專案設定|不適用|
|`README.md`|可以讀取|可以讀取|可以讀取|

因此，你使用 Codex 時，對應 Claude Code 的`CLAUDE.md` **就是** `AGENTS.md。不過，`AGENTS.md` 現在已經不只是 Codex 專屬的檔案，而是逐漸成為多種 Coding Agent 共用的 Repository Instructions 格式。值得注意的是，2026 年新版 Claude Code 已經支援直接載入 `AGENTS.md`。預設是沒有適用的 `CLAUDE.md` 時才使用它，也可以設定成兩者都載入。較舊版本仍可能需要手動匯入。

## **2.2 CLAUDE.md 對 Codex 是否完全無效？**

不是完全無效，而是**預設不會被當成專案指令自動載入**。Codex 仍然可以像閱讀普通 Markdown 檔案一樣讀取 `CLAUDE.md`。例如，你可以在 Codex 輸入：
```
Read CLAUDE.md and follow the project
instructions before starting your work.
```

另一個方法是修改 Codex 的使用者設定檔：
```
%USERPROFILE%\.codex\config.toml
```

加入：
```
project_doc_fallback_filenames = ["CLAUDE.md"]
```

如此 Codex 在搜尋專案指令檔案時，也會把 `CLAUDE.md` 當成備用檔案。但同一目錄如果已經存在有效的 `AGENTS.md`，Codex 不會再因為這個 fallback 設定而自動合併 `CLAUDE.md`。


## **2.3 Codex 如何載入 AGENTS.md？**

Codex 可以使用階層式 Instructions。

Level 1 — Global Instructions
**C:\Users\Username****\****.codex\AGENTS.md**
所有專案通用的個人開發習慣

Level 2 — Repository Instructions
**ai-coding-interview-practice/AGENTS.md**
整個 Repository 的共同規則

Level 3 — Project Instructions
**workspace/03****_****inventory****_****packer/AGENTS.md**
特定題目或 Module 的補充規則

Level 4 — Current Task
**你這次輸入給 Codex 的 Prompt**
目前要完成的 Requirement

Codex 啟動時會尋找全域設定，再從 Git Repository Root 向目前工作目錄尋找適用的專案指令，較接近目前工作目錄的指令可以補充或覆蓋較上層的專案指令。這是專案指令的載入順序示意，並不代表最下方的 Prompt 可以覆蓋所有系統安全規則。



## **2.4 如果公司同時使用 Codex、Claude Code、Copilot，應如何管理？**

我不建議分別撰寫三份幾乎完全一樣的文件。

比較好的方式是建立 **Single Source of Truth（單一可信規格來源）**。
![[Pasted image 20261210025856.png|578]]

例如 `CLAUDE.md` 可以非常簡短：
```
@AGENTS.md

# Claude-specific instructions

- Use plan mode for architectural changes.
- Use read-only subagents for code exploration.
- Do not commit without developer approval.
```
Claude Code 支援這種 `@AGENTS.md` 的匯入方式，方便不同版本及工具共用規範。這樣一來，團隊修改 Coding Standards，只需要主要維護 `AGENTS.md`，而不是同時更新三份文件。


## **2.5 用 Inventory Packer 舉例：AGENTS.md 應該如何寫？**

假設這不是面試題目，而是一個公司內部的 Warehouse Packing Project。

你可以建立以下 `AGENTS.md`：
```
# Project: Inventory Packer

## Project overview

A Python inventory packing system that assigns
items to capacity-constrained boxes.

## Architecture

- src/inventory.py: item validation and sorting
- src/solver.py: bin packing algorithms
- src/items.py: data loading and generation
- src/main.py: application entry point

## Development rules

- Preserve existing public interfaces.
- Use the Python standard library unless approved.
- Prefer minimal, focused changes.
- Do not mutate the input inventory.
- Do not hardcode dataset-specific answers.

## Testing rules

- Reproduce bugs with tests before fixing them.
- Add regression tests for every confirmed bug.
- Run relevant unit tests after each change.
- Run the full test suite before completion.
- Never weaken tests to make a change pass.

## Verification commands

python -m unittest discover -s src -v

## Code review requirements

- Verify correctness and edge cases.
- Check time and space complexity.
- Report actual test results.
- Explain known limitations.

## Safety and permissions

- Do not access production credentials.
- Do not install dependencies without approval.
- Do not push, merge, or deploy without approval.

## Definition of done

- Acceptance criteria are satisfied.
- All required tests pass.
- Code changes are reviewed.
- CI checks pass.
```

這個檔案只需要建立一次。之後每次執行 Codex，就不需要重新說明不能修改測試、不能安裝額外套件、必須執行 unittest 等規則。

**注意：你目前 Clone 的面試 Repository 已經有自己的** `AGENTS.md`**，不應直接覆蓋它。** 上面的範例是為之後建立獨立的工程化專案而設計。

另外，Markdown Instructions 是給 Agent 的行為指導，不是強制性的安全機制。真正禁止越權修改、Push 或 Deployment，還需要 Sandbox、Tool Permissions、CI Checks 與 GitHub Branch Protection。

# **Part 3. Skills、Harness、MCP、RAG、AI Code Review 是什麼？**

先從整體架構理解這些技術之間的關係。
![[Pasted image 20261210030624.png|578]]
概念架構：這些技術屬於不同層級，可以組合使用，不是互相取代的工具。

## **3.1 整體比較**

|技術|簡單理解|Inventory Packer 的用途|建議|
|---|---|---|---|
|Prompt|這次要做什麼|實作 `pack()`|必須|
|AGENTS.md|長期工作規則|禁止任意修改測試|必須|
|Context Engineering|提供正確的背景和資訊|README、程式、測試、規格|必須|
|Skills|可重複使用的 SOP|自動執行測試與 Review|建議|
|Agent|自己規劃、執行工具與修改程式|自動修 Bug、實作 Solver|已經使用|
|Harness|Agent 執行及驗證的環境|Codex、Shell、Sandbox、測試|已有基礎|
|Harness Engineering|系統化設計 Agent 工作環境|自動測試、權限、回饋循環|非常值得練習|
|MCP|標準化的外部工具連接|GitHub Issue、PR、CI Logs|選用|
|RAG|搜尋相關知識提供給模型|大型 Repo 或公司文件檢索|此題不需要額外建立|
|AI Code Review|讓 AI 檢查程式變更|檢查 Segment Tree 與 Edge Cases|強烈建議|
|Hooks|事件發生時執行指定動作|修改後自動格式化或測試|選用|
|Multi-agent|多個 Agent 分工合作|Planner、Coder、Tester、Reviewer|適合工程化練習|
|CI/CD|自動整合、驗證及交付|GitHub Actions 自動測試|日常工程建議|

## **3.2 Skills：讓 Agent 學會可重用的工作流程**

Skill 可以理解成專門為 AI Agent 編寫的 **Standard Operating Procedure（SOP）**。

假設你每天都要進行以下工作：
1. 分析 Bug。
2. 建立失敗測試。
3. 修正程式。
4. 執行 Unit Tests。
5. 檢查 Git Diff。
6. 產生報告。

如果每天都要輸入一大段 Prompt，就很容易忘記其中一些要求。Skill 可以將這些重複工作保存起來，之後由 Agent 按需使用。

### **Prompt、AGENTS.md、Skill 的差異**

|類型|範例|生效方式|
|---|---|---|
|Prompt|修正 `inventory.py` 零重量 Bug|當次任務|
|AGENTS.md|所有 Bug Fix 都要有 Regression Test|專案常駐規則|
|Skill|完整 Bug Fix、Testing、Review SOP|任務需要時載入|
|Script|`python -m unittest discover -s src -v`|實際執行可驗證的操作|

Skill 通常可以包含 Instructions、Scripts、References 和 Templates，而不只是一份 Prompt。Codex 官方使用 `SKILL.md` 定義 Skill，並支援依任務需要逐步載入內容，避免所有 SOP 同時占用 Context Window。


### **用目前的 Inventory Packer 建立 Skill**

假設在一個獨立的工程化 Repository 中，建立：
```
inventory-packer/
├── AGENTS.md
├── src/
└── .agents/
    └── skills/
        ├── bug-fix/
        │   └── SKILL.md
        ├── solver-implementation/
        │   └── SKILL.md
        ├── performance-optimization/
        │   └── SKILL.md
        └── code-review/
            └── SKILL.md
```

Codex 目前使用 `.agents/skills/` 作為 Repository-local Skills 的標準位置之一。

Claude Code 常見的專案 Skills 位置則是 `.claude/skills/`。GitHub Copilot 也支援多種 Skills 目錄，實際依使用介面而定。

例如建立：
```
.agents/skills/bug-fix/SKILL.md
```

內容：
```
---
name: bug-fix
description: >
  Reproduce and fix confirmed bugs with
  regression tests and minimal code changes.
---

# Bug Fix Workflow

## Step 1: Understand
Read the requirement and relevant source files.
Identify the expected and actual behavior.

## Step 2: Reproduce
Create or enable a regression test.
Run the test and confirm that it fails
for the expected reason.

## Step 3: Diagnose
Identify the root cause.
Do not edit unrelated code.

## Step 4: Fix
Apply the smallest reasonable fix.
Do not weaken existing tests.

## Step 5: Verify
Run the targeted regression tests.
Run the relevant unit test suite.

## Step 6: Review
Inspect the code diff.

Report:
- Root cause
- Modified files
- Test commands
- Actual test results
- Remaining risks
```

之後在 Codex 輸入：

```
$bug-fix

Investigate why Inventory accepts
zero-weight items.
```

在支援 Skill Selection 的 Codex 版本中，也可以透過 `$` 選擇已載入的 Skill。這樣 Codex 就知道要按照既定的 Bug Fix SOP 工作。不過 Skill 本身仍然不能保證 Agent 一定遵守規則。必須搭配實際測試、權限及檢查機制。

### **是否建議在目前這題使用 Skills？**

如果只是完成一次 `03_inventory_packer`，沒有必要特別花時間建立四個 Skills。但你的 Repository 有十道類似的 AI Coding Interview 題目，這些題目都包含理解程式、Bug Fix、Implementation、Optimization 和 Review。因此，如果你希望把它擴充成自己的 **AI Coding Interview Practice Framework**，建立可重複使用的 Skills 就非常有價值。


## **3.3 Harness：AI Agent 真正能工作的執行環境**

Harness 是 2026 年 AI Engineering 很重要的觀念，而且容易和 Agent 本身混淆。

先區分三個概念：

|名稱|作用|範例|
|---|---|---|
|LLM|理解、推理與產生文字／程式|GPT、Claude|
|Agent Harness|管理模型、工具、權限、Session 與執行循環|Codex Runtime|
|Engineering Harness|專案提供給 Agent 的可操作、可驗證環境|測試、Scripts、CI、Logs、規格|

單純 LLM 本身不一定能直接開啟你電腦上的檔案或執行 Python。Coding Agent 的 Harness 負責將模型的決策轉換成實際的工具操作，並將結果回傳給模型，形成下一次決策的依據。
![[Pasted image 20261210054117.png|511]]

例如 Codex 接到 Inventory Packer 的任務後，可以自動執行：

```
Read inventory.py
    ↓
Run test_inventory.py
    ↓
Observe 4 failures
    ↓
Analyze traceback
    ↓
Modify inventory.py
    ↓
Run tests again
    ↓
Observe results
    ↓
Continue or finish
```

這個過程不需要人類把每一次 Test Result 複製回聊天視窗。

這就是 Agentic Workflow。

### **Harness Engineering 又是什麼？**

Harness Engineering 不只是寫好 Prompt，而是**建立一套讓 Agent 能夠可靠理解、操作、驗證及修復軟體的工程環境**。

OpenAI 在 2026 年公開的 [Harness Engineering 技術文章](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com) 中，描述了一個由 Codex 大量負責實作的工程實驗。工程師將更多工作轉向設計環境、維護結構化 Repository Knowledge、建立自動化驗證，以及提供 Agent 可讀取的 Logs、Metrics、Traces 等資訊。

這是具體的工程實驗與經驗，不代表所有科技公司都採用完全相同的模式。

### **你的 Inventory Packer 其實已經有部分 Harness**

|現有檔案或工具|Harness 功能|
|---|---|
|`README.md`|Requirement Context|
|`AGENTS.md`|Agent Instructions|
|`src/test_inventory.py`|Bug Verification|
|`src/test_solver.py`|Correctness Verification|
|Timed Tests|Performance Verification|
|`tools/run.py`|Test Execution|
|`tools/session.py`|Session 與時間管理|
|`RUBRIC.md`|候選人表現評估|
|`workspace/`|隔離題目工作複本|
|Codex Sandbox|限制 Agent 的工具與寫入權限|

所以這個 GitHub Repo 可以視為一個小型的 **AI Coding Practice Harness**。

如果要將它提升成 Production Engineering Harness，則可以再加入：

- 自動執行的完整測試與 Benchmark。
- Static Analysis、Security Scans。
- 可版本控制的 Requirement 與 Design Documents。
- GitHub CI Checks、Branch Protection。
- Agent Execution Logs、測試報告及失敗回饋。
- 隔離的 Git Worktree、開發及部署環境。
    

一個很重要的原則是：

**當 Agent 一再犯同類型錯誤時，不應只是不斷修改 Prompt，也應思考是否缺少能自動發現或阻止這種錯誤的 Harness。**

例如，Codex 如果經常忘記測試 Overweight Item，最好的改善不只是提醒它，而是新增永久性的 Regression Test。

## **3.4 MCP：讓 AI Agent 連接外部系統**

MCP 全名是 **Model Context Protocol**。

它提供一個標準方式，讓 AI Agent 發現並使用其他系統提供的工具和資料。
![[Pasted image 20261210094024.png|411]]

例如，公司有以下需求：

```
GitHub Issue #17:
Fix zero-weight inventory validation and
implement an efficient bin packing solver.
```

如果 Codex 已經連接獲准的 GitHub MCP Server，你可以直接說：

```
Read GitHub Issue #17.

Understand its acceptance criteria.

Inspect the repository and create
an implementation plan.

Do not merge or deploy anything.
```

Codex 可以透過相應的 MCP Tools 取得 Issue，而不需要你手動複製所有內容。MCP 的 Server 會定義可使用的工具，並處理 Agent 傳來的請求。Codex 官方已支援這類整合。


### **這次 Inventory Packer 需要 MCP 嗎？**

**目前不需要。**

因為 Codex 已經可以直接讀取本地 Python、Markdown 檔案以及執行 unittest。

|操作|是否需要額外的 MCP？|
|---|---|
|讀取 `inventory.py`|不需要|
|修改 `solver.py`|不需要|
|執行 Python|不需要|
|執行 unittest|不需要|
|本地 Git Diff|不需要|
|讀取遠端 GitHub Issue|可使用 MCP，也可用 GitHub CLI|
|取得 Jira Ticket|可使用 MCP 或獲准的 API|
|查詢公司內部資料庫|MCP 是其中一種整合方式|

換句話說，**MCP 不是 Coding Agent 運作的必要條件，也不是所有 Tool Calling 都必須透過 MCP。**

如果想學習真正的 MCP 整合，可以先讓 Codex 連接 GitHub Issue、PR 或官方技術文件，而不是為了執行本地 unittest 特別架設 MCP Server。

## **3.5 RAG：讓 AI 找到正確的技術知識**

RAG 全名是 **Retrieval-Augmented Generation（檢索增強生成）**
![[Pasted image 20261210095141.png|404]]


它解決的主要問題是：AI Model 不一定知道目前公司所有的程式、架構、歷史決策及最新文件，因此在回答或實作之前，需要先找出相關資料。


### **你目前的 Repo 已經有類似 RAG 的操作嗎？**

有部分類似的功能，但不必把它稱為完整的 Vector Database RAG System。

當你告訴 Codex：

```
Find all source files and unit tests related
to Inventory.add_item().
```

Codex 可能使用檔名搜尋、文字搜尋、Symbol Search 或直接讀取檔案，找到需要的內容，再提供給模型分析。

廣義上，這屬於檢索程式碼 Context。

但是不代表 Codex 一定使用：
- Embedding Models
- Vector Database
- FAISS
- ChromaDB
- Pinecone

RAG 並不一定需要 Vector Database，Keyword Search、BM25、Symbol Search 都可以成為檢索機制。

### **何時才值得建立完整的 Code RAG System？**

|專案規模或情境|建議|
|---|---|
|Inventory Packer，六個 Python 檔案|直接讀取檔案即可|
|小型 Repository|Git、全文搜尋、Symbol Search|
|數百個檔案的產品|結構化文件與 Code Search|
|大型 Monorepo|Code Index、Dependency Graph、Hybrid Retrieval|
|跨數十個 Repositories|跨 Repo RAG、版本及權限管理|
|公司內部文件、歷史 PR、技術決策|Enterprise RAG + Access Control|

對目前這一道題建立 FAISS 或 Vector Database，通常是 Overengineering。

## **3.6 AI Code Review：讓另一個 Agent 檢查實作**

AI Code Review 並不是讓 Codex 看完自己的程式後回答一句「Code looks good」。

比較好的方式是將 Implementation 與 Review 分離。
![[Pasted image 20261210103137.png]]


假設 Codex 完成 Segment Tree Solver，Reviewer 應該檢查：

|Review 項目|Inventory Packer 的具體問題|
|---|---|
|Correctness|每個物品是否恰好被放入一次？|
|Boundary Condition|n = 0 時，Tree 初始化是否正確？|
|Error Handling|過重物品是否 Raise ValueError？|
|State Management|第二次呼叫 `pack()` 是否仍然正常？|
|Algorithm Invariant|Parent 是否始終保存子樹最大容量？|
|Complexity|是否真的避免 O(n²) 搜尋？|
|Performance|200,000 Items 是否在指定環境通過？|
|Security|是否引入不必要的檔案或網路存取？|
|Test Integrity|是否偷偷修改 Assertions 或 Time Limits？|

目前 Codex 已經有專門的 Code Review 功能，也可以將 Repository-specific Review Rules 記錄在 `AGENTS.md` 中。GitHub Copilot 則支援針對 Pull Request 進行 AI Review。

AI Reviewer 的結論仍然可能錯誤，因此重要問題應透過測試、程式分析及 Human Review 驗證。

# **Part 4. 傳統 AI Coding vs 2026 系統化 AI Engineering**

你提出的流程：

```
Requirements / GitHub Issue / Acceptance Criteria
Context Engineering / Repo Instructions / Skills
Codex Agent / Claude Agent / Copilot Agent
Implementation / Unit Tests / Integration Tests
AI Review / Human Review / Security Checks
CI/CD / Staging / Approval / Production / Monitoring
```

是一個相當完整的 AI-assisted Software Development Lifecycle（AI-SDLC）架構。

但這些步驟並不一定全部都是 2026 年才出現的。Requirements、Testing、Code Review、CI/CD 都是原本就存在的 Software Engineering Practices。

**真正的改變，是 AI Agent 現在可以參與甚至主動執行這些階段，而工程師則需要建立管理、驗證與限制 Agent 的機制。**

## **4.1 四個 AI Coding 成熟度等級**

以下是我為了方便理解而整理的成熟度分類，不是業界統一的正式標準。

![[Pasted image 20261210105618.png]]

![[Pasted image 20261210105701.png]]

![[Pasted image 20261210105723.png]]

你現在的 `03_inventory_packer` 流程主要是 **Level 2，已經包含一部分 Level 3 的機制**。

你的下一個學習目標應該是先完整實現 Level 3，再進入 Level 4。

## **4.2 傳統流程與系統化流程詳細比較**

|工程項目|傳統 AI Coding|系統化 Agentic Engineering|
|---|---|---|
|Requirement|聊天視窗中的 Prompt|GitHub Issue、版本化規格|
|Acceptance Criteria|大致描述想要的功能|明確且可測試的驗收條件|
|Context|人類複製貼上程式|Repo Instructions、Docs、Skills|
|Planning|每一步由人類指示|Agent 自動分析並提出 Plan|
|Implementation|AI 產生程式碼|Agent 直接修改 Repository|
|Testing|人類執行|Agent 執行與分析測試|
|Debugging|手動貼回 Error|Agent 透過 Tool Results 自動修復|
|Code Review|人類閱讀 AI Code|獨立 Reviewer、Human Review|
|Security|視個人習慣而定|Sandbox、Scanning、Permission Gates|
|Collaboration|單一 Developer + AI|多工程師、多 Agent、PR|
|Git|手動管理|Feature Branch、Worktree、PR|
|CI|不一定有|自動執行 Quality Gates|
|Deployment|手動執行|Staging、Approval、Production|
|Monitoring|發生問題後才處理|Logs、Metrics、Alerts、Rollback|
|Improvement|修改 Prompt|改善 Context、Skills、Tests、Harness|
|Traceability|聊天紀錄|Issue → Commit → PR → CI → Release|

最本質的差異是：傳統 AI Coding 主要改善一個工程師寫程式的速度；系統化 Agentic Engineering 則希望改善整個軟體開發 Lifecycle 的效率與可靠性。

# **Part 5. 可以直接使用 AI Agent 完成 Inventory Packer 嗎？**

**可以。你目前安裝的 Codex CLI 本身就是一個 Coding Agent，不需要另外安裝 LangChain、LangGraph 或 AutoGen 才能讓它成為 Agent。**

差異在於你給它多少自主權。

|自主程度|Developer 指令|Agent 工作方式|
|---|---|---|
|Low|解釋 `inventory.py`|只提供分析|
|Medium|修正這個 Bug，執行相關測試|自行修改及驗證|
|High|根據需求完成 Solver|自行規劃、實作、測試及修復|
|Multi-agent|分派給 Planner、Coder、Tester、Reviewer|多 Agent 協作|
|Workflow Automation|處理 Issue 並準備 PR|串接完整工程流程|

不過必須區分兩種情境。

**真實面試：** 目前的 Repository 明確要求 Agent 不得自行填寫所有測試答案、啟用所有 Timed Tests 或讀取參考解答；修改前也必須遵守 ASK／EDIT MODE 規則。

GitHub

**日常工作：** 如果你在自己的獨立專案中開發，則可以自行定義 Agent 的自主程度。只要權限、需求與驗收條件清楚，就可以讓 Agent 主動完成大部分 Implementation、Testing、Optimization 與 Review。

# **Part 6. 實戰：將 03 Inventory Packer 改造成系統化 AI Agent 專案**

接下來假設你不是面試受試者，而是公司的一位 Software Engineer。

公司交給你一項需求：

> 修復 Inventory 的資料驗證及排序問題，完成高效能 Bin Packing Solver，確保功能正確、效能符合要求，並透過自動化測試及 Code Review 完成交付。

我建議你建立一個獨立 Repository，實際練習以下流程。

## **Step 1. 建立新的 Engineering Repository**

保留原本的面試 Repository，不要破壞原始題庫及練習規則。

在 Windows CMD 執行：
```
cd /d "D:\others\[ AI coding ]"

mkdir inventory-packer-agentic

cd inventory-packer-agentic
```

以下指令假設這是一個新的空資料夾，不包含其他專案。

將原始的 `03_inventory_packer` 複製過來：
```
xcopy "D:\others\[ AI coding ]\ai-coding-interview-practice\problems\03_inventory_packer\*" "." /E /I
```

初始化新的 Git Repository：
```
git init -b main
```

在 VS Code 中開啟：
```
code .
```

建立 `.gitignore`：
```
__pycache__/
*.pyc
.venv/
.env
coverage.xml
.coverage
reports/
```

建立初始 Baseline Commit：
```
git add .
git commit -m "chore: initialize inventory packer project"
```

建立 Feature Branch：
```
git switch -c feat/inventory-packing-solver
```

現在你有一個完全獨立的 Git Repository，可以讓 Agent 自主開發，不會污染原本面試題庫，也沒有參考解答資料夾。

## **Step 2. 建立完整的 Repository Structure**

我建議的最終目錄如下：

**inventory-packer-agentic/**

**src/**   (#Application source code)
	inventory.py
	solver.py
	items.py
	main.py
	test_inventory.py
	test_solver.py
**data/**   (#Test datasets)
	items_small.txt
	items_medium.txt
	items_large.txt
	items_wide.txt
**docs/**   (#Context Engineering)
	REQUIREMENTS.md
	ARCHITECTURE.md
	IMPLEMENTATION_PLAN.md
	REVIEW.md
**.agents/skills/**   (#Reusable workflows)
	bug-fix/SKILL.md
	verification/SKILL.md
	optimization/SKILL.md
**.codex/agents/**   (#Specialized Codex Agents)
	planner.toml
	tester.toml
	reviewer.toml
**.github/**   (#GitHub automation)
	workflows/ci.yml
	pull_request_template.md
	copilot-instructions.md
**scripts/**   (#Engineering Harness)
	benchmark.py
	verify.py
AGENTS.md
CLAUDE.md
README.md
.gitignore

不需要現在手動建立所有檔案。後續可以由 Codex 建立部分文件與工具，但規格與驗收條件必須由你確認。這是為了教學而設計的較完整架構；對只有六個 Python 檔案的小型專案，實務上可以再精簡。

## **Step 3. Requirements Engineering：定義 GitHub Issue**

不要一開始就輸入「Help me solve this problem」。
建議先建立：
```
docs/REQUIREMENTS.md
```

內容可以是：

### Issue #1 — Implement and Optimize Inventory Packing

#### Background
The existing inventory module contains validation and sorting defects. The packing solver is incomplete.
#### Objective
Implement a reliable and efficient inventory packing system that supports large datasets.
#### Functional Requirements
- FR-01: Reject items with zero, negative, or non-integer weights.
- FR-02: Reject duplicate item names.
- FR-03: Sort items by descending weight and ascending name.
- FR-04: Pack every valid item into exactly one box.
- FR-05: Ensure that no box exceeds its capacity.
- FR-06: Raise ValueError when an item exceeds the capacity.
- FR-07: Return an empty list for an empty inventory.
- FR-08: Preserve the existing public interfaces.
#### Non-functional Requirements
- NFR-01: Support up to 200,000 items.
- NFR-02: Satisfy the original box-count requirements.
- NFR-03: Target O(n log n) time complexity.
- NFR-04: Use O(n) additional space or better.
- NFR-05: Do not modify the original inventory during packing.
- NFR-06: Satisfy the original performance thresholds on the designated benchmark environment.
#### Acceptance Criteria
- All 12 inventory tests pass.
- All 9 solver correctness tests pass.
- All 4 original performance tests are enabled and verified.
- Regression tests cover confirmed defects.
- No test assertions or performance requirements are weakened.
- Code review findings are resolved or documented.
- CI checks pass.
#### Constraints
- Use the Python standard library.
- Do not introduce new dependencies without approval.
- Do not hardcode dataset-specific solutions.
- Do not push, merge, or deploy without developer approval.
#### Definition of Done
Implementation, tests, complexity analysis, benchmark results, and review findings are documented in the pull request.


如果有 GitHub Repository，可以將這個內容建立成 GitHub Issue。如果目前只做 Local Development，使用 `docs/REQUIREMENTS.md` 就可以，不需要 MCP。

### **Requirements 與 Acceptance Criteria 的差別**

|類型|範例|
|---|---|
|Requirement|Solver 必須支援大量物品|
|Acceptance Criteria|200,000 Items 必須在指定環境符合原本的一秒限制|
|Test Case|`test_solver.py` 中對 Huge Dataset 的測試|
|Evidence|實際執行時間與測試結果|

這樣 AI Agent 才知道什麼叫做「任務完成」，而不是自行判斷差不多完成。

## **Step 4. Context Engineering：建立 AGENTS.md 與 Skills**

將 Part 2 的 `AGENTS.md` 放到新 Repository 根目錄。接著建立 Part 3 的 `bug-fix/SKILL.md`。你也可以直接要求 Codex 幫你建立這些開發基礎設施。

從新 Repository 啟動：
```
codex --sandbox workspace-write
```

輸入：
**Prompt — Set up the engineering harness**

```
Read docs/REQUIREMENTS.md and inspect the repository.

Set up a minimal agent-friendly engineering harness.

Create:
1. AGENTS.md
2. docs/ARCHITECTURE.md
3. .agents/skills/bug-fix/SKILL.md
4. .agents/skills/verification/SKILL.md
5. .agents/skills/optimization/SKILL.md

AGENTS.md should contain concise project rules
and references to the relevant documentation.

Skills should define reusable workflows for
debugging, testing, optimization, and verification.

Do not modify application code or existing tests.

Do not install dependencies, commit, or push.

Show me the resulting files for review.
```

你可以看到這時候 AI Agent 不是在解題，而是在協助你建立一個可持續使用的開發環境。

OpenAI 也有公開的實作案例，使用 Codex Skills、AGENTS.md 與 GitHub Actions 將維護、測試、PR Review 等工作轉換為可重用流程。


## **Step 5. 讓 Codex 擔任 Planner Agent**

首先要求 Codex 進行 Planning，不要立即寫程式。

```
Act as a senior software engineering planner.

Read:
- AGENTS.md
- docs/REQUIREMENTS.md
- docs/ARCHITECTURE.md
- Existing source code and tests

Analyze the current project and produce
docs/IMPLEMENTATION_PLAN.md.

Include:
1. Current architecture
2. Existing defects
3. Test coverage gaps
4. Proposed implementation strategy
5. Algorithm and data structure options
6. Performance risks
7. Implementation milestones
8. Verification strategy

Do not modify application code or tests.

Stop after creating the plan.
```

預期 Codex 建立：

```
docs/IMPLEMENTATION_PLAN.md
```

內容大致包括：

|Milestone|Task|Acceptance|
|---|---|---|
|M1|修正 Inventory Bugs|Inventory Tests PASS|
|M2|完成 Solver Correctness|Solver Correctness PASS|
|M3|Performance Optimization|Timed Tests PASS|
|M4|Extended Regression Tests|Edge Cases PASS|
|M5|Independent Code Review|Blocking Findings Resolved|
|M6|CI Configuration|GitHub Actions PASS|

此時你需要閱讀 Plan，確認：
- Codex 有沒有理解需求？
- 它選擇的演算法是否合理？
- 有沒有過度設計？
- 是否需要特別處理 Invalid Capacity？
- 效能要求是否有明確的 Benchmark Environment？

這就是第一個 **Human Approval Gate**。

# **Part 7. Multi-Agent Engineering：如何讓多個 AI Agents 協作？**

## **7.1 不一定需要同時使用 Codex、Claude、Copilot**

你提到：
```
Codex Agent
Claude Agent
Copilot Agent
```

這三個不是一定要全部使用的連續開發階段。
它們都是可以執行工程任務的 AI 工具。
你可以讓 Codex 負責所有工作，也可以讓不同工具扮演不同角色。

|Agent|職責|可使用工具|
|---|---|---|
|Orchestrator|任務分配及整合|Codex|
|Planner|需求與架構分析|Codex 或 Claude|
|Implementation Agent|寫 Code、Debug|Codex|
|Testing Agent|測試設計及驗證|Codex 或 Claude|
|Optimization Agent|Profiling、Algorithm Improvement|Codex 或 Claude|
|Review Agent|獨立檢查 Code|Claude、Codex 或 Copilot|
|Security Agent|安全性檢查|AI + Static Analysis|
|Release Agent|CI、PR、Release Preparation|Codex 或 Copilot|

使用不同模型有機會得到不同觀點，但不保證一定比較正確，而且會增加 Token Cost、時間與協調成本。對目前的小型 Inventory Packer，建議從 **Codex Main Agent + Codex Subagents** 開始。


## **7.2 Codex 原生 Subagents**

截至 2026 年 12 月，Codex 已經支援原生 Subagent Workflows。Main Agent 可以將獨立的分析或開發任務交給 Subagents，再收集結果。目前版本也支援透過 `.codex/agents/` 定義專門角色，CLI 可以使用 `/subagents` 查看 Subagent Threads。

先確認本地版本：
```
codex --version
codex --help
```
如果你的 Codex 版本支援 Subagents，可以直接透過 Prompt 要求分工，不需要自己撰寫 Python Orchestration Framework。

## **7.3 Inventory Packer 的 Multi-Agent Architecture**

![[Pasted image 20261210120352.png]]
![[Pasted image 20261210120426.png]]
這個設計有一個很重要的特點：**平行的是彼此獨立的分析工作，不是讓所有 Agent 同時修改同一個檔案。**

例如 Planner、Bug Analyst、Test Analyst 可以同時閱讀程式碼，但 `solver.py` 最好只由一個 Implementation Agent 負責修改。

## **7.4 第一階段：Parallel Read-only Analysis**

開啟 Codex，輸入：

```
Act as the orchestrator for this engineering task.

Read AGENTS.md and docs/REQUIREMENTS.md.

Use three independent subagents in parallel.

Agent 1: Inventory Analyst
- Inspect inventory.py and its tests.
- Identify defects and root causes.
- Propose minimal fixes.

Agent 2: Algorithm Analyst
- Inspect solver.py and solver requirements.
- Compare suitable packing algorithms.
- Recommend implementation and optimization options.

Agent 3: Test Analyst
- Inspect existing correctness and timed tests.
- Identify coverage gaps.
- Propose a verification strategy.

All subagents must be read-only.
Do not modify any source or test files.

Collect their findings and produce a consolidated
implementation plan with dependencies and risks.

Stop for my approval before implementation.
```

這個 Prompt 與上一個教學最大的不同，是你不再親自一步一步詢問 Codex 要怎麼找 Bug，而是將需求交給 Main Agent，讓它分配給三個專門的 Subagents。

預期的結果：

|Subagent|可能回報|
|---|---|
|Inventory Analyst|Zero-weight Validation、Tie-break Sorting|
|Algorithm Analyst|FFD Baseline、Segment Tree Optimization|
|Test Analyst|Existing Tests、Regression Gaps、Performance Limits|

Main Agent 再把三份結果合併成一份 Plan。

## **7.5 第二階段：Autonomous Implementation**

確認 Plan 之後，輸入：

```
I approve the implementation plan.

Act as the implementation agent.

Execute the approved milestones in order.

Milestone 1:
- Enable relevant inventory regression tests.
- Reproduce the defects.
- Fix the confirmed root causes.
- Run inventory tests.

Milestone 2:
- Complete Solver.pack().
- Enable the specified correctness tests.
- Verify all packing constraints.

Milestone 3:
- Analyze the performance bottleneck.
- Implement an appropriate optimization.
- Run the original performance tests.

Milestone 4:
- Add missing regression tests.
- Run the complete verification suite.

You may edit source and test files as required,
but never weaken existing assertions or thresholds.

Use actual tool results as evidence.

Do not install dependencies, push, merge, or deploy.

Stop and report if a requirement is ambiguous,
a permission is missing, or repeated attempts fail.

Finish by reporting all changes, test results,
complexity, and known limitations.
```

在這個工程化專案中，你已經允許 Agent 自行：

- 閱讀程式碼。
- 修正 Inventory。
- 實作 Solver。
- 選擇必要的資料結構。
- 執行測試。
- 根據失敗結果 Debug。
- 持續改善效能。

這與你原本逐步指示 Codex 的方式相比，自主程度明顯提高。

## **7.6 第三階段：Independent Verification**

Implementation Agent 完成之後，不要立即 Commit 或 Merge。

要求另外一個 Testing Agent 重新檢查。

```
Delegate verification to an independent subagent.

The verification agent must not modify code.

Independently inspect the requirements and
the current implementation.

Verify:
- Inventory validation
- Sorting and tie-breaking
- Packing completeness
- Capacity constraints
- Duplicate items
- Empty inventory
- Overweight items
- Repeatability
- Inventory immutability
- All original timed tests

Inspect the actual test output.

Report PASS, FAIL, or NOT RUN for each category.

Do not rely only on the implementation agent's
previous summary.
```

這一步特別重要，因為 Implementation Agent 可能誤判自己已經完成所有需求。

例如它可能執行了：
```
python -m unittest discover -s src -v
```

看到：
```
Ran 21 tests
OK
```
就宣稱全部完成。但實際上還有四個 Timed Tests 沒有啟用。Verification Agent 應該能檢查出這個問題。

## **7.7 第四階段：Independent Code Review**

你可以直接在新 Repository 開啟另一個 CMD。
執行：
```
codex review --uncommitted
```

Codex 目前支援針對尚未 Commit 的變更、特定 Commit 或指定 Base Branch 進行 Review。

如果希望 Review 整個 Feature Branch 相對於 main 的變更：
```
codex review --base main
```

也可以開啟一個新的 Claude Code Session（如果你有安裝 Claude Code），要求：
```
Review the current implementation as an
independent senior software engineer.

Read the requirements and git diff.

Focus on:
- Functional correctness
- Algorithm invariants
- Hidden edge cases
- Performance regressions
- Test integrity
- Maintainability
- Security

Do not modify any files.

Report each finding with severity, file location,
evidence, and recommended action.
```

假設 Review Agent 提出以下問題：

|Severity|Finding|Resolution|
|---|---|---|
|High|第二次 pack() 呼叫重複物品|新增 Regression Test 並修正|
|High|Wide Dataset 不符合箱數要求|重新檢查演算法|
|Medium|Segment Tree 更新邏輯缺少測試|加入 Differential Tests|
|Low|變數命名不清楚|改善可讀性|

這些只是示範可能的 Review Findings，不代表目前程式真的存在上述問題。Main Agent 必須先核實每個 Finding，再進行修復。

## **7.8 第五階段：Repair Loop**

```
Review the independent verification and
code review findings.

For each finding:
1. Determine whether it is valid.
2. Reproduce the issue where possible.
3. Apply a minimal fix for confirmed issues.
4. Add a regression test if appropriate.
5. Re-run affected tests.

Repeat independent verification and review
after the fixes.

Limit the repair process to three iterations.

If a blocking issue remains, stop and report
the evidence and unresolved risk.

Do not change acceptance criteria.
```

這就形成了真正的自動化 Engineering Feedback Loop。
![[Pasted image 20261210120659.png]]


# **Part 8. 如何建立專門的 Codex Agent 設定檔？**

如果你未來經常使用 Planner、Tester、Reviewer，就不需要每次都重新定義角色。

可以建立：
```
.codex/agents/
├── planner.toml
├── tester.toml
└── reviewer.toml
```

## **8.1 Planner Agent**

`.codex/agents/planner.toml`
```toml
name = "planner"
description = "Analyzes requirements and plans implementation."

developer_instructions = """
Act as a senior software architect.

Read the requirements and relevant source code.

Identify dependencies, risks, and trade-offs.

Produce a concise implementation plan.

Do not modify application files.
Do not commit or push changes.
"""
```

## **8.2 Testing Agent**

`.codex/agents/tester.toml`
```toml
name = "tester"
description = "Independently verifies code and test coverage."

developer_instructions = """
Act as an independent software test engineer.

Verify requirements against actual behavior.

Inspect unit tests, integration tests,
regression tests, and performance tests.

Run permitted verification commands.

Never weaken assertions or performance thresholds.

Do not modify source files.

Report PASS, FAIL, or NOT RUN with evidence.
"""
```

## **8.3 Reviewer Agent**

`.codex/agents/reviewer.toml`
```toml
name = "reviewer"
description = "Reviews changes for correctness and risks."

developer_instructions = """
Act as an independent senior code reviewer.

Inspect the requirements and git diff.

Prioritize correctness, regressions,
security, complexity, and test gaps.

Report findings with severity,
file location, evidence, and proposed fixes.

Do not modify any files.
Do not commit or push changes.
"""
```

這些是根據 Codex 自訂 Subagent 格式設計的範例，沒有鎖定特定 Model Name，因此可以沿用你目前 Codex 的模型設定。

建立之後重新啟動 Codex，再輸入：

```
Use the planner agent to analyze the task.

After implementation, use the tester and reviewer
agents to independently verify the changes.
```

Codex 官方支援 Repository-local Custom Agent 定義與角色專屬 Instructions。

注意這些 Instructions 裡寫了 `Do not modify any files`，仍然只是行為指導。若需要真正的唯讀隔離，可以另外使用 Read-only Sandbox 或將 Reviewer 放在唯讀的 Repository Snapshot 中。

## **8.4 Skill 與 Agent 定義有什麼差別？**

這兩個特別容易混淆。

|項目|Skill|Custom Agent|
|---|---|---|
|本質|一套可重用的工作流程|一個專門的工作角色|
|檔案|`SKILL.md`|Codex Agent `.toml`|
|主要描述|How to do the task|Who should do the task|
|範例|如何執行 Bug Fix|Bug Fix Agent|
|是否可以重用|可以|可以|
|是否有自己的執行 Session|本身沒有|Subagent 通常有自己的執行脈絡|
|是否能彼此組合|可以|可以|

例如：

```
Testing Agent
    ├── 使用 verification Skill
    ├── 使用 regression-test Skill
    └── 使用 benchmark Skill
```

Agent 是角色，Skill 是角色可以使用的專業工作方法。

# **Part 9. Unit Tests、Integration Tests、Security Checks 與 CI/CD**

## **9.1 目前的 Inventory Packer 是否只有 Unit Tests？**

不完全是。

目前所有測試都使用 Python 的 `unittest` Framework，但**測試框架的名稱並不決定測試類型**。

|Test Type|Inventory Packer 範例|
|---|---|
|Unit Test|測試 `Inventory.add_item()`|
|Component Test|建立 Inventory 再呼叫 Solver|
|Integration Test|從資料檔載入物品、建立 Inventory、呼叫 Solver|
|End-to-End Test|執行整個 `main.py` 並驗證輸出|
|Regression Test|確認零重量 Bug 不會再次發生|
|Performance Test|測試 200,000 Items 的執行時間|
|Differential Test|比較 Baseline FFD 與 Segment Tree FFD|
|Security Test|檢查不安全的檔案讀寫、依賴或輸入處理|

原本部分 `test_solver.py` 測試已經同時使用 Inventory、Solver 及 Data Loaders，因此也具有 Component 或 Integration Testing 的性質。

### **額外新增 Integration Test 範例**

假設你建立：
```
src/test_integration.py
```

可以使用：
```
import unittestfrom inventory import Inventoryfrom solver import Solverfrom items import get_small_itemsclass TestPackingPipeline(unittest.TestCase):    def test_small_dataset_pipeline(self):        pairs = get_small_items()        inventory = Inventory(pairs)        original_items = inventory.items()        boxes = Solver(inventory).pack(10)        weights = dict(pairs)        packed = [            name            for box in boxes            for name in box        ]        # All items are packed exactly once.        self.assertCountEqual(            packed,            weights.keys()        )        # Every box satisfies the capacity limit.        for box in boxes:            self.assertTrue(box)
```

這裡額外驗證 Inventory 沒有被 Solver 修改。
你可以執行：
```
python -m unittest discover -s src -p "test_integration.py" -v
```

順便補充前面單一測試指令的一個細節：我重新確認了公開原始碼，`test_rejects_zero_weight` 所屬的 Class 實際叫做 `TestAddItem`，因此取消註解後，從 `src` 執行的正確指令是：
```
python -m unittest test_inventory.TestAddItem.test_rejects_zero_weight -v
```

原始 Solver 測試也確實已經包含 Single Item 與 Empty Inventory，所以這兩個不需要重複新增。


## **9.2 GitHub Actions：建立 CI Pipeline**

建立：
```
.github/workflows/ci.yml
```

最小的 CI 範例如下：
```yaml
name: Inventory Packer CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
  workflow_dispatch:

permissions:
  contents: read

jobs:
  correctness:
    runs-on: ubuntu-latest

    strategy:
      matrix:
        python-version: ["3.11", "3.12", "3.13"]

    steps:
      - name: Checkout repository
        uses: actions/checkout@v6

      - name: Set up Python
        uses: actions/setup-python@v6
        with:
          python-version: ${{ matrix.python-version }}

      - name: Check Python syntax
        run: python -m compileall -q src

      - name: Run inventory tests
        working-directory: src
        run: python -m unittest test_inventory -v

      - name: Run solver correctness tests
        working-directory: src
        run: python -m unittest test_solver.TestSolverCorrectness -v

      - name: Run integration tests
        working-directory: src
        run: python -m unittest test_integration -v
```

這個 CI Workflow 會在 Push 到 main 或建立 Pull Request 時，自動執行不同 Python Versions 的功能測試。

GitHub 官方也建議使用 `setup-python` Action 建立一致的 Python 測試環境。


### **為什麼沒有直接在一般 CI 執行一秒限制的 Performance Tests？**

因為共享 GitHub Runner 的 CPU、負載與效能可能不同於你的 Windows Laptop。一個在你的電腦需要 0.7 秒的演算法，在共享 CI Runner 可能需要 1.3 秒，但不一定代表程式出現 Regression。

比較好的工程做法是：

|CI Job|測試內容|是否阻擋 Merge|
|---|---|---|
|Correctness|Unit / Integration / Regression Tests|是|
|Static Analysis|Syntax、Lint、Type Checking|是|
|Security|Secrets、Dependencies、SAST|依嚴重程度|
|Performance|固定硬體上的 Timed Tests|是|
|Exploratory Benchmark|共享 Runner 的速度紀錄|通常作為趨勢參考|
|AI Review|Code Review Findings|重大問題須核實及處理|

保留原本的一秒效能要求，在指定 Benchmark Environment 上執行，不應直接把測試門檻調高。

如果你沒有固定 Benchmark Runner，則應清楚記錄效能要求尚未完成可靠的 CI 自動化，而不是讓 CI 綠燈代表效能也已經通過。

另外，上面 YAML 假設 `test_integration.py` 已建立，且原本註解的 Correctness Tests 已啟用。否則就需要先完成這些步驟。

## **9.3 Security Checks 應該使用哪些工具？**

|工具|作用|此專案必要性|
|---|---|---|
|Ruff|Python Lint / Formatting|建議|
|mypy / Pyright|Static Type Checking|選用|
|Bandit|Python Security Analysis|選用|
|CodeQL|Static Application Security Testing|適合工程化練習|
|Gitleaks|偵測意外提交的 Secrets|建議|
|pip-audit|Python Dependency Vulnerabilities|有第三方依賴時建議|
|Coverage.py|測試覆蓋率|建議|
|unittest|功能驗證|必須|

原始 Inventory Packer 只使用 Python Standard Library，所以現在沒有太多第三方 Dependency Risks。

不需要為了展示 AI Coding 能力就安裝所有工具。但是如果你要建立可展示給面試官的 Side Project，加入 Lint、Coverage、Security Scanning 和 CI 是有意義的。

## **9.4 Agent 在 CI 發現錯誤後如何自動修復？**

你可以透過 Codex CLI 的非互動模式：
```
codex exec
```

將 Codex 整合到 Script 或 CI Workflow。
例如：
```
codex exec --sandbox read-only "Inspect the current repository and report test and implementation risks."
```

或者在經批准的本地工作環境：
```
codex exec --sandbox workspace-write "Investigate the failing tests, fix confirmed implementation defects, and rerun verification. Do not weaken tests or commit changes."
```

`codex exec` 是 Codex 官方提供的非互動執行方式，適合 Script、Automation 及 CI。也有官方 Codex GitHub Action 可用於整合此類任務。

ChatGPT Learn+2

這會讓 AI Coding 從互動式操作進入 Workflow Automation。

但是如果 Agent 要在 CI 中修改 Repository，必須特別管理 API Credentials、Token Permissions、Untrusted PR Content 及可修改的 Branch，不能直接給予 Production 權限。

# **Part 10. 完成 Git Commit、PR、Merge、Deployment**

## **10.1 Local 開發完成後**

先檢查：
```
git status
git diff
git diff --stat
git diff --check
```

再執行完整測試：
```
python -m unittest discover -s src -v
```

確認 Code Review Findings 已處理。
接著提交變更：
```
git add src docs .agents .codex .github
git add AGENTS.md
git status
```

確認沒有不必要的檔案或 Secrets，並加入其他你已審查、確定要提交的檔案。
```
git commit -m "feat: implement efficient inventory packing with verification"
```

如果你已經在自己的 GitHub 帳號建立空白 Repository，再設定對應的 Remote：
```
git remote add origin https://github.com/YOUR_USERNAME/inventory-packer-agentic.git
```

首次發布 Baseline Branch：
```
git push -u origin main
```

再發布 Feature Branch：
```
git push -u origin feat/inventory-packing-solver
```

最後在 GitHub 建立 Pull Request：
```
feat/inventory-packing-solver → main
```

## **10.2 Pull Request Review 流程**

****
![[Pasted image 20261210121005.png]]
公司通常會設定 Branch Protection 或 Repository Rulesets，要求指定 Status Checks 與 Review Approval 完成後才允許 Merge。

如果是個人 Side Project，你可以練習 Required CI Checks，但真正的獨立 Human Reviewer 仍需要另一位有權限的協作者，不能把自己或 AI 的 Review 當成另一位人類的正式批准。

## **10.3 Inventory Packer 是否需要 Staging 和 Production？**

目前原始專案只是一個 Python Algorithm / CLI Demo，因此沒有真正需要部署的 Production Service。

如果只是解題：
```
Code → Tests → Review → Merge → Release
```

就已經足夠。如果你希望展示完整 CI/CD Lifecycle，可以將 Inventory Packer 擴充為 Warehouse Packing REST API。

例如：
```
POST /pack
```

Request：
```
{
  "capacity": 10,
  "items": [
    {"name": "anvil", "weight": 9},
    {"name": "book", "weight": 3},
    {"name": "egg", "weight": 1}
  ]
}
```

Response：
```
{
  "box_count": 2,
  "boxes": [
    ["anvil", "egg"],
    ["book"]
  ]
}
```

這時候就適合使用：

|Component|Technology|
|---|---|
|API Server|FastAPI|
|Container|Docker|
|API Tests|pytest / unittest|
|CI|GitHub Actions|
|Registry|GitHub Container Registry|
|Staging|Docker / AWS ECS|
|Production|AWS ECS / EC2|
|Monitoring|CloudWatch / Prometheus|
|Deployment Approval|GitHub Environments|
|Rollback|Previous Container Image|

這是額外的 Side Project 擴充方向，需要另外核准第三方依賴、Cloud Credentials 及部署成本，不是原本 Interview 題目的要求。

### **完整 Production Lifecycle**
![[Pasted image 20261210121120.png]]
![[Pasted image 20261210121141.png]]

GitHub Actions 可以透過 Deployment Environments 設定 Approval、Branch Restrictions 及其他 Deployment Protection Rules，但具體功能會受到 GitHub Plan 和 Repository 可見性影響。


## **10.4 Production Monitoring 要觀察什麼？**

對 Inventory Packing API，可以使用：

|Metric|用途|
|---|---|
|Request Success Rate|API 是否正常|
|Error Rate|Solver 或 Input Validation 錯誤|
|P50 / P95 / P99 Latency|實際服務效能|
|Items per Second|Packing Throughput|
|Memory Usage|大型 Dataset 的成本|
|Average Box Count|裝箱品質|
|Capacity Utilization|空間利用率|
|Invalid Packing Count|正確性違規|
|Deployment Failure Rate|Release 品質|
|Revert Rate|新變更是否經常需要撤回|

假設新版 Solver 上線後，P95 Latency 增加了三倍，Monitoring System 可以發出 Alert。

接著 Agent 取得對應的 Logs、Metrics 和版本資訊，協助分析 Root Cause，再由獲准的人員決定修復或 Rollback。

這才是完整的 Production Feedback Loop。

# **Part 11. 多 Agent 同時使用 Codex、Claude 和 Copilot 的進階做法**

如果你未來想展示更完整的 Multi-Agent Collaboration 能力，可以採用以下架構：
![[Pasted image 20261210121223.png]]

但當多個 Agent 都有寫入權限時，需要額外處理 Git Worktrees。

## **Git Worktree 的用途**

假設兩個 Agent 同時在同一資料夾修改 `solver.py`：

```
Agent A → 修改 solver.py
Agent B → 同時修改 solver.py
```

可能發生：
- 互相覆蓋程式碼。
- Git Index 被同時修改。
- 測試執行時讀到尚未完成的檔案。
- 一個 Agent 撤回另一個 Agent 的修改。

Worktree 可以為不同 Agent 提供獨立的工作目錄。

例如在新 Repository 中執行：
```
git worktree add -b feat/inventory-fix "..\inventory-agent" main

git worktree add -b feat/solver-tests "..\testing-agent" main
```

目錄會類似：
```
D:\others\[ AI coding ]\
├── inventory-packer-agentic\
├── inventory-agent\
└── testing-agent\
```

各 Agent 分別在不同 Branch 與工作目錄開發。

最終由 Human 或 Main Agent 檢查、整合這些 Branch。

不過對 Inventory Packer，我仍建議按照依賴順序先修 Inventory，再完成 Solver。Worktree 應用於可真正平行的工作，而不是為了讓 Multi-Agent 看起來複雜而強行平行化。

# **Part 12. 如果想讓 AI Agent 自動完成整道題目，最簡單的方法**

上面是完整的工程化流程，但你不需要第一次就建立所有 Agent 設定、MCP、CI 和 Cloud Infrastructure。

假設你現在已經在獨立的 `inventory-packer-agentic` 專案中，並準備好 `AGENTS.md` 及 `docs/REQUIREMENTS.md`。

啟動 Codex：

```
codex --sandbox workspace-write
```

接著直接使用以下 Master Prompt。

```
Act as the primary engineering agent responsible
for completing the Inventory Packer project.

Use AGENTS.md as the project instructions and
docs/REQUIREMENTS.md as the source of truth.

Follow this workflow:

PHASE 1: DISCOVERY
- Inspect the codebase and existing tests.
- Run the baseline tests.
- Identify defects, missing features, and risks.

PHASE 2: PLANNING
- Produce an implementation plan.
- Define testable acceptance criteria.
- Compare algorithm and data structure options.
- Stop for my approval.

PHASE 3: IMPLEMENTATION
- Reproduce and fix inventory defects.
- Implement Solver.pack().
- Add necessary regression tests.
- Run targeted correctness tests.

PHASE 4: OPTIMIZATION
- Identify the performance bottleneck.
- Optimize the solver without weakening tests.
- Verify all original performance requirements.

PHASE 5: INDEPENDENT VERIFICATION
- Delegate verification to a read-only test agent.
- Delegate review to a read-only review agent.
- Inspect actual test evidence and code changes.

PHASE 6: REPAIR
- Fix confirmed defects and review findings.
- Repeat tests and review.
- Limit repair attempts to three iterations.

PHASE 7: DELIVERY
- Prepare a final change summary.
- Report test results and benchmark results.
- Report complexity and known limitations.
- Prepare a pull request description.

Constraints:
- Preserve existing public interfaces.
- Never weaken tests or acceptance criteria.
- Do not introduce dependencies without approval.
- Do not access external services without approval.
- Do not commit, push, merge, or deploy automatically.

Use subagents for independent analysis and review
when supported and beneficial.

Do not claim success without verification evidence.

Begin with Phase 1 and Phase 2 only.
```

這個 Prompt 對應的 Agent Workflow 是：
```
Requirements
    ↓
Autonomous Discovery
    ↓
Planning
    ↓
Human Approval
    ↓
Autonomous Implementation
    ↓
Testing
    ↓
Independent Review
    ↓
Repair Loop
    ↓
Final Report
    ↓
Human Approval
```

如果你未來對流程更熟悉，就可以把這份 Master Prompt 轉換成可重複使用的 Skill，例如：
```
.agents/skills/implement-feature/SKILL.md
```

之後每次只需要說：
```
$implement-feature

Implement the requirements in GitHub Issue #17.
```

Agent 就能根據既定 Workflow 開始工作。

# **Part 13. 哪些技術最值得你現在練習？**

**針對 Inventory Packer 的學習優先程度**

AGENTS.md / Context Engineering   5/5
建立跨工具共用的專案規範

Unit / Integration / Regression Tests   5/5
提供可客觀驗證的正確性證據

AI Code Review   5/5
將 Implementation 與 Review 分離

Harness Engineering   5/5
建立可執行、可驗證、可限制的 Agent 環境

Git / Branch / PR / CI   5/5
完整工程交付能力

Skills   4/5
將常用工作流程標準化

Multi-agent / Subagents   4/5
平行分析、獨立驗證與分工

MCP   3/5
連接 Issue、PR、Docs 與外部工具

CD / Monitoring   3/5
將演算法擴充為服務後實作

Vector Database RAG   1/5
目前的 Repository 規模不需要

以上是針對此專案的建議優先程度，不是整個 AI 產業的技術重要性排名。

## **建議分成四次實作練習**

|練習|使用工具|目標|
|---|---|---|
|Practice 1|Codex + unittest + Git Diff|人類主導 AI-assisted Interview|
|Practice 2|Codex + AGENTS.md + Skills|系統化單一 Agent 開發|
|Practice 3|Codex Main Agent + Subagents|Multi-agent Planning、Coding、Testing、Review|
|Practice 4|GitHub + Actions + Docker + API|完整 AI-assisted Software Engineering Lifecycle|

**AI Engineering 實作學習計畫**

## **0****/19**

**Level 1 — Human-led Coding**
理解原始 Inventory Packer
完成 Bug Fix 與 Regression Tests
實作並最佳化 Solver
使用 Codex 進行 Code Review

**Level 2 — Systematic Agent**
建立獨立 Git Repository
建立 Requirements 與 Acceptance Criteria
建立 AGENTS.md
建立可重用的 Skills
完成 Autonomous Agent Workflow

**Level 3 — Multi-Agent Engineering**
建立 Planner Agent
建立 Tester Agent
建立 Reviewer Agent
完成 Independent Review
完成有迭代限制的 Repair Loop

**Level 4 — Engineering Lifecycle**
建立 GitHub Issue 與 Feature Branch
建立 GitHub Actions CI
建立 PR 與 Required Checks
擴充 REST API 與 Docker
建立 Staging、Approval、Monitoring 與 Rollback


# **Part 14. 官方技術文件與進階學習資源**

這幾份是特別值得閱讀的第一手技術資料。

|技術|官方文件|
|---|---|
|Harness Engineering|[OpenAI — Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/?utm_source=chatgpt.com)|
|Codex Instructions|[Custom instructions with AGENTS.md](https://developers.openai.com/codex/guides/agents-md?utm_source=chatgpt.com)|
|Codex Skills|[Agent Skills](https://developers.openai.com/codex/skills?utm_source=chatgpt.com)|
|Codex Multi-agent|[Subagents](https://developers.openai.com/codex/multi-agent?utm_source=chatgpt.com)|
|MCP|[Codex MCP Integration](https://developers.openai.com/codex/mcp?utm_source=chatgpt.com)|
|Claude Instructions|[How Claude remembers your project](https://code.claude.com/docs/en/memory?utm_source=chatgpt.com)|
|Agentic Development Workflow|[Iterating Development Workflows with Codex](https://developers.openai.com/cookbook/examples/codex/iterating-development-workflows-with-codex?utm_source=chatgpt.com)|
|Agent Repair Loop|[Build iterative repair loops with Codex](https://developers.openai.com/cookbook/examples/codex/build_iterative_repair_loops_with_codex?utm_source=chatgpt.com)|
|GitHub CI|[Building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python?utm_source=chatgpt.com)|
|Copilot Review|[GitHub Copilot Code Review](https://docs.github.com/en/copilot/concepts/agents/code-review?utm_source=chatgpt.com)|
|Codex 原始碼|[GitHub — openai/codex](https://github.com/openai/codex?utm_source=chatgpt.com)|
|Agent Skills 題庫|[GitHub — openai/skills](https://github.com/openai/skills?utm_source=chatgpt.com)|

其中第一篇 Harness Engineering 文章，以及 Iterating Development Workflows with Codex，最符合你目前想理解的系統化 AI Coding 方向。

以上教學中的設定檔、Agent Prompt 與 CI YAML 是針對你目前題目設計的參考實作。我已核對相關工具的公開文件，但沒有在你的 Windows 筆電實際建立新 Repository、啟動 Agents 或執行 CI，因此仍需依你本地安裝的 Codex 版本驗證。

# **最後總結**

你現在應該將 AI Coding 理解成三個層次，而不是只理解成「用 AI 寫程式」。

**1. AI Coding**
人類提供 Prompt，AI 協助產生程式碼。

**2. Agentic Coding**
AI Agent 自行閱讀、規劃、修改、測試與除錯，人類主導重要技術決策。

**3. Agentic Software Engineering**
人類建立 Requirements、Context、Skills、Harness、Quality Gates 與工程架構，讓一個或多個 Agent 在可控制、可驗證的環境內完成完整的 Software Development Lifecycle。

以你要準備 Senior Software Engineer、Senior AI Engineer 的目標來說，我認為最有價值的 Side Project 不只是把 Inventory Packer 的 25 個 Tests 全部做對。

而是把它改造成一個真正的 **Agentic Software Engineering Reference Repository**，可以展示：

- 如何將 Requirement 轉換成 Acceptance Criteria。
- 如何建立 AGENTS.md、Skills 與 Harness。
- 如何讓 Coding Agent 自主實作並執行測試。
- 如何讓 Independent Agents 進行驗證及 Code Review。
- 如何使用 Git、PR、CI/CD 與 Security Checks 管理品質。
- 如何量化 Agent 的 Task Success Rate、Token Cost、執行時間、修復次數及人類介入次數。

最後再以相同的題目比較 Manual Coding、Human-led Agentic Coding、Single-agent Autonomous Coding 和 Multi-agent Coding 的實際結果。

**這樣你展示的就不只是會使用 Codex 或 Claude，而是有能力設計、建立、管理及最佳化一套 AI-assisted Software Engineering System。**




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
![[Pasted image 20261209091010.png|315]]

有一個很重要的地方：**建議不要直接修改** `problems/03_inventory_packer` **裡面的原始題目。**

Repository 已經提供 `session.py`，會建立一份新的工作複本到 `workspace/03_inventory_packer`。這樣即使 Codex 修改錯誤，你仍然可以重新開始，而不用重新 Clone Repository。

## **Step 3：選擇 Practice Mode，而不是 Interview Mode**

Repository 提供兩種模式。

|模式|Codex 的角色|適合情境|
|---|---|---|
|Practice Mode|你的 AI Coding Assistant|初學者、練習 AI 協作|
|Interview Mode|AI 面試官，限制提示、追問與評分|已經熟悉流程後的正式模擬|

這次我們使用 **Practice Mode**，而且會練習在 ASK MODE 和 EDIT MODE 之間切換。Repository 的 `AGENTS.md` 規定，Agent 一開始只提供分析與建議，直到候選人明確說 `edit mode`，才可以修改指定的題目檔案。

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
![[Pasted image 20261210121913.png]]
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
![[Pasted image 20261210122025.png]]

Solver 預期的 Output 不是 Box 數量，也不是每個 Box 的重量，而是：
```python
[    
	["anvil", "egg"],    
	["fan", "dish"],    
	["globe", "book"],    
	["cup"]
]
```

每個 Box 是一個 `List[str]`，整體是 `List[List[str]]`。

要注意：Bin Packing 的最佳解是 NP-hard Problem，但這題沒有要求一定找到數學上的最佳解，只要符合 Packing Constraints 和測試設定的箱數限制即可。

這就是為什麼我們之後可以使用 Greedy Algorithm，而不需要使用 DFS + Backtracking 搜尋所有排列組合。

## **Step 9：讓 Codex 協助閱讀 Codebase**

在 Codex 輸入以下 Prompt。

**Prompt 01 — Understand the codebase**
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
![[Pasted image 20261210122152.png]]
![[Pasted image 20261210122210.png]]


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
![[Pasted image 20261210122315.png]]

依據公開原始碼推導的預期輸出，紅色標示值得調查的地方，並非你的電腦實際執行截圖。

你可以看到幾個可疑地方：
第一，重量為 0 的 `ghost` 居然被加入 Inventory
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

**Inventory Tests**   8 / 8 PASS
**Solver Tests**   0 / 5 PASS

預期初始狀態：13 個啟用的測試，8 個通過、3 個 Assertion Failures、2 個 Errors。

為什麼 Inventory Tests 全部通過，但 Inventory 仍然有 Bug？因為現有啟用的 Tests 沒有涵蓋所有 Edge Cases。有四個可以抓出 Bug 的測試被 Comment Out。這也是實際 Software Engineering 中非常重要的觀念：

**All tests passed 不代表程式沒有 Bug，只代表目前執行的測試沒有發現 Bug。**


## **Step 13：向面試官說明目前理解的結果**

你可以在真實面試中用英文說：

> I've reviewed the codebase and established a baseline by running the demo and the existing tests. The Inventory class handles item validation and ordering, while Solver.pack is responsible for bin packing. The existing inventory tests pass, but the demo suggests issues with zero-weight validation and tie-breaking. The solver failures are expected because pack is not implemented yet.

這樣面試官知道你不是單純讓 AI 讀完程式，而是真的理解目前的程式狀態。

# **Part 4. Phase 2 — Debugging（找出並修正兩個 Bug）**

**目標時間：第 8–18 分鐘**

這個階段我們使用：
Reproduce ->Diagnose ->Fix -> Verify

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

### **第一個 Test 為什麼是 False？**

```
inventory.add_item("feather", 0)
```

雖然 README 只說 Integer Weight，但 `test_rejects_zero_weight` 明確表示重量為 0 的物品應被拒絕。所以預期 `add_item()` 回傳 `False`，Inventory 裡也不應該有該物品。

### **第二個 Test 為什麼是 1？**

輸入資料：
```python
[    
	("anvil", 9),   
	("ghost", 0),    
	("hat", -2),    
	("anvil", 1)
]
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
![[Pasted image 20261210122615.png]]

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

## **Step 17：執行新增的 Inventory Tests**

在 Terminal 3：
```
python -m unittest discover -s src -p "test_inventory.py" -v
```

現在只執行 Inventory Tests，不需要同時處理 Solver 的錯誤。

預期結果：
![[Pasted image 20261210122730.png]]

這裡特別值得注意：**雖然有四個測試失敗，但並不代表有四個 Bug。**

事實上，四個測試失敗是由兩個 Root Causes 所造成。
![[Pasted image 20261210122747.png]]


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

現在 Inventory 已經正常運作，接下來要完成真正的裝箱演算法。這個階段先追求 Correctness，再追求 Performance。不要一開始就要求 Codex 使用最複雜的資料結構。

## **Step 21：閱讀 Solver Interface**

開啟 `src/solver.py`。目前 `Solver` 的建構函式已經提供 `Inventory`，而 `pack()` 尚未實作。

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
![[Pasted image 20261210123012.png]]

小物品如果太早放在一起，可能導致後面的大物品無法有效利用箱子的剩餘容量。先處理大物品，再用小物品填補剩餘空間，就是 FFD 的主要觀念。

## **Step 24：啟用其他 Correctness Tests**

開啟 `src/test_solver.py`。除了原本五個測試之外，還有四個尚未啟用的 Correctness Tests。

|Test|Expected Count|推導方式|
|---|---|---|
|`test_example_box_count`|4|總重量 31，Capacity 10|
|`test_decreasing_order_matters`|3|三組 6 + 4|
|`test_exact_fit_boxes`|2|四個 5，每箱可放兩個|
|`test_small_file`|6|總重量 58，Capacity 10，存在合法的六箱裝法|

其中 `test_small_file` 的資料來自 `data/items_small.txt`。我查閱了公開資料檔，12 個物品的重量如下：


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

```python
from inventory import Inventory

class Solver:
    def __init__(self, inventory: Inventory):
        self.inventory = inventory

    def pack(self, capacity):
        items = self.inventory.items_by_weight()

        boxes = []
        remaining = []

        for item in items:
            if item.weight > capacity:
                raise ValueError(
                    f"{item.name} exceeds box capacity"
                )

            placed = False

            for i in range(len(boxes)):
                if remaining[i] >= item.weight:
                    boxes[i].append(item.name)
                    remaining[i] -= item.weight
                    placed = True
                    break

            if not placed:
                boxes.append([item.name])
                remaining.append(
                    capacity - item.weight
                )

        return boxes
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

Inventory Tests   12 / 12 PASS
Solver Correctness   9 / 9 PASS

**Total**    **21 / 21**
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

![[Pasted image 20261210123630.png|351]]

空間複雜度為 O(n)，包含排序後的物品、箱子與剩餘容量資訊。

你應該已經能預測：這個版本可以通過小型測試，但當資料量達到 200,000 Items 時，就可能嚴重超時。

# **Part 6. Phase 4 — Optimization（效能最佳化）**

**目標時間：第 30–45 分鐘**

這是整場面試最能展現 Algorithm、Data Structure 與 AI Collaboration 能力的階段。因為前面只是把問題做對，現在需要把問題做快。

## **Step 30：閱讀 Timed Tests**

打開 `src/test_solver.py`，找到：
```
class TestSolverSpeed(unittest.TestCase):
```

公開版本提供四個效能測試，要求如下：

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

順序為：
```
第 1 次 → Medium (2,000)
第 2 次 → Large (40,000)
第 3 次 → Huge (200,000)
第 4 次 → Wide (20,000)
```

原本的 FFD Baseline 很可能可以通過 Medium，但無法在時間限制內完成 Large 或 Huge。如果 Large 已經明顯超時，就可以停止測試並開始最佳化，不需要讓平方級演算法繼續跑完 Huge Test。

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
![[Pasted image 20261210123858.png]]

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
![[Pasted image 20261210123947.png]]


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

```python
from inventory import Inventory

class Solver:
    def __init__(self, inventory: Inventory):
        self.inventory = inventory

    def pack(self, capacity):

        # Step 1: Sort items by descending weight.
        items = self.inventory.items_by_weight()

        if not items:
            return []

        # Since items are sorted, the first item
        # has the maximum weight.
        if items[0].weight > capacity:
            raise ValueError("Item exceeds box capacity")

        # Step 2: Initialize the segment tree.
        n = len(items)

        size = 1 << (n - 1).bit_length()

        tree = [0] * (2 * size)

        boxes = []

        # Step 3: Pack each item.
        for item in items:

            w = item.weight

            # Step 4: Create a new box if no
            # existing box can accommodate the item.
            if tree[1] < w:

                idx = len(boxes)

                boxes.append([item.name])

                remaining = capacity - w

            else:

                # Step 5: Find the leftmost box
                # with sufficient remaining capacity.
                node = 1

                while node < size:

                    left = node * 2

                    if tree[left] >= w:
                        node = left
                    else:
                        node = left + 1

                idx = node - size

                boxes[idx].append(item.name)

                remaining = tree[node] - w

            # Step 6: Update the corresponding leaf.
            node = size + idx

            tree[node] = remaining

            # Step 7: Update ancestors.
            while node > 1:

                node //= 2

                a = tree[node * 2]
                b = tree[node * 2 + 1]

                new_max = a if a >= b else b

                # If the maximum did not change,
                # ancestors will not change either.
                if tree[node] == new_max:
                    break

                tree[node] = new_max

        return boxes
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

因為 First Fit 要求找到 Index 最小的合法箱子。如果左子樹存在可以容納物品的箱子，就不需要查看右子樹。每次只選擇一個方向，所以搜尋複雜度為O(log n) 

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

**但需要注意：** 這是我在獨立環境執行重建測試資料得到的結果，不是直接在你的 Windows 筆電執行整套原始 unittest。你的 CPU、Python 版本及其他背景程式都可能影響結果，尤其 Huge Test 距離一秒限制已經比較近。

## **Step 41：如果你的筆電仍無法通過 Huge Test 怎麼辦？**

假設在你的電腦得到：
```
FAIL: test_huge_200000_items

AssertionError:
1.35 not less than 1.0
```
不要請 Codex 把 `expected_time` 從 1.0 改成 2.0。那不是最佳化，而是降低驗收標準。應該繼續分析。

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

```python
def pack(self, capacity):

    items = self.inventory.items_by_weight()

    boxes = []
    buckets = {}

    # Bit r indicates whether there is a box
    # with remaining capacity r.
    mask = 0

    for item in items:

        w = item.weight

        if w > capacity:
            raise ValueError("Item exceeds box capacity")

        # Remove capacities smaller than w.
        eligible = mask >> w

        if eligible:

            # Find the smallest available capacity.
            offset = (
                (eligible & -eligible).bit_length() - 1
            )

            remaining = w + offset

            group = buckets[remaining]

            idx = group.pop()

            if not group:
                del buckets[remaining]
                mask &= ~(1 << remaining)

        else:

            idx = len(boxes)
            boxes.append([])

            remaining = capacity

        boxes[idx].append(item.name)

        new_remaining = remaining - w

        if new_remaining > 0:

            if new_remaining not in buckets:

                buckets[new_remaining] = []

                mask |= 1 << new_remaining

            buckets[new_remaining].append(idx)

    return boxes
```

它使用的是 Best Fit Decreasing，而不是 First Fit Decreasing。

其核心概念是利用 Bit Operations 快速找到大於等於物品重量的最小可用容量。我也在相同的重建資料上測試了這個方法，四個效能資料集都通過箱數要求。兩種參考實作的單次執行時間。小型測試容易受到環境波動影響，不能當成嚴謹的效能 Benchmark。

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

Inventory:   **12/12**
Correctness:   **9/9**
Performance:    **4/4**

**Expected Final Result**:    **25 / 25**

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

這一步的重點是訓練你建立 AI Code Review Workflow。Codex 生成程式碼之後，不代表你應該直接接受它的所有修改。如果 Codex 提出新的問題，要先自己確認是不是實際問題，再決定要不要修正。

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

找到檔案下半部的評分 Prompt，複製到**原本與你協作的同一個 Codex Session**。不要另外開一個新的 Codex Session 評分，因為新的 Session 不一定知道你在前 50 分鐘如何分析、決策和使用 AI。Repository 的評估主要包含六個維度，每項最高四分。

**AI Coding Interview 自我評分表**

Total Score:  **6** **/ 24**
Average:   **1.0** **/ 4**

Code Comprehension能否理解現有架構:   1
Debugging能否定位 Root Cause:   1
Implementation能否實作正確功能:   1
Optimization能否改善演算法複雜度:   1
AI Usage能否有效使用並驗證 AI:  1
Communication能否說明自己的技術決策:   1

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
![[Pasted image 20261210124743.png]]
這套流程其實和你未來在科技公司使用 AI Agent 開發 Production Software 非常相似，只是正式面試把時間壓縮成 50–60 分鐘。

# **Part 13. 完整 50 分鐘 Interview Checklist**

你可以將下面的 Checklist 當成未來練習其他九道題目的通用 Template。

**Interview Progress**   **0** **/ 25**

Comprehension
00–08 min
	閱讀 README 與 Requirements
	請 Codex 說明 Codebase
	執行 Demo
	執行 Baseline Tests
	說明目前已知問題

Debugging
08–18 min
	自己推導 Expected Values
	啟用相關 Unit Tests
	重現 Bug
	分析 Root Causes
	執行 Minimal Fix 並驗證

Implementation
18–30 min
	比較可能的演算法
	提出自己的 Implementation Plan
	使用 Codex 實作 Baseline
	Review 產生的程式碼
	通過所有 Correctness Tests

Optimization
30–45 min
	逐一啟用 Timed Tests
	定位 Performance Bottleneck
	選擇適當的 Data Structure
	實作並驗證最佳化演算法
	通過全部 Performance Tests

Final Review
45–50 min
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
![[Pasted image 20261210125023.png]]

以你原本正在準備 Blind 75、NeetCode 150，以及 Senior Software Engineer、AI Engineer、Computer Vision Engineer 面試的方向來說，這個 Repository 很適合補足傳統 LeetCode 沒有涵蓋的工程實作能力。

我建議你將這次 `03_inventory_packer` 視為建立 AI-assisted Coding Workflow 的第一個完整練習。之後用同樣的方法練習 Task Scheduler（Graph / Topological Sort）、Route Planner（Graph / Pathfinding）、Log Analyzer 等其他題目。

**最終目標不是記住這十二個 Prompt，而是培養一種能力：當面試官交給你任何陌生的 Codebase，你都能在有限時間內，有系統地利用 AI 工具理解、實作、最佳化、驗證並交付可靠的程式碼。**




#### readme.md等也都算是hardness的一部分?
```
所以假設我現在就是AI coding interview的受試者, 而AI coding interview的題目就是ai-coding-interview-practice github(https://github.com/azizu06/ai-coding-interview-practice)的03_inventory_packer題目. 

請看以下的說法是否正確並更具體的解釋(先以介紹給初學者的方式, 並具體舉三個例子說明, 再以介紹給senior engineer的方式講解細節)以下概念: 

所以當user輸入prompt之後由harness負責搭建執行任務的環境選擇工具等(譬如python environment, 調用library, 讀取檔案..), 所以像readme.md, test_solver.py等也都算是hardness的一部分? 或者說除了user輸入的prompt之外, 有哪些不是hardness? 

"當 Agent 一再犯同類型錯誤時，不應只是不斷修改 Prompt，也應思考是否缺少能自動發現或阻止這種錯誤的 Harness"例如，Codex 如果經常忘記測試 Overweight Item，最好的改善不只是提醒它，而是新增永久性的 Regression Test。這講法是否正確, 所以看起來harness像是一個plan可以決定要做哪些test, 但我看之前的skill.md的example更像是plan, 所以我還是不清楚skills跟harness的差別: 
---
name: bug-fix
description: >
  Reproduce and fix confirmed bugs with
  regression tests and minimal code changes.
---

# Bug Fix Workflow

## Step 1: Understand
Read the requirement and relevant source files.
Identify the expected and actual behavior.

## Step 2: Reproduce
Create or enable a regression test.
Run the test and confirm that it fails
for the expected reason.

## Step 3: Diagnose
Identify the root cause.
Do not edit unrelated code.

## Step 4: Fix
Apply the smallest reasonable fix.
Do not weaken existing tests.

## Step 5: Verify
Run the targeted regression tests.
Run the relevant unit test suite.

## Step 6: Review
Inspect the code diff.

Report:
- Root cause
- Modified files
- Test commands
- Actual test results
- Remaining risks
```
你對「Agent 一再犯錯時，應該加 Harness 而不是改 Prompt」的理解是**完全正確且非常進階的**！這正是 AI 軟體工程（AI-Assisted Software Engineering）的核心精神：**用確定性的機制（Harness/Tests）來防堵 AI 的不確定性（幻覺）**。

不過，你對 Harness、Skill 以及它們與 `README.md`、`test_solver.py` 之間的邊界有一點混淆。我們將這套概念拆解，先用白話與三個具體例子說明，再切換到 Senior Engineer 的底層視角。

### 一、 給初學者的白話解析與具體例子

你可以把 AI 想像成一個**聰明但容易分心的新手廚師**，而你（Developer）是餐廳經理。

- **Prompt（提示詞）**：你口頭對廚師說的指示（「今天做牛肉麵，不要太鹹」）。
    
- **Context（上下文）**：食譜、菜單、食材清單。`**README.md**` **和原始碼** `**inventory.py**` **屬於這裡。** 它們只是「文字資訊」，不會自己動起來。
    
- **Skill（技能/SOP）**：餐廳的標準作業流程。例如你貼的那個 YAML 檔案，它規定廚師必須「1. 讀菜單 → 2. 試做 → 3. 找問題 → 4. 修正」。它是一份**寫給 AI 看的工作計畫表**。
    
- **Harness（測試線束/執行環境）**：廚房裡的**烤箱定時器、溫度計、毒物檢測儀**。它是會「執行並給出絕對結果（Pass/Fail）」的自動化設施。`**tools/run.py**`**、**`**test_solver.py**`**、Python 執行環境屬於這裡。**
    

**什麼不是 Harness？** 只要是「純文字、不能執行、單純給 AI 讀取理解」的東西，就不是 Harness（如 `README.md`、你的 Prompt、`AGENTS.md`、Skill 定義檔）。 只要是「負責跑程式、檢查對錯、量測時間、回傳紅綠燈結果」的基礎設施，就是 Harness。

#### 三個具體例子（以 `03_inventory_packer` 為例）

**例子 1：修復預設 Bug（區分 Skill 與 Harness）**

- **情境**：`inventory.py` 裡算總重量的邏輯寫錯了。
    
- **Skill 的作用**：AI 依照你定義的 `Bug Fix Workflow`，執行到 Step 2，知道自己應該先去跑測試。
    
- **Harness 的作用**：AI 呼叫了 `python -m unittest`。這個**測試引擎（Harness）** 跑完後，無情地噴出紅字 `AssertionError: Total weight is 15, expected 10`。
    
- **結論**：Skill 告訴 AI「該做什麼」，Harness 給 AI「客觀的對錯回饋」。
    

**例子 2：解決 AI 忘記檢查「物品超重」的問題（加 Harness，不改 Prompt）**

- **情境**：你讓 AI 寫 `pack()`，但 AI 老是忘記判斷「單一物品重量是否大於箱子容量」，導致塞爆。
    
- **錯誤的做法（狂改 Prompt）**：你在 Prompt 裡加上「請務必、絕對、千萬要記得檢查超重物品！如果沒檢查我會生氣！」（AI 下次還是可能會忘記）。
    
- **正確的做法（加 Harness）**：你在 `test_solver.py` 裡加一個 `def test_overweight_item_should_be_rejected()`。這就是你說的**增加永久性的 Regression Test**。現在，測試環境（Harness）多了這道關卡，AI 只要寫錯，Harness 就會直接賞它一個 Error，逼它修到過為止。
    

**例子 3：效能優化（Harness 作為防護網）**

- **情境**：你請 AI 把 `solver.py` 的時間複雜度從 $O(N^2)$ 優化到 $O(N \log N)$。
    
- **現象**：AI 寫出了一個超快但邏輯全錯的演算法（把高價值物品丟掉了）。
    
- **Harness 的防護**：因為你有 `tools/run.py timed` 這個 Harness 罩著，它不僅測時間，還會檢查打包結果是否合法。Harness 攔截了這個錯誤，把 AI 擋在門外，確保「優化不能犧牲正確性」。
    

### 二、 給 Senior Engineer 的底層架構解析

對於 Senior Engineer 來說，理解這些名詞要從 **Agentic Workflow（代理工作流）** 與 **Evaluation-Driven Development（評估驅動開發）** 的底層邏輯切入。

**1. Skill (Cognitive Architecture / 狀態機)** 你貼的那個 YAML 格式的 `# Bug Fix Workflow`，本質上是一個 **State Machine（狀態機）** 或是 **Chain-of-Thought (CoT) 的約束框架**。

- **作用**：LLM 本身是自迴歸模型（Auto-regressive），它只會預測下一個字，沒有規劃能力。Skill 的作用是把複雜任務（修 Bug）強制切分成 Step 1 到 Step 6。
    
- **與 Harness 的關係**：Skill 負責「發號施令」（Control Flow）。當 Skill 走到 "Step 2: Run the test" 時，它會透過 Tool Calling / MCP 向外呼叫，把執行權交給 Harness。
    

**2. Harness (Execution & Evaluation Environment)** Harness 在 AI 系統工程中（例如 Google 的 Harness2 架構），指的是 **Sandbox Execution + Evaluation Loop（沙盒執行與評估迴圈）**。

- **組成要件**：
    
    - **Runtime**：隔離的 Python 環境、`tools/session.py`。
        
    - **Test Runner**：`unittest`、`pytest`、`tools/run.py`。
        
    - **Oracles (判定機)**：`test_solver.py` 裡面定義的 `assert` 邏輯。
        
    
- **Propose-Probe-Compose 模式**：AI 提出程式碼（Propose），丟進 Harness 進行探測運行（Probe），Harness 將 STDOUT/STDERR 與 Pass/Fail 狀態回傳，AI 根據回饋重新組合修正（Compose）。
    

**3. 為什麼「加 Harness 遠勝於修改 Prompt」是真理？** 這涉及到 LLM 的 **Stochasticity（隨機性）與 Context Window Degradation（上下文衰退）**。

- **Prompt 的極限**：人類工程師常犯的錯，是把邊界條件（Edge cases）全寫進 Prompt（例如「注意重量、注意空陣列、注意型別」）。這會導致 Attention 機制失焦，Instruction 越長，LLM 越容易出現「Lost in the middle」現象，依然會犯錯。
    
- **Harness 的優勢（Deterministic Guardrails）**：Regression Test（回歸測試）是確定性的（Deterministic）。把約束條件從 Prompt 轉移到 Test Code（Harness）中，我們就不需要依賴 LLM 不穩定的注意力。我們依賴的是**編譯器和測試框架的鐵律**。
    
- **總結流程**：
    
    - 你的 YAML `Bug Fix Workflow`（Skill）告訴 AI：「你去跑測試，失敗了就修」。
        
    - 你的 `test_solver.py`（Harness）告訴 AI：「你具體在哪裡失敗了」。
        
    - 因此，當 AI 犯錯，我們不是去修改 Skill 叫它「想清楚再寫」，而是去 Harness 裡加一條 `test_edge_case()`，讓 Harness 用紅字強迫 AI 面對問題。



#### 甚麼叫做建立完整的 Code RAG System
```
所以假設我現在就是AI coding interview的受試者, 而AI coding interview的題目就是ai-coding-interview-practice github(https://github.com/azizu06/ai-coding-interview-practice)的03_inventory_packer題目. 

請看以下的說法是否正確並更具體的解釋(先以介紹給初學者的方式, 並具體舉三個例子說明, 再以介紹給senior engineer的方式講解細節)以下概念: 

甚麼叫做建立完整的 Code RAG System? 是指增加某些code file? or md file? or 步驟? 完整的 Code RAG System通常包括哪些部分? 所以是類似電腦內repo搜索引擎? 是否包括聯網找資料? 請多詳細解釋細節或具體技術

FAISS, Vector Database, Symbol Search, Code Index、Dependency Graph、Hybrid Retrieval各是甚麼?
```
關於「建立完整的 Code RAG System（程式碼檢索增強生成系統）」的想像，你的直覺「類似電腦內 repo 搜索引擎」是非常精準的！

但在具體實作上，它**絕對不是**單純新增幾個 `.md` 或 `.py` 檔案就能完成。它是一套獨立運作的**資料管線與檢索基礎設施**。在像 `03_inventory_packer` 這種只有不到 10 個檔案、總共幾百行程式碼的 50 分鐘面試題中，你**完全不需要** Code RAG（因為你可以把所有程式碼直接貼給 AI，不會超出 Token 限制）。

但如果是你在真實世界開發的數十萬行大型專案（例如涉及影像處理、UI 介面、演算法的複雜系統），你就無法把整個專案塞給 AI。這時就需要 Code RAG。

### 一、 什麼是完整的 Code RAG System？

#### 👶 給初學者的白話解析

你可以把 AI 當作一個記憶力極短暫、但非常聰明的外包工程師。如果你要他幫忙改程式，你不可能把整間公司的程式碼印成一座山丟給他。

Code RAG 系統就是這個外包工程師的**專屬超級秘書（智慧搜尋引擎）**。當 AI 說「我需要知道怎麼算重量」時，秘書會去程式碼山裡面，精準抽出那 2 頁相關的規則，遞給 AI 看。 它通常**不包含聯網找資料**（那是 Web RAG 或 Web Search Tool 的工作），Code RAG 專注於讓 AI 讀懂你們家**私有的 Repo**。

**具體 3 個運作例子（以** `**03_inventory_packer**` **擴充為大型專案來想像）：**

1. **AI 尋找模糊概念（語義搜尋）**： 你問 AI：「幫我寫一個檢查箱子是否裝滿的函數。」AI 不知道你原本寫的變數叫什麼，秘書（RAG）會去尋找跟「滿、容量、極限」意思相近的程式碼，並把 `inventory.py` 裡的 `bin.current_weight >= bin.max_capacity` 這段邏輯抽出來給 AI 參考。
    
2. **AI 順藤摸瓜（依賴圖搜尋）**： 你問 AI：「幫我優化 `solver.py` 裡的 `pack()`。」秘書發現 `pack()` 裡面呼叫了 `Item` 類別，秘書會自動把 `Item` 類別的定義也一起抽出來遞給 AI。如果沒這個動作，AI 就會瞎猜 `Item` 有哪些屬性而寫出 bug。
    
3. **AI 尋找確切函數（符號搜尋）**： 你問 AI：「為什麼 `test_medium_2000_items` 跑不過？」秘書會直接鎖定這個「確切的名字」，精準把這個測試函數的 10 行程式碼抓出來給 AI，一字不差。
    

#### 🧙‍♂️ 給 Senior Engineer 的底層架構解析

建立完整的 Code RAG System，實際上是建立一組 **Data Ingestion Pipeline (資料攝取管線)** 與 **Query Routing (查詢路由)** 系統。這正是目前 Cursor 或 GitHub Copilot 讀取 `@Codebase` 的底層機制。

一個完整的架構包含四個模組，而不是幾個檔案：

1. **Parsing & Chunking (解析與切塊)**：不能像純文字一樣按字數切斷（會切壞 function）。必須用 Tree-sitter 等工具，把程式碼解析成 AST（抽象語法樹），以 Class 或 Function 為單位進行切塊。
    
2. **Embedding & Indexing (向量化與索引)**：把切好的程式碼區塊送進 Embedding Model（如 OpenAI `text-embedding-3-small`）轉成高維度向量，並存入 Vector Database。
    
3. **Context Retrieval (上下文檢索)**：當 User 下達 Prompt 時，系統同時使用 Hybrid Retrieval（混合檢索）找出關聯的 Code Chunks。
    
4. **Prompt Injection (提示詞注入)**：把找出的 Code Chunks 依照重要性排序，安插到隱藏的 System Prompt 中，最後才把這包完整的 Context 送給 LLM（Codex/Claude 等）。
    

### 二、 核心技術名詞解釋

這六個名詞，就是構成上述「超級秘書」大腦與骨幹的技術元件。

#### 1. Vector Database (向量資料庫)

- **初學者**：一個專門存「感覺」跟「含義」的資料庫。一般的資料庫找「蘋果」，只會找到字面上有「蘋果」的資料；向量資料庫會連「香蕉」、「水果」都一起找出來，因為它們意思相近。
    
- **Senior**：專為儲存、管理和查詢高維度向量（Embeddings）最佳化的資料庫系統（例如 Milvus, Pinecone, ChromaDB）。它支援 KNN（K-Nearest Neighbors）或 ANN（Approximate Nearest Neighbors）演算法，用於計算 Query 向量與文檔向量之間的餘弦相似度（Cosine Similarity）。
    

#### 2. FAISS (Facebook AI Similarity Search)

- **初學者**：向量資料庫的「終極渦輪引擎」。它是臉書發明的一種極速搜尋技術，讓你在幾百萬筆資料中找相似意思時，不用一秒就能找到。
    
- **Senior**：這是一個由 Meta AI 開源的 C++ 函式庫（帶有 Python 綁定）。它不是一個完整的資料庫，而是一個極致優化的**底層索引與搜尋演算法庫**。它提供 HNSW、IVF 等索引結構，讓你在十億級別的向量空間中實現毫秒級的相似度比對。許多向量資料庫底層就是包裝 FAISS。
    

#### 3. Symbol Search (符號搜尋)

- **初學者**：就像書本後面的「專有名詞索引」。它只找程式碼裡具體被命名的東西（例如某個變數名稱、函數名稱、類別名稱），不找註解或一般文字。
    
- **Senior**：基於編譯器理論的精確檢索。透過 LSP（Language Server Protocol）或 ctags，精確定位變數宣告、函數定義（Definitions）與引用（References）。當 Query 明確提及 `calculateTotal()` 時，Symbol Search 能做到 $O(1)$ 或極低時間複雜度的精確命中，彌補語義搜尋容易失焦的缺點。
    

#### 4. Code Index (程式碼索引)

- **初學者**：整個軟體專案的地圖。地圖上標示了「客廳在哪裡（主程式）」、「廁所在哪裡（工具庫）」。
    
- **Senior**：專案靜態分析的元資料集合。它不只包含原始碼文字，還記錄了檔案結構、依賴關係、AST 節點位置、以及符號表。這通常在 RAG 的 Ingestion 階段由系統在背景預先建立，讓檢索階段有地圖可查。
    

#### 5. Dependency Graph (依賴圖)

- **初學者**：描述「誰需要誰」的人際關係網。例如：要執行「啟動車子」這個動作，依賴圖會告訴你它需要「鑰匙」、「引擎」和「汽油」。AI 如果要改「啟動車子」，RAG 就會看依賴圖，把這三個相關零件一起拿給 AI 參考。
    
- **Senior**：一個有向無環圖（DAG），節點是模組/類別/函數，邊（Edges）代表 `import` 或 `call` 的關係。在 Code RAG 中極為關鍵：當檢索命中 Node A 時，系統會透過 Dependency Graph 自動展開並拉取 Node B 與 Node C（即 A 的依賴項），確保 LLM 獲得的是一個能成功編譯的完整邏輯閉環。
    

#### 6. Hybrid Retrieval (混合檢索)

- **初學者**：雙管齊下的找法。同時派兩個人去找資料：一個人用「精確的關鍵字」找（字面對不對），另一個人用「語意感覺」找（意思近不近）。然後把兩人的結果綜合起來，給出最準確的答案。
    
- **Senior**：結合 **Keyword-based Search（如 BM25，基於 TF-IDF 的稀疏向量）** 與 **Semantic Search（基於 Embedding 的密集向量）** 的檢索策略。
    
    - _為什麼需要？_ 向量搜尋不擅長精確比對（例如搜尋特定的 UUID 或報錯的變數名稱 `tmp_idx_01`）；關鍵字搜尋不擅長概念匹配（如搜尋 "authentication"，但程式碼裡全寫 `login`）。
        
    - _作法_：兩邊各自跑檢索，最後利用 RRF (Reciprocal Rank Fusion) 演算法將兩邊的排名權重重新計算並融合，產生最終 Context，這是目前業界 Code RAG 準確率最高的標準做法。




#### AI Code Review：讓另一個 Agent 檢查實作?
```
所以假設我現在就是AI coding interview的受試者, 而AI coding interview的題目就是ai-coding-interview-practice github(https://github.com/azizu06/ai-coding-interview-practice)的03_inventory_packer題目. 

甚麼叫做AI Code Review：讓另一個 Agent 檢查實作? 如果我是使用Codex協助幫我修改03_inventory_packer的code內容, 那另外一個agent是指另外開一個Codex or claude? 或者要怎麼具體實作你說的讓另一個 Agent 檢查實作? 

在figure裡有看到將 Implementation 與 Review 分離, 然後Implementation Agent是用Codex：實作 FFD + Segment Tree, 接著是Git Diff / Test Results有分成AI Reviewer(Correctness、Edge Cases、Complexity)跟另一邊Automated Checks(Tests、Security、Static Analysis). 再接下來才是Human Review / Approval. 請詳細解釋Git Diff / Test Results部分

目前 Codex 已經有專門的 Code Review 功能，也可以將 Repository-specific Review Rules 記錄在 `AGENTS.md` 中. 請解釋如何開啟"Codex 已經有專門的 Code Review 功能"
```
在 AI 軟體工程中，「實作」與「審查」的分離是確保程式碼品質的黃金法則。這源自於 LLM（大型語言模型）一個致命的弱點：**確認偏誤（Confirmation Bias）**。如果同一個對話視窗裡的 AI 剛寫完一段 Code，你接著問它「這段 Code 有問題嗎？」，它幾乎總是會回答「這段程式碼非常完美」。

以下針對你提出的三個概念，詳細拆解實作細節與架構原理：

### 一、 什麼是「讓另一個 Agent 檢查實作」？具體怎麼做？

「另一個 Agent」在工程實踐中，指的是「另一個獨立的上下文（Context）與系統角色（System Prompt）」，而不是非得換一套 AI 模型。這稱為 **Actor-Critic（執行者-評論者）模式**。

在 `03_inventory_packer` 的解題情境中，具體實作有兩種常見方式：

1. **跨模型審查（最強力）**：
    
    - **實作方式**：你用 GitHub Copilot (Codex) 在 IDE 裡把 `solver.py` 寫完。接著，你打開 Claude (網頁版或 Claude Desktop)，把 `README.md`、`AGENTS.md` 以及你寫好的 `solver.py` 貼給 Claude。
        
    - **Prompt**：「你現在是嚴格的 Senior Staff Engineer。這是我用 Codex 寫的庫存打包邏輯。請不要重新寫一份，而是指出這份實作在邊界條件與時間複雜度上有什麼盲點。」
        
    - **為什麼有效**：不同模型的訓練資料與權重不同，Claude 通常在邏輯糾錯與安全審查上表現極佳，能抓出 Codex 瞎掰的細節。
        
    
2. **同模型、不同 Session（最常見）**：
    
    - **實作方式**：如果你只用 Codex（例如 GitHub Copilot Chat），你必須**開一個全新的 Chat 視窗（Clear Context）**。
        
    - **為什麼要開新視窗**：切斷 AI 「這是我剛剛寫的，所以我必須為它辯護」的上下文記憶。在新視窗中賦予它 Reviewer 的角色。
        
    

### 二、 架構圖解析：Git Diff / Test Results 的分流處理

你提到的這個架構（Implementation → Git Diff / Test Results → 分流為 AI Reviewer 與 Automated Checks → Human Review），正是目前矽谷科技巨頭實作 **AI CI/CD 管線**的標準設計。

當 Implementation Agent（Codex）寫完 FFD（First Fit Decreasing，降冪首適演算法）或 Segment Tree（線段樹優化）後，程式碼會被轉換為 **Git Diff（修改差異）**。接著進入兩條平行的檢查軌道：

#### 1. 右軌：Automated Checks（自動化檢查 / 確定性防線）

這就是我們前面提過的 Harness。它不具備「智慧」，但絕對精準。

- **Tests (測試)**：執行 `python tools/run.py 03` 裡的 `unittest` 與 `timed` 計時測試。它只告訴你：過（Pass）、不過（Fail）或超時（Timeout）。
    
- **Static Analysis (靜態分析)**：執行 Flake8 (抓語法錯誤)、MyPy (檢查 Type Hint 型別是否正確，例如 `Item` 物件有沒有被錯當成 `int` 操作)。
    
- **Security (資安)**：掃描有沒有把密碼寫死在 code 裡（如 Bandit 掃描器）。
    

#### 2. 左軌：AI Reviewer（AI 審查員 / 啟發式防線）

這是一個擁有獨立 System Prompt 的 AI Agent。**它的輸入是：Git Diff + Automated Checks 的執行報告**。它負責找出「雖然測試綠燈，但依然是爛扣」的問題：

- **Correctness (正確性)**：AI 會看 Diff 發現：「測試過了，但你的排序沒有寫 `reverse=True`。它變成 First Fit 而不是 First Fit Decreasing，這在隱藏測資中會導致使用過多箱子。」
    
- **Edge Cases (邊界條件)**：AI 會指出：「如果傳入的 `items` 陣列是空的，或者 `bin_capacity` 是 0，這段迴圈會噴 `ZeroDivisionError`，雖然現有測試沒測到這個。」
    
- **Complexity (複雜度)**：AI 會抓出隱藏效能殺手：「雖然你用了 Segment Tree，但你在每次更新節點時都做了一次 `list.copy()`，這讓你的時間複雜度退化回 $O(N^2)$。」
    

**交會點 (Human Review)**： 兩邊的報告會彙整成一份 Markdown，丟給人類（你）。你不需要一行一行看 Code，只需看 AI Reviewer 抓出的風險，決定要 Approve (通過) 還是 Reject (退回給 Codex 重寫)。

### 三、 如何開啟 Codex (Copilot) 的專門 Code Review 功能？

如果你在本地 IDE（如 VS Code）使用 GitHub Copilot（底層是 Codex 模型家族），它的「Review 功能」並不是一個神祕的按鈕，而是透過**指令（Slash Commands）與 Context 注入**來觸發的。

#### 步驟 1：定義 Repository-specific Review Rules (在 `AGENTS.md` 裡設定)

為了讓 Codex 知道怎麼審查，你需要在 `AGENTS.md`（或 GitHub Copilot 支援的 `.github/copilot-instructions.md` 或 工作區 `.cursorrules`）中加入專屬的審查條款。例如：

```
# Code Review Guidelines for 03_inventory_packer
When performing a code review using `/review`, you MUST check for the following:
1. **Time Complexity**: The `pack()` function must not exceed O(N log N). Warn if O(N^2) nested loops are detected over the items list.
2. **Immutability**: Ensure the domain classes (`Item`, `Bin`) in `inventory.py` are not mutated directly by the solver.
3. **Memory Allocation**: Warn against unnecessary large array allocations or deep copies during the bin packing loop.
```

#### 步驟 2：在 IDE 中觸發 Review

1. **選取差異（Git Diff）**：在 VS Code 的 Source Control 面板中，點擊你修改過的 `solver.py`，開啟 Diff 檢視（左邊舊扣、右邊新扣）。
    
2. **呼叫 Review Agent**：打開 Copilot Chat 面板。
    
3. **輸入 Review 指令**： 打上 `@workspace /review`（在某些版本中是直接輸入 `/review` 或 `/explain`）。
    
4. **發生了什麼事？**
    
    - Copilot 會把當前選取的 Git Diff 打包。
        
    - Copilot 會去搜尋並讀取你寫的 `AGENTS.md` 裡的 Review Guidelines。
        
    - 它會在 Chat 視窗中產出一份**沒有確認偏誤**的審查報告，條列你的演算法是否符合 $O(N \log N)$ 限制，並建議修改。




#### 四個 AI Coding 成熟度等級
```
所以假設我現在就是AI coding interview的受試者, 而AI coding interview的題目就是ai-coding-interview-practice github(https://github.com/azizu06/ai-coding-interview-practice)的03_inventory_packer題目. 

請具體描述以下面四個 AI Coding 成熟度等級: Level 1 — Prompt-based Coding, Level 2 — Human-led Agentic Coding, Level 3 — Systematic Agentic Engineering, Level 4 — Multi-Agent / Agent-first Engineering如果在工程上要解決或完成這需求03_inventory_packer題目, 要怎麼從頭建立及每個步驟並詳細解釋?
```
針對 `03_inventory_packer`（庫存打包問題），解決同一個需求時，AI Coding 成熟度的四個等級代表了從「純手工複製貼上」到「全自動軟體工廠」的演進。以下為你具體拆解在各個等級下，工程師與 AI 如何合作，以及從頭建立與執行的詳細步驟。

### Level 1 — Prompt-based Coding (對話驅動 / 複製貼上工程)

**核心概念**：AI 只是一個隔離的網頁大腦（如 ChatGPT/Claude Web UI）。人類是搬運工，負責複製程式碼、貼給 AI、再把結果貼回本地 IDE，人類負責啟動所有的測試。

**執行步驟**：

1. **讀取上下文**：你手動打開 `problems/03_inventory_packer/README.md`，複製所有文字，貼到網頁端對話框，說：「我要解這題」。
    
2. **尋找 Bug**：你打開 `src/inventory.py`（Domain class），複製整個檔案內容貼上：「這裡面有兩個 Bug，幫我找出來」。AI 回覆後，你手動在 IDE 裡修改。
    
3. **實作 Solver**：你複製 `src/solver.py` 貼給 AI，要求實作 `pack()` 函數（例如要求寫 First Fit Decreasing 演算法）。
    
4. **人工驗證與搬運錯誤**：你把 AI 寫好的 code 貼回 IDE。你在本地終端機手動輸入 `python tools/run.py 03`。如果噴出 `AssertionError` 或是 `TimeoutError`，你必須把 Terminal 的錯誤紅字複製起來，再貼回網頁給 AI：「它報錯了，請修復」。反覆此循環直到綠燈。
    
**痛點**：沒有 Context 記憶，AI 無法看見整個 repo，複製貼上極度耗時且容易貼錯位置。

![[Pasted image 20261210105618.png]]

### Level 2 — Human-led Agentic Coding (人類主導的代理輔助)

**核心概念**：AI 已經整合進你的 IDE（例如 Cursor、GitHub Copilot Chat）。AI 具備 `@workspace` 讀取專案目錄的能力，並能直接在編輯器中產生 Diff 供你一鍵 Apply。**你是主控大腦，決定何時讀題、何時寫扣、何時測試。**

**執行步驟**：

1. **建立專案規則**：確保目錄下有 `AGENTS.md` 或 `.cursorrules`，裡面寫明：「解題時不可偷看 `/solutions`，必須考慮時間複雜度」。
    
2. **IDE 內對話（Context Injection）**：你在 Cursor Chat 中輸入：`@problems/03_inventory_packer/README.md @src/inventory.py 請找出 inventory 裡面的 2 個 Bug 並直接套用修復。`
    
3. **人類把關 Diff**：AI 直接在你的 `inventory.py` 顯示 Git Diff。你檢視邏輯（例如確認它修正了總重量計算錯誤），點擊 "Accept"。
    
4. **推進下一步**：你手動在終端機跑 `python -m unittest`。確認綠燈後，你在 Chat 中下令：`@src/solver.py 請實作 pack()，使用降冪首適演算法 (FFD)。`
    
5. **人類主導效能調優**：你手動跑 `python tools/run.py 03 timed`，發現 2,000 筆資料超時。你再對 AI 說：「超時了，幫我引入 Segment Tree 或 Binary Search 來優化搜尋合適箱子的時間複雜度。」
    

**痛點**：你依然需要親自下達每一個指令（Propose）、親自按鈕跑測試（Probe），AI 不會自己糾錯。

### Level 3 — Systematic Agentic Engineering (系統化代理工程)

![[Pasted image 20261210105701.png]]

**核心概念**：引入 Harness（測試線束）與自主 Agent（如 Aider、Cline/Roo Code）。**測試框架取代人類成為 AI 的裁判。** AI 會自己修改程式碼、自己跑測試、自己看 Error Log、自己再修改，直到測試全過才叫人類來看。

**執行步驟**：

1. **設定 Harness 與邊界**：你確保 `tools/run.py` 是一個穩定的進入點。
    
2. **啟動自主迴圈**：你在 Terminal 啟動 CLI Agent（例如輸入 `aider` 或使用 Cline），給出單一高階指令：
    
    > "請解決 03_inventory_packer 的需求。先修復 `inventory.py` 的 Bug，再實作 `solver.py`。修改後請自行執行 `python tools/run.py 03 timed`。如果遇到錯誤或超時，請自動分析錯誤訊息並修正，直到該指令輸出完全成功為止。請遵守 `AGENTS.md` 的規範。"
    
1. **Agent 自治執行 (The Loop)**：
    - Agent 自動讀取 `README.md`。
    - Agent 發現 `inventory.py` 的 Bug 並發出修改指令（File Edit）。
    - Agent **自己下指令**執行 `python tools/run.py 03`。
    - 如果噴錯，Agent 會自己攔截 STDERR，對自己說：「啊，重量計算錯了」，然後發動第二次 File Edit。
    - Agent 實作 `solver.py`。跑效能測試發現 Timeout，Agent 自動發動重構，優化時間複雜度。
    
2. **Human Approval**：系統完全綠燈後，停止迴圈。你只需打開 Git Diff 進行最後的 Code Review，確認演算法沒有用作弊手段（例如直接回傳假結果）來騙過測試。
    
**優勢**：徹底解放工程師的雙手，從「寫 Code」變成「定義測試與驗收標準」。

### Level 4 — Multi-Agent / Agent-first Engineering (多代理 / 代理優先工程)
![[Pasted image 20261210105723.png]]

**核心概念**：這是一個微型的軟體公司。不再是單一 AI 處理所有事，而是將 Implementation（實作）、Review（審查）、Testing（測試）拆分成具備不同 System Prompt 的多個 Agent 進行協作。這通常在 CI/CD Pipeline 或高階 Agent 框架（如 LangGraph, AutoGen）中實作。

**執行步驟**：

1. **建立任務與路由 (Issue Tracker)**：你在系統中建立一個 Ticket：「實作 03_inventory_packer」。
    
2. **規劃 Agent (PM)**：
    - 讀取 `README.md`，將任務拆解為：Task 1: Fix Inventory Bugs. Task 2: Implement Base FFD. Task 3: Optimize to $O(N \log N)$.
    
3. **實作 Agent (Coder - Codex 驅動)**：
    - 專注於 Task 1 與 Task 2，生成 `solver.py` 的程式碼並提交 Git Commit。它不去管測試，只負責極速產出。
        
4. **自動化 Harness (CI Pipeline)**：
    - 系統背景自動觸發 `python tools/run.py 03`，記錄測試覆蓋率、效能耗時，並產出 JSON 報告。
    
5. **審查 Agent (Reviewer - Claude 驅動)**：
    - 接收 Coder 的 Git Diff 與 CI 的 JSON 報告。
    - 進行**靜態代碼與邏輯審查**。如果它發現 Coder 寫的 FFD 演算法用了兩層巢狀迴圈（$O(N^2)$），即使目前的測試資料碰巧沒超時，Reviewer Agent 依然會發出 Reject 報告：「Reject: The bin search loop is $O(N)$. For 2000 items, this degrades to $O(N^2)$. Refactor using `bisect` or a Segment Tree.」
    
6. **協作與修正**：
    - Coder Agent 收到 Reject 報告，針對 Reviewer 的意見重構程式碼，並再次推播。
    
7. **人類最終決策 (Production Ready)**：
    - 當 Coder、Reviewer 與 CI/CD 全部達成共識（綠燈），你會收到一則通知：「03_inventory_packer 開發與審查完畢，是否合併 PR？」

**總結與面試應用**：在 50 分鐘的 AI Coding 面試中，考官通常期望你展現出 **Level 2** 的熟練度（能在 IDE 中精準操控 AI），同時具備 **Level 3 的思維**（知道要先寫好單元測試作為 Harness，再讓 AI 去迭代），並能口頭與考官討論 **Level 4 的架構**（如何在公司內部部署 AI CI/CD Review Pipeline）。
### Level 2 — Human-led Agentic Coding (人類主導的代理輔助)

**核心概念**：AI 已經整合進你的 IDE（例如 Cursor、GitHub Copilot Chat）。AI 具備 `@workspace` 讀取專案目錄的能力，並能直接在編輯器中產生 Diff 供你一鍵 Apply。**你是主控大腦，決定何時讀題、何時寫扣、何時測試。**

**執行步驟**：

1. **建立專案規則**：確保目錄下有 `AGENTS.md` 或 `.cursorrules`，裡面寫明：「解題時不可偷看 `/solutions`，必須考慮時間複雜度」。
    
2. **IDE 內對話（Context Injection）**：你在 Cursor Chat 中輸入：`@problems/03_inventory_packer/README.md @src/inventory.py 請找出 inventory 裡面的 2 個 Bug 並直接套用修復。`
    
3. **人類把關 Diff**：AI 直接在你的 `inventory.py` 顯示 Git Diff。你檢視邏輯（例如確認它修正了總重量計算錯誤），點擊 "Accept"。
    
4. **推進下一步**：你手動在終端機跑 `python -m unittest`。確認綠燈後，你在 Chat 中下令：`@src/solver.py 請實作 pack()，使用降冪首適演算法 (FFD)。`
    
5. **人類主導效能調優**：你手動跑 `python tools/run.py 03 timed`，發現 2,000 筆資料超時。你再對 AI 說：「超時了，幫我引入 Segment Tree 或 Binary Search 來優化搜尋合適箱子的時間複雜度。」
    

**痛點**：你依然需要親自下達每一個指令（Propose）、親自按鈕跑測試（Probe），AI 不會自己糾錯。

### Level 3 — Systematic Agentic Engineering (系統化代理工程)

**核心概念**：引入 Harness（測試線束）與自主 Agent（如 Aider、Cline/Roo Code）。**測試框架取代人類成為 AI 的裁判。** AI 會自己修改程式碼、自己跑測試、自己看 Error Log、自己再修改，直到測試全過才叫人類來看。

**執行步驟**：

1. **設定 Harness 與邊界**：你確保 `tools/run.py` 是一個穩定的進入點。
    
2. **啟動自主迴圈**：你在 Terminal 啟動 CLI Agent（例如輸入 `aider` 或使用 Cline），給出單一高階指令：
    
    > "請解決 03_inventory_packer 的需求。先修復 `inventory.py` 的 Bug，再實作 `solver.py`。修改後請自行執行 `python tools/run.py 03 timed`。如果遇到錯誤或超時，請自動分析錯誤訊息並修正，直到該指令輸出完全成功為止。請遵守 `AGENTS.md` 的規範。"
    
3. **Agent 自治執行 (The Loop)**：
    
    - Agent 自動讀取 `README.md`。
        
    - Agent 發現 `inventory.py` 的 Bug 並發出修改指令（File Edit）。
        
    - Agent **自己下指令**執行 `python tools/run.py 03`。
        
    - 如果噴錯，Agent 會自己攔截 STDERR，對自己說：「啊，重量計算錯了」，然後發動第二次 File Edit。
        
    - Agent 實作 `solver.py`。跑效能測試發現 Timeout，Agent 自動發動重構，優化時間複雜度。
        
    
4. **Human Approval**：系統完全綠燈後，停止迴圈。你只需打開 Git Diff 進行最後的 Code Review，確認演算法沒有用作弊手段（例如直接回傳假結果）來騙過測試。
    

**優勢**：徹底解放工程師的雙手，從「寫 Code」變成「定義測試與驗收標準」。

### Level 4 — Multi-Agent / Agent-first Engineering (多代理 / 代理優先工程)

**核心概念**：這是一個微型的軟體公司。不再是單一 AI 處理所有事，而是將 Implementation（實作）、Review（審查）、Testing（測試）拆分成具備不同 System Prompt 的多個 Agent 進行協作。這通常在 CI/CD Pipeline 或高階 Agent 框架（如 LangGraph, AutoGen）中實作。

**執行步驟**：

1. **建立任務與路由 (Issue Tracker)**：你在系統中建立一個 Ticket：「實作 03_inventory_packer」。
    
2. **規劃 Agent (PM)**：
    
    - 讀取 `README.md`，將任務拆解為：Task 1: Fix Inventory Bugs. Task 2: Implement Base FFD. Task 3: Optimize to $O(N \log N)$.
        
    
3. **實作 Agent (Coder - Codex 驅動)**：
    
    - 專注於 Task 1 與 Task 2，生成 `solver.py` 的程式碼並提交 Git Commit。它不去管測試，只負責極速產出。
        
    
4. **自動化 Harness (CI Pipeline)**：
    
    - 系統背景自動觸發 `python tools/run.py 03`，記錄測試覆蓋率、效能耗時，並產出 JSON 報告。
        
    
5. **審查 Agent (Reviewer - Claude 驅動)**：
    
    - 接收 Coder 的 Git Diff 與 CI 的 JSON 報告。
        
    - 進行**靜態代碼與邏輯審查**。如果它發現 Coder 寫的 FFD 演算法用了兩層巢狀迴圈（$O(N^2)$），即使目前的測試資料碰巧沒超時，Reviewer Agent 依然會發出 Reject 報告：「Reject: The bin search loop is $O(N)$. For 2000 items, this degrades to $O(N^2)$. Refactor using `bisect` or a Segment Tree.」
        
    
6. **協作與修正**：
    
    - Coder Agent 收到 Reject 報告，針對 Reviewer 的意見重構程式碼，並再次推播。
        
    
7. **人類最終決策 (Production Ready)**：
    
    - 當 Coder、Reviewer 與 CI/CD 全部達成共識（綠燈），你會收到一則通知：「03_inventory_packer 開發與審查完畢，是否合併 PR？」
        
    

**總結與面試應用**：在 50 分鐘的 AI Coding 面試中，考官通常期望你展現出 **Level 2** 的熟練度（能在 IDE 中精準操控 AI），同時具備 **Level 3 的思維**（知道要先寫好單元測試作為 Harness，再讓 AI 去迭代），並能口頭與考官討論 **Level 4 的架構**（如何在公司內部部署 AI CI/CD Review Pipeline）。