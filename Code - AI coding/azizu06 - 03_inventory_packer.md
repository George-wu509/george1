
|                                             |     |
| ------------------------------------------- | --- |
| [[#### 03_inventory_packer code structure]] |     |
| [[#### 03_inventory_packer用Codex求解]]        |     |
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
![[Pasted image 20261209091010.png|315]]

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
