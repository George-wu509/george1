
### LintCode 137: 克隆图 (Clone Graph)

克隆一张无向图. 无向图的每个节点包含一个 `label` 和一个列表 `neighbors`. 保证每个节点的 `label` 互不相同. 你的程序需要返回一个经过深度拷贝的新图. 新图和原图具有同样的结构, 并且对新图的任何改动不会对原图造成任何影响.
**输入**：
- `node` 是图的一个节点。
**输出**：
- 返回图的克隆。

|                                 |     |
| ------------------------------- | --- |
| [[#### 解釋流程每一步及變數]]             |     |
| [[#### 為何nodes就擁有完整graph所有的節點]] |     |
|                                 |     |

Example:
```python
输入:
{1,2,4#2,1,4#4,1,2}
输出: 
{1,2,4#2,1,4#4,1,2}
解释:
1------2  
 \     |  
  \    |  
   \   |  
    \  |  
      4   
节点之间使用 '#' 分隔
1,2,4 表示某个节点 label = 1, neighbors = [2,4]
2,1,4 表示某个节点 label = 2, neighbors = [1,4]
4,1,2 表示某个节点 label = 4, neighbors = [1,2]
```

##### 解法：BFS（广度优先搜索 + 队列）
###### 思路
1. **克隆节点和边**：
    - 遍历整个图，逐一复制每个节点和它的边（邻居关系）。
    - 使用一个哈希表 `node_map` 记录原节点和克隆节点的映射关系，避免重复克隆。
2. **广度优先搜索**：
    - 从起始节点开始，使用队列依次克隆节点及其邻居。
    - 遍历当前节点的邻居，如果邻居未克隆，则创建克隆节点并加入队列；如果已克隆，则直接添加到当前克隆节点的邻居列表。

```python
from collections import deque

class Solution:
    def clone_graph(self, node):
        root = node
        if node is None:
            return node
            
        # use bfs algorithm to traverse the graph and get all nodes.
        nodes = self.getNodes(node)
        
        # copy nodes, store the old->new mapping information in a hash map
        mapping = {}
        for node in nodes:
            mapping[node] = UndirectedGraphNode(node.label)
        
        # copy neighbors(edges)
        for node in nodes:
            new_node = mapping[node]
            for neighbor in node.neighbors:
                new_neighbor = mapping[neighbor]
                new_node.neighbors.append(new_neighbor)
        
        return mapping[root]
        
    def getNodes(self, node):
        q = collections.deque([node])
        result = set([node])
        while q:
            head = q.popleft()
            for neighbor in head.neighbors:
                if neighbor not in result:
                    result.add(neighbor)
                    q.append(neighbor)
        return result
```
pass
解釋:
step1  clone_graph輸入的node是graph的節點一不是整個graph. 因為會透過getNodes() function用BFS將graph遍歷並存到nodes是一個set 譬如 { 舊節點1, 舊節點2, 舊節點4 }, 每個節點的資料型態是UndirectedGraphNode.

step2  創建mapping是一個字典例如: { 舊節點1: 新節點1, 舊節點2: 新節點2, 舊節點4: 新節點4 }

step3  複製neighbors (edges). **`mapping[node] = ...`**：把「舊物件」當作鑰匙（Key），「新物件」當作值（Value），存進一個 **Python 字典（`dict`）** 裡. 

step4 最後新的node應該為
node1 = UndirectedGraphNode(1)
node2 = UndirectedGraphNode(2)
node3 = UndirectedGraphNode(3)
node1.neighbors = [node2, node3]
node2.neighbors = [node1, node3]
node3.neighbors = [node1, node2]


[[需要自己實作build_graph_from_string嗎]]



這段程式碼採用了清晰的 **三步驟 BFS（廣度優先搜尋）算法** 來複製無向圖（Clone Graph）。這種拆分式的寫法非常結構化，邏輯明確。
##### 一、 核心解法邏輯拆解

複製圖的關鍵問題在於：**圖可能包含環（Cycle）**，且點與點之間存在雙向關係。直接遞迴或隨意複製容易陷入死循環或重複創建節點。

這段程式碼將難題拆解為三個步驟：

1. **`getNodes(node)`（尋找所有點）**：從入口節點開始，用 BFS 遍歷整張圖，找出原始圖中的所有點，並收集成集合 `result`
2. **`mapping`（複製所有點）**：遍歷第一步找到的所有舊節點，為每一個舊節點建立一個對應的新節點（複製 `val` / `label`），並用 Hash Map 記錄對應關係：`{舊節點: 新節點}`。
3. **`copy neighbors`（複製所有邊）**：遍歷所有舊節點，找出其原本連接的鄰居，透過 `mapping` 找到對應的新鄰居，並把新鄰居加入新節點的 `neighbors` 串列中。

##### 二、 具體範例圖解分析

###### 範例輸入結構：`graph = {1,2,4#2,1,4#4,1,2}`
- `1,2,4`：節點 **1** 的鄰居是 **2** 和 **4**
- `2,1,4`：節點 **2** 的鄰居是 **1** 和 **4**
- `4,1,2`：節點 **4** 的鄰居是 **1** 和 **2**

這是一個包含三個點（1, 2, 4）且兩兩相連（三角形）的無向圖：
```
 (1) -------- (2)
   \        /
    \      /
     \    /
      (4)
```
##### 三、 執行步驟與變數變化詳解

假設輸入的起點為 **節點 1**（記作 `N1`）。
###### Step 1: 執行 `getNodes(N1)` —— 遍歷圖並蒐集所有節點

- **初始化**：`q = [N1]`, `result = {N1}`
- **Round 1**：
    - 彈出 `head = N1`
    - 檢查 `N1.neighbors` 包含 `[N2, N4]`：
        - `N2` 不在 `result` 中 $\rightarrow$ `result.add(N2)`, `q.append(N2)`
        - `N4` 不在 `result` 中 $\rightarrow$ `result.add(N4)`, `q.append(N4)`
    - 目前 `q = [N2, N4]`, `result = {N1, N2, N4}`
        
- **Round 2**：
    - 彈出 `head = N2`
    - 檢查 `N2.neighbors` 包含 `[N1, N4]`：
        - `N1` 與 `N4` 均已在 `result` 中，跳過
            
- **Round 3**：
    - 彈出 `head = N4`
    - 檢查 `N4.neighbors` 包含 `[N1, N2]`：
        - `N1` 與 `N2` 均已在 `result` 中，跳過
- **`q` 清空，回傳**：`nodes = {N1, N2, N4}`

#### Step 2: 建立點的對應映射表 (`mapping`)

遍歷 `nodes = {N1, N2, N4}`，為每個舊節點建立一個新的無向圖節點物件（記作 `N1'`, `N2'`, `N4'`）：

Plaintext

```
mapping = {
    N1: N1',  (標籤為 1, neighbors 為 [])
    N2: N2',  (標籤為 2, neighbors 為 [])
    N4: N4'   (標籤為 4, neighbors 為 [])
}
```

#### Step 3: 連接邊（複製鄰居關係）

遍歷每一個舊節點，並建立對應新節點的 `neighbors`：

1. **處理 `N1`**：
    
    - `new_node` = `mapping[N1]` $\rightarrow$ `N1'`
        
    - `N1.neighbors` 為 `[N2, N4]`
        
    - 查表找到新鄰居：`mapping[N2]` 是 `N2'`，`mapping[N4]` 是 `N4'`
        
    - 執行：`N1'.neighbors.append(N2')`、`N1'.neighbors.append(N4')`
        
    - 結果：`N1'.neighbors = [N2', N4']`
        
2. **處理 `N2`**：
    
    - `new_node` = `mapping[N2]` $\rightarrow$ `N2'`
        
    - `N2.neighbors` 為 `[N1, N4]`
        
    - 查表找到新鄰居：`mapping[N1]` 是 `N1'`，`mapping[N4]` 是 `N4'`
        
    - 執行：`N2'.neighbors.append(N1')`、`N2'.neighbors.append(N4')`
        
    - 結果：`N2'.neighbors = [N1', N4']`
        
3. **處理 `N4`**：
    
    - `new_node` = `mapping[N4]` $\rightarrow$ `N4'`
        
    - `N4.neighbors` 為 `[N1, N2]`
        
    - 查表找到新鄰居：`mapping[N1]` 是 `N1'`，`mapping[N2]` 是 `N2'`
        
    - 執行：`N4'.neighbors.append(N1')`、`N4'.neighbors.append(N2')`
        
    - 結果：`N4'.neighbors = [N1', N2']`
        

#### Step 4: 回傳結果

- 回傳 `mapping[root]`，即 `mapping[N1]`，為全新的複製圖入口節點 `N1'`。
    

### 四、 複雜度分析

- **時間複雜度**：$O(V + E)$
    
    - $V$ 為節點數（Vertices），$E$ 為邊數（Edges）。
        
    - `getNodes` 遍歷所有點與邊一次：$O(V + E)$。
        
    - 複製點與邊的迴圈總共執行 $V$ 次點的建立，與 $2E$ 次邊的連接：$O(V + E)$。
        
- **空間複雜度**：$O(V)$
    
    - `q`、`result` 以及 `mapping` 最多儲存 $V$ 個節點。




#### 解釋流程每一步及變數
```
以下是leetcode Clone Graph的solution code, 請解釋流程每一步並以{1,2,4#2,1,4#4,1,2}為例, 寫出node, nodes, mapping, new_node等變數在流程中是多少.
```
這段程式碼採用 **「先複製所有點，再連接所有邊」** 的兩階段策略來深拷貝（Deep Copy）無向圖。

以輸入 `{1,2,4#2,1,4#4,1,2}` 為例，這代表一個由節點 `1`、`2`、`4` 兩兩相連組成的三角形無向圖，且傳入的起始節點為 `1`。

為了區分記憶體中的「原節點」與「複製的新節點」，以下追蹤過程以 **`Old_1`** 代表原始節點 1，**`New_1`** 代表複製出來的新節點 1。

### 階段一：初始化與收集所有節點（BFS）

程式碼透過 `getNodes` 函式，從起點開始用廣度優先搜尋（BFS）走訪整張圖，將所有不重複的原始節點放入集合 `nodes` 中。

- **初始狀態**：
    
    - `node` = `Old_1`
        
    - `root` = `Old_1`（保存起點參考，因為後續迴圈會覆寫 `node` 變數）
        
- **`getNodes(Old_1)` 內部執行過程**：
    
    1. 起始：`q = deque([Old_1])`，`result = {Old_1}`
        
    2. 取出 `Old_1`，檢查其鄰居 `[Old_2, Old_4]`，皆不在 `result` 中，加入兩者：
        
        - `q = deque([Old_2, Old_4])`
            
        - `result = {Old_1, Old_2, Old_4}`
            
    3. 依序取出 `Old_2`、`Old_4`，它們的鄰居都已在 `result` 內，不再重複加入，直到 `q` 為空。
        
- **階段一結束時的變數值**：
    
    - `nodes` = `{Old_1, Old_2, Old_4}`（注意：`set` 無固定順序，以下假設走訪順序為 `Old_1` $\rightarrow$ `Old_2` $\rightarrow$ `Old_4`）
        

### 階段二：複製所有節點（建立新舊對照表）

遍歷 `nodes`，為每個原始節點建立一個只有標籤（label）、沒有鄰居（neighbors 為空）的新節點，並將對應關係存入哈希表 `mapping`。

Python

```
mapping = {}
for node in nodes:
    mapping[node] = UndirectedGraphNode(node.label)
```

|**迴圈輪次**|**node 的值**|**執行的動作**|**mapping 的狀態（Key → Value）**|
|---|---|---|---|
|**第 1 輪**|`Old_1`|建立 `New_1` (`neighbors=[]`)|`{Old_1: New_1}`|
|**第 2 輪**|`Old_2`|建立 `New_2` (`neighbors=[]`)|`{Old_1: New_1, Old_2: New_2}`|
|**第 3 輪**|`Old_4`|建立 `New_4` (`neighbors=[]`)|`{Old_1: New_1, Old_2: New_2, Old_4: New_4}`|

### 階段三：複製所有邊（連接新節點的鄰居）

再次遍歷 `nodes`，透過 `mapping` 找出對應的新節點 `new_node`，並將原節點鄰居所對應的新節點加入 `new_node.neighbors`。

Python

```
for node in nodes:
    new_node = mapping[node]
    for neighbor in node.neighbors:
        new_neighbor = mapping[neighbor]
        new_node.neighbors.append(new_neighbor)
```

|**迴圈輪次**|**node**|**new_node**|**node.neighbors**|**內層迴圈依序加入的 new_neighbor**|**new_node.neighbors 最終結果**|
|---|---|---|---|---|---|
|**第 1 輪**|`Old_1`|`New_1`|`[Old_2, Old_4]`|`New_2`, `New_4`|`[New_2, New_4]`|
|**第 2 輪**|`Old_2`|`New_2`|`[Old_1, Old_4]`|`New_1`, `New_4`|`[New_1, New_4]`|
|**第 3 輪**|`Old_4`|`New_4`|`[Old_1, Old_2]`|`New_1`, `New_2`|`[New_1, New_2]`|

### 階段四：回傳結果

- 執行 `return mapping[root]`。
    
- 因為 `root` 紀錄的是 `Old_1`，`mapping[Old_1]` 會回傳 **`New_1`**。此時 `New_1` 已經透過 `neighbors` 指標與 `New_2`、`New_4` 完整連接，成為一張獨立的深拷貝圖。
    

### 複雜度摘要

- **時間複雜度**：$O(V + E)$，其中 $V$ 為節點數、$E$ 為邊數。BFS 走訪所有點與邊，後續兩次迴圈也各走訪一次所有點與邊。
    
- **空間複雜度**：$O(V)$，`nodes` 集合、`mapping` 字典與 BFS 佇列最多各儲存 $V$ 個節點。




```
所以輸入是{1,2,4#2,1,4#4,1,2}, 但clone_graph function的輸入node似乎不是{1,2,4#2,1,4#4,1,2}而是其中一個節點? 所以root = node應該表示成類似{1,2,4#2,1,4#4,1,2} or {1,2,4}或者怎麼樣? 所以這一行nodes = self.getNodes(node)的nodes應該是類似這樣的表示嗎{1,2,4#2,1,4#4,1,2}? 那這行mapping[node] = UndirectedGraphNode(node.label)是甚麼, 所以mapping也是類似{1,2,4#2,1,4#4,1,2}這樣的表達方式嗎
```
造成混淆的原因在於：**`{1,2,4#2,1,4#4,1,2}` 只是 LeetCode 題目用來「印出整張圖」的文字格式（序列化字串），並不是 Python 程式裡實際運作的資料結構。**

在呼叫 `clone_graph(node)` 之前，LeetCode 後台已經把那串文字轉換成**記憶體中的物件（Object）**，並且**只把起點（節點 1）丟進函式**。

每個變數在 Python 裡的真實長相如下：

### 1. `node` 與 `root` 是什麼？

它們**不是**整串 `{1,2,4#2,1,4#4,1,2}`，而是**單一個 `UndirectedGraphNode` 物件**（起點 1）。如果硬要用你寫的格式比喻，它比較接近 **`{1, 2, 4}`**，但在 Python 裡的真實結構長這樣：

Python

```
# 假設每個節點類別長這樣：
class UndirectedGraphNode:
    def __init__(self, x):
        self.label = x        # 整數，例如 1
        self.neighbors = []   # 列表，裡面裝著「指向其他節點物件的指標」
```

所以傳進來的 `node`（以及 `root = node`）其實是這樣一個物件：

- `root.label` $\rightarrow$ `1`
    
- `root.neighbors` $\rightarrow$ `[節點2物件, 節點4物件]`
    

> **為什麼只傳一個節點就夠了？** 因為透過 `root.neighbors` 可以摸到節點 2 和 4，再透過節點 2 的 `.neighbors` 又可以摸到其他點，就像抓起蜘蛛網的一個角，整張網都連在後面。

### 2. `nodes = self.getNodes(node)` 是什麼？

它**不是** `{1,2,4#2,1,4#4,1,2}`，而是一個 **Python 的集合（`set`）**，裡面平放著這張圖裡抓出來的 **3 個獨立物件**：

Python

```
nodes = { 節點1物件, 節點2物件, 節點4物件 }
```

- 這個 `set` 只有 3 個元素。
    
- 雖然這 3 個元素被平放在集合裡，但每個元素內部依然保有原本的 `.label` 與 `.neighbors`（例如 `節點1物件.neighbors` 依然是 `[節點2物件, 節點4物件]`）。
    

### 3. `mapping[node] = UndirectedGraphNode(node.label)` 是什麼？

這行程式碼在做兩件事：

1. **`UndirectedGraphNode(node.label)`**：呼叫建構子，在記憶體中**憑空創造一個全新的物件**。這個新物件只有號碼（例如 `1`），但它的 `neighbors` 預設是**空的 `[]`**。
    
2. **`mapping[node] = ...`**：把「舊物件」當作鑰匙（Key），「新物件」當作值（Value），存進一個 **Python 字典（`dict`）** 裡。
    

所以 `mapping` **完全不是** `{1,2,4#2,1,4#4,1,2}` 這種圖的表達方式，它是一張「舊物件 $\rightarrow$ 新物件」的對照表：

Python

```
mapping = {
    舊節點1物件(neighbors=[舊2, 舊4]) : 新節點1物件(neighbors=[]),
    舊節點2物件(neighbors=[舊1, 舊4]) : 新節點2物件(neighbors=[]),
    舊節點4物件(neighbors=[舊1, 舊2]) : 新節點4物件(neighbors=[])
}
```

_(註：在這個第二階段剛結束時，右邊所有新物件的 `neighbors` 都還是空的 `[]`，直到下一個 `for` 迴圈才把新物件彼此的 `neighbors` 連起來。)_

### 總結對照

|**變數名稱**|**資料型態**|**實際內容（以記憶體物件表示）**|
|---|---|---|
|**`node` / `root`**|`UndirectedGraphNode` (單一物件)|`舊節點1` (其 `.neighbors` 連著 `舊2`, `舊4`)|
|**`nodes`**|`set` (集合)|`{ 舊節點1, 舊節點2, 舊節點4 }`|
|**`mapping`**|`dict` (字典/哈希表)|`{ 舊節點1: 新節點1, 舊節點2: 新節點2, 舊節點4: 新節點4 }`|
|**`new_node`**|`UndirectedGraphNode` (單一物件)|迴圈當下正在處理的那個新物件（例如 `新節點1`）|

當最後 `return mapping[root]` 執行時，回傳的是 **`新節點1` 這個單一物件**；LeetCode 系統收到這個物件後，會自動順著它的 `.neighbors` 把整張新圖走訪一遍，再自己轉印成 `{1,2,4#2,1,4#4,1,2}` 顯示在畫面上驗證答案是否正確。




#### 為何nodes就擁有完整graph所有的節點
```
但就像你說的在呼叫clone_graph時只把節點一丟進function, 那在這個function裡面的nodes = self.getNodes(node), 為何nodes就擁有完整graph所有的節點? 即使節點一是UndirectedGraphNode object可以得到neighbors, 但如果複雜一點的graph, 那為何nodes = self.getNodes(node)的nodes會是完整graph的所有節點?
```
關鍵在於 `getNodes` 裡面的 **`while q:` 迴圈**與 **`q.append(neighbor)`** 產生了「**人傳人（波紋擴散）**」的連鎖反應——節點 1 雖然只認識自己的直接鄰居，但只要把這些鄰居排進佇列 `q` 裡，等輪到它們出列時，就會由它們繼續介紹「鄰居的鄰居」進來，直到整張圖再也沒有新面孔為止。

以一個節點 1 **完全摸不到**深處節點的直線圖為例：`1 — 2 — 3 — 4`（起點只有 `1`，`1` 只認識 `2`，完全不知道 `3` 和 `4` 的存在）：

### `getNodes(1)` 逐步擴散過程

Python

```
q = collections.deque([node])   # 待拜訪名單（排隊佇列）
result = set([node])            # 已發現名單（防止重複拜訪）
while q:
    head = q.popleft()          # 叫排在最前面的人出來
    for neighbor in head.neighbors:
        if neighbor not in result:
            result.add(neighbor)
            q.append(neighbor)  # 把新發現的鄰居排進隊伍後面！
```

|**步驟**|**從 q 叫出來的 head**|**head 的鄰居**|**動作與發現**|**result（已收集節點）**|**q（接下來還要問誰）**|
|---|---|---|---|---|---|
|**初始**|-|-|起點 1 先入列|`{1}`|`[1]`|
|**第 1 輪**|**`1`**|`[2]`|`1` 介紹了 `2`，把 `2` 排進隊伍|`{1, 2}`|`[2]`|
|**第 2 輪**|**`2`**|`[1, 3]`|`1` 已在 `result` 跳過；**`2` 介紹了新面孔 `3`**，把 `3` 排進隊伍|`{1, 2, 3}`|`[3]`|
|**第 3 輪**|**`3`**|`[2, 4]`|`2` 已在 `result` 跳過；**`3` 介紹了新面孔 `4`**，把 `4` 排進隊伍|`{1, 2, 3, 4}`|`[4]`|
|**第 4 輪**|**`4`**|`[3]`|`3` 已在 `result` 跳過；沒有新面孔了|`{1, 2, 3, 4}`|`[]`（空了，結束）|

### 為什麼複雜的圖也能抓到「全部」？

這依賴兩個核心機制：

1. **接力賽機制（BFS 廣度優先搜尋）**：`1` 不需要直接認識 `4`，只要 `1` 能透過 `1 → 2 → 3 → 4` 這條路徑間接連到 `4`，`q.append(neighbor)` 就會像接力棒一樣一層一層往外探勘，把所有可到達的節點都收進 `result`。
    
2. **題目的前提假設（連通圖 Connected Graph）**：LeetCode 這題保證輸入是一張**單一連通圖**（任意兩點之間一定有路徑相連）。如果圖中有另一座完全孤立、沒有任何邊連過來的「孤島節點 99」，那從 `1` 出發確實永遠找不到 `99`。
    

_(補充：`if neighbor not in result:` 這行也非常重要。因為圖裡面通常有環，例如 `2` 的鄰居包含 `1`，這行能確保不會把 `1` 重複塞回 `q`，避免陷入無窮迴圈。)_