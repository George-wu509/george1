Lintcode 178
给出 `n` 个节点，标号分别从 `0` 到 `n - 1` 并且给出一个 `无向` 边的列表 (给出每条边的两个顶点), 写一个函数去判断这张｀无向｀图是否是一棵树


**样例 1:**
```python
"""
输入: n = 5 edges = [[0, 1], [0, 2], [0, 3], [1, 4]]
输出: true.
```
**样例 2:**
```python
"""
输入: n = 5 edges = [[0, 1], [1, 2], [2, 3], [1, 3], [1, 4]]
输出: false.
```



```python
class Solution:
    """
    @param n: An integer
    @param edges: a list of undirected edges
    @return: true if it's a valid tree, or false
    """
    def validTree(self, n, edges):
        if n - 1 != len(edges):
            return False
        
        self.father = {i: i for i in range(n)}
        self.size = n
        
        for a, b in edges:
            self.union(a, b)
            
        return self.size == 1
        
    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.size -= 1
            self.father[root_a] = root_b
        
    def find(self, node):
        path = []
        while node != self.father[node]:
            path.append(node)
            node = self.father[node]
            
        for n in path:
            self.father[n] = node
            
        return node
```
pass
解釋:
step1: 在ValidTree function就檢查edge數目是否是node-1(第一個條件), 如果不是直接False. 
step2: 接著檢查第二個條件用Union-Find. 檢查每個edge用union() function, 在union裡面會用find() function找每個節點的父節點, 而如果父節點一樣則merge.
step3: 在find() function裡面, 從node一直往上找每個node的father直到父節點
step4: 如果所以的節點有同樣父節點, 則這就是tree


##### LeetCode: Graph Valid Tree 代碼詳解

在無向圖中，**$n$ 個節點要構成一棵「合法的樹」，必須同時滿足兩個條件**
1. **邊數條件**：無向邊的數量必須恰好等於 **$n - 1$**。
2. **連通性條件**：所有節點必須全部連通（即整張圖只有 **1 個連通分量**）。
###### 代碼逐段剖析與邏輯分析

```python
class Solution:
    def validTree(self, n: int, edges: list[list[int]]) -> bool:
        # 1. 邊數定理過濾：
        # N 個節點的樹必有 N-1 條邊。
        # 若邊數 < n - 1，則圖必然不連通；若邊數 > n - 1，則圖中必然存在環（Cycle）。
        if n - 1 != len(edges):
            return False
        
        # 2. 初始化父節點映射與連通分量計數
        self.father = {i: i for i in range(n)}  # 用 dict 記錄 father（效果等同於 list）
        self.size = n                           # 初始時有 n 個獨立節點（n 個連通分量）
        
        # 3. 遍歷每條無向邊進行合併
        for a, b in edges:
            self.union(a, b)
            
        # 4. 若所有邊處理完成後連通分量縮減為 1，代表圖完全連通且無環，即為合法樹
        return self.size == 1
        
    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        
        # 若根節點不同，說明兩節點原先處於兩個獨立的連通塊
        if root_a != root_b:
            self.size -= 1                # 連通塊數量減 1
            self.father[root_a] = root_b  # 將 root_a 掛載到 root_b 下
        
    def find(self, node):
        path = []
        # 顯式迴圈尋找根節點，同時收集沿途節點
        while node != self.father[node]:
            path.append(node)
            node = self.father[node]
            
        # 顯式路徑壓縮：將沿途所有節點直接指向根節點 node
        for n in path:
            self.father[n] = node
            
        return node
```

這段程式碼使用的演算法叫做 **並查集（Union-Find / Disjoint Set）**。

在圖論中，一個無向圖要成為一棵「合法的樹（Valid Tree）」，必須同時滿足兩個條件：

1. **不能有環（No Cycles）**
    
2. **所有節點必須全部連通（Fully Connected）**
    

數學上有一個非常漂亮的性質：對於 $n$ 個節點的圖，只要滿足 **「邊的數量剛好等於 $n - 1$」** 且 **「所有節點都連在一起」**，就**絕對不會有環**，也就一定是一棵合法的樹。這段程式碼就是利用這個性質來解題的。

### 核心比喻：幫派認老大

你可以把每個節點想像成一個人，一開始大家各自為王。程式執行的過程，就像是在看「誰跟誰結盟」，把小幫派合併成大幫派：

- **`self.father`（字典）**：記錄每個人的「直屬老大」是誰。如果一個人的老大是自己（`father[x] == x`），代表他就是這個幫派的**總舵主（Root）**。
    
- **`self.size`（整數）**：記錄目前場上還有幾個「獨立的幫派」。一開始有 $n$ 個人，就有 $n$ 個幫派。
    

### 三個 Function 的作用與細節

#### 1. `validTree(self, n, edges)` —— 總指揮

負責檢查基本條件、初始化狀態，並把所有邊（結盟關係）依序丟進去合併。

- `if n - 1 != len(edges): return False`：**第一道防線**。如果邊數不是 $n - 1$，邊太少一定連不起來（斷開），邊太多一定會形成環，直接淘汰。
    
- `self.father = {i: i for i in range(n)}`：初始化，每個人的老大都是自己。
    
- `for a, b in edges: self.union(a, b)`：遍歷每一條邊，把 `a` 和 `b` 所在的幫派合併。
    
- `return self.size == 1`：**最終驗收**。因為邊數已經確定是 $n - 1$ 了，只要最後所有人都合併成 **1 個大幫派**（`size == 1`），代表沒有任何孤島，也就證明了這是一棵合法的樹。
    

#### 2. `find(self, node)` —— 找總舵主 + 路徑壓縮（Path Compression）

給定一個人 `node`，一路往上問他的老大是誰，直到找到「老大就是自己」的總舵主。

- **`while` 迴圈**：順著 `father` 字典往上爬，並把沿途經過的人放進 `path` 陣列裡。
    
- **路徑壓縮（精髓所在）**：
    
    Python
    
    ```
    for n in path:
        self.father[n] = node
    ```
    
    找到總舵主（此時的 `node`）後，迴圈會把剛剛沿途經過的所有人，**直接改成認總舵主當直屬老大**。這樣可以把原本長長一條的階級制度「壓扁」，下次再查這些人的老大時，只要一步就能找到，時間複雜度趨近於 $O(1)$。
    

#### 3. `union(self, a, b)` —— 幫派合併

負責把 `a` 和 `b` 兩個人連在一起。

- 先透過 `find` 分別找出 `a` 的總舵主（`root_a`）和 `b` 的總舵主（`root_b`）。
    
- `if root_a != root_b:`：如果兩人的總舵主不同，代表他們原本屬於不同幫派。這時就讓 `root_a` 歸順 `root_b`（`self.father[root_a] = root_b`），並且場上的幫派總數減一（`self.size -= 1`）。
    
- _(註：如果 `root_a == root_b`，代表他們本來就在同一個幫派，這條邊是多餘的、會形成環，所以 `size` 不會減少，最後就會導致 `size > 1` 而回傳 `False`。)_
    

### 實戰演練：`n = 5`, `edges = [[0, 1], [0, 2], [0, 3], [1, 4]]`

#### 初始狀態

- 檢查邊數：`n - 1 = 4`，`len(edges) = 4`，通過檢查。
    
- `father = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}`
    
- `size = 5`
    

#### 逐步執行過程

|**步驟**|**處理邊 [a, b]**|**find 尋找總舵主與路徑壓縮**|**union 合併動作**|**更新後的 father 狀態**|**剩餘幫派 size**|
|---|---|---|---|---|---|
|**1**|`[0, 1]`|`root_0 = 0`<br><br>  <br><br>`root_1 = 1`|不同幫派，`0` 歸順 `1`<br><br>  <br><br>`father[0] = 1`|`{0: 1, 1: 1, 2: 2, 3: 3, 4: 4}`|**4**|
|**2**|`[0, 2]`|`find(0)`: 路徑 `0 -> 1`，找到 `root_0 = 1`<br><br>  <br><br>`root_2 = 2`|不同幫派，`1` 歸順 `2`<br><br>  <br><br>`father[1] = 2`|`{0: 1, 1: 2, 2: 2, 3: 3, 4: 4}`|**3**|
|**3**|`[0, 3]`|`find(0)`: 路徑 `0 -> 1 -> 2`，找到 `root_0 = 2`<br><br>  <br><br>**路徑壓縮**：將 `0` 和 `1` 直接指向 `2`<br><br>  <br><br>`root_3 = 3`|不同幫派，`2` 歸順 `3`<br><br>  <br><br>`father[2] = 3`|`{0: 2, 1: 2, 2: 3, 3: 3, 4: 4}`|**2**|
|**4**|`[1, 4]`|`find(1)`: 路徑 `1 -> 2 -> 3`，找到 `root_1 = 3`<br><br>  <br><br>**路徑壓縮**：將 `1` 和 `2` 直接指向 `3`<br><br>  <br><br>`root_4 = 4`|不同幫派，`3` 歸順 `4`<br><br>  <br><br>`father[3] = 4`|`{0: 2, 1: 3, 2: 3, 3: 4, 4: 4}`|**1**|

#### 最終結果

迴圈結束後，檢查 `self.size == 1` 為 `True`，因此回傳 **`True`**，成功驗證這是一棵合法的樹。