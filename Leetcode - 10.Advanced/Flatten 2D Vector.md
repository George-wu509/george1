Lintcode 601 
设计一个迭代器来实现摊平二维向量的功能

例1:
```python
"""
输入:[[1,2],[3],[4,5,6]]
输出:[1,2,3,4,5,6]
```
例2:
```python
"""
输入:[[7,9],[5]]
输出:[7,9,5]
```


|                              |     |
| ---------------------------- | --- |
| [[#### 设计一个迭代器来实现摊平二维向量的功能]] |     |
| [[#### 摊平二维向量跟嵌套的列表比較]]      |     |
|                              |     |

#### 设计一个迭代器来实现摊平二维向量的功能
```python
class Vector2D(object):

    # @param vec2d {List[List[int]]}
    def __init__(self, vec2d):
        self.vec2d = vec2d
        self.row, self.col = 0, -1
        self.next_elem = None

    # @return {int} a next element
    def next(self):
        if self.next_elem is None:
            self.hasNext()
            
        temp, self.next_elem = self.next_elem, None
        return temp

    # @return {boolean} true if it has next element or false
    def hasNext(self):
        # 修正點：明確檢查 is not None，避免元素為 0 時被誤判為 False
        if self.next_elem is not None:
            return True
        
        self.col += 1
        while self.row < len(self.vec2d) and self.col >= len(self.vec2d[self.row]):
            self.row += 1
            self.col = 0
            
        if self.row < len(self.vec2d) and self.col < len(self.vec2d[self.row]):
            self.next_elem = self.vec2d[self.row][self.col]
            return True
            
        return False
```
pass
解釋:
step1: 在init function create self.vec2d, row, col跟next_elem存下一個找到的在真實數字(即使在list裡面)
step2: 每次next()如果next_elem不是空就會跑hasNext() function, hasNext()就是往前探路, 如果找到真實數字就存到next_elem, 而如果next()裡next_elem非空, 則這就是找到的數



### 1. 核心設計思想（Idea）：「探路快取模式」

要攤平（Flatten）二維陣列，最棘手的邊界情況是**陣列裡可能夾雜空列表**，例如 `[[1], [], [], [2], []]`。

如果 `hasNext()` 只是單純看指標有沒有超出陣列長度，遇到後面的 `[]` 時就會誤判為「還有元素」。因此，這段程式碼採用了迭代器（Iterator）設計中非常標準的「探路 + 快取（Lookahead & Caching）」策略：

- **把「找下一個有效數字」的苦差事全交給 `hasNext()`**：每次呼叫 `hasNext()`，它就從目前位置往前走，用 `while` 迴圈自動跳過所有走到底的列或空列表，直到抓到下一個真正的數字，放進 `self.next_elem` 這個「暫存槽」裡。
    
- **`next()` 變得很單純**：不管外部有沒有先呼叫過 `hasNext()`，它只要確保暫存槽 `self.next_elem` 裡有東西（沒有就叫 `hasNext()` 去抓），然後把東西拿出來、清空暫存槽即可。
    
- **防呆機制（Idempotency）**：因為有 `self.next_elem` 當快取，就算使用者連續呼叫 10 次 `hasNext()`，指標也只會往前推進一次，不會重複移動。
    

### 3. 三個函式的分工解析

- **`__init__(self, vec2d)`（初始化）**
    - 存下二維陣列 `vec2d`。
    - 將指標設在 `(row = 0, col = -1)`。**為什麼 `col` 是 `-1`？** 因為 `hasNext()` 每次探路的第一步都是 `self.col += 1`，從 `-1` 加 `1` 剛好會落在第 `0` 欄，讓第一次探路與後續每一次探路的邏輯完全一致。
    - `self.next_elem = None` 表示目前暫存槽是空的。
        
- **`hasNext(self)`（探路與快取）**
    1. **檢查快取**：如果 `self.next_elem is not None`，代表之前已經探好路了，直接回傳 `True`。
    2. **往前走一步**：`self.col += 1`，試探同一列的下一個位置。
    3. **跨列與跳過空陣列**：利用 `while self.row < len(self.vec2d) and self.col >= len(self.vec2d[self.row]):`，只要目前 `col` 超出該列長度（包含該列本身就是空的 `[]`，長度為 `0`，`0 >= 0` 也會成立），就自動換到下一列開頭（`row += 1, col = 0`）。
    4. **確認結果**：跳出迴圈後，如果 `row` 還在合法範圍內，就把找到的數字存進 `self.next_elem` 並回傳 `True`；否則代表整個二維陣列都走完了，回傳 `False`。
        
- **`next(self)`（取值與清空）**
    1. **確保有值**：如果 `self.next_elem is None`（代表使用者沒有先呼叫 `hasNext()` 就直接呼叫 `next()`），主動呼叫一次 `self.hasNext()` 把下一個數字抓進暫存槽。
    2. **取出並重置**：用 `temp` 接住 `self.next_elem` 的值，同時把 `self.next_elem` 設回 `None`（代表這個數字已被消耗，下次需要重新探路），最後回傳 `temp`。

### 4. 實際演練：以 `[[1, 2], [3], [4, 5, 6]]` 為例

假設我們依序執行呼叫，觀察內部狀態 `(row, col)` 與 `next_elem` 的變化：

| 操作步驟                            | 執行細節與指標變化                                                                         | `row` | `col` | `next_elem` | 回傳值               |
| ------------------------------- | --------------------------------------------------------------------------------- | ----- | ----- | ----------- | ----------------- |
| **1. `Vector2D(vec2d)`**        | 初始化指標在第一列之前，暫存槽為空                                                                 | `0`   | `-1`  | `None`      | —                 |
| **2. `hasNext()`**              | `col` 變 `0`；`0 < 2` 不進 while；抓取 `vec2d[0][0]`                                     | `0`   | `0`   | `1`         | `True`            |
| **3. `next()`**                 | `next_elem` 已有值 `1`，直接取出並清空快取                                                     | `0`   | `0`   | `None`      | **`1`**           |
| **4. `next()`** _(未先呼 hasNext)_ | 發現 `next_elem` 是 `None`，自動呼叫 `hasNext()`：`col` 變 `1`，抓取 `vec2d[0][1] = 2`，隨即取出並清空 | `0`   | `1`   | `None`      | **`2`**           |
| **5. `hasNext()`**              | `col` 變 `2`；觸發 while（`2 >= len([1,2])`），換列為 `row=1, col=0`；抓取 `vec2d[1][0]`       | `1`   | `0`   | `3`         | `True`            |
| **6. `hasNext()`** _(重複呼叫)_     | 檢查到 `next_elem` 已經是 `3`（非 `None`），直接回傳，指標不動                                       | `1`   | `0`   | `3`         | `True`            |
| **7. `next()`**                 | 取出快取中的 `3` 並清空                                                                    | `1`   | `0`   | `None`      | **`3`**           |
| **8. 連續三次 `next()`**            | 依序換到 `row=2`，分別走過 `col=0, 1, 2`，取出 `4`, `5`, `6`                                  | `2`   | `2`   | `None`      | **`4`, `5`, `6`** |
| **9. `hasNext()`**              | `col` 變 `3`；觸發 while（`3 >= 3`），`row` 變成 `3, col=0`；因 `row == len(vec2d)` 結束       |       |       |             |                   |


### 2. 時間複雜度分析（Time Complexity）

假設二維陣列中總共有 **$N$ 個整數元素**，以及 **$R$ 個子陣列（列數）**。

|**函式**|**單次最壞情況（Worst-Case）**|**均攤時間複雜度（Amortized）**|
|---|---|---|
|**`__init__`**|$O(1)$|$O(1)$|
|**`hasNext()`**|$O(R)$|**$O(1)$**|
|**`next()`**|$O(R)$|**$O(1)$**|

#### 為什麼是這樣的複雜度？

1. **`__init__` 為 $O(1)$**：
    
    初始化時並沒有複製整個陣列，只是將 `self.vec2d` 指向原本的記憶體位址，並宣告三個變數（`row`、`col`、`next_elem`），花費常數時間。
    
2. **單次最壞情況為 $O(R)$**：
    
    如果輸入包含大量連續的空列表，例如 `[[], [], [], ..., [], [1]]`（前面有 $R-1$ 個空陣列），那麼在第一次呼叫 `hasNext()` 或 `next()` 時，`while` 迴圈必須連續跳過這 $R-1$ 個空列才能找到 `1`，因此單次呼叫最壞會花費 $O(R)$ 的時間。
    
3. **均攤時間複雜度（Amortized）為 $O(1)$**：
    
    這是面試官最看重的分析重點。雖然單次呼叫可能遇到 $O(R)$ 的跳躍，但兩個指標 `row` 和 `col` **永遠只會往前走、不會回頭**：
    
    - 在整個走訪生命週期中，`row` 最多只會遞增 $R$ 次。
        
    - `col` 走過的有效元素總數加起來剛好是 $N$ 次。
        
    - 也就是說，從頭到尾把所有元素取完，所有 `hasNext()` 與 `next()` 呼叫加起來的**總操作次數為 $O(N + R)$**。
        
    - 當我們將這 $O(N + R)$ 的總成本平均分攤到每次呼叫上時，**每次操作的均攤時間複雜度就是 $O(1)$**（一般情況下列數 $R$ 不會遠大於元素總數 $N$；若算上空列，精確寫法為均攤 $O(\frac{N+R}{N})$）。
        

### 3. 空間複雜度分析（Space Complexity）

- **額外空間複雜度（Auxiliary Space）：$O(1)$**
    

#### 為什麼是 $O(1)$？

設計迭代器（Iterator）最大的忌諱，就是在 `__init__` 時直接開一個一維陣列把所有數字存起來（那樣空間會變成 $O(N)$，而且無法應對動態資料流）。

這份寫法在執行過程中：

1. `self.vec2d = vec2d` 在 Python 中只是建立一個**參照（Reference）**，並沒有複製二維陣列裡的資料。
    
2. 除此之外，整個物件只額外使用了 `row`、`col`、`next_elem`（以及 `next()` 裡的區域變數 `temp`）這幾個純量變數。
    

無論輸入的二維陣列有 10 個還是 1,000 萬個數字，程式額外佔用的記憶體空間都是固定不變的，因此空間複雜度為 **$O(1)$**。



#### 摊平二维向量跟嵌套的列表比較
```
那Leetcode Flatten 2D Vector的solution code跟Flatten Nested List Iterator questions的解法應該是相同的? 因為一個是摊平二维向量, 另一個是嵌套的列表实现一个迭代器将其摊平? 如果有不同請比較分析
```
**不完全相同**——兩者的**核心設計模式（延遲探路 `Lookahead`）完全一致**，但因為「巢狀深度（Depth）」不同，底層使用的資料結構與程式碼實作有本質上的差異。

簡單來說：**Flatten 2D Vector 只要用「雙指標」就能解決；但 Flatten Nested List Iterator 必須升級成「堆疊（Stack）」或「遞迴（Recursion）」。**

### 1. 為什麼不能直接套用？關鍵在於「深度」

- **Flatten 2D Vector（LeetCode 251）**：輸入保證是**固定 2 層**的二維陣列（`List[List[int]]`）。你永遠知道第一層是 `row`、第二層裡裝的一定是整數 `int`，所以只需要兩個數字指標 `(row, col)` 就能精準定位。
    
- **Flatten Nested List Iterator（LeetCode 341）**：輸入是**任意深度**的巢狀結構（例如 `[1, [4, [6, [7, []]]]]`），且每個元素被包裝成 `NestedInteger` 物件（可能是單一數字，也可能是另一個列表）。如果只用 `(row, col)`，當你走到 `[4, [6]]` 的第二個元素時，它不是數字而是另一個列表，指標會瞬間失去方向。
    

### 2. 兩題全面比較

|**比較維度**|**Flatten 2D Vector (LC 251)**|**Flatten Nested List Iterator (LC 341)**|
|---|---|---|
|**巢狀深度**|**固定 2 層**（`List[List[int]]`）|**任意 $D$ 層**（深度未知，可無限巢狀）|
|**元素型別**|純粹的 `int` 列表|`NestedInteger` 介面（需用 `.isInteger()` 判斷）|
|**核心資料結構**|**雙指標**（`row`, `col`）|**堆疊（Stack）** 或 遞迴生成器（Generator）|
|**`hasNext()` 的工作**|用 `while` 跳過空列，移動 `row/col`|用 `while` 將堆疊頂端的列表**不斷拆解（Unpack）**，直到堆疊頂端是單一整數|
|**均攤時間複雜度**|$O(1)$|$O(1)$|
|**額外空間複雜度**|**$O(1)$**（僅存兩個指標）|**$O(D)$**（$D$ 為最大巢狀深度，最壞 $O(N)$）|

### 3. Flatten Nested List Iterator 的標準寫法（對照組）

為了讓你更直觀看出差異，以下是 LC 341 最標準的 **Stack + 延遲拆解** 解法。注意看它的 `hasNext()` 與 `next()` 是如何呼應你原本的 2D Vector 程式碼：

Python

```
class NestedIterator(object):

    def __init__(self, nestedList):
        # 將最外層列表「反轉」放入 stack，這樣 pop() 時才會由左到右取出
        self.stack = nestedList[::-1]

    def next(self):
        # 題目通常保證呼叫 next() 前會先呼叫 hasNext()；
        # 若要像 2D Vector 一樣防呆，這裡也可以加上 if not self.hasNext(): return None
        return self.stack.pop().getInteger()

    def hasNext(self):
        # 只要 stack 還有東西，就檢查最頂端的元素
        while self.stack:
            top = self.stack[-1]
            
            # 如果頂端已經是「單一數字」，探路成功！直接回傳 True
            if top.isInteger():
                return True
            
            # 如果頂端是「列表」（包含空列表 []），把它彈出並反轉拆解塞回 stack
            self.stack.pop()
            self.stack.extend(top.getList()[::-1])
            
        return False
```

### 4. 兩者共通的靈魂：相同的迭代器設計哲學

雖然一個用指標、一個用 Stack，但這兩題在面試時考察的**工程思維（Design Pattern）一模一樣**：

1. **禁止在 `__init__` 裡一次全部攤平（No Eager Flattening）**：
    
    兩題最直覺的暴力解都是「在 `__init__` 裡把所有數字塞進一個新陣列」，但這在真實系統中會造成初始化極慢且耗費 $O(N)$ 記憶體。兩份最佳解都採用 **Lazy Evaluation（隨用隨取）**。
    
2. **`hasNext()` 負責清理空殼與探路**：
    
    不管是 2D Vector 的 `[[], [], [1]]`，還是 Nested List 的 `[[[]], [1]]`，裡面都可能藏著沒有數字的空列表。兩者的 `hasNext()` 都利用 `while` 迴圈把「尋找下一個真正整數」的邏輯包起來，確保回傳 `True` 時，下一個元素一定準備好了。
    
3. **冪等性（Idempotency）**：
    
    連續呼叫多次 `hasNext()` 都不會改變狀態：
    
    - 2D Vector 靠 `self.next_elem is not None` 擋住重複推進。
        
    - Nested List 靠 `if top.isInteger(): return True`（只偷看 `stack[-1]` 而不 `pop`）擋住重複拆解。