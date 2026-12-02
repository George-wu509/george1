Lintcode 528
给你一个嵌套的列表，实现一个迭代器将其摊平。  
一个列表的每个元素可能是整数或者一个列表。

**样例1**
```python
"""
输入: list = [[1,1],2,[1,1]]
输出: [1,1,2,1,1]
```
**样例2**
```python
"""
输入: list = [1,[4,[6]]]
输出: [1,4,6]
```



```python
class NestedIterator(object):

    def __init__(self, nestedList):
        self.next_elem = None
        self.stack = []
        for elem in reversed(nestedList):
            self.stack.append(elem)
            
    # @return {int} the next element in the iteration
    def next(self):
        if self.next_elem is None:
            self.hasNext()
        temp, self.next_elem = self.next_elem, None
        return temp
        
    # @return {boolean} true if the iteration has more element or false
    def hasNext(self):
        if self.next_elem:
            return True
            
        while self.stack:
            top = self.stack.pop()
            if top.isInteger():
                self.next_elem = top.getInteger()
                return True
            for elem in reversed(top.getList()):
                self.stack.append(elem)
        return False
```
pass

list = [1,[4,[6]]]
解釋:
step1: (倒著放進待辦清單). 在__init__裡宣告next_elem=None, stack=[]. 從後面開始加入, stack = [ [ 4, [6]],  1]

step2: (hasNext(): 剝洋蔥找下一個整數, 真正的攤平引擎). 檢查 `stack` 頂端：如果是List，就拆開並一樣倒序塞回 `stack`；重複這個動作，直到**露出一個真正的整數**並暫存到 `self.next_elem` 才停手, 遇到 `[4, [6]]` 時，先拆成 `[[6], 4]`，看到頂端 `4` 是整數就停下來暫存

step3: (next(): 交貨並清空暫存)




這段程式碼的核心技巧是「反向堆疊（Reversed Stack）＋ 延遲展開（Lazy Evaluation）」，把巢狀結構的攤平過程分散到每次呼叫 `hasNext()` 時才執行，而不是在 `__init__` 就一口氣展開所有元素。

下面先以 `[[1,1], 2, [1,1]]` 逐步追蹤狀態變化，再說明它與 Python 標準 Iterator 的差異。

### 一、以 `[[1,1], 2, [1,1]]` 舉例追蹤

注意：堆疊（Stack）是**後進先出（LIFO）**，所以 `reversed()` 的目的是讓原本排在最前面的元素被壓在堆疊最頂端（最後放進去、最先拿出來）。
#### 1. 初始化：`__init__([[1,1], 2, [1,1]])`

- `reversed` 順序為 `[1,1]` → `2` → `[1,1]`。
- `self.stack` 狀態（右側為堆疊頂端 `top`）：`[[1,1], 2, [1,1]]`（最右邊的 `[1,1]` 是原本第一個元素）。
- `self.next_elem = None`

#### 2. 取得第 1 個元素：外部呼叫 `hasNext()` → `next()`

- **`hasNext()` 執行：**
    - `self.next_elem` 為 `None`，進入 `while self.stack:` 迴圈。
    - **第 1 輪 pop：** 彈出頂端的 `[1,1]`。它不是整數（`isInteger() == False`），反向拆解後依序推入 `1`、`1`。此時 `stack` 變成 `[[1,1], 2, 1, 1]`。
    - **第 2 輪 pop：** 彈出頂端的 `1`。它是整數（`isInteger() == True`），將 `self.next_elem = 1`，回傳 `True`。
- **`next()` 執行：**
    - `self.next_elem` 已經有值（`1`），直接取出 `temp = 1`，並把 `self.next_elem` 清空為 `None`。
    - 回傳 **`1`**。（此時 `stack` 剩下 `[[1,1], 2, 1]`）

#### 3. 取得第 2 個元素：外部呼叫 `hasNext()` → `next()`
- **`hasNext()` 執行：** 彈出頂端的 `1`（是整數），設定 `self.next_elem = 1`，回傳 `True`。
- **`next()` 執行：** 取出並清空 `next_elem`，回傳 **`1`**。（此時 `stack` 剩下 `[[1,1], 2]`）

#### 4. 取得第 3 個元素：外部呼叫 `hasNext()` → `next()`
- **`hasNext()` 執行：** 彈出頂端的 `2`（是整數），設定 `self.next_elem = 2`，回傳 `True`。
- **`next()` 執行：** 取出並清空 `next_elem`，回傳 **`2`**。（此時 `stack` 剩下 `[[1,1]]`）

#### 5. 取得第 4、5 個元素與結束

- 第 4 次：彈出 `[1,1]` 拆成 `1, 1` 推入，接著彈出 `1` → 回傳 **`1`**。
- 第 5 次：彈出最後一個 `1` → 回傳 **`1`**。（此時 `stack` 為空 `[]`）
- 第 6 次呼叫 `hasNext()`：`self.next_elem` 為 `None` 且 `self.stack` 為空，跳出迴圈回傳 **`False`**，迭代結束。

> **小細節（潛在 Bug）：** 這段寫法中 `if self.next_elem:` 若遇到數字 `0`，在 Python 中 `bool(0)` 為 `False`，會導致 `hasNext()` 誤以為還沒找過下一個元素而多 pop 一次（把 `0` 吞掉）。比較嚴謹的寫法應該用 `if self.next_elem is not None:`。

### 二、這是否是一個 Python 標準 Iterator？

**不是。** 這其實是 **Java 風格的 Iterator 設計**（LeetCode 為了跨語言統一介面，直接把 Java 的 `hasNext()` / `next()` 照搬到 Python 題目模板中）。

根據 **Python Iterator Protocol（迭代器協定）**，一個標準的 Python Iterator 必須實作以下兩個魔術方法（Dunder Methods）：

|**比較項目**|**題目中的設計（Java 風格）**|**Python 標準 Iterator**|
|---|---|---|
|**可迭代宣告**|無|必須實作 `__iter__(self)`，通常直接 `return self`|
|**取得下一筆**|`next(self)` 與 `hasNext(self)` 搭配使用|必須實作 `__next__(self)`（Python 3）|
|**結束信號**|`hasNext()` 回傳 `False`|沒有元素時拋出 `StopIteration` 例外|
|**原生語法支援**|不能直接放進 `for x in obj:` 或 `list(obj)`|可直接用於 `for` 迴圈、`next()` 內建函式、`list()` 轉換|

如果要把這段程式碼改寫成符合 Python 標準協定的 Iterator，只需在類別中補上 `__iter__` 並將 `next` 改名為 `__next__`（無元素時 `raise StopIteration`），就能直接寫出 `for num in NestedIterator(nestedList):` 的 Pythonic 語法。