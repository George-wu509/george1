Lintcode 3659
在本题中，你需要设计一个电话目录管理系统类。

该电话目录管理系统的构造函数会接收一个整数类型的变量 `maxNumbers` ，该变量表示电话目录的最大编号。

除了构造函数以外，你还需要合理设计该类中的以下函数：

- `int get()`：获取电话目录中下一个可用编号，如果不存在可用编号则返回 -1
- `bool check(int number)`：检查指定编号是否可用
- `void release(int number)`：修改某个编号的状态为可用


|                  |     |
| ---------------- | --- |
| [[#### 題目及解法解釋]] |     |
|                  |     |


**样例 1**
输入：
```python
"""
3
["get()", "check(0)", "get()", "get()", "release(2)", "check(2)", "get()", "check(2)"]
```
输出：
```python
"""
[0, false, 1, 2, null, true, 2, false]
```

**样例 2**
输入：
```python
"""
0
["get()", "check(0)", "release(0)"]
```
```python
"""
[-1, false, null]
```



```python
class PhoneDirectory:

    def __init__(self, maxNumbers: int):
        self.available = [True] * maxNumbers

    """
    @return: the available number of the phone directory 
    """
    def get(self) -> int:
        for i in range(len(self.available)):
            if self.available[i]:
                self.available[i] = False
                return i
        return -1


    """
    @param number: the number to be checked
    @return: check whether the number of the phone directory is available
    """
    def check(self, number: int) -> bool:
        if number < 0 or number >= len(self.available):
            return False
        return self.available[number]


    """
    @param number: the number of the phone directory to be released
    @return: nothing
    """
    def release(self, number: int):
        if number < 0 or number >= len(self.available):
            return
        self.available[number] = True
```
pass





#### 題目及解法解釋
```
在leetcode Design Phone Directory(在本题中，你需要设计一个电话目录管理系统类), 請解釋題目以及簡單解釋以下的解法的idea以及流程並以以下為例:

3

["get()", "check(0)", "get()", "get()", "release(2)", "check(2)", "get()", "check(2)"]
```
### 題目解釋（Design Phone Directory）

這題要求設計一個電話號碼管理系統，系統在初始化時會給定一個整數 `maxNumbers`，代表系統擁有從 `0` 到 `maxNumbers - 1` 的號碼可供分配。需要實作以下三個功能：

- **`get()`**：分配一個目前「未被使用」的號碼並回傳。如果所有號碼都被佔用了，則回傳 `-1`（分配順序不限）。
    
- **`check(number)`**：檢查指定的 `number` 目前是否可以分配（可用回傳 `True`，已被佔用或超出範圍回傳 `False`）。
    
- **`release(number)`**：釋放指定的 `number`，讓它重新變回「可使用」的狀態（若原本就可用則無影響）。
    

### 解法 Idea 與流程

這段程式碼的核心概念是「用布林陣列（Boolean Array）的索引直接對應電話號碼」，以記錄每個號碼的狀態：

1. **初始化 (`__init__`)**： 建立長度為 `maxNumbers` 的陣列 `self.available`，全部預設為 `True`。陣列的索引 `i` 代表電話號碼 `i`，`True` 表示可用，`False` 表示已被佔用。
    
2. **取得號碼 (`get`)**： 從索引 `0` 開始由前往後線性掃描（Linear Scan），找到第一個值為 `True` 的位置，將其改為 `False`（標記為已使用）並回傳該索引。若掃描完都沒找到，回傳 `-1`。時間複雜度為 $O(N)$。
    
3. **檢查號碼 (`check`)**： 先檢查 `number` 是否在合法範圍（`0` 到 `maxNumbers - 1`）內，接著直接透過陣列索引回傳 `self.available[number]` 的布林值。時間複雜度為 $O(1)$。
    
4. **釋放號碼 (`release`)**： 同樣先做邊界檢查，確認合法後直接將 `self.available[number]` 設回 `True`。時間複雜度為 $O(1)$。
    

### 範例逐步追蹤

**初始狀態**：`maxNumbers = 3` 此時系統擁有號碼 `0, 1, 2`，`self.available` 為 `[True, True, True]`。

|**步驟**|**呼叫操作**|**執行邏輯說明**|**回傳值**|**self.available 狀態 ([0, 1, 2])**|
|---|---|---|---|---|
|**1**|`get()`|從頭掃描，發現索引 `0` 為 `True`，改為 `False` 並回傳|`0`|`[False, True, True]`|
|**2**|`check(0)`|查詢索引 `0` 的狀態，目前為 `False`|`False`|`[False, True, True]`|
|**3**|`get()`|索引 `0` 為 `False`，往下找到索引 `1` 為 `True`，改為 `False` 並回傳|`1`|`[False, False, True]`|
|**4**|`get()`|索引 `0, 1` 皆為 `False`，找到索引 `2` 為 `True`，改為 `False` 並回傳|`2`|`[False, False, False]`|
|**5**|`release(2)`|將索引 `2` 重新標記為 `True`|_(無)_|`[False, False, True]`|
|**6**|`check(2)`|查詢索引 `2` 的狀態，目前為 `True`|`True`|`[False, False, True]`|
|**7**|`get()`|索引 `0, 1` 皆為 `False`，找到索引 `2` 為 `True`，改為 `False` 並回傳|`2`|`[False, False, False]`|
|**8**|`check(2)`|查詢索引 `2` 的狀態，剛剛已被領走，目前為 `False`|`False`|`[False, False, False]`|