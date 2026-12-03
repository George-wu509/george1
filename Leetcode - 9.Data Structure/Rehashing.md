Lintcode 129
哈希表容量的大小在一开始是不确定的。如果哈希表存储的元素太多（如超过容量的十分之一），我们应该将哈希表容量扩大一倍，并将所有的哈希值重新安排。假设你有如下一哈希表：

`size=3`, `capacity=4`

```python
"""
[null, 21, 14, null]
       ↓    ↓
       9   null
       ↓
      null
```

哈希函数为：

```python
"""
int hashcode(int key, int capacity) {
    return key % capacity;
}
```

这里有三个数字9，14，21，其中21和9共享同一个位置，因为它们有相同的哈希值1(21 % 4 = 9 % 4 = 1)。我们将它们存储在同一个链表中。

重建哈希表，将容量扩大一倍，我们将会得到：

`size=3`, `capacity=8`

```python
"""index:   0    1    2    3     4    5    6   7
hash : [null, 9, null, null, null, 21, 14, null]
```

给定一个哈希表，返回重哈希后的哈希表。


**样例 1：**
输入：
```python
"""
hashTable = [null, 21->9->null, 14->null, null]
```
输出：
```python
"""
[null, 9->null, null, null, null, 21->null, 14->null, null]
```
解释：

将哈希表容量扩大一倍，并将所有的哈希值重新安排。

哈希表容量的大小在一开始是不确定的。如果哈希表存储的元素太多（如超过容量的十分之一），我们应该将哈希表容量扩大一倍，并将所有的哈希值重新安排。假设你有如下一哈希表：
`size=3`, `capacity=4`
```python
"""
[null, 21, 14, null]
       ↓    ↓
       9   null
       ↓
      null
```
哈希函数为：
```python
"""
int hashcode(int key, int capacity) {
    return key % capacity;
}
```
这里有三个数字9，14，21，其中21和9共享同一个位置，因为它们有相同的哈希值1(21 % 4 = 9 % 4 = 1)。我们将它们存储在同一个链表中。

重建哈希表，将容量扩大一倍，我们将会得到：
`size=3`, `capacity=8`
```
index:   0    1    2    3     4    5    6   7
hash : [null, 9, null, null, null, 21, 14, null]
```
给定一个哈希表，返回重哈希后的哈希表。


```python
class Solution:
    def addlistnode(self, node, number):
        if node.next != None:
            self.addlistnode(node.next, number)
        else:
            node.next = ListNode(number)

    def addnode(self, anshashTable, number):
        p = number % len(anshashTable)
        if anshashTable[p] == None:
            anshashTable[p] = ListNode(number)
        else:
            self.addlistnode(anshashTable[p], number)

    def rehashing(self,hashTable):
        HASH_SIZE = 2 * len(hashTable)
        anshashTable = [None for i in range(HASH_SIZE)]
        for item in hashTable:
            p = item
            while p != None:
                self.addnode(anshashTable,p.val)
                p = p.next
        return anshashTable
```
pass

這題的核心目標是：**當雜湊表（Hash Table）快被裝滿、碰撞變多時，將底層陣列的空間放大 2 倍，並把所有舊資料重新計算位置放進去。**

### 一、 解題核心 Idea：為什麼需要 Rehashing？

雜湊表就像一排「置物櫃」，每個數字透過取餘數（`number % 櫃子總數`）決定要放進哪一格。

- 如果櫃子太少、東西太多，不同數字算出來的位置就會重複（稱為**雜湊碰撞 Hash Collision**）。
    
- 這段程式採用 **鏈結串列法（Separate Chaining）** 解決碰撞：同一個格子裡如果已經有數字，就把新數字像火車車廂一樣接在後面（`ListNode`）。
    
- 但如果「火車」接太長，每次找資料都要從頭走到尾，效率會從 $O(1)$ 退化成 $O(n)$。因此需要 **Rehashing**：把櫃子數量變成 **2 倍**，讓原本擠在一起的數字重新打散分配。
    

> **關鍵細節**：櫃子總數（`HASH_SIZE`）變了，取餘數的分母就變了，所以**不能直接把舊陣列複製貼上**，必須把每個數字拿出來重新算 `number % 新長度`。

### 二、 三個 Functions 的作用與邏輯

這三個函式是「由大到小」的分工關係：

#### 1. `rehashing(self, hashTable)` — 總指揮（開新表、搬資料）

- **作用**：建立 2 倍大的新雜湊表，走訪舊表中的每一個格子與每一條鏈結串列，把裡面的數字交給 `addnode` 放進新表。
    
- **關鍵邏輯**：
    
    - `HASH_SIZE = 2 * len(hashTable)`：算出新陣列長度。
        
    - `for item in hashTable:`：一格一格檢查舊陣列。
        
    - `while p != None:`：如果那一格有一串 `ListNode`，就順著 `p = p.next` 把整串的 `p.val` 都取出來搬家。
        

#### 2. `addnode(self, anshashTable, number)` — 櫃檯人員（算位置、決定直接放或排隊）

- **作用**：計算 `number` 在新表中應該去哪一格，並放進去。
    
- **關鍵邏輯**：
    
    - `p = number % len(anshashTable)`：用新長度取餘數，算出目標索引 `p`。
        
    - `if anshashTable[p] == None:`：如果該格是空的，直接建立一個新的頭節點 `ListNode(number)` 放進去。
        
    - `else:`：如果該格已經有節點了（發生碰撞），就呼叫 `addlistnode` 把它接到這串鏈結的最後面。
        

#### 3. `addlistnode(self, node, number)` — 尾部掛載員（處理碰撞）

- **作用**：當某個格子已經有 `ListNode` 時，用遞迴（Recursion）一路找到該串鏈結的尾巴，把新數字接上去。
    
- **關鍵邏輯**：
    
    - `if node.next != None:`：只要後面還有節點，就繼續往下找（`self.addlistnode(node.next, number)`）。
        
    - `else:`：找到尾巴了（`node.next` 是空的），就把 `ListNode(number)` 接在這裡。
        

### 三、 實際範例演練：`hash_table = [null, 21, null, null, 14, null]`

假設輸入的舊雜湊表長度為 `6`（索引 `0` 到 `5`），裡面在索引 `1` 放了 `21`，索引 `4` 放了 `14`：

1. **初始化新表 (`rehashing`)**
    
    - 舊表長度 `len(hashTable) = 6`。
        
    - `HASH_SIZE = 2 * 6 = 12`。
        
    - 建立長度為 `12` 的 `anshashTable`（索引 `0` 到 `11`，全部為 `None`）。
        
2. **走訪舊表搬移資料**
    
    - **Index 0**：`None` $\rightarrow$ 跳過。
        
    - **Index 1**：找到節點 `21` $\rightarrow$ 呼叫 `addnode(anshashTable, 21)`：
        
        - 計算新位置：`21 % 12 = 9`。
            
        - 檢查 `anshashTable[9]` 為 `None`，直接放入 `ListNode(21)`。
            
    - **Index 2, 3**：`None` $\rightarrow$ 跳過。
        
    - **Index 4**：找到節點 `14` $\rightarrow$ 呼叫 `addnode(anshashTable, 14)`：
        
        - 計算新位置：`14 % 12 = 2`。
            
        - 檢查 `anshashTable[2]` 為 `None`，直接放入 `ListNode(14)`。
            
    - **Index 5**：`None` $\rightarrow$ 跳過。
        
3. **回傳結果**
    
    - `anshashTable` 變成：`[null, null, 14, null, null, null, null, null, null, 21, null, null]`。
        

> **補充（如果發生碰撞會怎樣？）**：假設舊表 Index 1 原本是 `21 -> 9`，搬完 `21`（放在新表 Index 9）之後，接著搬 `9` 時會算出 `9 % 12 = 9`。此時 `addnode` 發現新表 Index 9 已經有 `21` 了，就會呼叫 `addlistnode`，把 `9` 接在 `21` 後面，變成 `21 -> 9`。

### 四、 Hash Size 跟 Capacity 的差別是什麼？

在資料結構實作中，這兩個詞代表完全不同的概念：

|**名稱**|**中文含義**|**對應概念**|**在範例中的數值**|
|---|---|---|---|
|**Capacity（容量）**|底層陣列的**總格子數**|停車場總共有幾個車位|`len(hashTable)`（題目變數叫 `HASH_SIZE` 其實指的是 Capacity）|
|**Size（大小／數量）**|目前**實際存入的元素總數**|停車場裡目前停了幾台車|總共有幾個 `ListNode`（例如 `21` 和 `14`，共 2 個）|

#### 為什麼會從 `size=3, capacity=4` 變成 `size=3, capacity=8`？

這是由 **負載因子（Load Factor）** 決定的，公式為：

$$\text{Load Factor} = \frac{\text{Size}}{\text{Capacity}}$$

1. **擴容前（`size=3, capacity=4`）**
    
    - 陣列只有 `4` 格，但已經塞了 `3` 筆資料。
        
    - 此時的負載因子高達 $\frac{3}{4} = 0.75$（在 Java `HashMap` 等標準庫中，`0.75` 就是觸發擴容的警戒線）。
        
2. **觸發 Rehashing**
    
    - 系統判定空間太擁擠，決定將底層陣列擴充為原本的 2 倍，因此 `capacity` 從 `4` 變成 `8`。
        
3. **擴容後（`size=3, capacity=8`）**
    
    - 系統把原本的 `3` 筆資料用 `% 8` 重新放進新陣列。
        
    - 因為**沒有新增或刪除任何資料**，實際儲存的元素數量依然是 `size=3`，但總格子數變成了 `capacity=8`，負載因子隨之下降為 $\frac{3}{8} = 0.375$，碰撞機率大幅降低。



```
所以假設我們要做rehashing, 單純把譬如ans = (104x33^4 +104x33^3 +104x33^2 +104x33^1 +104) %size 改成 ans = (104x33^4 +104x33^3 +104x33^2 +104x33^1 +104) %(2*size)也就是hash size改成兩倍這樣可以嗎? 或者會發生甚麼事
```
**單就「計算新位置」這件事來說，把 `% size` 改成 `% (2 * size)` 是完全正確的**——這正是 Rehashing 計算新索引的核心公式。

但如果你在程式裡「只改了這個公式」，而沒有配合其他動作，雜湊表會立刻壞掉，甚至發生「明明存過資料卻查不到」的靈異現象。具體來說會發生以下三件事：

### 1. 舊資料會「憑空消失」（沒有同步搬家）

雜湊表的「寫入」與「查詢」必須使用同一套規則。如果你只把公式的 `% size` 改成 `% (2 * size)`，卻沒有開一個新陣列把舊資料搬過去，舊資料就會留在原地導致找不到。

- **實際算一次（以你的公式為例）**：
    
    你的公式 `104*33^4 + 104*33^3 + 104*33^2 + 104*33^1 + 104`（這正是字串 `"hhhhh"` 的 Polynomial Rolling Hash，`'h'` 的 ASCII 是 `104`）算出來是 **`127,281,208`**。
    
    - **擴容前 (`size = 6`)**：`127281208 % 6 = 4`，所以 `"hhhhh"` 存在 **Index 4**。
        
    - **直接改公式後 (`2 * size = 12`)**：`127281208 % 12 = 10`。當你再次查詢 `"hhhhh"` 時，程式會直接去 **Index 10** 找，但那裡是空的，因為資料還躺在 **Index 4**。
        

> **結論**：改 `% (2 * size)` 之前，必須先配置長度為 `2 * size` 的新陣列，並把舊陣列的每個元素重新算一次 `% (2 * size)` 放進去。

### 2. 如果你只存了「舊的餘數」，就無法直接算出新位置

從數學上看，一個數字 $X$ 對 `2 * size` 取餘數，結果只會有兩種可能：

1. **留在原地**：`X % size`
    
2. **往後移動 `size` 格**：`(X % size) + size`
    

例如剛剛的 `127,281,208`：

- `% 6` 的結果是 **`4`**。
    
- `% 12` 的結果是 **`10`**（剛好就是 `4 + 6`）。
    

**這會帶來什麼問題？**

如果你在實作雜湊表時，為了省空間**只存了舊位置 `4`，而把原始字串 `"hhhhh"` 或原始總和 `127,281,208` 丟掉了**，你就永遠無法知道擴容後它該留在 `4` 還是搬去 `10`。因此，雜湊表的節點裡**一定要保留原始 Key（或未對 `size` 取過餘數的完整 `hashCode`）**。

### 3. 防溢位（Overflow）的取餘數陷阱

你在問題中寫的是先把多項式全部加總完，最後才 `% size`：

$$\text{ans} = (104 \times 33^4 + 104 \times 33^3 + \dots + 104) \pmod{\text{size}}$$

但在寫程式時，如果字串有 100 個字元，$33^{100}$ 早就超過整數上限（Overflow）了。所以實務上（包含 LintCode 128 題）都會在**迴圈每一步**就先取餘數：

Python

```
ans = (ans * 33 + ord(c)) % size
```

**如果你是每一步都 `% size` 算出來的結果，就不能拿那個結果直接改成 `% (2 * size)`**，因為中間的進位資訊已經在每一步被截斷了，必須拿**原始字串**從頭再跑一次迴圈。

_(註：Java 的 `String.hashCode()` 解決這個問題的做法是：算 `hashCode` 時固定對 $2^{32}$ 取餘數，讓它與陣列長度無關；等到要放進雜湊表時，才拿這個固定的 `hashCode` 去 `% size` 或 `% (2 * size)`。)_

### 4. 額外副作用：`2 * size` 一定是偶數，可能讓碰撞變多

把容量直接乘以 2（`2 * size`）雖然實作最簡單，但會讓新容量變成**偶數**（甚至永遠是 2 的次方）。

- 如果你的雜湊函式設計得不夠好，算出來的數字剛好都是偶數，那麼拿偶數去 `% (2 * size)`，結果就**永遠只會落在偶數格子**，奇數格子全空著，浪費一半空間。
    
- 因此有些語言（如 C++ 的部分實作或早期雜湊表）在擴容時，會刻意挑選「大於 `2 * size` 的最小質數」當作新容量，讓餘數分佈得更均勻；而 Java `HashMap` 雖然堅持用 `2 * size`，但會在取餘數前多做一步「高位與低位 XOR 混合（Bit Mixing）」來打散規律。