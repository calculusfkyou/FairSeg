# DeepLabV3+ 敏感屬性分類器：三種輸入的比較（規格）

- 日期：2026-12-14
- 狀態：已確認（2026-12-14）
- 依據：[`spec_probe.md`](spec_probe.md)（12/1 的二值化 GAP probe）、[`results_probe.md`](results_probe.md)、12/3 meeting（「分類器可以先不做 GAP、二值化的版本看看」）與 2026-12-14 和使用者的討論
- 實作位置：`FairSeg/DeepLabv3+/`，沿用 `probe.py`、`probe_features.py` 與 12/1 抽好的 GAP 特徵

本文件標記說明（同 `spec.md`）：
- 沒有標記的設定：使用者已決定。
- **【我的建議】**：使用者沒有明確決定、由我提出的預設值，使用者可以改。
- **【待確認】**：還需要使用者決定的事。
- **【交給實作】**：不影響實驗結果，由寫程式的人決定。

---

## 1. 目的

12/1 的 probe 只看了一種輸入：「某層輸出 → GAP → 以 val median 二值化」。這一輪再加兩種輸入，三種一起比較，評估**特徵在哪一步之前就含有敏感屬性的資訊、資訊有沒有在 GAP 或二值化時流失**：

| 代號 | 輸入 | 和上一個版本的差別 |
|---|---|---|
| `binarized` | 某層輸出 → GAP → val median 二值化（12/1 的版本） | — |
| `gap`（版本 b） | 某層輸出 → GAP（連續值） | 不做二值化 |
| `raw`（版本 a） | 某層輸出攤平（channel × 位置） | 不做 GAP |

所以 `gap − binarized` 衡量二值化造成的差異，`raw − gap` 衡量 GAP 造成的差異。

這一輪只評估資訊量，不考慮結果能不能直接用在 proposed method（I-score 需要每個 channel 一個 0／1 數字）（使用者決定，2026-12-14）。

## 2. 目標、非目標、反目標

**目標**

- 三種輸入使用**同一個分類器、同一套 C 選擇與評估**，只差輸入（使用者決定，2026-12-14）。
- 每個（checkpoint, 屬性, 層, 輸入）在 val 上以 balanced accuracy 與 AUROC 判讀，附 95% CI；test 只報告。
- 版本之間做成對比較（第 8.2 節）。

**非目標（這一輪不做）**

- 把結果接回 proposed method（換層、換門檻、在其他輸入上做 I-score + BDA）。
- 非線性分類器（MLP、可訓練的卷積頭等）。
- 重新訓練分割模型。
- `raw` 在 ② checkpoint 上的分類器【我的建議】（成本見第 9 節）。

**反目標（就算程式能跑，出現這些就算失敗）**

- test 參與任何選擇：標準化的平均與標準差、`raw` 的轉換基底、C，都只能用 train（median 照舊用 val）。
- `raw` 的轉換不是數學上的等價轉換，而是近似（例如隨機投影、空間池化），卻當成「不做 GAP」報告。
- 把 `raw` 轉換後的特徵再標準化一次，或把 `gap` 的特徵檔當成 `raw` 讀（等價關係就不成立，而且不會報錯）。
- 選到網格最大的 C，或選到的 C 沒有收斂，報告中卻沒有標出（前者代表更弱的正則化可能更好，後者代表解不是 L2 的最佳解，第 6.1 節的等價關係也不成立）。
- 正式執行時程式有未 commit 的修改，或沒有記錄 commit。

## 3. 限制與環境

同 `spec_probe.md` §3：使用者在本機寫程式，所有執行（含小資料試跑）都在雙卡 RTX 3060 12 GB 的機器上；分類器與指標用 scikit-learn 1.9.1，不新增套件。

補充：
- 顯存不足時 Windows 會改用系統記憶體而不報錯，只會變得很慢（repo `CLAUDE.md`）。`raw` 的 GPU 計算要控制在 12 GB 以內。
- 12/1 同時跑兩個分類器時，OpenBLAS 執行緒互搶導致幾乎停止（`results_probe.md` §2.1）。平行執行多個分類器時，要設 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`。

## 4. 考慮過的做法

### 4.1 `raw`：維度遠大於樣本數

攤平後每張影像的維度：layer1 802,816、layer2 401,408、layer3 200,704、layer4 401,408、ASPP 50,176，train 只有 7,000 張。全部存下來每個 checkpoint 約 74 GB（float32）。

| 做法 | 取捨 |
|---|---|
| **內積矩陣 → 等價的 n 維表示，再用 sklearn（採用，使用者決定 2026-12-14）** | 和直接在原始維度上做 L2 logistic regression 數學上完全相同（第 6 節）；三種輸入可以共用 `probe.py` 的 C 選擇與評估；不需要存原始特徵。代價是 GPU 要分批重跑推論，並且要附等價性的測試 |
| PyTorch 在 GPU 上直接訓練線性層 | 直觀，但優化器、學習率、epoch 數都要自己定，不保證收斂到和 sklearn 相同的解，三種輸入之間多了「優化方式不同」的差異；C 的 CV 要重訓很多次 |
| 先把空間池化到 2×2、4×4 | 等於部分 GAP，不是「不做 GAP」 |
| 隨機投影降維 | 只是近似，多一個變因 |

### 4.2 連續值的標準化

連續值各維度的尺度差很多，不標準化時 L2 對各維度的懲罰不一致；`binarized` 是 0／1，不需要。

**`gap`**：每個 channel 用 train 的平均與標準差標準化【我的建議】。

**`raw`**：每個 channel 一組平均與標準差，同一個 channel 的所有位置共用，再除以 √(位置數)（使用者決定，2026-12-14）。考慮過的做法：

| 做法 | 取捨 |
|---|---|
| **每個 channel 一組平均與標準差，同一個 channel 的所有位置共用，再除以 √(位置數)（採用）** | 穩定：ReLU 之後很多位置只在少數 train 影像上不是 0，每個位置各自標準化時，這些位置的標準差很小，val／test 上一出現激活就被放大到數十倍以上，分數反映的是 train 與 val 的差異，而不是資訊量。另外，「同一個 channel 各位置用相同權重」的 `raw` 分類器就等於一個 GAP 分類器；在這個做法下，它的 L2 懲罰也和「用同一組平均、標準差標準化的 GAP 分類器」相同（除以 √(位置數) 正是為此）。所以 `raw` 比 `gap` 多出來的主要是「各位置可以用不同權重」，`raw − gap` 衡量空間位置帶來的額外資訊。除以 √(位置數) 也讓每張影像特徵的平方長度約等於 channel 數，和 `gap` 同一量級，三種輸入可以用同一個 C 網格 |
| 每個（channel, 位置）各自標準化 | 最直接的「每個維度標準化」，但有上面說的放大問題，會把 `raw − gap` 推向「GAP 沒有流失資訊」 |
| 每個位置各自標準化，但設標準差下限或「至少多少比例的 train 影像不是 0」 | 可以減輕放大問題，但門檻要另外決定，又多一個設定 |

train 上為常數的 channel（所有 train 影像、所有位置都相同，例如全部是 0）捨去。

### 4.3 C 的網格

12/1 的網格是 10⁻⁴～10²（7 個值），實際選到的只有 10⁻⁴～10⁻²：

- 選到最小值 10⁻⁴ 的有 3 組（best_dice maritalstatus layer4、best_es_ethnicity layer3、best_es_language layer3）。這不代表分數被低估：C 趨近 0 時，w 的方向收斂到「各類別加權後的平均差」，AUROC 不受 w 的長度影響，所以 CV AUROC 在 C 很小時會持平，再往下延伸變化不大。
- C 很大時正則化很弱。`raw` 轉換後約 7,000 維、train 只有約 5,600 張（5-fold），C 大時資料幾乎一定線性可分，lbfgs 會跑滿 `max_iter` 而不收斂，時間也會暴增。12/1 從沒選到 10⁻¹ 以上。

| 做法 | 取捨 |
|---|---|
| **三種輸入都用 10⁻⁶～10⁻¹、每 10 倍一個值（6 個）（採用）【我的建議】** | 三種輸入流程相同；涵蓋 12/1 實際選到的範圍，下方多延伸兩格；去掉 `raw` 不會收斂、又從沒被選到的大 C |
| 沿用 12/1 的 10⁻⁴～10² | 和 12/1 完全相同，但 `raw` 在 10⁰～10² 不會收斂，分類器時間會增加十幾小時以上 |
| 各輸入用不同網格 | 「只差輸入」不再成立 |

`binarized` 要重跑：版本之間的成對比較需要每次執行的預測機率（第 8.2 節），12/1 沒有存。重跑時特徵、median、fold 都相同；選到的 C 在 10⁻³～10⁻² 的組合，結果只會有優化容差內的差異，3 組選到 10⁻⁴ 的可能改選更小的 C。

選到網格最大值 10⁻¹、或選到的 C 沒有收斂時，log 與報告都要標出；選到最小值時也記錄，但依上面的理由不視為問題。

## 5. 範圍

**Checkpoint × 屬性**：沿用 12/1 的 11 組：① `best_dice` × 六個屬性，② `best_es_<屬性>` × 該屬性（race、gender、ethnicity、language、age）。

**層**：layer1–4、ASPP 輸出，同 `spec_probe.md` §5.2。

**輸入 × checkpoint**【我的建議】：

| 輸入 | Checkpoint | 需要 GPU |
|---|---|---|
| `binarized`（新網格重跑） | 11 組全部 | 否（沿用 12/1 的特徵檔） |
| `gap` | 11 組全部 | 否（沿用 12/1 的特徵檔） |
| `raw` | 只有 ① 的 6 個屬性 | 是 |

① 是 12/3 定下的 primary baseline；`raw` 的成本見第 9 節。

## 6. `raw` 的等價轉換

### 6.1 為什麼等價

設某層標準化後，train 的特徵矩陣為 X_t（n_t × d，n_t = 7,000），val 或 test 的為 X_o。

1. L2 logistic regression 的解 w 一定是 train 特徵的線性組合：w = X_tᵀ a。損失只透過 x_i · w 依賴 w，懲罰 ‖w‖² 會把和所有 x_i 垂直的分量壓成 0。只用 train 的子集訓練時（5-fold CV、排除 Unknown），解在子集張成的空間裡，也包含在 X_t 張成的空間內。
2. 所以只需要內積：K_tt = X_t X_tᵀ（n_t × n_t）、K_ot = X_o X_tᵀ。
3. 對 K_tt 做特徵分解 K_tt = U Λ Uᵀ，保留 r 個大於門檻的特徵值（r ≤ 7,000），令
   Z_t = U_r Λ_r^{1/2}，Z_o = K_ot U_r Λ_r^{-1/2}。
4. 任何 w = X_tᵀ a 都對應 w̃ = Λ_r^{1/2} U_rᵀ a，使 train、val、test 都滿足 X w = Z w̃，而且 ‖w‖ = ‖w̃‖。反過來，任何 w̃ 也對應一個 w。所以在 Z（r 維）上做 L2 logistic regression，目標函數、CV 選到的 C、預測機率，都和在 X（d 維）上做相同。截距不受懲罰（sklearn 的 lbfgs），不影響這個推論。

**Z 已經是最終輸入，`probe.py` 不能再對它標準化**（反目標）。

補充：
- 等價指的是最佳解相同。lbfgs 依梯度最大分量判斷停止，這個值和座標系有關，所以在 X 和 Z 上實際停下的點會有優化容差內的差異。第 10 節的測試會把容差調嚴，確認這個差異只來自優化。
- K_tt 若有接近 0 的特徵值（例如 train 列共線），r 會小於 7,000，特徵值門檻要把它們去掉。每個 channel 的平均由所有位置共用，減去 train 平均不會讓每一維的 train 加總為 0，所以預期 r = 7,000。

### 6.2 計算流程

對一個 checkpoint：

1. **統計量**：對 train 7,000 張跑一次推論，依第 4.2 節的標準化方式算平均、標準差（母體標準差）、最小值、最大值，以 float64 累加。
2. **分批算內積**：每層依 channel 切成數批，每批對 train／val／test 全部 10,000 張重跑推論，只保留該批 channel 的特徵，標準化後累加到 K（10,000 × 7,000，float64）。推論設定同 `probe_features.py`：`eval()`、`TestGenerator`、batch size 1、`cudnn.deterministic`、關閉 TF32。
3. **特徵分解與轉換**：每層算完 K 後依第 6.1 節得到 Z，存檔。
4. **train 上為常數的 channel**（最大值 = 最小值）捨去：標準差為 0，不能除；而 train 上恆為常數的維度，對 L2 的解沒有影響。

【交給實作】每批的大小、累加在 GPU 或 CPU、特徵值門檻（建議相對於最大特徵值，例如 10⁻¹⁰）、只需要 layer1 的批次能不能在 layer1 之後就停止推論。限制是顯存不超過 12 GB，K 以 float64 累加。

### 6.3 執行中的檢查

- **和 12/1 的特徵一致**：每批算出該批 channel 在每張影像上的空間平均，必須和 12/1 存的 `features_best_dice.npz` 的 GAP 相同（`np.allclose`，容差同 `spec_probe.md` §6）；檔名順序也必須相同。不一致就停止。這可以確認多次重跑的推論結果相同、影像順序相同，也確認抽的是同一個層。
- **統計量一致**：第 1 步算的每個 channel 的 train 平均，必須和 12/1 GAP 特徵在 train 上的平均相同（容差同上）。加上每批的 GAP 檢查，就確保了每批的特徵和第 1 步一致。
- log 記錄每層的維度 d、捨去的常數維度數、保留的 r、最小保留特徵值與最大特徵值的比值。

## 7. 分類器

同 `spec_probe.md` §7（L2 logistic regression、`class_weight='balanced'`、三類用 multinomial、5-fold stratified CV 選 CV AUROC 最高的 C、seed 42、各層各自選 C、排除 Unknown），差別如下：

| 項目 | `binarized` | `gap` | `raw` |
|---|---|---|---|
| 輸入 | 0／1，val median 二值化（同 12/1） | 連續 GAP，每個 channel 用 train 7,000 張的平均與標準差標準化，train 上為常數的 channel 捨去【我的建議】 | 第 6 節的 Z（標準化方式見第 4.2 節），不再做任何處理 |
| 特徵來源 | 12/1 的 `features_<checkpoint>.npz` | 同左 | 第 6 節產生的檔案 |
| median 檢查（`--bda_medians`） | ethnicity layer4 照舊檢查 | 不適用 | 不適用 |
| `ones_shift` | 照舊 | 不適用（特徵與 median 和 `binarized` 相同，數字直接引用） | 不適用 |
| C 網格 | 10⁻⁶～10⁻¹，6 個【我的建議】 | 同左 | 同左 |

每個（層, C）的 CV 都要記錄是否收斂（sklearn 的 `ConvergenceWarning`）。

標準化的平均與標準差用全部 train 7,000 張（含該屬性為 Unknown 的影像）【我的建議】。標準化不看標籤，所以六個屬性可以共用，`raw` 也只需要算一次內積矩陣。

**防呆**：特徵檔要記錄它是哪一種（`gap` 或 `raw`），`probe.py` 的輸入選項和特徵檔種類不符就停止（反目標）。

## 8. 評估

### 8.1 每個版本

同 `spec_probe.md` §8：val／test 的 balanced accuracy、AUROC（95% CI，族群內 bootstrap 5,000 次、seed 42）、各族群 recall、三類屬性各族群的 one-vs-rest AUROC、accuracy；train 的 CV AUROC 平均與標準差；每個版本內各層與 layer4 的成對差距（Bonferroni 98.75%）。

### 8.2 版本之間的比較【我的建議】

- **比較**：每個（checkpoint, 屬性, 層）算 `gap − binarized`（二值化的影響），① 另外算 `raw − gap`（GAP 的影響）。`raw − binarized`（兩步合計）不另外比較：點估計等於前兩者相加；另外做會讓多重比較從 10 次變 15 次，CI 變寬（使用者決定，2026-12-14）。
- **成對 bootstrap**：每次執行都存 val／test 的預測機率與標籤，評估時對三個版本用同一組重抽的索引（族群內重抽、seed 42）算差距。
- **多重比較**：每個（checkpoint, 屬性）是一組。① 有 5 層 × 2 種比較 = 10 次，CI 取 99.5%；② 有 5 層 × 1 種 = 5 次，CI 取 99%。
- **重抽次數**：版本間的比較用 12,500 次。99.5% 的 CI 每側只剩 0.25%，5,000 次時每側約只有 12 個樣本，下界會隨 seed 明顯變動，12,500 次約有 31 個，和 `spec_probe.md` §8.2 的考量相同。各版本自己的 95% CI 和層間 98.75% 的差距照舊用 5,000 次，和 12/1 一致。
- **判讀**（val AUROC）：
  - 差距 CI 下界 > 0：後面的版本資訊明顯較多，代表資訊在那一步（二值化或 GAP）流失。
  - 差距 CI 上界 < 0：後面的版本明顯較低。
  - 其他：沒有可量測的差異。
  - balanced accuracy 的差距一併列出，但只用 AUROC 判讀。
- **已知限制**：`raw` 的維度遠大於樣本數，線性分類器就算有資訊也可能抓不好（過擬合）。所以 `raw` 不高於 `gap`，不能證明 GAP 沒有讓資訊流失；`raw` 明顯較高，則足以說明 GAP 讓資訊流失。
- **轉移的干擾**：同 `spec_probe.md` §8.4，三個版本都列出「train CV AUROC − val AUROC」。

### 8.3 比較表

每個（checkpoint, 屬性）一張表，列為五個層，欄為三種輸入與版本間的差距【我的建議】。例如 ① × ethnicity 的 val AUROC：

| 層 | binarized | gap | raw | gap − binarized | raw − gap |
|---|---|---|---|---|---|
| layer1 | 值 [95% CI] | 值 [95% CI] | 值 [95% CI] | 差距 [99.5% CI] | 差距 [99.5% CI] |
| layer2 | … | … | … | … | … |
| layer3 | … | … | … | … | … |
| layer4 | … | … | … | … | … |
| ASPP | … | … | … | … | … |

- val balanced accuracy 用同樣格式另一張表；test 的兩張表只報告，放在後面。
- ② 只有 `binarized`、`gap` 兩欄和 `gap − binarized`，差距用 99% CI。
- 表格附上「train CV AUROC − val AUROC」與選到的 C（標出網格邊界與未收斂）。

### 8.4 9 成的目標

12/3 meeting 以「9 成」為分類器的目標（race layer4 val AUROC 0.857 算差強人意）。報告中標出 val AUROC ≥ 0.90 的（checkpoint, 屬性, 層, 輸入），不作為通過與否的門檻。以 AUROC 判斷【我的建議】：0.857 指的就是 AUROC，而 accuracy 在族群不平衡時沒有意義（`spec_probe.md` §8.4）。

## 9. 預估成本

依 12/1 的執行紀錄粗估，沒有實測：

| 項目 | 粗估 |
|---|---|
| `raw` 的 GPU 部分（① 一個 checkpoint） | 1 次統計 + 約 15 次 10,000 張推論（每次約 3 分鐘）+ float64 矩陣乘法約 20 分鐘，合計約 1.3 小時 |
| `raw` 的分類器（①，6 個屬性，r 約 7,000 維） | 數小時到十幾小時（單執行緒），取決於收斂需要的迭代次數，不確定性最大 |
| `raw` 的打亂標籤（5 次，只有 ethnicity） | 每次約為上一列的 1／6；5 次可以平行執行（每個程序單執行緒） |
| `gap`、`binarized` 的分類器（各 11 組） | 和 12/1 相近（① 約 30 分鐘、② 各約 4–10 分鐘） |
| `raw` 轉換後的特徵檔 | ① 約 1.4 GB（float32）或 2.8 GB（float64） |

## 10. 驗證（實作完成後、正式執行前）

- **小測試**（不需要 GPU）：
  - 等價性：合成資料（n_t < d，兩類與三類各一組）上，「直接在 X 上訓練」和「轉成 Z 後訓練」的預測機率在容差內相同（測試中把 sklearn 的收斂容差調嚴，排除優化本身的誤差）。
  - 分批累加的內積矩陣等於一次算出的 X Xᵀ。
  - 標準化只用 train；train 上為常數的 channel 被捨去。
  - `raw` 的 channel 標準化：同一個 channel 的所有位置共用一組平均與標準差，並除以 √(位置數)。
  - 特徵檔種類和 `--input` 不符時停止。
  - 用隨機初始化的模型、1–3 張影像，確認抽出的特徵圖取空間平均後等於 `probe_features.py` 的 GAP（同樣的模組），以及通道統計量正確。分批是否抽對 channel，正式執行時由每批的 GAP 檢查確認（第 6.3 節）。
- **小資料試跑**：用 `outputs/lists_tiny_dlv3` 的三份清單（各 16 張）跑完 `raw` 的轉換、三種輸入的分類器，輸出到 `outputs/deeplabv3plus_smoke/` 底下的新資料夾，不寫進正式輸出。
- **打亂標籤**【我的建議】：`gap` 與 `raw` 各用 5 個打亂種子（42–46）對 ① 的 ethnicity 跑一次，判準同 `spec_probe.md` §9（每層 5 次的 val AUROC 平均在 [0.42, 0.58]）。`binarized` 在 12/1 已經做過，網格改變不影響是否洩漏，不再重做。

## 11. 產出與紀錄

【交給實作】實際路徑與檔案拆分。建議：

- 新增一支 GPU 程式（如 `probe_raw.py`）產生 `raw` 的特徵檔，鍵的格式同 `probe_features.py`（`<split>_<layer>`、`<split>_names`、`<split>_attrs`、`meta`），`meta` 另記錄種類、每層的 d、捨去的常數維度數、r。
- `probe.py` 加上輸入選項（`binarized`／`gap`／`raw`），預設 `binarized`，讓 12/1 的指令保持可用。
- `scripts/deeplabv3plus.sh` 的 stage 清單加入新程式；`scripts/README.md`、`outputs/README.md` 補說明。
- 輸出放在 `outputs/deeplabv3plus/probe_inputs/`，不和 12/1 的 `probe/` 混在一起（`summarize_probe.py` 會讀 `probe/` 底下所有資料夾）。12/1 的結果不覆蓋。

每次執行至少要有：
- `results.csv`、`diffs.csv`（格式同 12/1）。
- val／test 的預測機率與標籤（第 8.2 節的版本比較要用）。
- `args.json`（含輸入種類、C 網格、特徵檔的 `meta`）、log，以及 `runs.txt` 的紀錄。

結果在評估階段整理成 `DeepLabv3+/docs/results_probe_inputs.md`，格式比照 `results_probe.md`。整理表格的程式（擴充 `summarize_probe.py` 或另寫）在結果傳回後再做。

## 12. 之後再做

- 依結果決定 proposed method 要不要改用其他輸入、換層或改門檻。
- `raw` 在 ② checkpoint 上的分類器。
- 非線性分類器。
