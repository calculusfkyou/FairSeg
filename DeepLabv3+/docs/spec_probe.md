# DeepLabV3+ 敏感屬性分類器（probe）規格

- 日期：2026-12-01
- 狀態：已確認（2026-12-01）
- 依據：[`spec.md`](spec.md)（ethnicity 實驗）、[`results_ethnicity.md`](results_ethnicity.md)，以及 2026-11-30～12-01 與使用者的討論
- 實作位置：`FairSeg/DeepLabv3+/`，沿用 ethnicity 實驗的資料讀取、模型與 checkpoint

本文件標記說明（同 `spec.md`）：
- 沒有標記的設定：使用者已決定。
- **【我的建議】**：使用者沒有明確決定、由我提出的預設值，使用者可以改。
- **【待確認】**：還需要使用者決定的事。
- **【交給實作】**：不影響實驗結果，由寫程式的人決定。

---

## 1. 目的

ethnicity 實驗中，遮罩 I-score + BDA 選出的 layer4 channels 對公平性沒有可量測的影響（`results_ethnicity.md` 第 6 節）。在調整方法之前，先確認一個前提：**proposed method 實際使用的資料裡，有沒有敏感屬性的資訊。**

Proposed method 的輸入是「某一層的輸出 → GAP → 以 val 的 median 二值化」得到的 0／1 特徵（`spec.md` §10.1–10.3）。這一輪用凍結的分割模型抽出這種特徵，訓練分類器預測敏感屬性：

1. layer4 的二值化 GAP 是否帶有 ethnicity 的資訊。
2. 其他層（layer1–3、ASPP 輸出）的二值化 GAP 是否帶有更多資訊。若 layer4 的結果不好，使用者會考慮調整整體架構，或把 proposed method 用在其他層的輸出；這一輪的結果是做這個決定的依據。

## 2. 目標、非目標、反目標

**目標**

- 對第 5.1 節的 checkpoint 與第 5.2 節的五個層，抽出 train／val／test 全部 10,000 張的 GAP 特徵，以 val 的 median 二值化。
- 每個（checkpoint, 屬性, 層）訓練一個分類器，在 val 上以 balanced accuracy 與 AUROC 判讀，附 95% 信賴區間；test 只報告。

**非目標（這一輪不做）**

- 連續值（未二值化）GAP 的分類器。I-score 必須離散化，而 median 二值化在 proposed method 中是固定的，連續值的分數再高也不能直接使用。若之後考慮改門檻或分段數，再用第 10 節保存的連續特徵補做。
- 不做 GAP、直接用空間特徵（如 Z 的 2048×14×14）的分類器。
- 在其他層實際做 I-score + BDA 與遮罩（下一輪，依這一輪的結果決定）。
- 非線性分類器（MLP 等）。
- 只在 val 內做 CV 的交叉檢查（review 建議用來處理第 8.4 節「轉移的干擾」；使用者 2026-12-01 決定不加，改看 `ones_shift` 與 train CV − val 差距）。
- 重新訓練分割模型、遮罩後 fine-tune。

**反目標（就算程式能跑，出現這些就算失敗）**

- 用 test 做任何選擇：median、分類器的超參數、「要不要換層」的判斷都只能用 train／val。
- median 不是用 val 算的，或 layer4 的 median 和 BDA 輸出的 `medians.npy` 不一致。這樣分類器看到的就不是 I-score 看到的資料。
- 分割模型或特徵抽取時開啟 augmentation、或模型不在 `eval()`。
- 正式執行時程式有未 commit 的修改，或沒有記錄 commit。

## 3. 限制與環境

同 `spec.md` §3。補充：

- 使用者在本機寫程式，所有執行（含小資料試跑）在雙卡 RTX 3060 的機器上進行。特徵抽取用單卡即可。
- scikit-learn 1.9.1 已在 `requirements-lock.txt`，分類器與指標用它，不新增套件。

## 4. 考慮過的做法

### 4.1 分類器的輸入

| 做法 | 取捨 |
|---|---|
| **二值化 GAP（採用）** | 就是 I-score 看到的資料，直接回答「方法用的資料有沒有資訊」 |
| 連續 GAP | 可以判斷資訊是否在二值化時流失，但 median 二值化在方法中是固定的，結果無法直接使用（非目標） |
| 不做 GAP 的空間特徵 | 可以判斷資訊是否被 GAP 平均掉，但 I-score 需要每個 channel 一個數字，同樣無法直接使用 |

### 4.2 分類器在哪裡訓練、在哪裡判讀

| 做法 | 取捨 |
|---|---|
| **train 7,000 張訓練、val 判讀、test 只報告（採用）** | 訓練資料多；val 正是 proposed method 使用的資料；test 不參與判斷 |
| 只在 val 內做 cross-validation | 完全不碰 train，但 val 只有 36 張 Hispanic、14 張 Spanish，訓練和評估都太少 |
| val 訓練、test 判讀 | test 會參與「要不要換層」的判斷，違反反目標 |

已知風險：train 的影像是分割模型訓練時看過的，train 與 val 的特徵分布可能不同。第 8.3 節以 train CV 分數和 val 分數的差距來檢查。

### 4.3 層

使用者決定每一層都抽（layer1–4，加上 ASPP 輸出），而不是只看 layer4。

### 4.4 分類器

| 做法 | 取捨 |
|---|---|
| **Logistic regression（採用）【我的建議】** | 簡單、穩定，和 8/14 meeting 的 linear classifier 一致；各層可以公平比較 |
| MLP | 能抓到 channel 之間的交互作用，但超參數多，各層比較時更難公平 |

已知限制：I-score 衡量的是幾個 channel 的 0／1 組合（交互作用），線性分類器抓不到這種資訊。所以線性分類器分數低，不能完全排除 I-score 找得到資訊的可能；分數高則足以說明資訊存在。

## 5. 特徵

### 5.1 Checkpoint

沿用 ethnicity 實驗訓練好的 checkpoint（`outputs/deeplabv3plus/train_seed42/`），不重新訓練。

| 屬性 | Checkpoint |
|---|---|
| ethnicity（必做） | ① `best_dice.pth`、② `best_es_ethnicity.pth`（和 BDA 相同） |
| race、gender、language、age【我的建議】 | ① `best_dice.pth`、② `best_es_<屬性>.pth` |
| maritalstatus【我的建議】 | ① `best_dice.pth`（`best_es_maritalstatus.pth` 與它是同一個 epoch、內容完全相同） |

其他五個屬性的成本只是多算幾組 median 和分類器，加上多抽 4 個 checkpoint 的特徵，所以建議一起做。實際要抽特徵的 checkpoint 共 6 個。

### 5.2 層

模型為 `eval()`、不做 augmentation（`TestGenerator`）、224×224 輸入。

| 層 | 位置 | 輸出形狀 | GAP 後維度 |
|---|---|---|---|
| layer1 | ResNet-50 layer1 輸出（也是 decoder 的 skip） | 256×56×56 | 256 |
| layer2 | layer2 輸出 | 512×28×28 | 512 |
| layer3 | layer3 輸出 | 1024×14×14 | 1,024 |
| layer4 | layer4 輸出 Z（目前的遮罩位置） | 2048×14×14 | 2,048 |
| aspp | ASPP 的 `project` 輸出（eval 下 Dropout 不作用），upsample 之前 | 256×14×14 | 256 |

每層做 global average pooling，每張影像得到一個向量。

### 5.3 數值一致性

照 `bda.py`：關閉 TF32、cuDNN deterministic、batch size 1，GAP 在 GPU 上以 float32 計算（`z.mean(dim=(2, 3))`）。這樣 layer4 的 val 特徵才會和 BDA 用的相同。`bda.py` 是對 1,000 張一起取平均，逐張取平均時 GPU 的加總順序可能不同，造成最後一位的差異，所以第 6 節的檢查允許極小的誤差。

## 6. 二值化

照 `spec.md` §10.3，每個（checkpoint, 屬性, 層）各算一次：

- median 只用 **val**，並排除該屬性為 Unknown 的影像（ethnicity、language、maritalstatus 有 Unknown；race、gender、age 沒有）。
- 用這組 median 二值化 train、val、test：大於 median 為 1，否則為 0（`iscore.binarize` 的規則）。
- **檢查**：ethnicity 的 layer4 median 和 BDA 輸出的 `medians.npy`（① 對 `bda_dice/`，② 對 `bda_es_ethnicity/`）必須在容差內相同（`np.allclose(rtol=1e-5, atol=1e-6)`），否則停止；log 記錄最大差距，以及用兩組 median 二值化 val 時不同的位元數。不要求 0／1 矩陣完全相同：val 945 張是奇數，median 就是某一張的值，特徵只差最後一位時，那一張和 BDA 的 median 比較可能從 0 變成 1。

## 7. 分類器

- 樣本：各 split 排除該屬性為 Unknown 的影像。
- 標籤：`read_attrs` 的分組代碼（`GROUP_NAMES`）。race、language 為三類，其他為兩類。
- 模型：L2 logistic regression，`class_weight='balanced'`（Hispanic 在 train 只佔 3.7%）。三類屬性用 multinomial。
- 超參數：C 從 10⁻⁴ 到 10² 取 7 個值（對數等距）【我的建議】，在 train 上做 5-fold stratified CV（shuffle，seed 42），選 CV AUROC 最高的 C，再用全部 train 重新訓練（三類屬性的 CV AUROC 用 macro one-vs-rest）。各層各自選 C，避免維度多的層（2,048 維）和維度少的層（256 維）用同一個正則化強度。
- 特徵為 0／1，不另外標準化。

## 8. 評估

### 8.1 指標

| 指標 | 兩類 | 三類 | 隨機水準 |
|---|---|---|---|
| **Balanced accuracy**（主要） | 兩類 recall 的平均 | 三類 recall 的平均 | 1／類別數 |
| **AUROC**（主要） | 正類為代碼 1 | macro one-vs-rest | 0.5 |
| 各族群 recall | ✓ | ✓ | — |
| 各族群 one-vs-rest AUROC | — | ✓（之後多類別 BDA 用 one-vs-rest，這個數字可以直接對應） | 0.5 |
| Accuracy（參考） | ✓ | ✓ | — |

Balanced accuracy 用分類器的預測類別（argmax），不另外調門檻。

### 8.2 信賴區間

val 和 test 的兩個主要指標附 95% 信賴區間：bootstrap 5,000 次、在每個族群內各自重抽（避免抽到某族群為 0 張）、取 2.5／97.5 百分位，seed 42【我的建議】。原本是 2,000 次；改用 Bonferroni 的 98.75% 差距 CI 後，每一側尾端只剩 0.625%，2,000 次約只有 12 個樣本，下界會隨 seed 明顯變動，5,000 次約有 31 個（2026-12-01 review）。val 的 Hispanic 只有 36 張、Spanish 只有 14 張，信賴區間會很寬，判讀時要一併看。

同一個（checkpoint, 屬性, split）下，五個層使用**同一組**重抽的樣本（成對 bootstrap），這樣才能算「某層 − layer4」差距的信賴區間（第 8.4 節）。直接看兩層的 CI 是否重疊太保守，樣本少時幾乎一定重疊。

### 8.3 要報告的 split

| Split | 用途 |
|---|---|
| train（5-fold CV 的平均與標準差，選定 C 時） | 和 val 比較；差距很大代表 train 與 val 的特徵分布不同（第 4.2 節的風險） |
| **val** | **判讀與決定的依據** |
| test | 只報告，不參與任何決定 |

另外每層、每個 split 記錄 `ones_shift`＝各 channel「1 的比例 − 0.5」的絕對值平均。train 或 test 的值比同一層 val 的值大越多，代表那個 split 的特徵相對 val median 偏移越多（第 4.2 節的風險）。要和同一層 val 的值比，不要和 0 比：val median 為 0 的 channel（例如沒有激活的 channel）在 val 上 1 的比例也低於 0.5，每一層因此有不同的固定偏移（ethnicity 實驗 ① 的 layer4 有 32 個 channel 的 median 為 0）。

### 8.4 判讀

- **有資訊**【我的建議】：val 上 AUROC 的 95% CI 下界 > 0.5，且 balanced accuracy 的 95% CI 下界 > 隨機水準。
- **不設絕對門檻，比較各層**（使用者決定，2026-12-01）。9/2 meeting 教授提的「accuracy 90% 以上」是 gender 的 accuracy，不適用於 ethnicity：Hispanic 只佔約 4%，全部猜 Non-Hispanic 的 accuracy 就超過 95%。
- **比較規則**【我的建議】：每個 checkpoint 各自判讀。以 layer4 為基準，對其他每一層計算「該層 val AUROC − layer4 val AUROC」的信賴區間（第 8.2 節的成對 bootstrap）。
- **多重比較**（使用者決定，2026-12-01）：四層各和 layer4 比一次，用 Bonferroni 校正，差距的信賴區間取 98.75%（= 1 − 0.05／4），讓四次比較合計的誤報機率維持在 5%。各層自己的指標仍用 95% CI。
  - 98.75% CI 下界 > 0：該層的資訊明顯多於 layer4，列為下一輪的候選；有多個候選時，取差距最大的。
  - 沒有任何層符合：維持 layer4，並在報告中寫明。
  - balanced accuracy 的差距用同樣方式計算並一併列出，但只用 AUROC 做決定（不受預測門檻影響）。
- **轉移的干擾**：分類器在 train 上訓練，而分割模型也是在這些影像上訓練的。如果某一層從 train 轉移到 val 的偏移比較大（通常是較深的層，以及 epoch 較晚的 checkpoint），它的 val AUROC 會偏低，原因不在 val 資料的資訊比較少。所以判讀候選層時，要同時列出候選層與 layer4 的「train CV AUROC − val AUROC」差距和 train 的 `ones_shift`。如果 layer4 的差距或偏移明顯比候選層大，報告中要寫明「差異可能來自轉移」，由使用者決定。

## 9. 驗證（實作完成後、正式執行前）

- **小資料試跑**：用 `outputs/lists_tiny_dlv3` 現有的 train／val／test 三份清單（各 16 張；test 是 11/23 建立的，和 val 不同）跑完抽特徵、二值化、分類器、評估整條流程，輸出到另一個資料夾，不寫進正式輸出。
- **median 檢查**：第 6 節的 layer4 median 與 `medians.npy` 一致（正式執行時自動檢查）。
- **打亂標籤**：把 train 的標籤隨機打亂後訓練，用來確認流程沒有洩漏。用 5 個打亂種子（42–46）各跑一次 ethnicity；每一層 5 次的 val AUROC **平均**要落在 [0.42, 0.58]，train CV AUROC 也應接近 0.5。不看單次的 CI：val 只有 36 張 Hispanic，單次打亂的 val AUROC 標準差約 0.06（review 的模擬），單次 CI 排除 0.5 的機率約 5–13%，五層合計約 25–50%，會經常誤判。5 次平均的標準差約 0.026，[0.42, 0.58] 約為 ±3 個標準差，五層合計的誤判機率約 1%；真正的洩漏通常會讓 AUROC 遠高於 0.58。
- **小測試**：
  - 合成資料中某個 channel 就等於標籤時，AUROC = 1、balanced accuracy = 1。
  - bootstrap 用固定 seed 時結果可以重現；族群內重抽時，每個族群的張數不變。

## 10. 產出與紀錄

【交給實作】決定實際路徑與檔案拆分，建議放在 `outputs/deeplabv3plus/probe/`。建議把 GPU 的抽特徵和 CPU 的分類器拆成兩支程式，改分類器設定時不必重抽。至少要有：

- 每個 checkpoint 的**連續** GAP 特徵（五層，train／val／test，含檔名與六個屬性代碼）。每個 checkpoint 約 160 MB（float32）。保存連續值是為了之後改門檻時不必重抽。
- 每個（checkpoint, 屬性, 層）的 val median。
- 結果表（CSV）：checkpoint、屬性、層、split、指標、數值、CI 下界、CI 上界、選定的 C。
- 差距表（CSV）：各層與 layer4 的 AUROC、balanced accuracy 差距及其 CI（第 8.4 節）。
- `args.json`、log，以及 `runs.txt` 的紀錄（時間、指令、git commit、是否有未 commit 的修改）。

結果整理成 `DeepLabv3+/docs/results_probe.md`，格式比照 `results_ethnicity.md`。

## 11. 之後再做

- 依第 8.4 節的判讀，在選定的層做 I-score + BDA 與遮罩。
- 若二值化的分數明顯不好，用保存的連續特徵比較「連續 vs 二值化」，判斷資訊是否在離散化時流失，再考慮改門檻或分段數。
- 非線性分類器、空間特徵分類器。
