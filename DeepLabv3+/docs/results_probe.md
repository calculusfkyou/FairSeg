# DeepLabV3+ 敏感屬性分類器（probe）結果

依 [`spec_probe.md`](spec_probe.md) 與 [`plan_probe.md`](plan_probe.md) Task 3 執行的結果：用 ethnicity 實驗的 6 個 checkpoint 抽出五層（layer1–4、ASPP 輸出）的 GAP，以 val 的 median 二值化，再用 logistic regression 預測六個敏感屬性，回答 spec §1 的兩個問題。

- 程式：commit `75b76c2`（抽特徵、洩漏檢查、分類器全部使用同一版，執行時沒有未 commit 的修改，見 `outputs/deeplabv3plus/runs.txt`）
- 資料：同 [`results_ethnicity.md`](results_ethnicity.md)：train 7,000／val 1,000／test 2,000（[`lists/FairSeg_split`](../lists/FairSeg_split)），各屬性排除 Unknown
- Checkpoint：`outputs/deeplabv3plus/train_seed42/` 的 ① `best_dice.pth`（epoch 33）與 ② `best_es_<屬性>.pth`（ethnicity epoch 204、race 31、gender 26、language 169、age 30）；maritalstatus 只用 ①（spec §5.1）
- 表格數字由 `scripts/summarize_probe.py` 從 `outputs/deeplabv3plus/probe/` 的 `results.csv`、`diffs.csv`、`medians.npz`、特徵檔與 `runs.txt` 產生（同一份表格也在 `outputs/deeplabv3plus/probe/tables.md`），未經人工抄寫

---

## 1. 結論摘要

1. **流程檢查都通過。** 打亂 train 標籤後，每層 5 次的 val AUROC 平均為 0.4642–0.5160，都在 [0.42, 0.58] 內（第 3 節）。ethnicity layer4 的 val median 和 BDA 的 `medians.npy` 完全相同，二值化後 val 沒有任何位元不同（第 2.2 節）。
2. **layer4 的二值化 GAP 有 ethnicity 的資訊（spec §1 問題 1）。** val AUROC：① 0.6865 [0.602, 0.765]、② 0.7104 [0.630, 0.785]；balanced accuracy 的 95% CI 下界分別為 0.509、0.535，剛好高於隨機水準 0.5（第 4 節）。所以 ethnicity 實驗的遮罩沒有效果（`results_ethnicity.md` 第 6 節），不是因為 layer4 的二值化特徵沒有 ethnicity 資訊。資訊量中等，而且 val 只有 36 張 Hispanic，AUROC 的 CI 寬約 0.16。
3. **ethnicity：沒有任何層的資訊明顯多於 layer4，維持 layer4（spec §1 問題 2）。** 兩個 checkpoint 中，四層與 layer4 的 val AUROC 差距的 98.75% CI 都包含 0。這些 CI 的半寬約 0.08–0.13，所以「沒有明顯差異」只代表差距沒有大到這個程度，不代表各層的資訊一樣多。
4. **其他屬性中只有 gender 出現候選層：layer3，兩個 checkpoint 都是**（val ΔAUROC ① +0.0679 [+0.025, +0.112]、② +0.0874 [+0.044, +0.132]）。但 layer4 的「train CV − val AUROC」差距與 train `ones_shift` 都比 layer3 大，依 spec §8.4 要寫明：**差異可能來自轉移**，由使用者決定（第 6.5 節）。race、language、maritalstatus、age 都維持 layer4。
5. **跨屬性的趨勢：layer3 一致略高、ASPP 一致最低**（第 10.1 節；只是觀察，不改變上面的判讀）。11 組（checkpoint, 屬性）中，layer3 的 train CV AUROC 全部是五層最高，val AUROC 有 10 組高於 layer4；ASPP 的 val AUROC 在 11 組都低於 layer4。
6. **各屬性在 layer4 的資訊量**（val AUROC，① ／ ②）：race 0.8573／0.8625、age 0.8455／0.8404、language 0.7314／0.7411、ethnicity 0.6865／0.7104、gender 0.6017／0.5841、maritalstatus 0.5888（只有 ①）。

---

## 2. 執行資訊

### 2.1 執行紀錄

Step 2（抽特徵，GPU）12:49–13:10；Step 3（洩漏檢查，CPU）在 ① 的特徵抽完後與其餘的抽特徵同時執行；Step 4（分類器）見下表最後幾列。

| 標籤 | commit | 未 commit 的修改 | exit | 開始 | 結束 |
|---|---|---|---|---|---|
| probe_features_best_dice | 75b76c2 | 無 | 0 | Tue Dec  1 12:49:27     2026 | Tue Dec  1 12:52:40     2026 |
| probe_features_best_es_ethnicity | 75b76c2 | 無 | 0 | Tue Dec  1 12:52:41     2026 | Tue Dec  1 12:55:49     2026 |
| probe_features_best_es_race | 75b76c2 | 無 | 0 | Tue Dec  1 12:55:50     2026 | Tue Dec  1 12:59:13     2026 |
| probe_shuffled_42 | 75b76c2 | 無 | 0 | Tue Dec  1 12:55:50     2026 | Tue Dec  1 12:58:46     2026 |
| probe_shuffled_43 | 75b76c2 | 無 | 0 | Tue Dec  1 12:58:46     2026 | Tue Dec  1 13:01:37     2026 |
| probe_features_best_es_gender | 75b76c2 | 無 | 0 | Tue Dec  1 12:59:14     2026 | Tue Dec  1 13:02:40     2026 |
| probe_shuffled_44 | 75b76c2 | 無 | 0 | Tue Dec  1 13:01:37     2026 | Tue Dec  1 13:04:33     2026 |
| probe_features_best_es_language | 75b76c2 | 無 | 0 | Tue Dec  1 13:02:40     2026 | Tue Dec  1 13:06:07     2026 |
| probe_shuffled_45 | 75b76c2 | 無 | 0 | Tue Dec  1 13:04:34     2026 | Tue Dec  1 13:07:23     2026 |
| probe_features_best_es_age | 75b76c2 | 無 | 0 | Tue Dec  1 13:06:07     2026 | Tue Dec  1 13:09:53     2026 |
| probe_shuffled_46 | 75b76c2 | 無 | 0 | Tue Dec  1 13:07:23     2026 | Tue Dec  1 13:10:12     2026 |
| probe_best_es_ethnicity | 75b76c2 | 無 | 0 | Tue Dec  1 13:10:44     2026 | Tue Dec  1 13:14:20     2026 |
| probe_best_dice | 75b76c2 | 無 | 127 | Tue Dec  1 13:10:44     2026 | Tue Dec  1 16:08:32     2026 |
| probe_best_es_race | 75b76c2 | 無 | 127 | Tue Dec  1 13:14:20     2026 | Tue Dec  1 16:08:32     2026 |
| probe_best_es_race | 75b76c2 | 無 | 0 | Tue Dec  1 16:08:50     2026 | Tue Dec  1 16:18:05     2026 |
| probe_best_dice | 75b76c2 | 無 | 0 | Tue Dec  1 16:08:50     2026 | Tue Dec  1 16:39:10     2026 |
| probe_best_es_gender | 75b76c2 | 無 | 0 | Tue Dec  1 16:18:05     2026 | Tue Dec  1 16:21:30     2026 |
| probe_best_es_language | 75b76c2 | 無 | 0 | Tue Dec  1 16:21:31     2026 | Tue Dec  1 16:29:20     2026 |
| probe_best_es_age | 75b76c2 | 無 | 0 | Tue Dec  1 16:29:20     2026 | Tue Dec  1 16:32:53     2026 |

**第一次執行的 `probe_best_dice` 與 `probe_best_es_race` 中止（exit 127）。** 13:10 起兩個分類器同時執行，每個程序的 OpenBLAS 預設開 16 條執行緒，32 條執行緒搶 8 個實體核心，CPU 滿載但進度幾乎停止：`best_es_race` 的 race layer1 花了 76 分鐘，單執行緒只要約 1 分鐘。16:08 手動停止，兩者都還沒寫出任何結果（`probe.py` 最後才寫檔）；log 改名為 `probe_best_dice_aborted.log`、`probe_best_es_race_aborted.log`，`runs.txt` 補了一行說明。16:08:50 用同一個 commit、同樣的參數重跑，只加上環境變數 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`（`runs.txt` 的指令欄不記錄環境變數）。

正式結果是 16:08:50 之後 exit 0 的五列，加上 `probe_best_es_ethnicity`。執行緒數只改變 BLAS 的加總順序，不改變演算法：中止前已完成的三組結果（`best_dice` 的 race layer1、layer2，`best_es_race` 的 race layer1）和重跑的結果，在選定的 C、train CV AUROC、val AUROC、val balanced accuracy 上到小數第 4 位都相同。洩漏檢查與 `probe_best_es_ethnicity` 是用預設的 16 條執行緒完成的。

### 2.2 Median 檢查

spec §6 預期逐張取平均可能造成最後一位的差異，實際上完全相同：最大差距 0，val 945 張 × 2,048 個 channel 的位元都相同。5 次洩漏檢查也各檢查了一次。

| 輸出資料夾 | Checkpoint | BDA medians | 最大差距 | val 不同的位元 |
|---|---|---|---|---|
| best_dice | best_dice（epoch 33） | outputs/deeplabv3plus/bda_dice/medians.npy | 0 | 0 / 1,935,360 |
| best_es_ethnicity | best_es_ethnicity（epoch 204） | outputs/deeplabv3plus/bda_es_ethnicity/medians.npy | 0 | 0 / 1,935,360 |
| shuffled_best_dice_seed42 | best_dice（epoch 33） | outputs/deeplabv3plus/bda_dice/medians.npy | 0 | 0 / 1,935,360 |
| shuffled_best_dice_seed43 | best_dice（epoch 33） | outputs/deeplabv3plus/bda_dice/medians.npy | 0 | 0 / 1,935,360 |
| shuffled_best_dice_seed44 | best_dice（epoch 33） | outputs/deeplabv3plus/bda_dice/medians.npy | 0 | 0 / 1,935,360 |
| shuffled_best_dice_seed45 | best_dice（epoch 33） | outputs/deeplabv3plus/bda_dice/medians.npy | 0 | 0 / 1,935,360 |
| shuffled_best_dice_seed46 | best_dice（epoch 33） | outputs/deeplabv3plus/bda_dice/medians.npy | 0 | 0 / 1,935,360 |

### 2.3 樣本數

所有 checkpoint 用同一份清單，張數相同。

| 屬性 | 族群 | train | val | test |
|---|---|---|---|---|
| race | Asian | 657 | 93 | 169 |
| race | Black | 1,028 | 146 | 299 |
| race | White | 5,315 | 761 | 1,532 |
| gender | Female | 4,039 | 579 | 1,229 |
| gender | Male | 2,961 | 421 | 771 |
| ethnicity | Non-Hispanic | 6,348 | 909 | 1,803 |
| ethnicity | Hispanic | 246 | 36 | 90 |
| ethnicity | Unknown | 406 | 55 | 107 |
| language | English | 6,473 | 927 | 1,837 |
| language | Spanish | 100 | 14 | 40 |
| language | Others | 352 | 52 | 105 |
| language | Unknown | 75 | 7 | 18 |
| maritalstatus | Married | 4,046 | 575 | 1,150 |
| maritalstatus | Not married | 2,778 | 402 | 815 |
| maritalstatus | Unknown | 176 | 23 | 35 |
| age | <60 | 2,912 | 413 | 855 |
| age | >=60 | 4,088 | 587 | 1,145 |

val 的 Hispanic 只有 36 張、Spanish 只有 14 張，信賴區間很寬：ethnicity 的 val AUROC 95% CI 寬約 0.16（例如 ① layer4 [0.602, 0.765]），race 約 0.05（① layer4 [0.833, 0.881]）；test 的 Hispanic 有 90 張，ethnicity 的 test AUROC CI 寬約 0.10。各層 − layer4 的差距用 98.75% CI，ethnicity 的半寬約 0.08–0.13。Spanish 的 recall 每一張就是 0.071（1／14），OvR AUROC 也只靠 14 張。

---

## 3. 洩漏檢查（spec §9）

用 ① 的特徵與 ethnicity，把 train 的標籤以 seed 42–46 各打亂一次。單次的 val AUROC 從 0.3706 到 0.6091，起伏和 spec §9 預估的單次標準差（約 0.06）相符，所以只看平均。五層的平均 0.4642–0.5160 都在 [0.42, 0.58] 內，train CV AUROC 平均 0.5049–0.5283，接近 0.5。流程沒有洩漏。

每層 5 個 seed 的 val AUROC 平均要在 [0.42, 0.58]。

| Checkpoint | 屬性 | 層 | seed 42 | seed 43 | seed 44 | seed 45 | seed 46 | val AUROC 平均 | train CV AUROC 平均 | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|
| best_dice | ethnicity | layer1 | 0.4975 | 0.3804 | 0.5068 | 0.4631 | 0.4732 | 0.4642 | 0.5095 | 通過 |
| best_dice | ethnicity | layer2 | 0.4683 | 0.4732 | 0.4378 | 0.4084 | 0.5711 | 0.4718 | 0.5283 | 通過 |
| best_dice | ethnicity | layer3 | 0.5156 | 0.3706 | 0.5359 | 0.6091 | 0.5082 | 0.5079 | 0.5049 | 通過 |
| best_dice | ethnicity | layer4 | 0.4992 | 0.4597 | 0.5291 | 0.5736 | 0.5053 | 0.5134 | 0.5098 | 通過 |
| best_dice | ethnicity | aspp | 0.5822 | 0.4866 | 0.5151 | 0.5313 | 0.4649 | 0.5160 | 0.5200 | 通過 |

---

## 4. ethnicity

- **有資訊**：兩個 checkpoint 的五層都符合，只有 ② 的 layer1 例外（balanced accuracy 下界 0.493）。
- **layer4**：① val AUROC 0.6865 [0.602, 0.765]、balanced accuracy 0.5870 [0.509, 0.669]；② 0.7104 [0.630, 0.785]、0.6170 [0.535, 0.699]。
- **比較各層**：沒有任何層的 val ΔAUROC 98.75% CI 下界 > 0，兩個 checkpoint 都**維持 layer4**。點估計最大的是 ① layer3 +0.0384 [−0.044, +0.117] 與 ② layer3 +0.0101 [−0.067, +0.085]。
- **layer4 的 Hispanic recall 偏低**：① 0.3611（13／36）、② 0.4167（15／36），layer1–3 為 0.5556–0.6389。這是預測門檻（argmax）的問題，不影響 AUROC；layer4 的 balanced accuracy 因此偏低，但判讀只用 AUROC。
- **轉移**：沒有候選層，不需要判斷。② 是 epoch 204 的 checkpoint，它的 layer4 與 ASPP 有 train 特有的偏移（第 10.2 節）。

### 4.1 ethnicity：各層分數

95% CI。「有資訊」= val AUROC 下界 > 0.5 且 val balanced accuracy 下界 > 0.5（spec §8.4）。

| Checkpoint | 層 | val balanced acc. | val AUROC | 有資訊 | test balanced acc. | test AUROC | train CV AUROC | C |
|---|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.6141 [0.531, 0.694] | 0.6867 [0.607, 0.766] | ✓ | 0.6220 [0.570, 0.673] | 0.6580 [0.605, 0.710] | 0.6576 ± 0.0228 | 0.001 |
| best_dice（epoch 33） | layer2 | 0.6455 [0.562, 0.725] | 0.7204 [0.642, 0.792] | ✓ | 0.5955 [0.543, 0.649] | 0.6780 [0.628, 0.729] | 0.6736 ± 0.0239 | 0.001 |
| best_dice（epoch 33） | layer3 | 0.6657 [0.583, 0.747] | 0.7249 [0.643, 0.800] | ✓ | 0.5955 [0.545, 0.648] | 0.6656 [0.610, 0.720] | 0.6877 ± 0.0309 | 0.001 |
| best_dice（epoch 33） | layer4 | 0.5870 [0.509, 0.669] | 0.6865 [0.602, 0.765] | ✓ | 0.5993 [0.550, 0.651] | 0.6768 [0.625, 0.729] | 0.6539 ± 0.0357 | 0.001 |
| best_dice（epoch 33） | aspp | 0.5996 [0.517, 0.682] | 0.6555 [0.572, 0.734] | ✓ | 0.6120 [0.561, 0.664] | 0.6227 [0.559, 0.684] | 0.6012 ± 0.0274 | 0.001 |
| best_es_ethnicity（epoch 204） | layer1 | 0.5765 [0.493, 0.660] | 0.6869 [0.611, 0.760] | — | 0.6045 [0.551, 0.657] | 0.6488 [0.594, 0.702] | 0.6518 ± 0.0272 | 0.001 |
| best_es_ethnicity（epoch 204） | layer2 | 0.6294 [0.545, 0.713] | 0.6922 [0.613, 0.763] | ✓ | 0.5997 [0.548, 0.651] | 0.6799 [0.628, 0.731] | 0.6790 ± 0.0271 | 0.001 |
| best_es_ethnicity（epoch 204） | layer3 | 0.6390 [0.556, 0.717] | 0.7205 [0.649, 0.789] | ✓ | 0.6303 [0.579, 0.680] | 0.6922 [0.645, 0.739] | 0.6808 ± 0.0290 | 0.0001 |
| best_es_ethnicity（epoch 204） | layer4 | 0.6170 [0.535, 0.699] | 0.7104 [0.630, 0.785] | ✓ | 0.5899 [0.541, 0.640] | 0.6809 [0.631, 0.730] | 0.6696 ± 0.0347 | 0.001 |
| best_es_ethnicity（epoch 204） | aspp | 0.6044 [0.517, 0.687] | 0.6242 [0.521, 0.720] | ✓ | 0.5914 [0.536, 0.644] | 0.6161 [0.556, 0.672] | 0.6037 ± 0.0298 | 0.001 |

### 4.2 ethnicity：各層 − layer4（98.75% CI，成對 bootstrap）

| Checkpoint | 層 | val ΔAUROC | val Δbalanced acc. | test ΔAUROC | test Δbalanced acc. | 候選（val ΔAUROC 下界 > 0） |
|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | +0.0002 [-0.102, +0.099] | +0.0271 [-0.088, +0.147] | -0.0188 [-0.090, +0.053] | +0.0227 [-0.056, +0.100] | — |
| best_dice（epoch 33） | layer2 | +0.0338 [-0.053, +0.126] | +0.0584 [-0.063, +0.184] | +0.0012 [-0.068, +0.070] | -0.0038 [-0.079, +0.071] | — |
| best_dice（epoch 33） | layer3 | +0.0384 [-0.044, +0.117] | +0.0787 [-0.030, +0.192] | -0.0112 [-0.076, +0.054] | -0.0039 [-0.086, +0.076] | — |
| best_dice（epoch 33） | aspp | -0.0310 [-0.126, +0.062] | +0.0125 [-0.123, +0.149] | -0.0541 [-0.119, +0.010] | +0.0126 [-0.056, +0.084] | — |
| best_es_ethnicity（epoch 204） | layer1 | -0.0235 [-0.119, +0.071] | -0.0406 [-0.177, +0.098] | -0.0321 [-0.107, +0.037] | +0.0146 [-0.058, +0.087] | — |
| best_es_ethnicity（epoch 204） | layer2 | -0.0182 [-0.110, +0.077] | +0.0124 [-0.117, +0.145] | -0.0009 [-0.065, +0.060] | +0.0098 [-0.057, +0.077] | — |
| best_es_ethnicity（epoch 204） | layer3 | +0.0101 [-0.067, +0.085] | +0.0220 [-0.099, +0.144] | +0.0113 [-0.043, +0.063] | +0.0404 [-0.022, +0.106] | — |
| best_es_ethnicity（epoch 204） | aspp | -0.0862 [-0.215, +0.036] | -0.0127 [-0.135, +0.105] | -0.0648 [-0.136, +0.006] | +0.0015 [-0.075, +0.079] | — |

- best_dice（epoch 33）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4
- best_es_ethnicity（epoch 204）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4

### 4.3 ethnicity：轉移（spec §8.4）

| Checkpoint | 層 | train CV − val AUROC | ones_shift train | ones_shift val | ones_shift test |
|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0291 | 0.0107 | 0.0005 | 0.0151 |
| best_dice（epoch 33） | layer2 | -0.0468 | 0.0113 | 0.0005 | 0.0150 |
| best_dice（epoch 33） | layer3 | -0.0372 | 0.0123 | 0.0008 | 0.0146 |
| best_dice（epoch 33） | layer4 | -0.0327 | 0.0202 | 0.0027 | 0.0202 |
| best_dice（epoch 33） | aspp | -0.0544 | 0.0183 | 0.0005 | 0.0170 |
| best_es_ethnicity（epoch 204） | layer1 | -0.0350 | 0.0105 | 0.0005 | 0.0162 |
| best_es_ethnicity（epoch 204） | layer2 | -0.0132 | 0.0113 | 0.0005 | 0.0146 |
| best_es_ethnicity（epoch 204） | layer3 | -0.0397 | 0.0126 | 0.0005 | 0.0141 |
| best_es_ethnicity（epoch 204） | layer4 | -0.0408 | 0.0288 | 0.0013 | 0.0168 |
| best_es_ethnicity（epoch 204） | aspp | -0.0205 | 0.0339 | 0.0005 | 0.0165 |

### 4.4 ethnicity：val 各族群

| Checkpoint | 層 | recall Non-Hispanic | recall Hispanic |
|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.6172 | 0.6111 |
| best_dice（epoch 33） | layer2 | 0.6799 | 0.6111 |
| best_dice（epoch 33） | layer3 | 0.7481 | 0.5833 |
| best_dice（epoch 33） | layer4 | 0.8130 | 0.3611 |
| best_dice（epoch 33） | aspp | 0.6436 | 0.5556 |
| best_es_ethnicity（epoch 204） | layer1 | 0.5974 | 0.5556 |
| best_es_ethnicity（epoch 204） | layer2 | 0.6755 | 0.5833 |
| best_es_ethnicity（epoch 204） | layer3 | 0.6392 | 0.6389 |
| best_es_ethnicity（epoch 204） | layer4 | 0.8174 | 0.4167 |
| best_es_ethnicity（epoch 204） | aspp | 0.6810 | 0.5278 |

---

## 5. race

- **有資訊**：兩個 checkpoint 的五層都符合。race 是六個屬性中資訊最多的（layer4 val AUROC 0.8573／0.8625）。
- **比較各層**：沒有候選層，**維持 layer4**。最接近的是 layer3：① +0.0202 [−0.001, +0.040]、② +0.0140 [−0.006, +0.034]。layer1 與 ASPP 明顯低於 layer4（差距 CI 的上界 < 0）。
- 只供參考（test 不參與判讀）：test 上 layer3 − layer4 的差距 CI 下界 > 0（① +0.0275 [+0.011, +0.044]、② +0.0286 [+0.011, +0.046]）。

### 5.1 race：各層分數

95% CI。「有資訊」= val AUROC 下界 > 0.5 且 val balanced accuracy 下界 > 0.333（spec §8.4）。

| Checkpoint | 層 | val balanced acc. | val AUROC | 有資訊 | test balanced acc. | test AUROC | train CV AUROC | C |
|---|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.6468 [0.603, 0.692] | 0.8271 [0.800, 0.853] | ✓ | 0.6203 [0.589, 0.653] | 0.8351 [0.818, 0.852] | 0.8424 ± 0.0039 | 0.01 |
| best_dice（epoch 33） | layer2 | 0.6182 [0.573, 0.661] | 0.8460 [0.821, 0.869] | ✓ | 0.6220 [0.591, 0.655] | 0.8528 [0.837, 0.869] | 0.8727 ± 0.0064 | 0.01 |
| best_dice（epoch 33） | layer3 | 0.6760 [0.631, 0.718] | 0.8775 [0.855, 0.898] | ✓ | 0.6223 [0.590, 0.655] | 0.8645 [0.849, 0.880] | 0.8894 ± 0.0065 | 0.001 |
| best_dice（epoch 33） | layer4 | 0.6444 [0.601, 0.689] | 0.8573 [0.833, 0.881] | ✓ | 0.6251 [0.593, 0.658] | 0.8370 [0.819, 0.855] | 0.8559 ± 0.0062 | 0.001 |
| best_dice（epoch 33） | aspp | 0.5736 [0.529, 0.619] | 0.7706 [0.740, 0.800] | ✓ | 0.5497 [0.519, 0.582] | 0.7709 [0.750, 0.791] | 0.7767 ± 0.0123 | 0.01 |
| best_es_race（epoch 31） | layer1 | 0.6285 [0.586, 0.673] | 0.8289 [0.803, 0.854] | ✓ | 0.6024 [0.571, 0.635] | 0.8290 [0.811, 0.846] | 0.8442 ± 0.0042 | 0.01 |
| best_es_race（epoch 31） | layer2 | 0.6261 [0.580, 0.669] | 0.8413 [0.816, 0.865] | ✓ | 0.6291 [0.597, 0.662] | 0.8502 [0.834, 0.866] | 0.8708 ± 0.0063 | 0.001 |
| best_es_race（epoch 31） | layer3 | 0.6774 [0.633, 0.719] | 0.8765 [0.853, 0.898] | ✓ | 0.6407 [0.609, 0.673] | 0.8658 [0.850, 0.881] | 0.8886 ± 0.0061 | 0.001 |
| best_es_race（epoch 31） | layer4 | 0.6450 [0.600, 0.690] | 0.8625 [0.838, 0.885] | ✓ | 0.6320 [0.600, 0.665] | 0.8372 [0.818, 0.856] | 0.8599 ± 0.0055 | 0.001 |
| best_es_race（epoch 31） | aspp | 0.5522 [0.506, 0.597] | 0.7688 [0.737, 0.799] | ✓ | 0.5265 [0.496, 0.558] | 0.7555 [0.735, 0.777] | 0.7724 ± 0.0089 | 0.01 |

### 5.2 race：各層 − layer4（98.75% CI，成對 bootstrap）

| Checkpoint | 層 | val ΔAUROC | val Δbalanced acc. | test ΔAUROC | test Δbalanced acc. | 候選（val ΔAUROC 下界 > 0） |
|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0301 [-0.060, -0.001] | +0.0025 [-0.057, +0.066] | -0.0018 [-0.025, +0.021] | -0.0048 [-0.055, +0.043] | — |
| best_dice（epoch 33） | layer2 | -0.0112 [-0.039, +0.016] | -0.0262 [-0.095, +0.037] | +0.0158 [-0.005, +0.036] | -0.0031 [-0.048, +0.041] | — |
| best_dice（epoch 33） | layer3 | +0.0202 [-0.001, +0.040] | +0.0316 [-0.029, +0.090] | +0.0275 [+0.011, +0.044] | -0.0028 [-0.047, +0.038] | — |
| best_dice（epoch 33） | aspp | -0.0867 [-0.122, -0.053] | -0.0708 [-0.135, -0.006] | -0.0661 [-0.090, -0.043] | -0.0754 [-0.122, -0.028] | — |
| best_es_race（epoch 31） | layer1 | -0.0336 [-0.063, -0.004] | -0.0166 [-0.082, +0.044] | -0.0082 [-0.032, +0.015] | -0.0297 [-0.077, +0.018] | — |
| best_es_race（epoch 31） | layer2 | -0.0212 [-0.046, +0.002] | -0.0190 [-0.074, +0.035] | +0.0130 [-0.008, +0.033] | -0.0029 [-0.050, +0.045] | — |
| best_es_race（epoch 31） | layer3 | +0.0140 [-0.006, +0.034] | +0.0323 [-0.023, +0.086] | +0.0286 [+0.011, +0.046] | +0.0087 [-0.034, +0.052] | — |
| best_es_race（epoch 31） | aspp | -0.0937 [-0.125, -0.064] | -0.0928 [-0.153, -0.033] | -0.0817 [-0.106, -0.058] | -0.1056 [-0.152, -0.058] | — |

- best_dice（epoch 33）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4
- best_es_race（epoch 31）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4

### 5.3 race：轉移（spec §8.4）

| Checkpoint | 層 | train CV − val AUROC | ones_shift train | ones_shift val | ones_shift test |
|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | +0.0152 | 0.0095 | 0.0000 | 0.0152 |
| best_dice（epoch 33） | layer2 | +0.0267 | 0.0105 | 0.0000 | 0.0148 |
| best_dice（epoch 33） | layer3 | +0.0119 | 0.0117 | 0.0002 | 0.0141 |
| best_dice（epoch 33） | layer4 | -0.0014 | 0.0226 | 0.0022 | 0.0221 |
| best_dice（epoch 33） | aspp | +0.0061 | 0.0208 | 0.0000 | 0.0196 |
| best_es_race（epoch 31） | layer1 | +0.0153 | 0.0097 | 0.0000 | 0.0157 |
| best_es_race（epoch 31） | layer2 | +0.0295 | 0.0100 | 0.0000 | 0.0145 |
| best_es_race（epoch 31） | layer3 | +0.0121 | 0.0119 | 0.0003 | 0.0143 |
| best_es_race（epoch 31） | layer4 | -0.0026 | 0.0243 | 0.0025 | 0.0233 |
| best_es_race（epoch 31） | aspp | +0.0036 | 0.0230 | 0.0000 | 0.0209 |

### 5.4 race：val 各族群

| Checkpoint | 層 | recall Asian | recall Black | recall White | OvR AUROC Asian | OvR AUROC Black | OvR AUROC White |
|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.5376 | 0.6644 | 0.7385 | 0.7808 | 0.8449 | 0.8557 |
| best_dice（epoch 33） | layer2 | 0.4731 | 0.6233 | 0.7582 | 0.8049 | 0.8531 | 0.8801 |
| best_dice（epoch 33） | layer3 | 0.5806 | 0.6575 | 0.7898 | 0.8551 | 0.8711 | 0.9063 |
| best_dice（epoch 33） | layer4 | 0.5376 | 0.6438 | 0.7516 | 0.8302 | 0.8599 | 0.8818 |
| best_dice（epoch 33） | aspp | 0.4946 | 0.5205 | 0.7057 | 0.7393 | 0.7740 | 0.7986 |
| best_es_race（epoch 31） | layer1 | 0.4839 | 0.6644 | 0.7372 | 0.7808 | 0.8474 | 0.8585 |
| best_es_race（epoch 31） | layer2 | 0.5161 | 0.6301 | 0.7319 | 0.8028 | 0.8510 | 0.8700 |
| best_es_race（epoch 31） | layer3 | 0.5914 | 0.6575 | 0.7832 | 0.8533 | 0.8755 | 0.9008 |
| best_es_race（epoch 31） | layer4 | 0.5591 | 0.6164 | 0.7595 | 0.8337 | 0.8700 | 0.8837 |
| best_es_race（epoch 31） | aspp | 0.4946 | 0.4932 | 0.6689 | 0.7561 | 0.7515 | 0.7989 |

---

## 6. gender

- **有資訊**：兩個 checkpoint 的五層都符合，但分數低（layer4 val AUROC 0.6017／0.5841）。
- **比較各層**：**候選是 layer3，兩個 checkpoint 都是。** val ΔAUROC ① +0.0679 [+0.025, +0.112]、② +0.0874 [+0.044, +0.132]；balanced accuracy 的差距 ① +0.0506 [+0.006, +0.096]、② +0.0424 [−0.003, +0.090]。
- **轉移**：差異可能來自轉移，見第 6.5 節。

### 6.1 gender：各層分數

95% CI。「有資訊」= val AUROC 下界 > 0.5 且 val balanced accuracy 下界 > 0.5（spec §8.4）。

| Checkpoint | 層 | val balanced acc. | val AUROC | 有資訊 | test balanced acc. | test AUROC | train CV AUROC | C |
|---|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.5662 [0.536, 0.599] | 0.5834 [0.548, 0.620] | ✓ | 0.5745 [0.553, 0.597] | 0.5944 [0.569, 0.620] | 0.5787 ± 0.0075 | 0.01 |
| best_dice（epoch 33） | layer2 | 0.5941 [0.564, 0.625] | 0.6283 [0.594, 0.662] | ✓ | 0.5774 [0.555, 0.600] | 0.6155 [0.591, 0.640] | 0.6037 ± 0.0152 | 0.01 |
| best_dice（epoch 33） | layer3 | 0.6238 [0.592, 0.654] | 0.6696 [0.635, 0.703] | ✓ | 0.6175 [0.596, 0.640] | 0.6683 [0.644, 0.693] | 0.6494 ± 0.0139 | 0.001 |
| best_dice（epoch 33） | layer4 | 0.5731 [0.543, 0.604] | 0.6017 [0.566, 0.637] | ✓ | 0.6091 [0.587, 0.631] | 0.6513 [0.627, 0.676] | 0.6307 ± 0.0084 | 0.001 |
| best_dice（epoch 33） | aspp | 0.5682 [0.537, 0.599] | 0.5842 [0.547, 0.620] | ✓ | 0.5708 [0.549, 0.593] | 0.6153 [0.591, 0.640] | 0.5975 ± 0.0059 | 0.001 |
| best_es_gender（epoch 26） | layer1 | 0.5686 [0.538, 0.600] | 0.5945 [0.559, 0.631] | ✓ | 0.5661 [0.544, 0.589] | 0.5871 [0.562, 0.613] | 0.5745 ± 0.0072 | 0.01 |
| best_es_gender（epoch 26） | layer2 | 0.5898 [0.559, 0.620] | 0.6198 [0.586, 0.653] | ✓ | 0.5803 [0.558, 0.602] | 0.6208 [0.596, 0.646] | 0.6044 ± 0.0091 | 0.01 |
| best_es_gender（epoch 26） | layer3 | 0.6129 [0.581, 0.644] | 0.6715 [0.636, 0.705] | ✓ | 0.6177 [0.596, 0.640] | 0.6603 [0.635, 0.685] | 0.6461 ± 0.0187 | 0.001 |
| best_es_gender（epoch 26） | layer4 | 0.5704 [0.540, 0.602] | 0.5841 [0.549, 0.620] | ✓ | 0.5955 [0.573, 0.618] | 0.6387 [0.613, 0.664] | 0.6265 ± 0.0098 | 0.001 |
| best_es_gender（epoch 26） | aspp | 0.5508 [0.519, 0.582] | 0.5760 [0.539, 0.611] | ✓ | 0.5676 [0.545, 0.590] | 0.6022 [0.577, 0.628] | 0.5892 ± 0.0137 | 0.001 |

### 6.2 gender：各層 − layer4（98.75% CI，成對 bootstrap）

| Checkpoint | 層 | val ΔAUROC | val Δbalanced acc. | test ΔAUROC | test Δbalanced acc. | 候選（val ΔAUROC 下界 > 0） |
|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0182 [-0.074, +0.041] | -0.0069 [-0.058, +0.044] | -0.0569 [-0.096, -0.016] | -0.0346 [-0.070, +0.003] | — |
| best_dice（epoch 33） | layer2 | +0.0266 [-0.027, +0.080] | +0.0209 [-0.028, +0.068] | -0.0357 [-0.074, +0.004] | -0.0317 [-0.069, +0.005] | — |
| best_dice（epoch 33） | layer3 | +0.0679 [+0.025, +0.112] | +0.0506 [+0.006, +0.096] | +0.0170 [-0.012, +0.046] | +0.0084 [-0.022, +0.039] | **候選** |
| best_dice（epoch 33） | aspp | -0.0175 [-0.058, +0.023] | -0.0050 [-0.047, +0.035] | -0.0360 [-0.061, -0.009] | -0.0382 [-0.068, -0.008] | — |
| best_es_gender（epoch 26） | layer1 | +0.0104 [-0.049, +0.073] | -0.0018 [-0.056, +0.055] | -0.0516 [-0.094, -0.010] | -0.0294 [-0.068, +0.010] | — |
| best_es_gender（epoch 26） | layer2 | +0.0357 [-0.018, +0.089] | +0.0193 [-0.032, +0.070] | -0.0179 [-0.057, +0.020] | -0.0152 [-0.051, +0.020] | — |
| best_es_gender（epoch 26） | layer3 | +0.0874 [+0.044, +0.132] | +0.0424 [-0.003, +0.090] | +0.0216 [-0.009, +0.052] | +0.0222 [-0.010, +0.053] | **候選** |
| best_es_gender（epoch 26） | aspp | -0.0081 [-0.050, +0.030] | -0.0196 [-0.061, +0.022] | -0.0365 [-0.064, -0.010] | -0.0279 [-0.058, +0.002] | — |

- best_dice（epoch 33）：候選 layer3；差距最大的是 **layer3**（val ΔAUROC +0.0679）
- best_es_gender（epoch 26）：候選 layer3；差距最大的是 **layer3**（val ΔAUROC +0.0874）

### 6.3 gender：轉移（spec §8.4）

| Checkpoint | 層 | train CV − val AUROC | ones_shift train | ones_shift val | ones_shift test |
|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0048 | 0.0095 | 0.0000 | 0.0152 |
| best_dice（epoch 33） | layer2 | -0.0246 | 0.0105 | 0.0000 | 0.0148 |
| best_dice（epoch 33） | layer3 | -0.0202 | 0.0117 | 0.0002 | 0.0141 |
| best_dice（epoch 33） | layer4 | +0.0291 | 0.0226 | 0.0022 | 0.0221 |
| best_dice（epoch 33） | aspp | +0.0133 | 0.0208 | 0.0000 | 0.0196 |
| best_es_gender（epoch 26） | layer1 | -0.0199 | 0.0095 | 0.0000 | 0.0152 |
| best_es_gender（epoch 26） | layer2 | -0.0154 | 0.0102 | 0.0000 | 0.0143 |
| best_es_gender（epoch 26） | layer3 | -0.0254 | 0.0119 | 0.0003 | 0.0142 |
| best_es_gender（epoch 26） | layer4 | +0.0424 | 0.0232 | 0.0026 | 0.0233 |
| best_es_gender（epoch 26） | aspp | +0.0133 | 0.0214 | 0.0000 | 0.0201 |

### 6.4 gender：val 各族群

| Checkpoint | 層 | recall Female | recall Male |
|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.5648 | 0.5677 |
| best_dice（epoch 33） | layer2 | 0.6252 | 0.5629 |
| best_dice（epoch 33） | layer3 | 0.6442 | 0.6033 |
| best_dice（epoch 33） | layer4 | 0.5976 | 0.5487 |
| best_dice（epoch 33） | aspp | 0.5544 | 0.5819 |
| best_es_gender（epoch 26） | layer1 | 0.5648 | 0.5724 |
| best_es_gender（epoch 26） | layer2 | 0.5976 | 0.5819 |
| best_es_gender（epoch 26） | layer3 | 0.6390 | 0.5867 |
| best_es_gender（epoch 26） | layer4 | 0.5803 | 0.5606 |
| best_es_gender（epoch 26） | aspp | 0.5458 | 0.5558 |

### 6.5 候選層與轉移（spec §8.4）

依 spec §8.4，判讀候選層時要比較候選層與 layer4 的「train CV − val AUROC」差距與 train `ones_shift`（第 6.3 節）：

- **train CV − val AUROC**：layer4 為 ① +0.0291、② +0.0424；layer3 為 ① −0.0202、② −0.0254。layer4 的 val 分數比自己的 train CV 低，layer3 反而比 train CV 高。
- **train `ones_shift`**（括號內是同一層 val 的值）：layer4 為 ① 0.0226（0.0022）、② 0.0232（0.0026）；layer3 為 ① 0.0117（0.0002）、② 0.0119（0.0003）。

layer4 的差距與偏移都明顯比 layer3 大，所以**依 spec §8.4：layer3 多出的資訊可能來自轉移，由使用者決定。**

補充（不改變判讀）：

- 同樣的方向在 train CV 上也看得到，但小很多：layer3 − layer4 的 train CV AUROC 為 ① +0.0187、② +0.0196，約是 val 差距的四分之一。
- 只供參考（test 不參與判讀）：test 上 layer3 − layer4 為 ① +0.0170 [−0.012, +0.046]、② +0.0216 [−0.009, +0.052]，CI 包含 0。
- val 上的大差距主要來自 layer4 的 val AUROC 偏低：layer4 的 val AUROC（① 0.6017、② 0.5841）低於自己的 train CV（0.6307、0.6265）與 test（0.6513、0.6387）；layer3 的 val（0.6696、0.6715）則和 test（0.6683、0.6603）接近。
- layer4 的 train 與 test `ones_shift` 幾乎相同（① 0.0226 與 0.0221、② 0.0232 與 0.0233），而 test 是分割模型沒看過的影像，所以這個偏移不是 train 特有的（第 10.2 節）。layer4 的 val 分數偏低，也可能只是 val 的抽樣變動。不論是哪一種，+0.07～+0.09 的 val 差距都可能高估了 layer3 多出的資訊。

---

## 7. language

- **有資訊**：兩個 checkpoint 的五層都符合（balanced accuracy 的隨機水準是 0.333）。layer4 val AUROC 0.7314／0.7411。
- **比較各層**：沒有候選層，**維持 layer4**。差距的 CI 很寬（Spanish 只有 14 張），layer3 為 ① +0.0264 [−0.025, +0.078]、② +0.0043 [−0.080, +0.083]。
- ② 的 layer4 沒有預測對任何一張 Spanish（recall 0／14），balanced accuracy 因此只有 0.4437；這是預測門檻的問題，Spanish 的 OvR AUROC 仍有 0.7004。

### 7.1 language：各層分數

95% CI。「有資訊」= val AUROC 下界 > 0.5 且 val balanced accuracy 下界 > 0.333（spec §8.4）。

| Checkpoint | 層 | val balanced acc. | val AUROC | 有資訊 | test balanced acc. | test AUROC | train CV AUROC | C |
|---|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.4929 [0.414, 0.580] | 0.6827 [0.611, 0.747] | ✓ | 0.4738 [0.417, 0.530] | 0.6735 [0.631, 0.716] | 0.6616 ± 0.0235 | 0.001 |
| best_dice（epoch 33） | layer2 | 0.5421 [0.451, 0.640] | 0.7237 [0.658, 0.783] | ✓ | 0.4385 [0.388, 0.492] | 0.6795 [0.639, 0.719] | 0.6918 ± 0.0132 | 0.001 |
| best_dice（epoch 33） | layer3 | 0.5390 [0.440, 0.634] | 0.7579 [0.694, 0.815] | ✓ | 0.4445 [0.396, 0.494] | 0.6920 [0.649, 0.731] | 0.7142 ± 0.0163 | 0.001 |
| best_dice（epoch 33） | layer4 | 0.5392 [0.447, 0.635] | 0.7314 [0.669, 0.788] | ✓ | 0.4206 [0.377, 0.467] | 0.6523 [0.608, 0.693] | 0.6596 ± 0.0228 | 0.001 |
| best_dice（epoch 33） | aspp | 0.4880 [0.391, 0.586] | 0.6686 [0.599, 0.737] | ✓ | 0.4038 [0.350, 0.456] | 0.6285 [0.585, 0.670] | 0.6419 ± 0.0304 | 0.001 |
| best_es_language（epoch 169） | layer1 | 0.4795 [0.409, 0.560] | 0.6929 [0.629, 0.752] | ✓ | 0.4405 [0.391, 0.492] | 0.6636 [0.621, 0.705] | 0.6649 ± 0.0229 | 0.001 |
| best_es_language（epoch 169） | layer2 | 0.4905 [0.402, 0.584] | 0.7034 [0.629, 0.773] | ✓ | 0.4640 [0.409, 0.522] | 0.6697 [0.628, 0.710] | 0.6792 ± 0.0202 | 0.001 |
| best_es_language（epoch 169） | layer3 | 0.5630 [0.463, 0.661] | 0.7455 [0.680, 0.805] | ✓ | 0.5163 [0.457, 0.577] | 0.7065 [0.661, 0.747] | 0.7122 ± 0.0178 | 0.0001 |
| best_es_language（epoch 169） | layer4 | 0.4437 [0.397, 0.490] | 0.7411 [0.688, 0.792] | ✓ | 0.4475 [0.401, 0.495] | 0.6847 [0.641, 0.724] | 0.6948 ± 0.0217 | 0.001 |
| best_es_language（epoch 169） | aspp | 0.5151 [0.414, 0.613] | 0.7088 [0.640, 0.769] | ✓ | 0.4932 [0.434, 0.552] | 0.6584 [0.615, 0.700] | 0.6229 ± 0.0286 | 0.001 |

### 7.2 language：各層 − layer4（98.75% CI，成對 bootstrap）

| Checkpoint | 層 | val ΔAUROC | val Δbalanced acc. | test ΔAUROC | test Δbalanced acc. | 候選（val ΔAUROC 下界 > 0） |
|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0487 [-0.147, +0.052] | -0.0463 [-0.212, +0.128] | +0.0212 [-0.040, +0.081] | +0.0532 [-0.024, +0.130] | — |
| best_dice（epoch 33） | layer2 | -0.0077 [-0.065, +0.049] | +0.0029 [-0.131, +0.138] | +0.0272 [-0.026, +0.082] | +0.0179 [-0.064, +0.100] | — |
| best_dice（epoch 33） | layer3 | +0.0264 [-0.025, +0.078] | -0.0002 [-0.076, +0.091] | +0.0397 [-0.009, +0.089] | +0.0239 [-0.053, +0.101] | — |
| best_dice（epoch 33） | aspp | -0.0629 [-0.142, +0.021] | -0.0512 [-0.202, +0.095] | -0.0238 [-0.066, +0.019] | -0.0169 [-0.092, +0.055] | — |
| best_es_language（epoch 169） | layer1 | -0.0483 [-0.142, +0.039] | +0.0358 [-0.059, +0.152] | -0.0211 [-0.076, +0.034] | -0.0070 [-0.089, +0.076] | — |
| best_es_language（epoch 169） | layer2 | -0.0378 [-0.142, +0.055] | +0.0468 [-0.069, +0.171] | -0.0150 [-0.069, +0.041] | +0.0164 [-0.071, +0.102] | — |
| best_es_language（epoch 169） | layer3 | +0.0043 [-0.080, +0.083] | +0.1194 [-0.008, +0.250] | +0.0218 [-0.020, +0.063] | +0.0688 [-0.002, +0.143] | — |
| best_es_language（epoch 169） | aspp | -0.0323 [-0.099, +0.030] | +0.0715 [-0.052, +0.196] | -0.0263 [-0.072, +0.020] | +0.0457 [-0.028, +0.124] | — |

- best_dice（epoch 33）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4
- best_es_language（epoch 169）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4

### 7.3 language：轉移（spec §8.4）

| Checkpoint | 層 | train CV − val AUROC | ones_shift train | ones_shift val | ones_shift test |
|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0211 | 0.0098 | 0.0005 | 0.0152 |
| best_dice（epoch 33） | layer2 | -0.0319 | 0.0104 | 0.0005 | 0.0148 |
| best_dice（epoch 33） | layer3 | -0.0436 | 0.0117 | 0.0007 | 0.0143 |
| best_dice（epoch 33） | layer4 | -0.0719 | 0.0226 | 0.0027 | 0.0222 |
| best_dice（epoch 33） | aspp | -0.0267 | 0.0207 | 0.0005 | 0.0196 |
| best_es_language（epoch 169） | layer1 | -0.0280 | 0.0097 | 0.0005 | 0.0157 |
| best_es_language（epoch 169） | layer2 | -0.0241 | 0.0102 | 0.0005 | 0.0141 |
| best_es_language（epoch 169） | layer3 | -0.0332 | 0.0120 | 0.0006 | 0.0140 |
| best_es_language（epoch 169） | layer4 | -0.0463 | 0.0297 | 0.0013 | 0.0190 |
| best_es_language（epoch 169） | aspp | -0.0860 | 0.0345 | 0.0005 | 0.0201 |

### 7.4 language：val 各族群

| Checkpoint | 層 | recall English | recall Spanish | recall Others | OvR AUROC English | OvR AUROC Spanish | OvR AUROC Others |
|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.6106 | 0.2143 | 0.6538 | 0.7495 | 0.5674 | 0.7313 |
| best_dice（epoch 33） | layer2 | 0.6537 | 0.3571 | 0.6154 | 0.7522 | 0.6838 | 0.7351 |
| best_dice（epoch 33） | layer3 | 0.7077 | 0.4286 | 0.4808 | 0.7711 | 0.7559 | 0.7466 |
| best_dice（epoch 33） | layer4 | 0.7411 | 0.3571 | 0.5192 | 0.7196 | 0.7689 | 0.7058 |
| best_dice（epoch 33） | aspp | 0.5739 | 0.4286 | 0.4615 | 0.6669 | 0.6734 | 0.6655 |
| best_es_language（epoch 169） | layer1 | 0.6224 | 0.1429 | 0.6731 | 0.7392 | 0.5888 | 0.7507 |
| best_es_language（epoch 169） | layer2 | 0.6472 | 0.2857 | 0.5385 | 0.7522 | 0.6375 | 0.7205 |
| best_es_language（epoch 169） | layer3 | 0.6451 | 0.4286 | 0.6154 | 0.7554 | 0.7274 | 0.7536 |
| best_es_language（epoch 169） | layer4 | 0.7540 | 0.0000 | 0.5769 | 0.7408 | 0.7004 | 0.7822 |
| best_es_language（epoch 169） | aspp | 0.6030 | 0.5000 | 0.4423 | 0.7041 | 0.7524 | 0.6700 |

---

## 8. maritalstatus

只有 ①（`best_es_maritalstatus.pth` 與 `best_dice.pth` 是同一個 epoch，spec §5.1）。

- **有資訊**：資訊很少，layer4 val AUROC 0.5888 [0.554, 0.624]；ASPP 不符合「有資訊」（balanced accuracy 下界 0.498）。
- **比較各層**：沒有候選層，**維持 layer4**。
- 只供參考：test 的 AUROC 為 0.5209–0.5511，比 val 低。

### 8.1 maritalstatus：各層分數

95% CI。「有資訊」= val AUROC 下界 > 0.5 且 val balanced accuracy 下界 > 0.5（spec §8.4）。

| Checkpoint | 層 | val balanced acc. | val AUROC | 有資訊 | test balanced acc. | test AUROC | train CV AUROC | C |
|---|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.5453 [0.514, 0.578] | 0.5741 [0.538, 0.611] | ✓ | 0.5329 [0.510, 0.556] | 0.5350 [0.509, 0.560] | 0.5490 ± 0.0079 | 0.001 |
| best_dice（epoch 33） | layer2 | 0.5644 [0.532, 0.596] | 0.5889 [0.552, 0.626] | ✓ | 0.5359 [0.514, 0.558] | 0.5502 [0.523, 0.577] | 0.5611 ± 0.0109 | 0.001 |
| best_dice（epoch 33） | layer3 | 0.5447 [0.513, 0.575] | 0.5756 [0.539, 0.611] | ✓ | 0.5277 [0.506, 0.550] | 0.5511 [0.525, 0.577] | 0.5728 ± 0.0130 | 0.001 |
| best_dice（epoch 33） | layer4 | 0.5582 [0.527, 0.589] | 0.5888 [0.554, 0.624] | ✓ | 0.5147 [0.492, 0.537] | 0.5272 [0.501, 0.553] | 0.5623 ± 0.0143 | 0.0001 |
| best_dice（epoch 33） | aspp | 0.5298 [0.498, 0.561] | 0.5748 [0.540, 0.610] | — | 0.5214 [0.499, 0.543] | 0.5209 [0.495, 0.547] | 0.5425 ± 0.0088 | 0.001 |

### 8.2 maritalstatus：各層 − layer4（98.75% CI，成對 bootstrap）

| Checkpoint | 層 | val ΔAUROC | val Δbalanced acc. | test ΔAUROC | test Δbalanced acc. | 候選（val ΔAUROC 下界 > 0） |
|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0147 [-0.062, +0.034] | -0.0129 [-0.059, +0.035] | +0.0078 [-0.026, +0.039] | +0.0182 [-0.014, +0.050] | — |
| best_dice（epoch 33） | layer2 | +0.0001 [-0.047, +0.047] | +0.0062 [-0.041, +0.053] | +0.0230 [-0.012, +0.057] | +0.0212 [-0.011, +0.054] | — |
| best_dice（epoch 33） | layer3 | -0.0133 [-0.057, +0.030] | -0.0136 [-0.056, +0.030] | +0.0238 [-0.008, +0.055] | +0.0130 [-0.017, +0.045] | — |
| best_dice（epoch 33） | aspp | -0.0140 [-0.050, +0.022] | -0.0285 [-0.070, +0.011] | -0.0064 [-0.032, +0.018] | +0.0067 [-0.023, +0.034] | — |

- best_dice（epoch 33）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4

### 8.3 maritalstatus：轉移（spec §8.4）

| Checkpoint | 層 | train CV − val AUROC | ones_shift train | ones_shift val | ones_shift test |
|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0251 | 0.0099 | 0.0005 | 0.0147 |
| best_dice（epoch 33） | layer2 | -0.0278 | 0.0107 | 0.0005 | 0.0145 |
| best_dice（epoch 33） | layer3 | -0.0028 | 0.0122 | 0.0007 | 0.0143 |
| best_dice（epoch 33） | layer4 | -0.0265 | 0.0243 | 0.0027 | 0.0240 |
| best_dice（epoch 33） | aspp | -0.0323 | 0.0226 | 0.0005 | 0.0215 |

### 8.4 maritalstatus：val 各族群

| Checkpoint | 層 | recall Married | recall Not married |
|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.5583 | 0.5323 |
| best_dice（epoch 33） | layer2 | 0.5965 | 0.5323 |
| best_dice（epoch 33） | layer3 | 0.5670 | 0.5224 |
| best_dice（epoch 33） | layer4 | 0.5617 | 0.5547 |
| best_dice（epoch 33） | aspp | 0.5322 | 0.5274 |

---

## 9. age

- **有資訊**：兩個 checkpoint 的五層都符合，資訊量僅次於 race（layer4 val AUROC 0.8455／0.8404）。
- **比較各層**：沒有候選層，**維持 layer4**。layer3 與 layer4 幾乎相同：① +0.0043 [−0.020, +0.029]、② +0.0027 [−0.018, +0.024]。layer1 與 ASPP 明顯低於 layer4。
- 只供參考（test 不參與判讀）：test 上 layer3 − layer4 的差距 CI 下界 > 0（① +0.0218 [+0.002, +0.041]、② +0.0225 [+0.006, +0.038]）。

### 9.1 age：各層分數

95% CI。「有資訊」= val AUROC 下界 > 0.5 且 val balanced accuracy 下界 > 0.5（spec §8.4）。

| Checkpoint | 層 | val balanced acc. | val AUROC | 有資訊 | test balanced acc. | test AUROC | train CV AUROC | C |
|---|---|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.7188 [0.690, 0.747] | 0.7999 [0.772, 0.827] | ✓ | 0.7159 [0.697, 0.735] | 0.7848 [0.765, 0.805] | 0.7913 ± 0.0129 | 0.01 |
| best_dice（epoch 33） | layer2 | 0.7467 [0.719, 0.775] | 0.8214 [0.794, 0.848] | ✓ | 0.7376 [0.718, 0.758] | 0.8154 [0.797, 0.834] | 0.8100 ± 0.0116 | 0.01 |
| best_dice（epoch 33） | layer3 | 0.7700 [0.742, 0.796] | 0.8498 [0.825, 0.873] | ✓ | 0.7521 [0.733, 0.771] | 0.8275 [0.810, 0.845] | 0.8343 ± 0.0074 | 0.01 |
| best_dice（epoch 33） | layer4 | 0.7667 [0.740, 0.793] | 0.8455 [0.820, 0.870] | ✓ | 0.7230 [0.703, 0.743] | 0.8058 [0.786, 0.825] | 0.8108 ± 0.0134 | 0.001 |
| best_dice（epoch 33） | aspp | 0.6919 [0.663, 0.721] | 0.7568 [0.725, 0.786] | ✓ | 0.6805 [0.660, 0.702] | 0.7375 [0.715, 0.760] | 0.7374 ± 0.0063 | 0.01 |
| best_es_age（epoch 30） | layer1 | 0.7229 [0.695, 0.751] | 0.7995 [0.772, 0.827] | ✓ | 0.7089 [0.690, 0.729] | 0.7891 [0.769, 0.809] | 0.7913 ± 0.0125 | 0.01 |
| best_es_age（epoch 30） | layer2 | 0.7498 [0.722, 0.777] | 0.8219 [0.795, 0.847] | ✓ | 0.7334 [0.714, 0.753] | 0.8113 [0.792, 0.830] | 0.8111 ± 0.0112 | 0.01 |
| best_es_age（epoch 30） | layer3 | 0.7666 [0.738, 0.793] | 0.8431 [0.817, 0.867] | ✓ | 0.7478 [0.729, 0.766] | 0.8291 [0.811, 0.847] | 0.8283 ± 0.0108 | 0.001 |
| best_es_age（epoch 30） | layer4 | 0.7532 [0.726, 0.780] | 0.8404 [0.814, 0.865] | ✓ | 0.7280 [0.708, 0.748] | 0.8066 [0.787, 0.826] | 0.8110 ± 0.0119 | 0.001 |
| best_es_age（epoch 30） | aspp | 0.6898 [0.659, 0.718] | 0.7614 [0.731, 0.790] | ✓ | 0.6699 [0.649, 0.691] | 0.7380 [0.716, 0.760] | 0.7406 ± 0.0125 | 0.01 |

### 9.2 age：各層 − layer4（98.75% CI，成對 bootstrap）

| Checkpoint | 層 | val ΔAUROC | val Δbalanced acc. | test ΔAUROC | test Δbalanced acc. | 候選（val ΔAUROC 下界 > 0） |
|---|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0456 [-0.077, -0.016] | -0.0479 [-0.086, -0.010] | -0.0210 [-0.044, +0.002] | -0.0071 [-0.033, +0.019] | — |
| best_dice（epoch 33） | layer2 | -0.0240 [-0.052, +0.003] | -0.0200 [-0.058, +0.016] | +0.0096 [-0.011, +0.030] | +0.0146 [-0.012, +0.041] | — |
| best_dice（epoch 33） | layer3 | +0.0043 [-0.020, +0.029] | +0.0034 [-0.030, +0.037] | +0.0218 [+0.002, +0.041] | +0.0290 [+0.006, +0.054] | — |
| best_dice（epoch 33） | aspp | -0.0886 [-0.119, -0.060] | -0.0747 [-0.114, -0.039] | -0.0683 [-0.089, -0.048] | -0.0425 [-0.069, -0.017] | — |
| best_es_age（epoch 30） | layer1 | -0.0409 [-0.073, -0.010] | -0.0303 [-0.068, +0.006] | -0.0176 [-0.041, +0.006] | -0.0191 [-0.045, +0.008] | — |
| best_es_age（epoch 30） | layer2 | -0.0185 [-0.047, +0.009] | -0.0035 [-0.040, +0.032] | +0.0046 [-0.017, +0.025] | +0.0054 [-0.020, +0.031] | — |
| best_es_age（epoch 30） | layer3 | +0.0027 [-0.018, +0.024] | +0.0134 [-0.017, +0.045] | +0.0225 [+0.006, +0.038] | +0.0198 [-0.002, +0.043] | — |
| best_es_age（epoch 30） | aspp | -0.0789 [-0.109, -0.049] | -0.0634 [-0.102, -0.025] | -0.0687 [-0.090, -0.048] | -0.0582 [-0.083, -0.032] | — |

- best_dice（epoch 33）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4
- best_es_age（epoch 30）：沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4

### 9.3 age：轉移（spec §8.4）

| Checkpoint | 層 | train CV − val AUROC | ones_shift train | ones_shift val | ones_shift test |
|---|---|---|---|---|---|
| best_dice（epoch 33） | layer1 | -0.0086 | 0.0095 | 0.0000 | 0.0152 |
| best_dice（epoch 33） | layer2 | -0.0114 | 0.0105 | 0.0000 | 0.0148 |
| best_dice（epoch 33） | layer3 | -0.0155 | 0.0117 | 0.0002 | 0.0141 |
| best_dice（epoch 33） | layer4 | -0.0346 | 0.0226 | 0.0022 | 0.0221 |
| best_dice（epoch 33） | aspp | -0.0195 | 0.0208 | 0.0000 | 0.0196 |
| best_es_age（epoch 30） | layer1 | -0.0083 | 0.0091 | 0.0000 | 0.0152 |
| best_es_age（epoch 30） | layer2 | -0.0108 | 0.0103 | 0.0000 | 0.0142 |
| best_es_age（epoch 30） | layer3 | -0.0148 | 0.0121 | 0.0002 | 0.0145 |
| best_es_age（epoch 30） | layer4 | -0.0294 | 0.0242 | 0.0028 | 0.0234 |
| best_es_age（epoch 30） | aspp | -0.0208 | 0.0231 | 0.0000 | 0.0212 |

### 9.4 age：val 各族群

| Checkpoint | 層 | recall <60 | recall >=60 |
|---|---|---|---|
| best_dice（epoch 33） | layer1 | 0.7119 | 0.7257 |
| best_dice（epoch 33） | layer2 | 0.7337 | 0.7598 |
| best_dice（epoch 33） | layer3 | 0.7530 | 0.7871 |
| best_dice（epoch 33） | layer4 | 0.7821 | 0.7513 |
| best_dice（epoch 33） | aspp | 0.6973 | 0.6865 |
| best_es_age（epoch 30） | layer1 | 0.7167 | 0.7291 |
| best_es_age（epoch 30） | layer2 | 0.7312 | 0.7683 |
| best_es_age（epoch 30） | layer3 | 0.7530 | 0.7802 |
| best_es_age（epoch 30） | layer4 | 0.7603 | 0.7462 |
| best_es_age（epoch 30） | aspp | 0.6828 | 0.6968 |

---

## 10. 跨屬性的觀察

### 10.1 各層的趨勢

以下只是觀察，判讀仍依第 4–9 節的規則（只有 gender 出現候選層）。

- **layer3**：11 組（checkpoint, 屬性）中，layer3 的 train CV AUROC 全部是五層最高；val AUROC 有 10 組高於 layer4（例外是 maritalstatus，−0.0133）。但只有 gender 的差距 CI 下界 > 0。
- **ASPP**：val AUROC 在 11 組都低於 layer4，race 與 age 的差距 CI 完全在 0 以下（race −0.0867、−0.0937，age −0.0886、−0.0789）。
- 也就是說，在這些二值化 GAP 特徵上，敏感屬性的資訊在 layer3 最多，到 layer4 略減，ASPP 之後明顯減少。
- spec §4.4 的限制：線性分類器抓不到 channel 之間的交互作用，而 I-score 看的正是這種組合。分數低不能排除 I-score 找得到資訊；分數高則足以說明資訊存在。

### 10.2 轉移（spec §8.4）

`ones_shift` 是各 channel「1 的比例 − 0.5」的絕對值平均。val 的 median 是用 val 自己算的，所以 val 的值接近 0（只剩 median 為 0 的 channel）；train 與 test 的值代表它們相對 val median 的偏移。

- **epoch 26–33 的 checkpoint**（①、②-race、②-gender、②-age）：train 的偏移沒有比 test 大。layer1–3 的 train 為 0.009–0.012、test 為 0.014–0.016；layer4 的 train 為 0.0202–0.0243、test 為 0.0202–0.0240。所以 train 的偏移不是「分割模型看過 train」造成的。layer4 與 ASPP 的偏移（約 0.02）比 layer1–3 大。
- **epoch 較晚的 ②-ethnicity（204）與 ②-language（169）**：layer4 與 ASPP 的 train `ones_shift`（0.0288–0.0345）明顯大於 test（0.0165–0.0201），出現了 train 特有的偏移，符合 spec §8.4「較深的層、epoch 較晚的 checkpoint」的預期。這兩組沒有候選層，不影響判讀。
- **train CV − val AUROC**：11 組的 layer4 中，9 組為負（val 比 train CV 高；其中 race 的兩組接近 0：−0.0014、−0.0026），只有 gender 的兩組為正（+0.0291、+0.0424）。整體上沒有看到 val 分數因轉移而偏低，gender 是例外（第 6.5 節）。

---

## 11. 檔案

| 位置 | 內容 |
|---|---|
| `outputs/deeplabv3plus/probe/features_<checkpoint>.npz` | 6 個 checkpoint 的連續 GAP 特徵（五層 × train／val／test，含檔名、六個屬性代碼、`meta`），各約 165 MB |
| `outputs/deeplabv3plus/probe/<checkpoint>/` | 正式結果：`results.csv`、`diffs.csv`、`medians.npz`（每個屬性 × 層的 val median）、`args.json`。`best_dice/` 含六個屬性，`best_es_<屬性>/` 只含該屬性 |
| `outputs/deeplabv3plus/probe/shuffled_best_dice_seed42`～`46/` | 洩漏檢查，檔案同上；`checkpoint` 欄標為 `best_dice_shuffled<seed>` |
| `outputs/deeplabv3plus/probe/tables.md` | `scripts/summarize_probe.py` 產生的表格，本文件的表格來自這份 |
| `outputs/deeplabv3plus/probe_*.log`、`runs.txt` | 每次執行的完整輸出與紀錄；`*_aborted.log` 是第 2.1 節中止的兩次 |
| `outputs/deeplabv3plus_smoke/probe/` | 小資料試跑（spec §9），分數不能用於任何比較 |

`outputs/` 的內容不在 git 中，說明見 `outputs/README.md`。
