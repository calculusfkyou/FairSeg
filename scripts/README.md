# scripts/

重現 FairSeg 論文 SAMed 與 TransUNet baseline 所用的腳本：資料檢查、訓練、測試，以及結果整理。另外也有 DeepLabV3+ 實驗（`DeepLabv3+/`，設定見 `DeepLabv3+/docs/spec.md`）的執行腳本。

- 所有指令都從 **repo 根目錄**執行。
- Python 腳本使用 `.venv\Scripts\python.exe`，套件版本見 `requirements-lock.txt`。
- `.sh` 用 Git Bash 執行，`.ps1` 用 Windows PowerShell 執行。
- 以下的 `<DATA>` 指 HF 資料集的 `Dataset` 資料夾，也就是裡面有 `Training/`、`Test/` 的那一層。本實驗為 `C:/Users/user/source/repo/master-thesis-fair-seg/data/fairseg_full/Dataset`。程式會往下搜尋所有 npz，再依官方 `lists/FairSeg_final` 決定哪些是訓練集、哪些是測試集。

整體流程與結果見 `docs/baseline_reproduction.md`。

## 總覽

| 階段 | 腳本 | 用途 |
|---|---|---|
| 資料檢查 | `visualize_samples.py` | mask 疊圖，人工確認前處理 |
| | `scan_crop_coverage.py` | 掃描全部 mask，確認中央裁切沒有切掉視盤 |
| 試訓練 | `benchmark_batch.py` | 測量不同 batch size 的顯存與速度 |
| 訓練 | `train_baselines.sh` | 依序訓練 TransUNet 與 SAMed |
| | `train_transunet.sh` | 只訓練 TransUNet |
| | `launch_baselines.ps1`、`launch_transunet.ps1` | 在背景啟動上面兩個腳本，並防止電腦睡眠 |
| | `rerun_transunet_after_samed.ps1` | 等 SAMed 結束後自動重跑 TransUNet（一次性，已用過） |
| | `deeplabv3plus.sh` | 執行 DeepLabV3+ 的訓練、BDA 或測試 |
| | `launch_deeplabv3plus.ps1` | 在背景啟動 DeepLabV3+ 正式訓練，並防止電腦睡眠 |
| | `watch_training.ps1` | 訓練進度視窗與完成提示 |
| 測試 | `test_baselines.sh` | 用 4 個屬性測試兩個模型 |
| 結果 | `summarize_tests.py` | 把測試 log 整理成表格，並與論文比較 |
| | `paper_baselines.csv` | 論文 Table 2–5 的 baseline 數值 |
| | `summarize_probe.py` | 把 DeepLabV3+ 敏感屬性分類器（probe）的結果整理成表格 |
| | `summarize_probe_inputs.py` | 比較 probe 三種輸入（binarized／gap／raw），含版本之間的成對 bootstrap |

## 資料檢查

### `visualize_samples.py`

把 mask 疊在影像上，依序顯示每個前處理階段：原圖、中央裁切 512、SAMed 輸入 512、SAMed loss 目標 128、TransUNet 輸入 224、TransUNet 訓練時的資料增強。使用的是兩個模型實際的 transform。綠色為 rim，紅色為 cup。

```bash
.venv/Scripts/python.exe scripts/visualize_samples.py --root_path <DATA>
.venv/Scripts/python.exe scripts/visualize_samples.py --root_path <DATA> --files data_00113.npz data_06252.npz
```

預設從訓練集與測試集各隨機挑 3 張。輸出到 `outputs/data_check/overlay.png`。

### `scan_crop_coverage.py`

逐一讀取全部 npz 的 mask，記錄每張影像的尺寸、視盤與 cup 的像素數、在 512×512 中央裁切內的像素數，以及視盤的範圍。

```bash
.venv/Scripts/python.exe scripts/scan_crop_coverage.py --root_path <DATA>
```

輸出到 `outputs/data_check/crop_coverage.csv`。讀取約 45 GB，需要數分鐘。本實驗的結果：10,000 張都沒有空 mask，視盤也都沒有被裁切到。

## 試訓練

### `benchmark_batch.py`

用隨機資料測量每個 batch size 的顯存峰值、每一步的時間，以及每秒可處理的影像數。加上 `--loader` 會再測量官方 DataLoader 讀取資料的速度。

```bash
.venv/Scripts/python.exe scripts/benchmark_batch.py --model samed --batch_sizes 4 8
.venv/Scripts/python.exe scripts/benchmark_batch.py --model samed --n_gpu 2 --batch_sizes 16
.venv/Scripts/python.exe scripts/benchmark_batch.py --model transunet --batch_sizes 24 42 --loader --root_path <DATA>
.venv/Scripts/python.exe scripts/benchmark_batch.py --model deeplabv3plus --n_gpu 1 --batch_sizes 24
```

`--batch_sizes` 是所有 GPU 加總的 batch，`--n_gpu 2` 時每張卡各分一半。`--model deeplabv3plus` 使用 DeepLabV3+ 的模型、SGD 與 `CEDiceLoss`，輸入 224；加上 `--loader` 時用官方 `train.txt` 的影像測量讀取速度。

在 Windows 上，顯存不夠時驅動程式不會報錯，而是借用系統記憶體，速度會變得非常慢。顯存用量接近上限時，輸出會加上提示。

## 訓練

訓練設定與官方程式（`train.sh`）的差異都寫在各腳本的註解中，完整比較見 `docs/baseline_reproduction.md` 第 3 節。

### `train_baselines.sh`

依序訓練 TransUNet 與 SAMed，每個模型只訓練一次。baseline 訓練不使用敏感屬性，所以一個模型可以用來測試全部四個屬性。

```bash
bash scripts/train_baselines.sh <DATA>
```

| 模型 | 設定 |
|---|---|
| TransUNet | 2 張 GPU × 12 = batch 24，lr 0.01，SGD，300 epochs |
| SAMed | 2 張 GPU × 8 = batch 16，lr 0.005，warmup，AdamW，最多 100 epochs，第 70 epoch 停止 |

log 寫到 `outputs/baseline/<model>_train.log`，開始與結束時間寫到 `outputs/baseline/runs.txt`。TransUNet 的模型存到 `model/`，SAMed 的模型存到 `outputs/baseline/samed/`。

### `train_transunet.sh`

只訓練 TransUNet，設定與 `train_baselines.sh` 相同。第二個參數是標籤，用來命名 log 檔與 `runs.txt` 中的紀錄。

```bash
bash scripts/train_transunet.sh <DATA> transunet_run3
```

### `launch_baselines.ps1`、`launch_transunet.ps1`

在另一個程序中執行上面的 bash 腳本，訓練期間防止 Windows 閒置睡眠，結束後自動解除，不會修改電源設定。用 `Start-Process` 啟動，關閉終端機或 Claude 都不會中斷訓練：

```bash
Start-Process powershell -WindowStyle Minimized -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\launch_transunet.ps1','<DATA>','<標籤>'
```

`launch_transunet.ps1` 開始前，會把上一次的 TransUNet 輸出資料夾改名保留（加上 `_before_<標籤>_<時間>`）。這是因為 `train.py` 會把 log 接在舊檔案後面，不改名的話新舊紀錄會混在一起。

防睡眠無法阻止闔上筆電螢幕、手動睡眠，或 Windows Update 自動重新開機。

### `rerun_transunet_after_samed.ps1`

等 `train_baselines.sh` 的 SAMed 結束後，自動以標籤 `transunet_rerun` 重跑 TransUNet。本實驗用過一次（第 2 次 TransUNet 訓練），之後不需要再用。

### `deeplabv3plus.sh`

在 `DeepLabv3+/` 執行 `train.py`、`bda.py`、`test.py`、`probe_features.py`、`probe_raw.py` 或 `probe.py`，自動加上 `--root_path`，其他參數原樣傳下去（`probe.py` 不讀資料，會忽略 `--root_path`）。

```bash
bash scripts/deeplabv3plus.sh <DATA> <train|bda|test|probe_features|probe_raw|probe> <標籤> [其他參數]
```

輸出接在 `outputs/deeplabv3plus/<標籤>.log` 後面，用相同標籤重跑不會清掉舊的 log。開始與結束時間寫到 `outputs/deeplabv3plus/runs.txt`，開始那一行另外記下 commit 與完整的執行指令。

DeepLabV3+ 的 `train.py --batch_size` 是**所有 GPU 加總**的 batch，和 TransUNet 的每卡 batch 不同，也不會自動換算 lr。`--n_gpu` 預設為 1：`--n_gpu 2` 會用 `nn.DataParallel`，在這台 Windows 上主程序每個 epoch 多佔約 0.43 GB 系統記憶體且不釋放，長時間訓練會用盡記憶體（見 spec §8）。

結果不會被覆蓋：`train`、`bda`、`probe` 的 `--output_dir` 裡已經有 `args.json`（之前跑過）時，`test`、`probe_features`、`probe_raw` 的 `--output` 已經存在時，都會直接停止。`test --selection` 也會確認 `selection.json` 是用同一個 `--checkpoint` 算出來的，並拒絕 spec §10.7 不需要另外跑的組合：選到 K = 0，或 K_ES = K_Dice 時的 `--key es`（沿用 `--key dice` 的結果）。

`probe.py --input` 決定分類器的輸入（`DeepLabv3+/docs/spec_probe_inputs.md`）：

| `--input` | 輸入 | `--features` |
|---|---|---|
| `binarized`（預設） | 各層 GAP 以 val median 二值化（12/1 的做法） | `probe_features.py` 的 npz |
| `gap` | 各層連續 GAP，每個 channel 以 train 的平均與標準差標準化 | 同上 |
| `raw` | 不做 GAP 的原始特徵，經 `probe_raw.py` 轉成等價表示，不再處理 | `probe_raw.py` 的 npz |

特徵檔種類和 `--input` 不符時直接停止；`--bda_medians` 只能配 `binarized`。C 網格為 10⁻⁶～10⁻¹（6 個值）；12/1 的 `outputs/deeplabv3plus/probe/` 是用舊網格 10⁻⁴～10²（7 個值）跑的。每次執行另寫 `proba.npz`（val／test 的預測機率、標籤與檔名，供版本之間的成對比較），`results.csv` 的 train 列多三個指標：`cv_unconverged_folds`（選定的 C 有幾個 fold 跑滿 `max_iter`）、`convergence_warnings`（所有 ConvergenceWarning），以及 `other_convergence_warnings`（扣掉 CV fold 跑滿 `max_iter` 之外的警告，來自選定 C 最後在全部 train 上的重新擬合或 line search 中止；大於 0 表示選定的 C 可能沒有收斂）。選到網格上限 10⁻¹ 時，log 會註明 `upper edge of the grid`。`ones_shift` 與 `medians.npz` 只有 `binarized` 才有。三種輸入擬合前都會減去類別平衡的 train 平均、擬合後把截距調回；L2 懲罰不含截距，最佳解不變，只是讓 lbfgs 在小 C 時不會停在截距 ≈ 0，不是重新標準化。平行執行多個 `probe.py` 時，先設 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`，否則執行緒互搶會幾乎停住（`results_probe.md` §2.1）。

`probe_raw.py` 產生 `--input raw` 用的特徵檔（`spec_probe_inputs.md` §6）。各層不做 GAP，每個 channel 以 train 的平均與標準差標準化（所有位置共用），再除以 √(位置數)；接著分批在 GPU 上算每張影像和每張 train 影像的內積，再轉成 train 張數維（約 7,000）的等價表示，在這個表示上訓練的 L2 logistic regression 和直接用原始特徵訓練的相同。

```bash
bash scripts/deeplabv3plus.sh <DATA> probe_raw <標籤> --checkpoint <模型檔> --gap_features <probe_features.py 的 npz> --output <npz> [--block_dims 150000]
```

`--gap_features` 必須是同一個模型檔、同一組清單算出的 `probe_features.py` 特徵檔，否則直接停止。每一批的空間平均都要和它的 GAP 相同（影像、順序、推論結果都一致），不同就停止。輸出的 npz 鍵和 `probe_features.py` 相同，`meta` 多了 `kind: raw` 與各層的 channel 數、位置數、捨去的常數 channel 數、等價表示的維度 `r`。需要一張約 12 GB 的 GPU；`--block_dims` 是每批的維度上限（channel × 位置），預設 150,000，GPU 記憶體不夠時調小。一個模型檔約 1.3 小時（預估，未實測）。

### `launch_deeplabv3plus.ps1`

和 `launch_transunet.ps1` 相同的做法：在背景執行 `deeplabv3plus.sh ... train`，訓練期間防止 Windows 睡眠。設定固定為 spec 的正式訓練：`lists/FairSeg_split`、batch 24（單卡）、lr 0.01、300 epochs、seed 42，輸出到 `outputs/deeplabv3plus/train_seed42/`。

```bash
Start-Process powershell -WindowStyle Minimized -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\launch_deeplabv3plus.ps1','<DATA>','deeplabv3plus_seed42'
```

標籤用 `deeplabv3plus_seed42`，`watch_training.ps1` 才認得。開始前，如果 `outputs/deeplabv3plus/train_seed42/` 已經存在，會先改名保留（加上 `_before_<標籤>_<時間>`）。

### `watch_training.ps1`

每分鐘更新一次的訓練進度視窗，顯示每個模型目前的 epoch、loss 和預計完成時間。訓練完成、出錯，或訓練程序意外消失時，會跳出置頂提示視窗。

```bash
Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','scripts\watch_training.ps1'
```

要監控的訓練寫在腳本開頭的 `$models`，以 `runs.txt` 中的標籤區分。新增其他訓練時，要在這裡加上一筆。結束紀錄會從 `outputs/baseline/runs.txt` 與 `outputs/deeplabv3plus/runs.txt` 兩個檔案找。關掉這個視窗不會影響訓練。

## 測試

### `test_baselines.sh`

用官方 `test.txt`（2,000 張）測試兩個最終模型，依序測試 race、gender、language、ethnicity 四個屬性。SAMed 使用 GPU 0，TransUNet 同時使用 GPU 1，全部約需 40 分鐘。

```bash
bash scripts/test_baselines.sh <DATA>
```

| 模型 | 測試用的模型檔 |
|---|---|
| SAMed | `outputs/baseline/samed/FairSeg_512_pretrain_vit_b_epo100_bs8_lr0.005/epoch_69.pth` |
| TransUNet | `model/TU_FairSeg224/TU_pretrain_ViT-B_16_skip0_epo300_bs12_224/epoch_299.pth` |

兩個都是最後一個 epoch 的模型，沒有用測試集挑選。結果寫到 `outputs/baseline_test/`。

## 結果整理

### `summarize_tests.py`

讀取 `test_baselines.sh` 產生的 8 個測試 log，以及 `paper_baselines.csv`，輸出三個檔案到 `outputs/baseline_test/`：

| 檔案 | 內容 |
|---|---|
| `results.csv` | 每一個數值：本實驗、論文、差距 |
| `comparison.md` | 依屬性分開的本實驗 vs 論文對照表 |
| `paper_tables.md` | 論文 Table 2–5 的格式，每一列論文數值下方加上本實驗的數值 |

```bash
.venv/Scripts/python.exe scripts/summarize_tests.py
```

`docs/baseline_reproduction.md` 的四張表就是 `paper_tables.md` 的內容。

族群名稱依照 HF 資料集的編碼（例如 gender 0 = Female、1 = Male）。論文的 gender 與 ethnicity 欄位疑似對調，詳見 `docs/baseline_reproduction.md`。

### `paper_baselines.csv`

論文 Table 2–5 中 SAMed 與 TransUNet baseline 的所有數值，數字依論文原文，族群名稱也依論文原表的標示。欄位如下：

| 欄位 | 內容 |
|---|---|
| `attribute` | race、gender、language、ethnicity |
| `model` | SAMed、TransUNet |
| `region` | Cup、Rim |
| `metric` | ES-Dice、Dice、ES-IoU、IoU |
| `group` | 空白表示整體分數，否則為族群名稱 |
| `value` | 數值 |

### `summarize_probe.py`

讀取 `DeepLabv3+/probe.py` 在 `outputs/deeplabv3plus/probe/<資料夾>/` 寫出的 `results.csv`、`diffs.csv`、`args.json`，以及 `runs.txt` 中 probe 的紀錄，輸出 `outputs/deeplabv3plus/probe/tables.md`：

| 區塊 | 內容 |
|---|---|
| 執行紀錄 | `runs.txt` 中 `probe` 開頭的標籤：commit、是否有未 commit 的修改、exit code |
| Median 檢查 | 用了 `--bda_medians` 的執行：從保存的特徵與 `medians.npz` 重新算 ethnicity layer4 median 與 BDA `medians.npy` 的最大差距，以及 val 不同的位元數 |
| 樣本數 | 各屬性、各族群在 train／val／test 的張數（含 Unknown） |
| 洩漏檢查 | 用了 `--shuffle_seed` 的執行：每層各 seed 的 val AUROC、平均與判定（平均在 [0.42, 0.58]） |
| 每個屬性 | 各層分數（含 95% CI 與「有資訊」判定）、各層 − layer4 的差距（98.75% CI）與候選層、轉移（train CV − val AUROC、`ones_shift`）、val 各族群的 recall 與 OvR AUROC |

```bash
.venv/Scripts/python.exe scripts/summarize_probe.py
.venv/Scripts/python.exe scripts/summarize_probe.py --probe_dir outputs/deeplabv3plus_smoke/probe   # 試跑
```

`DeepLabv3+/docs/results_probe.md` 的表格就是 `tables.md` 的內容。判定規則依 `DeepLabv3+/docs/spec_probe.md` §8.4、§9。

### `summarize_probe_inputs.py`

讀取 `probe.py --input binarized|gap|raw` 在 `outputs/deeplabv3plus/probe_inputs/<資料夾>/` 寫出的 `results.csv`、`proba.npz`、`args.json`，以及 `runs.txt` 中 `probe_binarized`、`probe_gap`、`probe_raw` 開頭的紀錄，輸出同一資料夾的 `comparisons.csv` 與 `tables.md`（`DeepLabv3+/docs/spec_probe_inputs.md` §8）：

| 區塊 | 內容 |
|---|---|
| 執行紀錄 | 同 `summarize_probe.py`；`runs.txt` 中手寫的 `crashed` 行顯示為 exit `crashed` |
| raw 特徵 | `probe_raw.py` 的 `meta`：每層的維度、捨去的 channel、r、最小／最大特徵值 |
| Median 檢查 | 同 `summarize_probe.py` |
| 收斂與 C 的網格邊界 | 每個執行：選到的 C 未收斂的 fold、其他 ConvergenceWarning、C 在網格上限／下限的格數 |
| 洩漏檢查 | 每個輸入、每層各 seed 的 val AUROC、平均與判定 |
| 每個（checkpoint, 屬性） | val AUROC、val balanced accuracy：各輸入的值（95% CI）與 `gap − binarized`、`raw − gap`；選到的 C 與 train CV − val AUROC。test 的表格放在最後 |

版本之間的差距用成對 bootstrap：每個（checkpoint, 屬性, split）只抽一組族群內重抽的索引（12,500 次、seed 42），所有輸入、所有層共用。CI 依同一組的比較次數做 Bonferroni：① 5 層 × 2 種比較，99.5%；② 5 層 × 1 種，99%。程式會確認各輸入的 `proba.npz` 是同一批影像、同樣順序，以及由它算出的分數和 `results.csv` 相同。用 8 個 process 平行計算，約需 27 分鐘（每個 process 會經由 `probe.py` 載入 torch，開 20 個時 Windows 的 commit 記憶體不足）。

```bash
.venv/Scripts/python.exe scripts/summarize_probe_inputs.py
```

`DeepLabv3+/docs/results_probe_inputs.md` 的表格就是 `tables.md` 的內容。
