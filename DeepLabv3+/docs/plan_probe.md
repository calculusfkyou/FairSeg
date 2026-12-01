# DeepLabV3+ 敏感屬性分類器（probe）實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal：** 抽出 6 個 checkpoint 在 train／val／test 上五個層的 GAP 特徵，以 val median 二值化後訓練 logistic regression 預測敏感屬性，報告 val／test 的 balanced accuracy、AUROC 與 CI，以及各層相對 layer4 的差距。

**Architecture：** 兩支程式。`probe_features.py`（GPU）用 forward hook 抽五個層的 GAP，存成一個 npz（連續值）；`probe.py`（CPU，sklearn）讀 npz，二值化、訓練、評估、bootstrap，寫 CSV。改分類器設定時不必重抽特徵。純函式放在兩支程式內、以 `if __name__ == '__main__'` 隔開 CLI，照 `bda.py` 的寫法，測試直接 import。

**Tech Stack：** Python 3.12、torch 2.14.1+cu126、NumPy、scikit-learn 1.9.1（`LogisticRegressionCV`、`StratifiedKFold`、`roc_auc_score`、`balanced_accuracy_score`），全部已在 `requirements-lock.txt`。

**Spec：** `DeepLabv3+/docs/spec_probe.md`（以下稱 spec，章節以 §N 表示）；沿用的設定見 `DeepLabv3+/docs/spec.md`。

## Global Constraints

- Python 一律用 repo 的 `.venv/Scripts/python.exe`；不新增任何套件。程式以 `FairSeg/DeepLabv3+` 為 cwd 執行。
- 測試檔寫法同 `docs/plan.md`：開頭 `sys.path.insert(0, <DeepLabv3+>)`，`test_*` 函式用 `assert`，檔尾依序執行全部 `test_*` 並印出 `OK`。
- Test set 不參與任何選擇：median、C、「要不要換層」都只用 train／val；test 只報告。
- 特徵抽取：`eval()`、`TestGenerator`（不做 augmentation）、batch size 1、`cudnn.deterministic = True`、`cudnn.benchmark = False`、兩個 `allow_tf32 = False`（同 `bda.py`）；GAP 在 GPU 上以 float32 計算 `out.mean(dim=(2, 3))`。
- 五個層：`layer1`（256）、`layer2`（512）、`layer3`（1024）、`layer4`（2048）、`aspp`（256，`model.aspp` 的輸出，upsample 之前）。
- 二值化：每個（checkpoint, 屬性, 層）的 median 只用 val、排除該屬性 Unknown（-1）；train／val／test 都用這組 median，`> median` 為 1（`iscore.binarize` 的規則）。
- 分類器：L2 logistic regression，`class_weight='balanced'`，`max_iter=5000`；C ∈ `np.logspace(-4, 2, 7)`；5-fold `StratifiedKFold(shuffle=True, random_state=42)`；選 CV AUROC 最高的 C（三類用 macro one-vs-rest），再用全部 train 重訓。
- Bootstrap：5,000 次、在每個族群內各自重抽、seed 42；同一個（checkpoint, 屬性, split）的五個層共用同一組索引。各層指標用 95% CI（2.5／97.5 百分位）；「各層 − layer4」的差距用 Bonferroni 校正後的 98.75% CI（`DIFF_LEVEL = 1 − 0.05／4`，0.625／99.375 百分位）。
- 所有隨機種子 42。
- 輸出不覆蓋（`utils.ensure_new`）；正式執行前先 commit，每次執行都經過 `scripts/deeplabv3plus.sh`，讓 `runs.txt` 有紀錄。
- 文件用繁體中文；commit message 用英文。

## Review Focus

spec 沒明寫、但最容易出事的五種情況，各自的測試已加到負責的 task：

1. **Unknown（-1）被當成一個類別**：分類器只看到已知族群，各 split 的 Unknown 都被排除，val median 也不含 Unknown。→ Task 2 `test_binarize_splits_uses_val_known_only`
2. **某族群在 train 少於 5 張或完全沒有**（小資料試跑、或日後換屬性）：明確的 `ValueError`，而不是 sklearn 深處的錯誤或靜默地少一欄機率。→ Task 2 `test_fit_probe_rejects_small_group`
3. **Bootstrap 抽到某族群為 0 張**，AUROC 無定義：族群內重抽，每次各族群張數不變。→ Task 2 `test_bootstrap_keeps_group_sizes`
4. **層與層的比較沒有成對**：兩層用不同的重抽，差距 CI 會被高估。同一層和自己比，差距 CI 必須是 (0, 0)。→ Task 2 `test_paired_diff_of_identical_layer_is_zero`
5. **hook 抽到的不是模型實際用的輸出**（掛錯模組、抽到 ReLU 前的值）：逐層和 `model.encode`／`model.aspp` 直接算出的 GAP 相同。→ Task 1 `test_extract_gap_matches_model`

---

## 檔案結構

| 檔案 | 責任 |
|---|---|
| `DeepLabv3+/probe_features.py` | 載入 checkpoint、用 hook 抽五層 GAP、存 npz（含檔名、屬性代碼、checkpoint 資訊），存檔後讀回驗證 |
| `DeepLabv3+/probe.py` | 二值化、median 檢查、訓練分類器、指標、bootstrap、寫 `results.csv`／`diffs.csv`／`medians.npz` |
| `DeepLabv3+/tests/test_probe_features.py`、`tests/test_probe.py` | 各 task 的測試 |
| `scripts/deeplabv3plus.sh`、`scripts/README.md`（修改） | stage 允許 `probe_features`、`probe`，並更新說明 |
| `DeepLabv3+/docs/results_probe.md` | 結果文件（Task 3） |
| `outputs/README.md`（修改） | 列出 `outputs/deeplabv3plus/probe/` |

輸出（不進 git）：`outputs/deeplabv3plus/probe/features_<checkpoint>.npz`、`outputs/deeplabv3plus/probe/<checkpoint>/`。

---

### Task 1：特徵抽取

**Files：**
- Create：`DeepLabv3+/probe_features.py`
- Test：`DeepLabv3+/tests/test_probe_features.py`
- Modify：`scripts/deeplabv3plus.sh`（`case` 那一行與 usage 說明）、`scripts/README.md`（stage 說明）

**Interfaces：**
- Consumes：`networks.deeplabv3plus.DeepLabV3Plus`（`encode`、`aspp`、`backbone.layer1..4`）、`datasets.dataset_fairseg` 的 `ATTRS`／`FairSegDataset`／`TestGenerator`、`utils` 的 `ensure_new`／`file_sha256`
- Produces：
  - `LAYERS = ('layer1', 'layer2', 'layer3', 'layer4', 'aspp')`
  - `extract_gap(model, loader) -> dict`：`loader` 是任何會產生 `{'image': FloatTensor[B, 3, 224, 224], 'attrs': LongTensor[B, 6], 'name': list[str]}` 的可迭代物件；回傳 `{layer: float32 ndarray [N, C]（每個 LAYERS 一個）, 'names': list[str], 'attrs': int64 ndarray [N, 6]（ATTRS 順序）}`。在 `model.backbone.layer1..layer4` 與 `model.aspp` 掛 forward hook，hook 內在 GPU 上做 GAP；每個 batch 執行 `z, _ = model.encode(x); model.aspp(z)`（`no_grad`）；結束時移除 hook。
  - `save_npz(path: str, arrays: dict[str, np.ndarray]) -> None`：寫到 `path + '.tmp'`、讀回逐一比較 `np.array_equal`、再 `os.replace` 到 `path`；不一致時丟出 `RuntimeError`（照 `save_checkpoint` 的理由：這台機器曾發生存檔損毀）
  - CLI：`probe_features.py --root_path <DATA> --list_dir lists/FairSeg_split --checkpoint <ckpt> --output <npz> [--num_workers 4]`；一開始 `ensure_new(output)`
  - npz 鍵：`<split>_<layer>`、`<split>_names`、`<split>_attrs`（split ∈ train／val／test），以及 `meta`（JSON 字串：checkpoint 路徑、sha256、epoch、list_dir）

- [ ] **Step 1：寫測試**

```python
def test_extract_gap_matches_model():
    torch.manual_seed(0)
    model = DeepLabV3Plus(pretrained=False).eval()
    x = torch.rand(2, 3, 224, 224)
    batches = [{'image': x[i:i + 1], 'attrs': torch.tensor([[0, 1, 0, -1, 1, 0]]), 'name': [f'n{i}']} for i in range(2)]
    out = extract_gap(model, batches)
    assert [out[l].shape for l in LAYERS] == [(2, 256), (2, 512), (2, 1024), (2, 2048), (2, 256)]
    with torch.no_grad():
        z, low = model.encode(x[1:2])
        assert np.allclose(out['layer4'][1], z.mean(dim=(2, 3))[0].numpy(), atol=1e-6)
        assert np.allclose(out['layer1'][1], low.mean(dim=(2, 3))[0].numpy(), atol=1e-6)
        assert np.allclose(out['aspp'][1], model.aspp(z).mean(dim=(2, 3))[0].numpy(), atol=1e-6)
    assert out['names'] == ['n0', 'n1'] and out['attrs'].tolist()[0] == [0, 1, 0, -1, 1, 0]

def test_save_npz_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'f.npz')
        arrays = {'val_layer1': np.random.rand(3, 4).astype(np.float32), 'val_names': np.array(['a', 'b', 'c'])}
        save_npz(path, arrays)
        with np.load(path) as f:
            assert all(np.array_equal(f[k], v) for k, v in arrays.items())
        assert not os.path.exists(path + '.tmp')
```

- [ ] **Step 2：執行測試，確認失敗**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe_features.py`
Expected：`ImportError`

- [ ] **Step 3：實作 `probe_features.py`，並在 `scripts/deeplabv3plus.sh` 的 stage 清單加入 `probe_features`、`probe`**

開頭的 deterministic／TF32 設定照 `bda.py`。三個 split 各建一個 batch 1、`shuffle=False` 的 loader。`meta` 的 epoch 取 checkpoint 的 `ckpt['epoch']`。

- [ ] **Step 4：執行測試，確認通過**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe_features.py`
Expected：`OK`

- [ ] **Step 5：小資料試跑（在雙卡機器上）**

直接使用 `outputs/lists_tiny_dlv3` 現有的 train／val／test 三份清單，各 16 張。`test.txt` 是 11/23 為 `test.py` 試跑建立的，內容和 `val.txt` 不同，不要用 `val.txt` 覆蓋它。gender（Female/Male）在 train／val／test 的分布是 6/10、9/7、10/6。

```bash
cd DeepLabv3+ && ../.venv/Scripts/python.exe probe_features.py --root_path <DATA> --list_dir ../outputs/lists_tiny_dlv3 --checkpoint ../outputs/deeplabv3plus_smoke/train/best_dice.pth --output ../outputs/deeplabv3plus_smoke/probe/features.npz
```

Expected：產生 npz，`train_layer4` 形狀為 (16, 2048)、`val_aspp` 為 (16, 256)；同一指令再跑一次時立即因 `FileExistsError` 停止。

- [ ] **Step 6：Commit**

```bash
git add DeepLabv3+/probe_features.py DeepLabv3+/tests/test_probe_features.py scripts/deeplabv3plus.sh scripts/README.md
git commit -m "DeepLabV3+: extract per-layer GAP features for the attribute probe"
```

---

### Task 2：分類器與評估

**Files：**
- Create：`DeepLabv3+/probe.py`
- Test：`DeepLabv3+/tests/test_probe.py`

**Interfaces：**
- Consumes：Task 1 的 npz 與 `LAYERS`、`iscore.binarize`、`datasets.dataset_fairseg` 的 `ATTRS`／`GROUP_NAMES`、`utils.ensure_new`
- Produces：
  - `binarize_splits(feats: dict[str, np.ndarray], codes: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]`：鍵為 train／val／test；每個 split 排除 `codes == -1`；median 由 val 的已知樣本以 `iscore.binarize` 算出；回傳 `(X: split → bool/uint8 [n, C], y: split → int [n], medians: [C])`
  - `check_medians(medians: np.ndarray, ref: np.ndarray) -> None`：形狀不同或 `not np.allclose(medians, ref, rtol=1e-5, atol=1e-6)` 時丟出 `ValueError`
  - `require_groups(y: np.ndarray, n_classes: int, minimum: int, what: str) -> None`：任一類別 0…n_classes−1 少於 `minimum` 張時丟出 `ValueError`。val／test 用 `minimum=1`：缺一組時 sklearn 不會報錯，而是回傳 AUROC nan、balanced accuracy 只平均出現的組（review #8）
  - `train_labels(y: np.ndarray, shuffle_seed: int | None) -> np.ndarray`：`None` 時原樣回傳，否則以該 seed 打亂（洩漏檢查）
  - `ones_shift(X: np.ndarray) -> float`：各 channel「1 的比例 − 0.5」的絕對值平均（spec §8.3）
  - `fit_probe(X: np.ndarray, y: np.ndarray, n_classes: int) -> tuple[LogisticRegressionCV, float, float]`：回傳（模型、選定 C 的 CV AUROC 平均、標準差）；以 `require_groups(minimum=5)` 檢查每組至少 5 張。CV 設定見 Global Constraints；`scoring` 兩類為 `'roc_auc'`、三類為 `'roc_auc_ovr'`
  - `scores(y: np.ndarray, proba: np.ndarray, names: Sequence[str]) -> dict[str, float]`：`balanced_accuracy`、`auroc`、`accuracy`、每個族群的 `recall_<name>`；三類時另有 `auroc_ovr_<name>`。預測類別 = `proba.argmax(1)`；兩類 AUROC 用 `proba[:, 1]`
  - `bootstrap_indices(y: np.ndarray, n_boot: int = 5000, seed: int = 42) -> np.ndarray`：形狀 `[n_boot, len(y)]`，每一列在每個族群內有放回地重抽，族群張數不變
  - `boot_metric(y: np.ndarray, proba: np.ndarray, idx: np.ndarray) -> dict[str, np.ndarray]`：`{'balanced_accuracy': [n_boot], 'auroc': [n_boot]}`
  - `ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]`：中間 `level` 的百分位區間；差距用 `DIFF_LEVEL`
  - CLI：`probe.py [--root_path <忽略>] --features <npz> --attributes <attr ...> --output_dir <dir> [--bda_medians <medians.npy>] [--shuffle_seed <int>]`。`--root_path` 只是為了相容 `deeplabv3plus.sh`（它一律會傳），程式不使用。`--bda_medians` 只能和包含 `ethnicity` 的 `--attributes` 一起用，否則丟出錯誤。`--shuffle_seed` 以該 seed 打亂 train 標籤（spec §9 的洩漏檢查，跑 5 個 seed）
  - 輸出（`output_dir`）：
    - `results.csv`，欄位 `checkpoint, attribute, layer, split, metric, value, ci_low, ci_high, C`（`checkpoint` 由 `run_label` 產生：洩漏檢查的列標為 `<名稱>_shuffled<seed>`，不會和正式結果混在一起）。val／test 每個 `scores` 指標一列，兩個主要指標附 CI；train 兩列 `cv_auroc_mean`、`cv_auroc_sd`（不附 CI）；train／val／test 各一列 `ones_shift`
    - `diffs.csv`，欄位 `checkpoint, attribute, layer, split, metric, diff, ci_low, ci_high, ci_level`：layer1–3 與 aspp 對 layer4，val／test，兩個主要指標；`ci_level` = 0.9875
    - `medians.npz`（鍵 `<attribute>_<layer>`）、`args.json`

- [ ] **Step 1：寫測試**

```python
def test_binarize_splits_uses_val_known_only():
    feats = {'train': np.array([[10.], [20.], [30.]]), 'val': np.array([[1.], [2.], [3.], [100.]]),
             'test': np.array([[2.5], [1.5]])}
    codes = {'train': np.array([0, -1, 1]), 'val': np.array([0, 1, 0, -1]), 'test': np.array([1, 0])}
    X, y, med = binarize_splits(feats, codes)
    assert med.tolist() == [2.0]                          # 100 是 Unknown，不算 median
    assert X['train'].ravel().tolist() == [1, 1] and y['train'].tolist() == [0, 1]
    assert X['val'].ravel().tolist() == [0, 0, 1] and X['test'].ravel().tolist() == [1, 0]

def test_check_medians_tolerance():
    med = np.array([0.5, 2.0], np.float32)
    check_medians(med, med * (1 + 1e-6))                  # 最後幾位的差異：通過
    for ref in (med + 1e-3, med[:1]):                     # 差太多、channel 數不同：停止
        try:
            check_medians(med, ref)
        except ValueError:
            continue
        raise AssertionError('expected ValueError')

def test_fit_probe_separable_channel():
    rng = np.random.default_rng(0)
    y = np.array([0] * 80 + [1] * 20)
    X = np.column_stack([y, rng.integers(0, 2, (100, 3))]).astype(np.uint8)
    model, cv_mean, _ = fit_probe(X, y, 2)
    s = scores(y, model.predict_proba(X), ('a', 'b'))
    assert s['auroc'] == 1.0 and s['balanced_accuracy'] == 1.0 and cv_mean > 0.99

def test_fit_probe_rejects_small_group():
    for y in (np.array([0] * 20 + [1] * 4), np.zeros(24, int)):   # 4 張、0 張
        try:
            fit_probe(np.zeros((len(y), 2), np.uint8), y, 2)
        except ValueError:
            continue
        raise AssertionError('expected ValueError')

def test_scores_multiclass_chance():
    y = np.array([0, 0, 1, 1, 2, 2])
    s = scores(y, np.full((6, 3), 1 / 3), ('a', 'b', 'c'))
    assert s['auroc'] == 0.5 and abs(s['balanced_accuracy'] - 1 / 3) < 1e-12
    assert {'accuracy', 'recall_a', 'recall_c', 'auroc_ovr_a', 'auroc_ovr_c'} <= set(s)

def test_bootstrap_keeps_group_sizes():
    y = np.array([0] * 30 + [1] * 5)
    idx = bootstrap_indices(y, n_boot=50, seed=42)
    assert idx.shape == (50, 35) and ((y[idx] == 1).sum(1) == 5).all()
    assert (idx == bootstrap_indices(y, n_boot=50, seed=42)).all()

def test_paired_diff_of_identical_layer_is_zero():
    y = np.array([0] * 30 + [1] * 5)
    p = np.random.default_rng(1).random(35)
    proba = np.column_stack([1 - p, p])
    idx = bootstrap_indices(y, n_boot=50)
    a, b = boot_metric(y, proba, idx), boot_metric(y, proba.copy(), idx)
    assert ci(a['auroc'] - b['auroc']) == (0.0, 0.0)
```

- [ ] **Step 2：執行測試，確認失敗**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe.py`
Expected：`ImportError`

- [ ] **Step 3：實作 `probe.py`**

`main` 的流程：`ensure_new(<output_dir>/args.json)` → 讀 npz 與 `meta`（checkpoint 名稱取檔名去掉 `.pth`）→ 對每個屬性：各 split 的代碼取 `attrs[:, ATTRS.index(attr)]`；每個 split 先產生一次 `bootstrap_indices`（五層共用）；對每個層：`binarize_splits` →（`ethnicity`、`layer4`、有 `--bda_medians` 時）`check_medians`，並 log 最大差距與用兩組 median 二值化 val 時不同的位元數 → `fit_probe` → val／test 的 `scores` 與 `boot_metric` → 收集列；五層做完後算 `diffs`。全部算完才寫檔，所以檢查失敗時不會留下半套結果。

- [ ] **Step 4：執行測試，確認通過**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe.py`
Expected：`OK`

- [ ] **Step 5：小資料試跑**

```bash
cd DeepLabv3+ && ../.venv/Scripts/python.exe probe.py --features ../outputs/deeplabv3plus_smoke/probe/features.npz --attributes gender --output_dir ../outputs/deeplabv3plus_smoke/probe/run
```

Expected：`results.csv` 有 5 層 × (train 2 列 + `ones_shift` 3 列 + val／test 各 `scores` 的全部指標)；`diffs.csv` 有 4 層 × 2 split × 2 指標 = 16 列。16 張的 train 只有 gender（6／10）、age（6／10）、maritalstatus（9／7）每組都有至少 5 張；race（1／1／14）與 ethnicity（15／1）會因 Review Focus 2 的 `ValueError` 停止，所以 gender 不行時改用 `age` 或 `maritalstatus`。ethnicity、Unknown 排除與 median 檢查的路徑，要到 Task 3 Step 3 才第一次在真實資料上執行；三類屬性（race、language）要到 Step 4（失敗時都不會寫出任何結果）。

- [ ] **Step 6：Commit**

```bash
git add DeepLabv3+/probe.py DeepLabv3+/tests/test_probe.py
git commit -m "DeepLabV3+: attribute probe on binarized per-layer GAP with bootstrap CIs"
```

---

### Task 3：正式執行與結果文件

沒有新程式，只有依序執行與檢查。全部在雙卡機器上，經過 `scripts/deeplabv3plus.sh`，從 repo 根目錄執行。

- [ ] **Step 1：確認工作目錄乾淨**

Run：`git status --porcelain --untracked-files=no`
Expected：沒有輸出。

- [ ] **Step 2：抽特徵（6 個 checkpoint，spec §5.1）**

```bash
for c in best_dice best_es_ethnicity best_es_race best_es_gender best_es_language best_es_age; do
  bash scripts/deeplabv3plus.sh <DATA> probe_features probe_features_$c --checkpoint ../outputs/deeplabv3plus/train_seed42/$c.pth --output ../outputs/deeplabv3plus/probe/features_$c.npz
done
```

Expected：6 個 npz；`runs.txt` 每次 exit 0。

- [ ] **Step 3：洩漏檢查（spec §9）**

```bash
for s in 42 43 44 45 46; do
  bash scripts/deeplabv3plus.sh <DATA> probe probe_shuffled_$s --features ../outputs/deeplabv3plus/probe/features_best_dice.npz --attributes ethnicity --bda_medians ../outputs/deeplabv3plus/bda_dice/medians.npy --shuffle_seed $s --output_dir ../outputs/deeplabv3plus/probe/shuffled_best_dice_seed$s
done
```

Expected：median 檢查通過（加上 `--bda_medians`，讓它在 Step 4 之前就先跑過）；每一層 5 次的 val AUROC 平均都在 [0.42, 0.58]，train `cv_auroc_mean` 也接近 0.5（spec §9；五層合計誤判約 1%）。不符合時先停下來找原因，不要進行 Step 4。不看單次的 CI：單次打亂時五層合計約有 25–50% 的機率誤判。

- [ ] **Step 4：分類器**

```bash
bash scripts/deeplabv3plus.sh <DATA> probe probe_best_dice --features ../outputs/deeplabv3plus/probe/features_best_dice.npz --attributes race gender ethnicity language maritalstatus age --bda_medians ../outputs/deeplabv3plus/bda_dice/medians.npy --output_dir ../outputs/deeplabv3plus/probe/best_dice
bash scripts/deeplabv3plus.sh <DATA> probe probe_best_es_ethnicity --features ../outputs/deeplabv3plus/probe/features_best_es_ethnicity.npz --attributes ethnicity --bda_medians ../outputs/deeplabv3plus/bda_es_ethnicity/medians.npy --output_dir ../outputs/deeplabv3plus/probe/best_es_ethnicity
for a in race gender language age; do
  bash scripts/deeplabv3plus.sh <DATA> probe probe_best_es_$a --features ../outputs/deeplabv3plus/probe/features_best_es_$a.npz --attributes $a --output_dir ../outputs/deeplabv3plus/probe/best_es_$a
done
```

Expected：兩次 median 檢查通過（log 有最大差距與不同的位元數）；6 個資料夾都有 `results.csv`、`diffs.csv`。

- [ ] **Step 5：整理結果文件**

新增 `DeepLabv3+/docs/results_probe.md`（繁體中文，格式比照 `results_ethnicity.md`，表格數字由程式從 CSV 產生，不手抄），至少包含：
- 執行資訊：commit、checkpoint、兩次 median 檢查的最大差距與不同的位元數、洩漏檢查結果。
- 每個（屬性, checkpoint）一張表：五層 × val balanced accuracy／AUROC（含 CI）、test 兩個指標（含 CI）、train CV AUROC、選定的 C。
- 差距表：各層減 layer4 的 val AUROC 差距與 CI，以及依 spec §8.4 的判讀（有沒有層的 98.75% CI 下界 > 0，選哪一層或維持 layer4）。
- 各層的 train CV − val AUROC 差距與 train／test 的 `ones_shift`，以及候選層的差異是否可能來自轉移（spec §8.4「轉移的干擾」）；val 小族群（Hispanic 36、Spanish 14）的 CI 寬度說明。
- 洩漏檢查：5 個 seed 的每層 val AUROC 與平均。

同時在 `outputs/README.md` 列出 `outputs/deeplabv3plus/probe/` 的內容，並標明 `outputs/deeplabv3plus_smoke/probe/` 是試跑。

```bash
git add DeepLabv3+/docs/results_probe.md outputs/README.md
git commit -m "DeepLabV3+: attribute probe results"
```
