# DeepLabV3+ 敏感屬性分類器：三種輸入的比較（實作計畫）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal：** 讓 `probe.py` 能用三種輸入（`binarized`、`gap`、`raw`）訓練同一個分類器，並新增 `probe_raw.py`，把原始特徵轉成數學上等價的 7,000 維表示；之後在雙卡機器上執行，結果傳回本機評估。

**Architecture：** `probe_raw.py`（GPU）分批重跑推論，算出標準化後原始特徵的內積矩陣，再以特徵分解轉成等價表示，存成和 `probe_features.py` 同樣鍵格式的 npz（`meta.kind = 'raw'`）。`probe.py`（CPU）加上 `--input`：`binarized` 照舊，`gap` 改成以 train 標準化，`raw` 直接使用；三者共用 C 選擇、bootstrap、寫檔，並多存預測機率供版本間比較。評估與結果文件在結果傳回後另寫計畫。

**Tech Stack：** Python 3.12、torch 2.14.1+cu126、NumPy 2.4.6、scikit-learn 1.9.1（`LogisticRegressionCV`、`LogisticRegression`），全部已在 `requirements-lock.txt`。

**Spec：** `DeepLabv3+/docs/spec_probe_inputs.md`（以下稱 spec，章節以 §N 表示）；沿用的設定見 `DeepLabv3+/docs/spec_probe.md`（以下稱 spec_probe）。

## Global Constraints

- Python 一律用 repo 的 `.venv/Scripts/python.exe`；不新增任何套件。程式以 `FairSeg/DeepLabv3+` 為 cwd 執行。
- 測試檔寫法同 `tests/test_probe.py`：開頭 `sys.path.insert(0, <DeepLabv3+>)`，`test_*` 函式用 `assert`，檔尾依序執行全部 `test_*` 並印出 `OK`。
- Test 不參與任何選擇：標準化的平均與標準差、`raw` 的轉換基底、C 都只用 train；median 照舊只用 val（排除 Unknown）。
- `gap`：每個 channel 用 train 全部影像（含該屬性 Unknown）的平均與標準差（母體，ddof = 0）標準化；train 上最大值 = 最小值的 channel 捨去。
- `raw`：每個 channel 一組平均與標準差，所有 train 影像、所有位置共用，z = (x − μ_c)／(σ_c · √P)，P = H × W；train 上為常數的 channel 捨去。轉換後的 Z 不再做任何處理。
- 分類器：同 spec_probe §7（L2、`class_weight='balanced'`、5-fold `StratifiedKFold(shuffle=True, random_state=42)`、選 CV AUROC 最高的 C、`max_iter=5000`），只有 C 網格改成 `np.logspace(-6, -1, 6)`，三種輸入共用。
- 每個版本內的 bootstrap 照舊：5,000 次、族群內重抽、seed 42；層間差距 98.75% CI。
- 推論設定同 `probe_features.py`：`eval()`、`TestGenerator`、batch size 1、`cudnn.deterministic = True`、`cudnn.benchmark = False`、兩個 `allow_tf32 = False`。
- 內積矩陣 K 以 float64 累加；顯存不超過 12 GB；特徵值門檻為最大特徵值的 1e-10 倍。
- 輸出不覆蓋（`utils.ensure_new`）；正式執行前 commit，每次執行都經過 `scripts/deeplabv3plus.sh`。正式輸出放在 `outputs/deeplabv3plus/probe_inputs/`，試跑放在 `outputs/deeplabv3plus_smoke/probe_inputs/`。
- 平行執行多個分類器時設 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`（spec §3）。
- 每次 commit 前用 code-reviewer agent review staged diff。文件用繁體中文；commit message 用英文。

## Review Focus

spec 沒有逐條寫出、但最容易靜默產生錯誤結果的五種情況，各自的測試已加到負責的 task：

1. **特徵檔和 `--input` 不符**（`gap` 的特徵檔當成 `raw` 讀，或反過來）：程式會照跑、不報錯，但等價關係不成立。應立即停止。→ Task 1 `test_check_kind`
2. **`--gap_features` 來自別的 checkpoint 或別的清單**（例如 ① 的特徵配 ② 的 checkpoint）：GAP 檢查的參考值就是錯的。應立即停止。→ Task 2 `test_check_gap_source_rejects_other_checkpoint`
3. **分批重跑時影像順序或推論結果不同**：K 會混入不一致的特徵。每批的空間平均要和 12/1 的 GAP 相同，否則停止。→ Task 2 `test_check_block_gap_rejects_mismatch`
4. **train 上為常數、val／test 上不是常數的 channel**（ReLU 後在 train 全為 0）：除以 0 會產生 inf／NaN。應捨去，結果全為有限值。→ Task 1 `test_standardize_splits_train_stats_and_constant`、Task 2 `test_channel_stats_matches_maps`
5. **排除 Unknown 後只用部分 train 訓練**：基底是用全部 train 算的，等價關係仍要成立。→ Task 2 `test_projection_matches_direct_logreg`（在 train 子集上訓練）

---

## 檔案結構

| 檔案 | 責任 |
|---|---|
| `DeepLabv3+/probe.py`（修改） | `--input`、`gap` 標準化、特徵檔種類檢查、新 C 網格、收斂紀錄、`proba.npz`、依層讀取特徵 |
| `DeepLabv3+/probe_raw.py`（新增） | 通道統計、分批推論與標準化、K 的累加、特徵分解轉換、GAP 檢查、存 npz |
| `DeepLabv3+/tests/test_probe.py`（修改）、`DeepLabv3+/tests/test_probe_raw.py`（新增） | 各 task 的測試 |
| `scripts/deeplabv3plus.sh`、`scripts/README.md`（修改） | stage 加入 `probe_raw`，說明 `--input` |
| `DeepLabv3+/docs/spec_probe_inputs.md`、`plan_probe_inputs.md` | 規格與本計畫（Task 1 一起 commit） |

輸出（不進 git）：`outputs/deeplabv3plus/probe_inputs/raw_best_dice.npz`、`outputs/deeplabv3plus/probe_inputs/<input>_<checkpoint>[_<屬性>]/`。

---

### Task 1：`probe.py` 支援三種輸入

**Files：**
- Modify：`DeepLabv3+/probe.py`
- Modify：`DeepLabv3+/tests/test_probe.py`（新增測試；`test_fit_probe_separable_channel` 改成 `model, cv_mean, *_ = fit_probe(...)`）
- Modify：`scripts/README.md`（`probe.py` 的 `--input` 與新輸出）

**Interfaces：**
- Consumes：既有的 `binarize_splits`、`check_medians`、`require_groups`、`bootstrap_indices`、`scores`、`boot_metric`、`ci`、`write_csv`；`probe_features.LAYERS`、`SPLITS`
- Produces：
  - `CS = np.logspace(-6, -1, 6)`、`MAX_ITER = 5000`、`INPUTS = ('binarized', 'gap', 'raw')`
  - `check_kind(input_kind: str, meta: dict) -> None`：特徵檔種類 `meta.get('kind', 'gap')`（12/1 的特徵檔沒有 `kind`，視為 `gap`）；`raw` 需要 `'raw'`，`binarized`／`gap` 需要 `'gap'`；不符時 `ValueError`
  - `standardize_splits(feats: dict[str, ndarray], codes: dict[str, ndarray]) -> tuple[dict, dict, int]`：回傳（各 split 排除 Unknown 後的 float64 特徵、標籤、捨去的 channel 數）
  - `known_splits(feats, codes) -> tuple[dict, dict]`：只排除 Unknown，數值不變（`raw` 用）
  - `fit_probe(X, y, n_classes) -> (model, cv_mean: float, cv_sd: float, unconverged: ndarray[len(CS)], n_warnings: int)`：`unconverged[j]` = C 為 `CS[j]` 時 `n_iter_ >= MAX_ITER` 的 fold 數（`model.n_iter_` 形狀為 (folds, 1, len(CS))）；`n_warnings` = fit（含 refit）期間的 `ConvergenceWarning` 數；擬合前先減去 X 的類別平衡平均，擬合後把截距調回（`intercept_ -= coef_ @ center`），避免小 C 時 lbfgs 停在截距 ≈ 0
  - CLI：`probe.py --features <npz> --input {binarized,gap,raw}（預設 binarized） --attributes ... --output_dir <dir> [--bda_medians <npy>] [--shuffle_seed <int>]`
  - 輸出：`results.csv`、`diffs.csv`（欄位同 12/1）；`binarized` 另有 `medians.npz`；`proba.npz`，鍵為 `<attr>_<split>_y`、`<attr>_<split>_names`、`<attr>_<layer>_<split>`（split ∈ val／test，機率 float64 [n, 類別數]）；`args.json` 多記 `Cs`、`max_iter`
  - `results.csv` 在 train split 多三個 metric：`cv_unconverged_folds`（選定 C 的值）、`convergence_warnings`、`other_convergence_warnings`（= `n_warnings − unconverged.sum()`，大於 0 表示選定 C 的 refit 可能沒收斂）；`ones_shift` 只在 `binarized` 寫

- [ ] **Step 1：寫測試**

```python
def test_cs_grid():
    assert np.allclose(CS, [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])

def test_check_kind():
    check_kind('binarized', {}); check_kind('gap', {'kind': 'gap'}); check_kind('raw', {'kind': 'raw'})
    for inp, meta in (('raw', {}), ('raw', {'kind': 'gap'}), ('gap', {'kind': 'raw'}), ('binarized', {'kind': 'raw'})):
        try:
            check_kind(inp, meta)
        except ValueError:
            continue
        raise AssertionError(f'expected ValueError for {inp} {meta}')

def test_standardize_splits_train_stats_and_constant():
    feats = {'train': np.array([[1., 5.], [3., 5.], [5., 5.]]), 'val': np.array([[3., 5.], [7., 9.]]),
             'test': np.array([[1., 0.]])}
    codes = {'train': np.array([0, -1, 1]), 'val': np.array([1, 0]), 'test': np.array([0])}
    X, y, dropped = standardize_splits(feats, codes)
    sd = np.sqrt(8 / 3)                                    # all 3 train rows, Unknown included, ddof 0
    assert dropped == 1 and X['val'].shape == (2, 1)      # channel 1 is constant on train
    assert np.allclose(X['train'].ravel(), [-2 / sd, 2 / sd]) and y['train'].tolist() == [0, 1]
    assert np.allclose(X['val'].ravel(), [0, 4 / sd]) and np.isfinite(X['test']).all()

def test_known_splits_passthrough():
    feats = {s: np.arange(6.).reshape(3, 2) for s in ('train', 'val', 'test')}
    codes = {s: np.array([1, -1, 0]) for s in feats}
    X, y = known_splits(feats, codes)
    assert X['val'].tolist() == [[0., 1.], [4., 5.]] and y['val'].tolist() == [1, 0]

def test_fit_probe_reports_unconverged():
    import probe
    rng = np.random.default_rng(0)
    y = np.array([0] * 30 + [1] * 30)
    X = rng.normal(size=(60, 5)) + y[:, None]
    old, probe.MAX_ITER = probe.MAX_ITER, 1
    try:
        _, _, _, unconverged, n_warnings = probe.fit_probe(X, y, 2)
    finally:
        probe.MAX_ITER = old
    assert unconverged.shape == (6,) and unconverged.sum() > 0 and n_warnings > 0
```

- [ ] **Step 2：執行測試，確認失敗**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe.py`
Expected：`ImportError`（`check_kind` 等尚未定義）

- [ ] **Step 3：實作**

- `fit_probe` 用 `warnings.catch_warnings(record=True)` 加 `simplefilter('always', ConvergenceWarning)` 計數；`max_iter=MAX_ITER`（在呼叫時讀取模組常數，測試才能改）。
- `main`：`check_kind(args.input, meta)` 在任何計算之前；`--bda_medians` 只允許 `binarized`（否則 `parser.error`）；依 `args.input` 呼叫 `binarize_splits`／`standardize_splits`／`known_splits`；特徵改成在 `with np.load(...) as f:` 內依層讀取 `f[f'{s}_{layer}']`，不一次載入整個檔案（`raw` 的檔案約 2.8 GB，平行執行時記憶體會不夠）。
- log 每層多印選定 C 的未收斂 fold 數、全部 C 的 `unconverged`、`n_warnings`；`gap` 另印捨去的 channel 數。

- [ ] **Step 4：執行測試，確認通過**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe.py`
Expected：`OK`（含 12/1 的舊測試）

- [ ] **Step 5：更新 `scripts/README.md`**：`probe.py` 段落加上 `--input` 三種值、`proba.npz`、新的 train metric，以及「12/1 的 `probe/` 用的是舊網格 10⁻⁴～10²」。

- [ ] **Step 6：code review 後 commit**（連同 spec 與本計畫）

```bash
git add DeepLabv3+/probe.py DeepLabv3+/tests/test_probe.py scripts/README.md DeepLabv3+/docs/spec_probe_inputs.md DeepLabv3+/docs/plan_probe_inputs.md
git commit -m "DeepLabV3+: probe.py takes binarized, continuous GAP or projected raw features"
```

---

### Task 2：`probe_raw.py`

**Files：**
- Create：`DeepLabv3+/probe_raw.py`
- Create：`DeepLabv3+/tests/test_probe_raw.py`
- Modify：`scripts/deeplabv3plus.sh`（stage 清單與 usage 加入 `probe_raw`）、`scripts/README.md`

**Interfaces：**
- Consumes：`probe_features.LAYERS`、`SPLITS`、`save_npz`（測試另用 `extract_gap`、`sklearn.linear_model.LogisticRegression`）；`networks.deeplabv3plus.DeepLabV3Plus`；`datasets.dataset_fairseg` 的 `FairSegDataset`、`TestGenerator`；`utils.ensure_new`、`file_sha256`
- Produces：
  - `BLOCK_DIMS = 150_000`（每批最多的維度數，CLI 可改）、`CHUNK = 8192`、`EIG_RTOL = 1e-10`
  - `layer_maps(model, x, layers=LAYERS) -> dict[str, Tensor[B, C, H, W]]`：和 `extract_gap` 掛在同樣的模組（`backbone.layer1..4`、`aspp`），執行 `z, _ = model.encode(x); model.aspp(z)`，回傳完整的特徵圖
  - `channel_stats(model, loader) -> dict[str, dict]`：每層 `{'mean': float64[C], 'std': float64[C], 'keep': bool[C], 'positions': int}`，平均與標準差（ddof 0）跨所有影像與所有位置，`keep` 為最大值 > 最小值
  - `standardize_block(maps: Tensor[B, Cb, H, W], mean: Tensor[Cb], std: Tensor[Cb]) -> Tensor[B, Cb·H·W]`（float32，(x − μ_c)／(σ_c · √(H·W))，依 channel 優先攤平）
  - `channel_blocks(channels: list[int], positions: int, max_dims: int) -> list[list[int]]`：依序切成連續的組，每組維度 ≤ `max_dims`，至少一個 channel
  - `gram_update(K: Tensor[N, n_t] float64, Z: Tensor[N, D] float32, n_train: int, chunk: int = CHUNK) -> None`：就地 K += Z Z[:n_train]ᵀ，每 `chunk` 個維度轉 float64 再乘
  - `project(K: ndarray[N, n_t] float64, n_train: int, rtol: float = EIG_RTOL) -> tuple[ndarray[N, r], ndarray[r]]`：見 Step 3
  - `check_gap_source(meta: dict, checkpoint_sha: str, list_dir: str) -> None`、`check_block_gap(gap: ndarray, ref: ndarray, what: str) -> None`：不符時 `ValueError`（後者用 `np.allclose(rtol=1e-5, atol=1e-6)`，訊息含最大差距）
  - CLI：`probe_raw.py --root_path <DATA> [--list_dir lists/FairSeg_split] --checkpoint <ckpt> --gap_features <probe_features.py 的 npz> --output <npz> [--block_dims 150000] [--num_workers 4]`
  - npz 鍵同 `probe_features.py`：`<split>_<layer>`（float64 [n, r]）、`<split>_names`、`<split>_attrs`、`meta`（JSON：`kind: 'raw'`、checkpoint、sha256、epoch、list_dir、gap_features、block_dims、eig_rtol，以及每層的 `channels`、`positions`、`dropped_channels`、`r`、`eig_ratio`＝保留的最小特徵值／最大特徵值）

- [ ] **Step 1：寫測試**

```python
def test_layer_maps_matches_extract_gap():             # same modules as the 12/1 GAP features
    torch.manual_seed(0)
    model = DeepLabV3Plus(pretrained=False).eval()
    x = torch.rand(1, 3, 224, 224)
    gap = extract_gap(model, [{'image': x, 'attrs': torch.zeros(1, 6, dtype=torch.long), 'name': ['n']}])
    with torch.no_grad():
        maps = layer_maps(model, x)
    for l in LAYERS:
        assert np.allclose(maps[l].mean(dim=(2, 3)).numpy(), gap[l], atol=1e-6)

def test_channel_stats_matches_maps():
    torch.manual_seed(0)
    model = DeepLabV3Plus(pretrained=False).eval()
    batches = [{'image': torch.rand(1, 3, 224, 224)} for _ in range(3)]
    stats = channel_stats(model, batches)
    with torch.no_grad():
        maps = torch.cat([layer_maps(model, b['image'])['layer2'] for b in batches]).double()
    assert np.allclose(stats['layer2']['mean'], maps.mean(dim=(0, 2, 3)).numpy())
    assert np.allclose(stats['layer2']['std'], maps.std(dim=(0, 2, 3), correction=0).numpy())
    assert stats['layer2']['positions'] == 28 * 28
    const = (maps.amax(dim=(0, 2, 3)) == maps.amin(dim=(0, 2, 3))).numpy()
    assert (stats['layer2']['keep'] == ~const).all()

def test_standardize_block():
    x = torch.arange(24.).reshape(2, 3, 2, 2)
    z = standardize_block(x, torch.tensor([1., 2., 3.]), torch.tensor([2., 4., 8.]))
    assert z.shape == (2, 12) and torch.allclose(z[1, 4:8], (x[1, 1].ravel() - 2) / (4 * 2))

def test_channel_blocks():
    assert channel_blocks(list(range(10)), 4, 12) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    assert channel_blocks([2, 5], 100, 12) == [[2], [5]]       # a channel larger than max_dims still gets a block

def test_gram_update_chunks():
    Z = torch.randn(10, 37)
    K = torch.zeros(10, 6, dtype=torch.float64)
    gram_update(K, Z, 6, chunk=8)
    assert torch.allclose(K, Z.double() @ Z[:6].double().T)

def test_project_inner_products():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 200)); X -= X[:20].mean(0)      # centered on train: one eigenvalue is ~0
    K = X @ X[:20].T
    Zp, eig = project(K, 20)
    assert Zp.shape == (30, 19) and np.allclose(Zp @ Zp[:20].T, K, atol=1e-8)

def test_projection_matches_direct_logreg():
    rng = np.random.default_rng(1)
    for k in (2, 3):
        X = rng.normal(size=(60, 300)); X -= X[:40].mean(0)
        y = np.arange(60) % k
        Zp, _ = project(X @ X[:40].T, 40)
        sub = np.r_[0:35]                                     # train subset, as when Unknown is excluded
        fit = lambda A: LogisticRegression(C=0.05, class_weight='balanced', tol=1e-12, max_iter=100000).fit(A[sub], y[sub])
        assert np.allclose(fit(X).predict_proba(X[40:]), fit(Zp).predict_proba(Zp[40:]), atol=1e-5)

def test_check_gap_source_rejects_other_checkpoint():
    meta = {'sha256': 'a', 'list_dir': 'lists/FairSeg_split'}
    check_gap_source(meta, 'a', 'lists/FairSeg_split')
    for sha, lst in (('b', 'lists/FairSeg_split'), ('a', '../outputs/lists_tiny_dlv3')):
        try:
            check_gap_source(meta, sha, lst)
        except ValueError:
            continue
        raise AssertionError('expected ValueError')

def test_check_block_gap_rejects_mismatch():
    ref = np.ones((4, 3), np.float32)
    check_block_gap(ref * (1 + 1e-7), ref, 'x')
    try:
        check_block_gap(ref[::-1] + np.arange(4)[:, None] * 1e-3, ref, 'x')
    except ValueError:
        return
    raise AssertionError('expected ValueError')
```

- [ ] **Step 2：執行測試，確認失敗**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe_raw.py`
Expected：`ImportError`

- [ ] **Step 3：實作 `probe_raw.py`**

開頭的 deterministic／TF32 設定同 `probe_features.py`。`project` 的計算（spec §6.1）：

```python
lam, U = np.linalg.eigh(K[:n_train])
keep = lam > rtol * lam.max()
Zp = K @ (U[:, keep] / np.sqrt(lam[keep]))     # train rows equal U Λ^{1/2}; val / test rows K_ot U Λ^{-1/2}
```

`main` 的順序：
1. `ensure_new(output)`；讀 `--gap_features` 的 `meta`，`check_gap_source(meta, file_sha256(checkpoint), list_dir)`。
2. 三個 split 各建一個 batch 1、`shuffle=False` 的 loader；檔名順序必須和 `--gap_features` 的 `<split>_names` 相同，否則停止。
3. `channel_stats` 只跑 train；每層的 `mean` 必須和 `--gap_features` 的 `train_<layer>` 平均相同（`check_block_gap`）。
4. 每層：在 GPU 上建 K（N × n_t，float64，train 排在最前面）；對 `channel_blocks(保留的 channel, P, block_dims)` 的每一組，依 train、val、test 順序跑完全部影像，把 `standardize_block` 的結果寫進預先配置的 GPU 緩衝區，並對該組原始（未標準化）特徵的空間平均做 `check_block_gap`（對 `<split>_<layer>` 的對應 channel）；整組跑完後 `gram_update`。
5. 每層 `project` 後依 split 切開存進 arrays；log 每層的 d、捨去的 channel 數、r、`eig_ratio` 與所花時間。
6. `save_npz(output, arrays)`。

- [ ] **Step 4：執行測試，確認通過**

Run：`cd DeepLabv3+ && ../.venv/Scripts/python.exe tests/test_probe_raw.py`
Expected：`OK`

- [ ] **Step 5：`scripts/deeplabv3plus.sh` 的 stage 清單與 usage 加入 `probe_raw`；`scripts/README.md` 補 `probe_raw.py` 的用途、參數、輸出與預估時間（① 約 1.3 小時）。**

- [ ] **Step 6：code review 後 commit**

```bash
git add DeepLabv3+/probe_raw.py DeepLabv3+/tests/test_probe_raw.py scripts/deeplabv3plus.sh scripts/README.md
git commit -m "DeepLabV3+: probe_raw.py projects standardized raw layer features to an equivalent train-span basis"
```

---

### Task 3：小資料試跑（雙卡機器）

試跑直接呼叫 Python（同 12/1），不經過 `deeplabv3plus.sh`，不寫進 `runs.txt`。用 12/1 試跑留下的 checkpoint 與特徵檔。

- [ ] **Step 1：`raw` 轉換**

```bash
cd DeepLabv3+ && ../.venv/Scripts/python.exe probe_raw.py --root_path <DATA> --list_dir ../outputs/lists_tiny_dlv3 --checkpoint ../outputs/deeplabv3plus_smoke/train/best_dice.pth --gap_features ../outputs/deeplabv3plus_smoke/probe/features.npz --output ../outputs/deeplabv3plus_smoke/probe_inputs/raw.npz --block_dims 20000
```

Expected：log 有每層的批數（`--block_dims 20000` 讓每層都分成多批）、GAP 與統計量檢查通過；`train_layer4` 形狀為 (16, r)，r ≤ 16。同一指令再跑一次時立即因 `FileExistsError` 停止。

- [ ] **Step 2：三種輸入的分類器**

```bash
cd DeepLabv3+
S=../outputs/deeplabv3plus_smoke
../.venv/Scripts/python.exe probe.py --input binarized --features $S/probe/features.npz --attributes gender --output_dir $S/probe_inputs/binarized
../.venv/Scripts/python.exe probe.py --input gap --features $S/probe/features.npz --attributes gender --output_dir $S/probe_inputs/gap
../.venv/Scripts/python.exe probe.py --input raw --features $S/probe_inputs/raw.npz --attributes gender --output_dir $S/probe_inputs/raw
../.venv/Scripts/python.exe probe.py --input raw --features $S/probe/features.npz --attributes gender --output_dir $S/probe_inputs/raw_wrong
```

Expected：前三個各有 `results.csv`、`diffs.csv`、`proba.npz`、`args.json`；第四個因特徵檔種類不符而停止，且沒有建立 `raw_wrong/`。分數不能用於任何比較。

---

### Task 4：正式執行（雙卡機器）

全部從 repo 根目錄、經過 `scripts/deeplabv3plus.sh` 執行。`O=../outputs/deeplabv3plus/probe_inputs`、`P=../outputs/deeplabv3plus/probe`、`C=../outputs/deeplabv3plus/train_seed42`（路徑相對於 `DeepLabv3+/`）。

- [ ] **Step 1：確認工作目錄乾淨**

Run：`git status --porcelain --untracked-files=no`
Expected：沒有輸出。

- [ ] **Step 2：`raw` 轉換（GPU，約 1.3 小時）**

```bash
bash scripts/deeplabv3plus.sh <DATA> probe_raw probe_raw_best_dice --checkpoint $C/best_dice.pth --gap_features $P/features_best_dice.npz --output $O/raw_best_dice.npz
```

Expected：exit 0；log 每層的 r 接近 7,000、`eig_ratio`、捨去的 channel 數。

- [ ] **Step 3：`binarized`、`gap` 的分類器（CPU，可和 Step 2 同時執行）**

依序執行約 2 小時（單執行緒；① 約 30 分鐘 × 2，② 各約 4–10 分鐘 × 2）。要更快可以把兩種輸入分到兩個終端。`runs.txt` 的指令欄不記錄環境變數（同 12/1）。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for IN in binarized gap; do
  MED=$([ $IN = binarized ] && echo "--bda_medians ../outputs/deeplabv3plus/bda_dice/medians.npy")
  bash scripts/deeplabv3plus.sh <DATA> probe probe_${IN}_best_dice --input $IN --features $P/features_best_dice.npz --attributes race gender ethnicity language maritalstatus age $MED --output_dir $O/${IN}_best_dice
  MED=$([ $IN = binarized ] && echo "--bda_medians ../outputs/deeplabv3plus/bda_es_ethnicity/medians.npy")
  bash scripts/deeplabv3plus.sh <DATA> probe probe_${IN}_best_es_ethnicity --input $IN --features $P/features_best_es_ethnicity.npz --attributes ethnicity $MED --output_dir $O/${IN}_best_es_ethnicity
  for A in race gender language age; do
    bash scripts/deeplabv3plus.sh <DATA> probe probe_${IN}_best_es_$A --input $IN --features $P/features_best_es_$A.npz --attributes $A --output_dir $O/${IN}_best_es_$A
  done
done
```

Expected：12 個資料夾，各有 `results.csv`、`diffs.csv`、`proba.npz`；`binarized` 的兩次 median 檢查通過。

- [ ] **Step 4：`gap` 的打亂標籤（CPU）**

```bash
for S in 42 43 44 45 46; do
  bash scripts/deeplabv3plus.sh <DATA> probe probe_gap_shuffled_$S --input gap --features $P/features_best_dice.npz --attributes ethnicity --shuffle_seed $S --output_dir $O/gap_shuffled_best_dice_seed$S
done
```

- [ ] **Step 5：`raw` 的分類器與打亂標籤（Step 2 完成後，CPU）**

每個屬性一個程序，同時在背景執行（`&`），全部結束後（`wait`）再跑打亂標籤。每個程序依層讀取，記憶體粗估 1–2 GB；機器記憶體不夠時拿掉 `&`，改成依序執行（時間會長很多，見 spec §9）。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for A in race gender ethnicity language maritalstatus age; do
  bash scripts/deeplabv3plus.sh <DATA> probe probe_raw_best_dice_$A --input raw --features $O/raw_best_dice.npz --attributes $A --output_dir $O/raw_best_dice_$A &
done; wait
for S in 42 43 44 45 46; do
  bash scripts/deeplabv3plus.sh <DATA> probe probe_raw_shuffled_$S --input raw --features $O/raw_best_dice.npz --attributes ethnicity --shuffle_seed $S --output_dir $O/raw_shuffled_best_dice_seed$S &
done; wait
```

Expected：每個資料夾都有三個輸出檔；log 中選定 C 的未收斂 fold 數為 0（不是 0 時照樣完成，評估時標出）。

- [ ] **Step 6：把結果傳回本機**

傳回 `outputs/deeplabv3plus/probe_inputs/`（`raw_best_dice.npz` 約 2.8 GB，評估不需要，可以不傳）、`outputs/deeplabv3plus/runs.txt`，以及這次新增的 `outputs/deeplabv3plus/probe_*.log`。洩漏檢查的判讀（spec §10）、版本間比較（spec §8.2–8.3）與 `results_probe_inputs.md` 在傳回後另寫計畫。
