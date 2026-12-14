import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from probe import (CS, DIFF_LEVEL, binarize_splits, boot_metric, bootstrap_indices, check_kind, check_medians, ci,
                   fit_probe, known_splits, ones_shift, require_groups, run_label, scores, standardize_splits,
                   train_labels)


def test_binarize_splits_uses_val_known_only():
    feats = {'train': np.array([[10.], [20.], [30.]]), 'val': np.array([[1.], [2.], [3.], [100.]]),
             'test': np.array([[2.5], [1.5]])}
    codes = {'train': np.array([0, -1, 1]), 'val': np.array([0, 1, 0, -1]), 'test': np.array([1, 0])}
    X, y, med = binarize_splits(feats, codes)
    assert med.tolist() == [2.0]                          # 100 is Unknown, not in the median
    assert X['train'].ravel().tolist() == [1, 1] and y['train'].tolist() == [0, 1]
    assert X['val'].ravel().tolist() == [0, 0, 1] and X['test'].ravel().tolist() == [1, 0]


def test_check_medians_tolerance():
    med = np.array([0.5, 2.0], np.float32)
    check_medians(med, med * (1 + 1e-6))                  # last-digit differences pass
    for ref in (med + 1e-3, med[:1]):                     # too far, or a different channel count: stop
        try:
            check_medians(med, ref)
        except ValueError:
            continue
        raise AssertionError('expected ValueError')


def test_fit_probe_separable_channel():
    rng = np.random.default_rng(0)
    y = np.array([0] * 80 + [1] * 20)
    X = np.column_stack([y, rng.integers(0, 2, (100, 3))]).astype(np.uint8)
    model, cv_mean, *_ = fit_probe(X, y, 2)
    s = scores(y, model.predict_proba(X), ('a', 'b'))
    assert s['auroc'] == 1.0 and s['balanced_accuracy'] == 1.0 and cv_mean > 0.99


def test_fit_probe_rejects_small_group():
    for y in (np.array([0] * 20 + [1] * 4), np.zeros(24, int)):   # 4 images, 0 images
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


def test_require_groups_rejects_empty_eval_group():
    require_groups(np.array([0, 1, 1]), 2, 1, 'val')     # every group present: passes
    try:
        require_groups(np.array([1, 1, 1]), 2, 1, 'val')  # sklearn would give AUROC nan, balanced accuracy 1.0
    except ValueError:
        return
    raise AssertionError('expected ValueError')


def test_train_labels_shuffle_seed():
    y = np.arange(20) % 2
    assert train_labels(y, None) is y
    a = train_labels(y, 42)
    assert sorted(a) == sorted(y) and np.array_equal(a, train_labels(y, 42))
    assert not np.array_equal(a, train_labels(y, 43))      # another seed, another shuffle


def test_ci_level():
    samples = np.arange(801.)
    assert np.allclose(ci(samples), (20, 780))                # 95%: 2.5 / 97.5 percentiles
    assert np.allclose(ci(samples, DIFF_LEVEL), (5, 795))     # Bonferroni over 4 layers: 98.75%


def test_run_label_marks_shuffled_runs():
    assert run_label('../outputs/x/best_dice.pth', None) == 'best_dice'
    assert run_label('../outputs/x/best_dice.pth', 43) == 'best_dice_shuffled43'   # never mistaken for real rows


def test_ones_shift():
    assert ones_shift(np.ones((4, 3), np.uint8)) == 0.5
    assert ones_shift(np.array([[0, 1], [1, 0]], np.uint8)) == 0.0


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


def test_main_reports_other_convergence_warnings():   # the refit at the chosen C is not in n_iter_
    import csv, json, tempfile
    import probe
    rng = np.random.default_rng(0)
    arrays = {'meta': np.array(json.dumps({'checkpoint': 'x/best_dice.pth'}))}
    for s, n in (('train', 40), ('val', 20), ('test', 20)):
        attrs = np.zeros((n, 6), np.int64)
        attrs[:, 1] = np.arange(n) % 2                                        # gender
        arrays[f'{s}_attrs'], arrays[f'{s}_names'] = attrs, np.array([f'{s}{i}' for i in range(n)])
        for layer in probe.LAYERS:
            arrays[f'{s}_{layer}'] = rng.random((n, 3)) + attrs[:, 1:2]
    old = probe.CS, probe.MAX_ITER, probe.bootstrap_indices
    with tempfile.TemporaryDirectory() as d:
        np.savez(f'{d}/f.npz', **arrays)
        # large C and 1 iteration: every CV fit and the refit stop at max_iter
        probe.CS, probe.MAX_ITER, probe.bootstrap_indices = np.array([1., 10.]), 1, lambda y: old[2](y, n_boot=20)
        try:
            probe.main(probe.parser.parse_args(['--input', 'gap', '--features', f'{d}/f.npz', '--attributes', 'gender',
                                                '--output_dir', f'{d}/out']))
        finally:
            probe.CS, probe.MAX_ITER, probe.bootstrap_indices = old
        with open(f'{d}/out/results.csv') as f:
            rows = [r for r in csv.DictReader(f) if r['metric'] == 'other_convergence_warnings']
    assert len(rows) == 5 and all(float(r['value']) == 1 for r in rows)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('OK')
