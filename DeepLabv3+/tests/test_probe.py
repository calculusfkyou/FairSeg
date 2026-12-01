import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from probe import (DIFF_LEVEL, binarize_splits, boot_metric, bootstrap_indices, check_medians, ci, fit_probe,
                   ones_shift, require_groups, run_label, scores, train_labels)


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
    model, cv_mean, _ = fit_probe(X, y, 2)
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


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('OK')
