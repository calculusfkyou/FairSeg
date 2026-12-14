import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from networks.deeplabv3plus import DeepLabV3Plus
from probe_features import LAYERS, extract_gap
from probe_raw import (channel_blocks, channel_stats, check_block_gap, check_gap_source, gram_update, layer_maps,
                       project, standardize_block)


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


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('OK')
