import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile

import numpy as np
import torch

from networks.deeplabv3plus import DeepLabV3Plus
from probe_features import LAYERS, extract_gap, save_npz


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


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
    print('OK')
