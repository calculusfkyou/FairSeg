"""Per-layer GAP features for the attribute probe (spec_probe §5): layer1–4 and the ASPP output of one
checkpoint on train / val / test, saved as continuous values in one npz.

  python probe_features.py --root_path <DATA> --checkpoint <ckpt> --output <npz>
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.dataset_fairseg import FairSegDataset, TestGenerator
from networks.deeplabv3plus import DeepLabV3Plus
from utils import ensure_new, file_sha256

# Same inference settings as bda.py, so layer4 matches the features BDA binarized (spec_probe §5.3).
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

LAYERS = ('layer1', 'layer2', 'layer3', 'layer4', 'aspp')
SPLITS = ('train', 'val', 'test')

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', required=True, help='HF Dataset folder (contains Training/ and Test/)')
parser.add_argument('--list_dir', default='lists/FairSeg_split', help='folder with train.txt, val.txt, test.txt')
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--output', required=True, help='npz file; never overwritten')
parser.add_argument('--num_workers', type=int, default=4)


def extract_gap(model, loader):
    """GAP of every LAYERS output for each image in loader order, via forward hooks."""
    model.eval()
    device = next(model.parameters()).device
    b = model.backbone
    feats = {name: [] for name in LAYERS}
    hooks = [m.register_forward_hook(lambda _m, _i, out, name=name: feats[name].append(out.mean(dim=(2, 3)).cpu()))
             for name, m in zip(LAYERS, (b.layer1, b.layer2, b.layer3, b.layer4, model.aspp))]
    names, attrs = [], []
    try:
        with torch.no_grad():
            for batch in loader:
                z, _ = model.encode(batch['image'].to(device))
                model.aspp(z)
                names += list(batch['name'])
                attrs.append(batch['attrs'])
    finally:
        for h in hooks:
            h.remove()
    out = {name: torch.cat(feats[name]).numpy().astype(np.float32) for name in LAYERS}
    return {**out, 'names': names, 'attrs': torch.cat(attrs).numpy().astype(np.int64)}


def save_npz(path, arrays):
    """Write via a temp file, check every array reads back equal, then rename into place."""
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:   # a file object: np.savez would append .npz to a .tmp name
        np.savez(f, **arrays)
    with np.load(tmp) as f:
        bad = [k for k, v in arrays.items() if k not in f or not np.array_equal(f[k], v)]
    if bad:
        raise RuntimeError(f'{tmp} does not read back equal for {bad}; kept for inspection')
    os.replace(tmp, path)


def main(args):
    ensure_new(args.output)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = DeepLabV3Plus(pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    model = model.cuda().eval()
    arrays = {}
    for split in SPLITS:
        t = time.time()
        db = FairSegDataset(args.root_path, os.path.join(args.list_dir, f'{split}.txt'), TestGenerator())
        loader = DataLoader(db, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        out = extract_gap(model, loader)
        arrays.update({f'{split}_{name}': out[name] for name in LAYERS})
        arrays[f'{split}_names'], arrays[f'{split}_attrs'] = np.array(out['names']), out['attrs']
        print(f'[{time.strftime("%H:%M:%S")}] {split}: {len(db)} images ({time.time() - t:.0f} s)', flush=True)
    arrays['meta'] = np.array(json.dumps({'checkpoint': args.checkpoint, 'sha256': file_sha256(args.checkpoint),
                                          'epoch': ckpt['epoch'], 'list_dir': args.list_dir}))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_npz(args.output, arrays)
    print(f'saved {args.output}', flush=True)


# Windows DataLoader workers re-import this file (spawn), so everything that builds
# models or starts workers must stay behind this guard.
if __name__ == '__main__':
    main(parser.parse_args())
