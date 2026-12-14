"""Raw (no GAP) layer features for the attribute probe (spec_probe_inputs §6). Each channel is standardized on
train (one mean / sd per channel, shared by all positions, divided by sqrt(positions)); the inner products of every
image with every train image are accumulated block by block on the GPU, and the result is projected onto the span
of the train features. An L2 logistic regression on the projection equals one on the raw features themselves.
Saved in probe_features.py's key format, with meta kind 'raw', for probe.py --input raw.

  python probe_raw.py --root_path <DATA> --checkpoint <ckpt> --gap_features <npz from probe_features.py> --output <npz>
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.dataset_fairseg import FairSegDataset, TestGenerator
from networks.deeplabv3plus import DeepLabV3Plus
from probe_features import LAYERS, SPLITS, save_npz
from utils import ensure_new, file_sha256

# Same inference settings as probe_features.py, so each block can be checked against the 12/1 GAP features.
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

BLOCK_DIMS = 150_000   # 10,000 images x 150,000 float32 = 6 GB of the 12 GB GPU
CHUNK = 8192           # dims per float64 product in gram_update
EIG_RTOL = 1e-10       # eigenvalues below this fraction of the largest are dropped (only if K_tt is rank-deficient)

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', required=True, help='HF Dataset folder (contains Training/ and Test/)')
parser.add_argument('--list_dir', default='lists/FairSeg_split', help='folder with train.txt, val.txt, test.txt')
parser.add_argument('--checkpoint', required=True)
parser.add_argument('--gap_features', required=True, help='npz from probe_features.py for the same checkpoint and lists')
parser.add_argument('--output', required=True, help='npz file; never overwritten')
parser.add_argument('--block_dims', type=int, default=BLOCK_DIMS, help='most dims (channels x positions) per block')
parser.add_argument('--num_workers', type=int, default=4)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def layer_maps(model, x, layers=LAYERS):
    """Full output maps of the given layers, hooked on the same modules as probe_features.extract_gap."""
    b = model.backbone
    modules = dict(zip(LAYERS, (b.layer1, b.layer2, b.layer3, b.layer4, model.aspp)))
    maps = {}
    hooks = [modules[name].register_forward_hook(lambda _m, _i, out, name=name: maps.__setitem__(name, out))
             for name in layers]
    try:
        z, _ = model.encode(x)
        if 'aspp' in layers:
            model.aspp(z)
    finally:
        for h in hooks:
            h.remove()
    return maps


def channel_stats(model, loader):
    """Per layer and channel, over all images and positions: mean, sd (ddof 0), keep (max > min), positions."""
    model.eval()
    device = next(model.parameters()).device
    acc = {}
    with torch.no_grad():
        for batch in loader:
            for name, m in layer_maps(model, batch['image'].to(device)).items():
                m = m.double()
                a = acc.setdefault(name, {'sum': 0, 'sumsq': 0, 'min': None, 'max': None, 'count': 0,
                                          'positions': m.shape[2] * m.shape[3]})
                a['sum'] = a['sum'] + m.sum(dim=(0, 2, 3))
                a['sumsq'] = a['sumsq'] + (m * m).sum(dim=(0, 2, 3))
                lo, hi = m.amin(dim=(0, 2, 3)), m.amax(dim=(0, 2, 3))
                a['min'] = lo if a['min'] is None else torch.minimum(a['min'], lo)
                a['max'] = hi if a['max'] is None else torch.maximum(a['max'], hi)
                a['count'] += m.shape[0] * a['positions']
    out = {}
    for name, a in acc.items():
        mean = a['sum'] / a['count']
        std = (a['sumsq'] / a['count'] - mean * mean).clamp_min(0).sqrt()
        out[name] = {'mean': mean.cpu().numpy(), 'std': std.cpu().numpy(), 'keep': (a['max'] > a['min']).cpu().numpy(),
                     'positions': a['positions']}
    return out


def standardize_block(maps, mean, std):
    """(x - mean_c) / (sd_c * sqrt(H*W)), flattened channel-major to [B, C*H*W] float32 (spec_probe_inputs §4.2)."""
    scale = std * math.sqrt(maps.shape[2] * maps.shape[3])
    return ((maps - mean[None, :, None, None]) / scale[None, :, None, None]).reshape(maps.shape[0], -1).float()


def channel_blocks(channels, positions, max_dims):
    """Consecutive groups of channels with at most max_dims dims each; a channel never splits across groups."""
    per = max(1, max_dims // positions)
    return [channels[i:i + per] for i in range(0, len(channels), per)]


def gram_update(K, Z, n_train, chunk=CHUNK):
    """K += Z Z[:n_train]^T in float64, chunk dims at a time (train rows come first in Z)."""
    for c in range(0, Z.shape[1], chunk):
        A = Z[:, c:c + chunk].double()
        K += A @ A[:n_train].T


def project(K, n_train, rtol=EIG_RTOL):
    """Rows of K are inner products with the train rows (train first). Returns Zp [N, r] with Zp Zp[:n_train]^T = K,
    so any w in the train span has X w = Zp w~ and |w| = |w~| (spec_probe_inputs §6.1), and the kept eigenvalues."""
    lam, U = np.linalg.eigh(K[:n_train])
    keep = lam > rtol * lam.max()
    return K @ (U[:, keep] / np.sqrt(lam[keep])), lam[keep]


def check_gap_source(meta, checkpoint_sha, list_dir):
    """Stop unless --gap_features comes from this checkpoint and these lists: it is the reference for every check."""
    if meta.get('sha256') != checkpoint_sha or meta.get('list_dir') != list_dir:
        raise ValueError(f"--gap_features was made from {meta.get('checkpoint')} (sha256 {meta.get('sha256')}) with "
                         f"lists {meta.get('list_dir')}, not this checkpoint (sha256 {checkpoint_sha}) with {list_dir}")


def check_block_gap(gap, ref, what):
    """Stop unless the spatial means of a block equal the 12/1 GAP: same images, same order, same deterministic output."""
    if gap.shape != ref.shape or not np.allclose(gap, ref, rtol=1e-5, atol=1e-6):
        diff = np.abs(gap - ref).max() if gap.shape == ref.shape else 'n/a'
        raise ValueError(f'{what}: features differ from --gap_features (shapes {gap.shape} vs {ref.shape}, '
                         f'max |diff| {diff})')


def main(args):
    ensure_new(args.output)
    with np.load(args.gap_features) as g:
        gap_meta = json.loads(str(g['meta']))
        ref = {k: g[k] for k in g.files if k != 'meta'}
    sha = file_sha256(args.checkpoint)
    check_gap_source(gap_meta, sha, args.list_dir)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = DeepLabV3Plus(pretrained=False)
    model.load_state_dict(ckpt['state_dict'])
    model = model.cuda().eval()
    device = next(model.parameters()).device
    loaders = {}
    for s in SPLITS:
        db = FairSegDataset(args.root_path, os.path.join(args.list_dir, f'{s}.txt'), TestGenerator())
        if db.names != ref[f'{s}_names'].tolist():
            raise ValueError(f'{s}: image list or order differs from --gap_features')
        # persistent workers: every block re-reads all splits, and Windows restarts workers ~50 s each time otherwise
        loaders[s] = DataLoader(db, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True,
                                persistent_workers=args.num_workers > 0)
    n = {s: len(loaders[s].dataset) for s in SPLITS}
    n_train, n_all = n['train'], sum(n.values())

    t = time.time()
    stats = channel_stats(model, loaders['train'])
    for layer in LAYERS:
        check_block_gap(stats[layer]['mean'], ref[f'train_{layer}'].astype(np.float64).mean(axis=0),
                        f'train mean of {layer}')
    log(f'channel stats on {n_train} train images ({time.time() - t:.0f} s); train means match --gap_features')

    arrays, layer_meta = {}, {}
    for layer in LAYERS:
        st = stats[layer]
        positions = st['positions']
        kept = np.flatnonzero(st['keep']).tolist()
        mean = torch.as_tensor(st['mean'], device=device)
        std = torch.as_tensor(st['std'], device=device)
        blocks = channel_blocks(kept, positions, args.block_dims)
        K = torch.zeros(n_all, n_train, dtype=torch.float64, device=device)
        for bi, chans in enumerate(blocks):
            t = time.time()
            idx = torch.tensor(chans, device=device)
            Z = torch.empty(n_all, len(chans) * positions, dtype=torch.float32, device=device)
            row = 0
            with torch.no_grad():
                for s in SPLITS:
                    gaps = []
                    for batch in loaders[s]:
                        m = layer_maps(model, batch['image'].to(device), (layer,))[layer][:, idx]
                        gaps.append(m.mean(dim=(2, 3)).cpu().numpy())
                        Z[row:row + m.shape[0]] = standardize_block(m, mean[idx], std[idx])
                        row += m.shape[0]
                    check_block_gap(np.concatenate(gaps), ref[f'{s}_{layer}'][:, chans], f'{s} {layer} block {bi}')
                gram_update(K, Z, n_train)
            del Z
            # Block sizes differ by layer and the cached block can't serve a slightly larger one; on Windows the extra
            # allocation spills into system RAM without an error instead of failing, so hand the memory back.
            torch.cuda.empty_cache()
            log(f'{layer} block {bi + 1}/{len(blocks)}: channels {chans[0]}..{chans[-1]}, '
                f'{len(chans) * positions} dims ({time.time() - t:.0f} s)')
        t = time.time()
        Zp, lam = project(K.cpu().numpy(), n_train)
        del K
        start = 0
        for s in SPLITS:
            arrays[f'{s}_{layer}'] = Zp[start:start + n[s]]
            start += n[s]
        layer_meta[layer] = {'channels': len(st['keep']), 'positions': positions, 'dims': len(st['keep']) * positions,
                             'dropped_channels': len(st['keep']) - len(kept), 'blocks': len(blocks), 'r': Zp.shape[1],
                             'eig_ratio': float(lam.min() / lam.max())}
        log(f'{layer}: {layer_meta[layer]} (projection {time.time() - t:.0f} s)')

    for s in SPLITS:
        arrays[f'{s}_names'], arrays[f'{s}_attrs'] = ref[f'{s}_names'], ref[f'{s}_attrs']
    arrays['meta'] = np.array(json.dumps({'kind': 'raw', 'checkpoint': args.checkpoint, 'sha256': sha,
                                          'epoch': ckpt['epoch'], 'list_dir': args.list_dir,
                                          'gap_features': args.gap_features, 'block_dims': args.block_dims,
                                          'eig_rtol': EIG_RTOL, 'layers': layer_meta}))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_npz(args.output, arrays)
    log(f'saved {args.output}')


# Windows DataLoader workers re-import this file (spawn), so everything that builds
# models or starts workers must stay behind this guard.
if __name__ == '__main__':
    main(parser.parse_args())
