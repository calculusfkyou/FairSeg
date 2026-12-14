"""Attribute probe (spec_probe §6–8, spec_probe_inputs): per layer, fit a logistic regression on train, report
val / test balanced accuracy and AUROC with bootstrap CIs, and each layer's paired difference from layer4.
--input picks what the classifier sees: binarized (GAP at the val median), gap (continuous GAP standardized on
train) or raw (probe_raw.py's projected raw features, used as they are).

  python probe.py --features <npz> --input binarized --attributes ethnicity --output_dir <dir>
"""
import argparse
import csv
import json
import os
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from datasets.dataset_fairseg import ATTRS, GROUP_NAMES
from iscore import binarize
from probe_features import LAYERS, SPLITS
from utils import ensure_new

# 12/1 used 10^-4..10^2; one grid for all inputs, without the large C where raw never converges (spec_probe_inputs §4.3)
CS = np.logspace(-6, -1, 6)
MAX_ITER = 5000
INPUTS = ('binarized', 'gap', 'raw')
N_FOLDS = 5
N_BOOT = 5000   # the 98.75% difference CI leaves 0.625% per tail: ~31 draws, not ~12 as with 2,000
SEED = 42
MAIN = ('balanced_accuracy', 'auroc')
# Each of the 4 other layers is compared with layer4: Bonferroni keeps the family-wise level at 95% (spec_probe §8.4).
DIFF_LEVEL = 1 - 0.05 / (len(LAYERS) - 1)

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', help='ignored; accepted because scripts/deeplabv3plus.sh always passes it')
parser.add_argument('--features', required=True, help='npz from probe_features.py (binarized, gap) or probe_raw.py (raw)')
parser.add_argument('--input', choices=INPUTS, default='binarized')
parser.add_argument('--attributes', nargs='+', required=True, choices=ATTRS)
parser.add_argument('--output_dir', required=True)
parser.add_argument('--bda_medians', help='medians.npy from bda.py; checked against the ethnicity layer4 median')
parser.add_argument('--shuffle_seed', type=int,
                    help='leak check: shuffle the train labels with this seed; val AUROC should average ~0.5 over seeds')


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def binarize_splits(feats, codes):
    """Drop Unknown (-1) in every split; binarize all splits at the median of the known val samples."""
    known = {s: codes[s] != -1 for s in feats}
    _, medians = binarize(feats['val'][known['val']])
    X = {s: (feats[s][known[s]] > medians).astype(np.uint8) for s in feats}
    return X, {s: codes[s][known[s]] for s in feats}, medians


def standardize_splits(feats, codes):
    """Standardize each channel with the mean / sd (ddof 0) of all train rows, Unknown included, drop channels that
    are constant on train, then drop Unknown in every split (spec_probe_inputs §4.2, §7)."""
    train = feats['train'].astype(np.float64)
    keep = train.max(axis=0) > train.min(axis=0)
    mean, sd = train[:, keep].mean(axis=0), train[:, keep].std(axis=0)
    known = {s: codes[s] != -1 for s in feats}
    X = {s: (feats[s][known[s]][:, keep].astype(np.float64) - mean) / sd for s in feats}
    return X, {s: codes[s][known[s]] for s in feats}, int((~keep).sum())


def known_splits(feats, codes):
    """Drop Unknown (-1) in every split, values unchanged: projected raw features are final (spec_probe_inputs §6.1)."""
    known = {s: codes[s] != -1 for s in feats}
    return {s: feats[s][known[s]] for s in feats}, {s: codes[s][known[s]] for s in feats}


def check_kind(input_kind, meta):
    """Stop unless the features file fits --input: raw needs probe_raw.py's file, binarized / gap need
    probe_features.py's GAP (12/1 files have no 'kind'). A mismatch would run without error but break the
    equivalence of spec_probe_inputs §6.1."""
    kind, need = meta.get('kind', 'gap'), 'raw' if input_kind == 'raw' else 'gap'
    if kind != need:
        raise ValueError(f'--input {input_kind} needs a {need} features file, got a {kind} one')


def check_medians(medians, ref):
    """Stop unless our val medians equal BDA's up to float rounding (spec_probe §6)."""
    if medians.shape != ref.shape or not np.allclose(medians, ref, rtol=1e-5, atol=1e-6):
        diff = np.abs(medians - ref).max() if medians.shape == ref.shape else 'n/a'
        raise ValueError(f'val medians differ from bda.py medians (shapes {medians.shape} vs {ref.shape}, '
                         f'max |diff| {diff}): the probe would not see what I-score saw')


def require_groups(y, n_classes, minimum, what):
    """Stop unless every group 0..n_classes-1 has at least `minimum` samples; sklearn would not complain
    about an empty group in val / test, it returns AUROC nan and balanced accuracy over the groups present."""
    counts = np.bincount(y, minlength=n_classes)
    if len(counts) > n_classes or (counts < minimum).any():
        raise ValueError(f'{what}: each of the {n_classes} groups needs at least {minimum} images, got {counts.tolist()}')


def train_labels(y, shuffle_seed):
    """y unchanged, or shuffled with shuffle_seed for the leak check (spec_probe §9)."""
    return y if shuffle_seed is None else np.random.default_rng(shuffle_seed).permutation(y)


def run_label(checkpoint_path, shuffle_seed):
    """Checkpoint name for the CSV `checkpoint` column; leak-check runs are marked so they never pass as real."""
    name = os.path.splitext(os.path.basename(checkpoint_path))[0]
    return name if shuffle_seed is None else f'{name}_shuffled{shuffle_seed}'


def ones_shift(X):
    """Mean over channels of |fraction of 1s - 0.5|. Compare train / test with the val value of the same layer,
    not with 0: a channel whose val median is 0 (dead channel) is below 0.5 even on val (spec_probe §8.3)."""
    return float(np.abs(X.mean(axis=0) - 0.5).mean())


def fit_probe(X, y, n_classes):
    """L2 logistic regression, C by 5-fold CV AUROC on train. Returns (model, CV AUROC mean, sd at that C,
    folds that hit MAX_ITER for each C in CS, ConvergenceWarnings during the fit and refit)."""
    require_groups(y, n_classes, N_FOLDS, f'train ({N_FOLDS}-fold CV)')
    model = LogisticRegressionCV(Cs=CS, l1_ratios=(0,), cv=StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED),
                                 scoring='roc_auc' if n_classes == 2 else 'roc_auc_ovr', class_weight='balanced',
                                 max_iter=MAX_ITER, use_legacy_attributes=False)
    # Fit on X centered at its class-balanced mean, where the optimal intercept is ~0 at small C: lbfgs otherwise stops
    # with b ~ 0 while the true b ~ -w.mean (it gets no gradient), which shifts balanced accuracy at C = 1e-6.
    # The intercept is unpenalized, so this is the same model; the intercept is moved back below for uncentered X.
    sw = compute_sample_weight('balanced', y)
    center = sw @ X / sw.sum()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(X - center, y)
    model.intercept_ -= model.coef_ @ center
    for w in caught:   # record=True also swallows other warnings: show those as usual
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    fold_scores = model.scores_[:, 0, np.flatnonzero(model.Cs_ == model.C_)[0]]
    unconverged = (np.asarray(model.n_iter_)[:, 0, :] >= MAX_ITER).sum(axis=0)   # n_iter_: (folds, 1, len(CS))
    n_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model, float(fold_scores.mean()), float(fold_scores.std()), unconverged, n_warnings


def _auroc(y, proba):
    if proba.shape[1] == 2:
        return roc_auc_score(y, proba[:, 1])
    return roc_auc_score(y, proba, multi_class='ovr', average='macro', labels=list(range(proba.shape[1])))


def scores(y, proba, names):
    pred = proba.argmax(1)
    out = {'balanced_accuracy': balanced_accuracy_score(y, pred), 'auroc': _auroc(y, proba),
           'accuracy': accuracy_score(y, pred)}
    recalls = recall_score(y, pred, labels=list(range(len(names))), average=None, zero_division=0)
    out.update({f'recall_{name}': r for name, r in zip(names, recalls)})
    if len(names) > 2:
        out.update({f'auroc_ovr_{name}': roc_auc_score(y == k, proba[:, k]) for k, name in enumerate(names)})
    return {k: float(v) for k, v in out.items()}


def bootstrap_indices(y, n_boot=N_BOOT, seed=SEED):
    """Each row resamples every group with replacement inside itself, so group sizes never change."""
    rng = np.random.default_rng(seed)
    idx = np.empty((n_boot, len(y)), np.int64)
    for k in np.unique(y):
        members = np.flatnonzero(y == k)
        idx[:, members] = rng.choice(members, size=(n_boot, len(members)))
    return idx


def boot_metric(y, proba, idx):
    pred = proba.argmax(1)
    return {'balanced_accuracy': np.array([balanced_accuracy_score(y[r], pred[r]) for r in idx]),
            'auroc': np.array([_auroc(y[r], proba[r]) for r in idx])}


def ci(samples, level=0.95):
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(samples, [tail, 100 - tail])
    return float(lo), float(hi)


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(args):
    if args.bda_medians and args.input != 'binarized':
        parser.error('--bda_medians checks the val median, which only --input binarized uses')
    if args.bda_medians and 'ethnicity' not in args.attributes:
        parser.error('--bda_medians is the ethnicity layer4 median from bda.py; add ethnicity to --attributes')
    ensure_new(os.path.join(args.output_dir, 'args.json'))
    ref = np.load(args.bda_medians) if args.bda_medians else None
    results, diffs, medians, probas = [], [], {}, {}
    # Layers are read one at a time: a raw features file is ~2.8 GB and several probes may run side by side.
    with np.load(args.features) as data:
        meta = json.loads(str(data['meta']))
        check_kind(args.input, meta)
        ckpt = run_label(meta['checkpoint'], args.shuffle_seed)
        for attr in args.attributes:
            names = GROUP_NAMES[attr]
            codes = {s: data[f'{s}_attrs'][:, ATTRS.index(attr)] for s in SPLITS}
            point, boots = {}, {}
            for layer in LAYERS:
                feats = {s: data[f'{s}_{layer}'] for s in SPLITS}
                if args.input == 'binarized':
                    X, y, med = binarize_splits(feats, codes)
                    medians[f'{attr}_{layer}'] = med
                    if ref is not None and attr == 'ethnicity' and layer == 'layer4':
                        check_medians(med, ref)
                        val = feats['val'][codes['val'] != -1]
                        log(f'median check passed: max |diff| {np.abs(med - ref).max():.3g}, '
                            f'{int(((val > med) != (val > ref)).sum())} of {val.size} val bits differ')
                elif args.input == 'gap':
                    X, y, dropped = standardize_splits(feats, codes)
                    log(f'{attr} {layer}: {dropped} channels constant on train, dropped')
                else:
                    X, y = known_splits(feats, codes)
                if layer == LAYERS[0]:   # labels are the same for every layer: one shuffle, one paired bootstrap
                    for s in ('val', 'test'):
                        require_groups(y[s], len(names), 1, f'{s} {attr}')
                        probas[f'{attr}_{s}_y'] = y[s]
                        probas[f'{attr}_{s}_names'] = data[f'{s}_names'][codes[s] != -1]
                    y_train = train_labels(y['train'], args.shuffle_seed)
                    idx = {s: bootstrap_indices(y[s]) for s in ('val', 'test')}
                model, cv_mean, cv_sd, unconverged, n_warnings = fit_probe(X['train'], y_train, len(names))
                at_c = int(unconverged[np.flatnonzero(CS == model.C_)[0]])
                # Each failed lbfgs run warns once. Warnings beyond the CV folds that hit MAX_ITER come from the refit
                # at the chosen C (not in n_iter_) or a line-search stop: > 0 means the chosen C may be unconverged.
                other = n_warnings - int(unconverged.sum())
                edge = ', upper edge of the grid' if model.C_ == CS[-1] else ''
                base = {'checkpoint': ckpt, 'attribute': attr, 'layer': layer}
                results += [{**base, 'split': 'train', 'metric': m, 'value': v, 'ci_low': '', 'ci_high': '', 'C': model.C_}
                            for m, v in (('cv_auroc_mean', cv_mean), ('cv_auroc_sd', cv_sd),
                                         ('cv_unconverged_folds', at_c), ('convergence_warnings', n_warnings),
                                         ('other_convergence_warnings', other))]
                if args.input == 'binarized':
                    results += [{**base, 'split': s, 'metric': 'ones_shift', 'value': ones_shift(X[s]), 'ci_low': '',
                                 'ci_high': '', 'C': model.C_} for s in SPLITS]
                for s in ('val', 'test'):
                    proba = model.predict_proba(X[s])
                    probas[f'{attr}_{layer}_{s}'] = proba
                    point[layer, s], boots[layer, s] = scores(y[s], proba, names), boot_metric(y[s], proba, idx[s])
                    for m, v in point[layer, s].items():
                        lo, hi = ci(boots[layer, s][m]) if m in MAIN else ('', '')
                        results.append({**base, 'split': s, 'metric': m, 'value': v, 'ci_low': lo, 'ci_high': hi, 'C': model.C_})
                log(f'{ckpt} {attr} {layer}: C {model.C_:g}{edge} ({at_c} of {N_FOLDS} folds unconverged; per C '
                    f'{unconverged.tolist()}, {n_warnings} ConvergenceWarnings, {other} not from CV max_iter), '
                    f'train CV AUROC {cv_mean:.4f}, val AUROC '
                    f'{point[layer, "val"]["auroc"]:.4f}, val balanced accuracy {point[layer, "val"]["balanced_accuracy"]:.4f}')
            for layer in LAYERS:
                if layer == 'layer4':
                    continue
                for s in ('val', 'test'):
                    for m in MAIN:
                        lo, hi = ci(boots[layer, s][m] - boots['layer4', s][m], DIFF_LEVEL)   # paired: same resamples
                        diffs.append({'checkpoint': ckpt, 'attribute': attr, 'layer': layer, 'split': s, 'metric': m,
                                      'diff': point[layer, s][m] - point['layer4', s][m], 'ci_low': lo, 'ci_high': hi,
                                      'ci_level': DIFF_LEVEL})

    os.makedirs(args.output_dir, exist_ok=True)
    out = lambda name: os.path.join(args.output_dir, name)
    write_csv(out('results.csv'), results)
    write_csv(out('diffs.csv'), diffs)
    if args.input == 'binarized':
        np.savez(out('medians.npz'), **medians)
    np.savez(out('proba.npz'), **probas)   # val / test probabilities and labels: paired comparison between inputs
    with open(out('args.json'), 'w') as f:
        json.dump({**vars(args), 'Cs': CS.tolist(), 'max_iter': MAX_ITER, 'features_meta': meta}, f, indent=2)
    log(f'wrote {args.output_dir}')


if __name__ == '__main__':
    main(parser.parse_args())
