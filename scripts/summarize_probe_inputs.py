"""Collect the probe-input comparison (DeepLabv3+/docs/spec_probe_inputs.md §8) into Markdown tables for
results_probe_inputs.md.

Reads every <probe_dir>/<run>/results.csv, proba.npz and args.json written by probe.py --input binarized / gap /
raw, and the probe lines of outputs/deeplabv3plus/runs.txt. Computes the paired differences between inputs
(gap - binarized; raw - gap where raw exists) with one set of within-group resamples per (checkpoint, attribute,
split), and writes <probe_dir>/comparisons.csv and <probe_dir>/tables.md.
Run from the repo root:
  .venv/Scripts/python.exe scripts/summarize_probe_inputs.py [--probe_dir outputs/deeplabv3plus/probe_inputs]
"""
import argparse
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from summarize_probe import LEAK_RANGE, REPO, f4, load_runs, median_check, run_log, table, with_ci
from datasets.dataset_fairseg import ATTRS, GROUP_NAMES                        # noqa: E402 (path set by summarize_probe)
from probe import CS, LAYERS, MAIN, SEED, boot_metric, bootstrap_indices, ci, scores, write_csv   # noqa: E402

N_BOOT = 12500   # §8.2: the 99.5% CI leaves 0.25% per tail, ~31 draws
COMPARISONS = (('gap', 'binarized'), ('raw', 'gap'))   # (later, earlier): what binarizing / GAP loses
INPUTS = ('binarized', 'gap', 'raw')
TARGET = 0.90    # §8.4: flagged, not a pass mark
WORKERS = 8
TAGS = ('probe_binarized', 'probe_gap', 'probe_raw')
METRIC_NAMES = {'auroc': 'AUROC', 'balanced_accuracy': 'balanced accuracy'}

parser = argparse.ArgumentParser()
parser.add_argument('--probe_dir', default=os.path.join(REPO, 'outputs', 'deeplabv3plus', 'probe_inputs'))
parser.add_argument('--runs', default=os.path.join(REPO, 'outputs', 'deeplabv3plus', 'runs.txt'))


def paired(checkpoint, attr, split, dirs):
    """dirs: input -> run folder. All inputs share one set of resamples, so their differences are paired (§8.2).
    Returns the comparison rows and each input's point scores (checked against results.csv by the caller)."""
    names = GROUP_NAMES[attr]
    data = {}
    for i, d in dirs.items():
        with np.load(os.path.join(d, 'proba.npz')) as f:
            data[i] = {k: f[k] for k in f.files if k.startswith(attr + '_')}
    y, img = data['binarized'][f'{attr}_{split}_y'], data['binarized'][f'{attr}_{split}_names']
    for i, x in data.items():   # same images in the same order, or the pairing means nothing
        if not (np.array_equal(x[f'{attr}_{split}_y'], y) and np.array_equal(x[f'{attr}_{split}_names'], img)):
            raise ValueError(f'{checkpoint} {attr} {split}: {i} has other images or labels than binarized')
    idx = bootstrap_indices(y, N_BOOT, SEED)
    comps = [c for c in COMPARISONS if c[0] in dirs and c[1] in dirs]
    level = 1 - 0.05 / (len(LAYERS) * len(comps))   # ① 10 comparisons -> 99.5%, ② 5 -> 99%
    rows, points = [], {}
    for layer in LAYERS:
        boot = {}
        for i, x in data.items():
            p = x[f'{attr}_{layer}_{split}']
            points[i, layer], boot[i] = scores(y, p, names), boot_metric(y, p, idx)
        for later, earlier in comps:
            for m in MAIN:
                lo, hi = ci(boot[later][m] - boot[earlier][m], level)
                rows.append({'checkpoint': checkpoint, 'attribute': attr, 'layer': layer, 'split': split, 'metric': m,
                             'comparison': f'{later} - {earlier}',
                             'diff': points[later, layer][m] - points[earlier, layer][m],
                             'ci_low': lo, 'ci_high': hi, 'ci_level': level, 'n_boot': N_BOOT})
    return rows, points


def c_mark(c):
    return ' †' if np.isclose(c, CS[-1]) else ' ‡' if np.isclose(c, CS[0]) else ''


def main(args):
    runs = load_runs(args.probe_dir)
    if not runs:
        sys.exit(f'no probe runs (args.json) under {args.probe_dir}')
    for r in runs:
        r['probe_dir'] = args.probe_dir
    real = [r for r in runs if r['args']['shuffle_seed'] is None]
    leak = [r for r in runs if r['args']['shuffle_seed'] is not None]
    by = defaultdict(dict)   # (checkpoint, attribute) -> input -> run
    for r in real:
        for attr in r['args']['attributes']:
            if r['args']['input'] in by[r['name'], attr]:
                sys.exit(f"two {r['args']['input']} runs for {r['name']} {attr}")
            by[r['name'], attr][r['args']['input']] = r
    ckpts = sorted({ck for ck, _ in by}, key=lambda c: (c != 'best_dice', c))
    cells = [(ck, a) for ck in ckpts for a in ATTRS if (ck, a) in by]
    for ck, a in cells:
        if 'binarized' not in by[ck, a] or 'gap' not in by[ck, a]:
            sys.exit(f'{ck} {a}: needs both a binarized and a gap run, got {sorted(by[ck, a])}')

    tasks = [(ck, a, s, {i: os.path.join(args.probe_dir, r['dir']) for i, r in by[ck, a].items()})
             for ck, a in cells for s in ('val', 'test')]
    # Each worker imports torch through probe.py; 20 workers ran out of Windows commit memory (12/15).
    with Pool(min(len(tasks), WORKERS)) as pool:
        out = pool.starmap(paired, tasks)

    v = {(r['name'], r['args']['input'], x['attribute'], x['layer'], x['split'], x['metric']): x
         for r in real for x in r['results']}
    comps = {}
    for (ck, a, s, _), (rows, points) in zip(tasks, out):
        for (i, layer), pt in points.items():   # proba.npz must reproduce the scores probe.py reported
            for m in MAIN:
                if not np.isclose(pt[m], float(v[ck, i, a, layer, s, m]['value']), rtol=0, atol=1e-12):
                    sys.exit(f'{ck} {i} {a} {layer} {s} {m}: proba.npz gives {pt[m]}, results.csv a different value')
        comps.update({(x['checkpoint'], x['attribute'], x['layer'], x['split'], x['metric'], x['comparison']): x
                      for x in rows})
    write_csv(os.path.join(args.probe_dir, 'comparisons.csv'), [x for rows, _ in out for x in rows])

    label = {ck: f"{ck}（epoch {next(r['epoch'] for r in real if r['name'] == ck)}）" for ck in ckpts}
    rel = os.path.relpath(args.probe_dir, REPO).replace('\\', '/')
    lines = ['# Probe input tables', '', f'由 `scripts/summarize_probe_inputs.py` 從 `{rel}` 產生。', '',
             '記號：數值的 CI 為 95%（各執行的 `results.csv`，5,000 次）；差距的 CI 為成對 bootstrap '
             f'（{N_BOOT:,} 次、族群內重抽、seed {SEED}），① 99.5%、② 99%。▲ 差距 CI 下界 > 0，▼ 上界 < 0。'
             f'★ val AUROC ≥ {TARGET}（spec §8.4）。† 選到的 C 是網格上限 {CS[-1]:g}，‡ 是下限 {CS[0]:g}。', '']

    log_rows = [x for x in run_log(args.runs) if x['tag'].startswith(TAGS)]
    lines += ['## 執行紀錄（runs.txt）', '']
    lines += table(['標籤', 'commit', '未 commit 的修改', 'exit', '開始', '結束'],
                   [[x['tag'], x['commit'], '有' if x['dirty'] else '無', x['exit'] or '（沒有紀錄）', x['started'],
                     x['finished']] for x in log_rows]) if log_rows else ['（runs.txt 沒有這次的紀錄）']
    lines.append('')

    raw = next((r for r in runs if r['args']['input'] == 'raw'), None)
    if raw:
        meta = raw['args']['features_meta']
        lines += ['## raw 特徵（probe_raw.py，spec §6）', '', f"`{meta['checkpoint']}`，epoch {meta['epoch']}。", '']
        lines += table(['層', 'channels', 'positions', '維度', '捨去的常數 channel', 'r', '最小／最大特徵值'],
                       [[l, x['channels'], x['positions'], f"{x['dims']:,}", x['dropped_channels'], f"{x['r']:,}",
                         f"{x['eig_ratio']:.2g}"] for l, x in meta['layers'].items()])
        lines.append('')

    checked = [r for r in runs if r['args'].get('bda_medians')]
    lines += ['## Median 檢查（binarized，ethnicity layer4）', '']
    rows = []
    for r in checked:
        diff, bits, total = median_check(r)
        rows.append([r['dir'], f'{diff:.3g}', f'{bits:,} / {total:,}'])
    lines += table(['輸出資料夾', '和 bda.py 的最大差距', 'val 不同的位元'], rows) if rows else ['（沒有）']
    lines.append('')

    lines += ['## 收斂與 C 的網格邊界', '', '每個執行所有（屬性, 層）的合計。', '']
    rows = []
    for r in runs:
        tr = [x for x in r['results'] if x['split'] == 'train' and x['metric'] == 'cv_unconverged_folds']
        oth = [x for x in r['results'] if x['split'] == 'train' and x['metric'] == 'other_convergence_warnings']
        rows.append([r['dir'], sum(int(float(x['value'])) for x in tr), sum(int(float(x['value'])) for x in oth),
                     f"{sum(np.isclose(float(x['C']), CS[-1]) for x in tr)} / {len(tr)}",
                     f"{sum(np.isclose(float(x['C']), CS[0]) for x in tr)} / {len(tr)}"])
    lines += table(['輸出資料夾', '選到的 C 未收斂的 fold', '其他 ConvergenceWarning', 'C 在上限 †', 'C 在下限 ‡'], rows)
    lines.append('')

    if leak:
        lines += ['## 洩漏檢查（打亂 train 標籤，spec §10）', '',
                  f'每層 5 個 seed 的 val AUROC 平均要在 [{LEAK_RANGE[0]}, {LEAK_RANGE[1]}]。', '']
        lk = defaultdict(dict)
        for r in leak:
            for x in r['results']:
                key = r['name'], r['args']['input'], x['attribute'], x['layer']
                if x['split'] == 'val' and x['metric'] == 'auroc':
                    lk[key][r['args']['shuffle_seed']] = float(x['value'])
                if x['split'] == 'train' and x['metric'] == 'cv_auroc_mean':
                    lk[key]['cv', r['args']['shuffle_seed']] = float(x['value'])
        seeds = sorted({r['args']['shuffle_seed'] for r in leak})
        rows = []
        for (ck, i, a, layer), x in sorted(lk.items(), key=lambda kv: (kv[0][0], INPUTS.index(kv[0][1]), kv[0][2],
                                                                     LAYERS.index(kv[0][3]))):
            vals = [x[s] for s in seeds if s in x]
            mean = float(np.mean(vals))
            ok = LEAK_RANGE[0] <= mean <= LEAK_RANGE[1] and len(vals) == len(seeds)
            rows.append([ck, i, a, layer, *[f4(x[s]) if s in x else '—' for s in seeds], f4(mean),
                         f4(np.mean([x['cv', s] for s in seeds if ('cv', s) in x])), '通過' if ok else '**不通過**'])
        lines += table(['Checkpoint', '輸入', '屬性', '層', *[f'seed {s}' for s in seeds], 'val AUROC 平均',
                        'train CV AUROC 平均', '判定'], rows)
        lines.append('')

    def compare_table(ck, a, s, m):
        ins = [i for i in INPUTS if i in by[ck, a]]
        cs = [c for c in COMPARISONS if c[0] in ins and c[1] in ins]
        rows = []
        for layer in LAYERS:
            row = [layer]
            for i in ins:
                x = v[ck, i, a, layer, s, m]
                star = ' ★' if s == 'val' and m == 'auroc' and float(x['value']) >= TARGET else ''
                row.append(with_ci(x['value'], x['ci_low'], x['ci_high']) + star + c_mark(float(x['C'])))
            for later, earlier in cs:
                d = comps[ck, a, layer, s, m, f'{later} - {earlier}']
                lo, hi = float(d['ci_low']), float(d['ci_high'])
                row.append(with_ci(d['diff'], lo, hi, True) + (' ▲' if lo > 0 else ' ▼' if hi < 0 else ''))
            rows.append(row)
        return table(['層', *ins, *[f'{l} − {e}' for l, e in cs]], rows)

    def fit_table(ck, a):
        ins = [i for i in INPUTS if i in by[ck, a]]
        rows = []
        for layer in LAYERS:
            cvals, gaps = [], []
            for i in ins:
                t = lambda m: v[ck, i, a, layer, 'train', m]
                c = float(t('cv_auroc_mean')['C'])
                bad = int(float(t('cv_unconverged_folds')['value'])) + int(float(t('other_convergence_warnings')['value']))
                cvals.append(f'{c:g}{c_mark(c)}' + (' 未收斂' if bad else ''))
                gaps.append(f"{float(t('cv_auroc_mean')['value']) - float(v[ck, i, a, layer, 'val', 'auroc']['value']):+.4f}")
            rows.append([layer, *cvals, *gaps])
        return table(['層', *[f'C {i}' for i in ins], *[f'CV − val AUROC {i}' for i in ins]], rows)

    for ck in ckpts:
        lines += [f'## {label[ck]}', '']
        for a in [a for c, a in cells if c == ck]:
            for m in MAIN[::-1]:   # AUROC first: the comparison is read on it (§8.2)
                lines += [f'### {ck} × {a}：val {METRIC_NAMES[m]}', '', *compare_table(ck, a, 'val', m), '']
            lines += [f'### {ck} × {a}：選到的 C 與 train CV AUROC − val AUROC', '', *fit_table(ck, a), '']

    lines += ['## test（只報告，不判讀）', '']
    for ck, a in cells:
        for m in MAIN[::-1]:
            lines += [f'### {ck} × {a}：test {METRIC_NAMES[m]}', '', *compare_table(ck, a, 'test', m), '']

    path = os.path.join(args.probe_dir, 'tables.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'wrote {path} and comparisons.csv')


if __name__ == '__main__':
    main(parser.parse_args())
