"""Collect the attribute-probe outputs (DeepLabv3+/probe.py) into Markdown tables for results_probe.md.

Reads every <probe_dir>/<run>/results.csv, diffs.csv and args.json, the features npz and BDA medians those
runs used, and the probe lines of outputs/deeplabv3plus/runs.txt, and writes <probe_dir>/tables.md.
Run from the repo root:
  .venv/Scripts/python.exe scripts/summarize_probe.py [--probe_dir outputs/deeplabv3plus/probe]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DLV3 = os.path.join(REPO, 'DeepLabv3+')
sys.path.insert(0, DLV3)
from datasets.dataset_fairseg import ATTRS, GROUP_NAMES   # noqa: E402
from probe import DIFF_LEVEL, LAYERS, SPLITS                # noqa: E402

LEAK_RANGE = (0.42, 0.58)   # spec_probe §9: mean val AUROC over the 5 shuffle seeds, per layer

parser = argparse.ArgumentParser()
parser.add_argument('--probe_dir', default=os.path.join(REPO, 'outputs', 'deeplabv3plus', 'probe'))
parser.add_argument('--runs', default=os.path.join(REPO, 'outputs', 'deeplabv3plus', 'runs.txt'))


def from_dlv3(path):
    """Paths in args.json are relative to DeepLabv3+/, where probe.py runs."""
    return os.path.normpath(os.path.join(DLV3, path))


def load_runs(probe_dir):
    runs = []
    for args_path in sorted(glob.glob(os.path.join(probe_dir, '*', 'args.json'))):
        d = os.path.dirname(args_path)
        with open(args_path, encoding='utf-8') as f:
            args = json.load(f)
        with open(os.path.join(d, 'results.csv'), encoding='utf-8') as f:
            results = list(csv.DictReader(f))
        with open(os.path.join(d, 'diffs.csv'), encoding='utf-8') as f:
            diffs = list(csv.DictReader(f))
        name = os.path.splitext(os.path.basename(args['features_meta']['checkpoint']))[0]
        runs.append({'dir': os.path.basename(d), 'args': args, 'name': name, 'epoch': args['features_meta']['epoch'],
                     'results': results, 'diffs': diffs})
    return runs


def f4(v):
    return f'{float(v):.4f}'


def with_ci(v, lo, hi, signed=False):
    s = '+.4f' if signed else '.4f'
    c = '+.3f' if signed else '.3f'
    return f'{float(v):{s}} [{float(lo):{c}}, {float(hi):{c}}]'


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return out


def run_log(path):
    """Probe lines of runs.txt: tag -> {commit, dirty, started, exit, finished}."""
    if not os.path.exists(path):
        return []
    rows, open_ = [], {}
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.match(r'(\S+) commit (\w+)( \(uncommitted changes\))?  started (.*?)  cmd: ', line)
            if m and m.group(1).startswith('probe'):
                open_[m.group(1)] = {'tag': m.group(1), 'commit': m.group(2)[:7], 'dirty': bool(m.group(3)),
                                     'started': m.group(4).strip(), 'exit': '', 'finished': ''}
                rows.append(open_[m.group(1)])
            m = re.match(r'(\S+) exit (\d+)  finished (.*)$', line)
            if m and m.group(1) in open_:
                open_[m.group(1)].update(exit=m.group(2), finished=m.group(3).strip())
            m = re.match(r'(\S+) crashed  (.*?\d{4})  ', line)   # hand-written after a machine crash (12/14)
            if m and m.group(1) in open_:
                open_[m.group(1)].update(exit='crashed', finished=m.group(2).strip())
    return rows


def median_check(run):
    """Max |our val median - bda.py median| and the val bits that differ, recomputed from the saved files."""
    with np.load(from_dlv3(run['args']['features'])) as f:
        val, codes = f['val_layer4'], f['val_attrs'][:, ATTRS.index('ethnicity')]
    with np.load(os.path.join(run['probe_dir'], run['dir'], 'medians.npz')) as f:
        med = f['ethnicity_layer4']
    ref = np.load(from_dlv3(run['args']['bda_medians']))
    val = val[codes != -1]
    return float(np.abs(med - ref).max()), int(((val > med) != (val > ref)).sum()), val.size


def group_counts(features_path):
    rows = []
    with np.load(features_path) as f:
        attrs = {s: f[f'{s}_attrs'] for s in SPLITS}
    for j, attr in enumerate(ATTRS):
        for k, g in list(enumerate(GROUP_NAMES[attr])) + [(-1, 'Unknown')]:
            n = [int((attrs[s][:, j] == k).sum()) for s in SPLITS]
            if k != -1 or any(n):
                rows.append([attr, g, *[f'{x:,}' for x in n]])
    return rows


def main(args):
    runs = load_runs(args.probe_dir)
    if not runs:
        sys.exit(f'no probe runs (args.json) under {args.probe_dir}')
    for r in runs:
        r['probe_dir'] = args.probe_dir
    real = [r for r in runs if r['args']['shuffle_seed'] is None]
    leak = [r for r in runs if r['args']['shuffle_seed'] is not None]
    label = lambda r: f"{r['name']}（epoch {r['epoch']}）"
    rel = os.path.relpath(args.probe_dir, REPO).replace('\\', '/')
    lines = ['# Probe tables', '', f'由 `scripts/summarize_probe.py` 從 `{rel}` 產生。', '']

    log_rows = run_log(args.runs)
    lines += ['## 執行紀錄（runs.txt）', '']
    lines += table(['標籤', 'commit', '未 commit 的修改', 'exit', '開始', '結束'],
                   [[x['tag'], x['commit'], '有' if x['dirty'] else '無', x['exit'] or '（沒有紀錄）', x['started'],
                     x['finished']] for x in log_rows]) if log_rows else ['（runs.txt 沒有 probe 的紀錄）']
    lines.append('')

    checked = [r for r in runs if r['args'].get('bda_medians')]
    lines += ['## Median 檢查（ethnicity layer4，spec §6）', '']
    rows = []
    for r in checked:
        diff, bits, total = median_check(r)
        rows.append([r['dir'], label(r), os.path.relpath(from_dlv3(r['args']['bda_medians']), REPO).replace('\\', '/'),
                     f'{diff:.3g}', f'{bits:,} / {total:,}'])
    lines += table(['輸出資料夾', 'Checkpoint', 'BDA medians', '最大差距', 'val 不同的位元'], rows) if rows else ['（沒有）']
    lines.append('')

    lines += ['## 樣本數', '', '所有 checkpoint 用同一份清單，張數相同。', '']
    lines += table(['屬性', '族群', 'train', 'val', 'test'], group_counts(from_dlv3(runs[0]['args']['features'])))
    lines.append('')

    if leak:
        lines += [f'## 洩漏檢查（打亂 train 標籤，spec §9）', '',
                  f'每層 5 個 seed 的 val AUROC 平均要在 [{LEAK_RANGE[0]}, {LEAK_RANGE[1]}]。', '']
        by = defaultdict(dict)
        for r in leak:
            for x in r['results']:
                if x['split'] == 'val' and x['metric'] == 'auroc':
                    by[r['name'], x['attribute'], x['layer']][r['args']['shuffle_seed']] = float(x['value'])
                if x['split'] == 'train' and x['metric'] == 'cv_auroc_mean':
                    by[r['name'], x['attribute'], x['layer']]['cv', r['args']['shuffle_seed']] = float(x['value'])
        seeds = sorted({r['args']['shuffle_seed'] for r in leak})
        rows = []
        for (name, attr, layer), v in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], LAYERS.index(kv[0][2]))):
            vals = [v[s] for s in seeds if s in v]
            cvs = [v['cv', s] for s in seeds if ('cv', s) in v]
            mean = float(np.mean(vals))
            ok = LEAK_RANGE[0] <= mean <= LEAK_RANGE[1] and len(vals) == len(seeds)
            rows.append([name, attr, layer, *[f4(v[s]) if s in v else '—' for s in seeds], f4(mean),
                         f4(np.mean(cvs)), '通過' if ok else '**不通過**'])
        lines += table(['Checkpoint', '屬性', '層', *[f'seed {s}' for s in seeds], 'val AUROC 平均',
                        'train CV AUROC 平均', '判定'], rows)
        lines.append('')

    for attr in ATTRS:
        rs = [r for r in real if any(x['attribute'] == attr for x in r['results'])]
        if not rs:
            continue
        names = GROUP_NAMES[attr]
        chance = 1 / len(names)
        lines += [f'## {attr}', '']
        main_rows, diff_rows, shift_rows, group_rows, decisions = [], [], [], [], []
        for r in rs:
            v = {(x['layer'], x['split'], x['metric']): x for x in r['results'] if x['attribute'] == attr}
            for layer in LAYERS:
                g = lambda s, m: v[layer, s, m]
                ba, au = g('val', 'balanced_accuracy'), g('val', 'auroc')
                info = float(au['ci_low']) > 0.5 and float(ba['ci_low']) > chance
                cv = f"{f4(g('train', 'cv_auroc_mean')['value'])} ± {float(g('train', 'cv_auroc_sd')['value']):.4f}"
                main_rows.append([label(r), layer, with_ci(ba['value'], ba['ci_low'], ba['ci_high']),
                                  with_ci(au['value'], au['ci_low'], au['ci_high']), '✓' if info else '—',
                                  *[with_ci(g('test', m)['value'], g('test', m)['ci_low'], g('test', m)['ci_high'])
                                    for m in ('balanced_accuracy', 'auroc')], cv, f"{float(au['C']):g}"])
                shift_rows.append([label(r), layer, f"{float(g('train', 'cv_auroc_mean')['value']) - float(au['value']):+.4f}",
                                   *[f4(g(s, 'ones_shift')['value']) for s in SPLITS]])
                group_rows.append([label(r), layer, *[f4(g('val', f'recall_{n}')['value']) for n in names],
                                   *([f4(g('val', f'auroc_ovr_{n}')['value']) for n in names] if len(names) > 2 else [])])
            d = {(x['layer'], x['split'], x['metric']): x for x in r['diffs'] if x['attribute'] == attr}
            cands = []
            for layer in LAYERS:
                if layer == 'layer4':
                    continue
                cell = lambda s, m: with_ci(d[layer, s, m]['diff'], d[layer, s, m]['ci_low'], d[layer, s, m]['ci_high'], True)
                cand = float(d[layer, 'val', 'auroc']['ci_low']) > 0
                if cand:
                    cands.append((float(d[layer, 'val', 'auroc']['diff']), layer))
                diff_rows.append([label(r), layer, cell('val', 'auroc'), cell('val', 'balanced_accuracy'),
                                  cell('test', 'auroc'), cell('test', 'balanced_accuracy'), '**候選**' if cand else '—'])
            decisions.append(f'- {label(r)}：' + (f'候選 {", ".join(l for _, l in sorted(cands, reverse=True))}；'
                                                  f'差距最大的是 **{max(cands)[1]}**（val ΔAUROC {max(cands)[0]:+.4f}）'
                                                  if cands else '沒有任何層的 val ΔAUROC 下界 > 0，維持 layer4'))
        lines += [f'### {attr}：各層分數', '',
                  f'95% CI。「有資訊」= val AUROC 下界 > 0.5 且 val balanced accuracy 下界 > {chance:.3g}（spec §8.4）。', '']
        lines += table(['Checkpoint', '層', 'val balanced acc.', 'val AUROC', '有資訊', 'test balanced acc.', 'test AUROC',
                        'train CV AUROC', 'C'], main_rows)
        lines += ['', f'### {attr}：各層 − layer4（{DIFF_LEVEL * 100:g}% CI，成對 bootstrap）', '']
        lines += table(['Checkpoint', '層', 'val ΔAUROC', 'val Δbalanced acc.', 'test ΔAUROC', 'test Δbalanced acc.',
                        '候選（val ΔAUROC 下界 > 0）'], diff_rows)
        lines += ['', *decisions, '', f'### {attr}：轉移（spec §8.4）', '']
        lines += table(['Checkpoint', '層', 'train CV − val AUROC', 'ones_shift train', 'ones_shift val', 'ones_shift test'],
                       shift_rows)
        lines += ['', f'### {attr}：val 各族群', '']
        lines += table(['Checkpoint', '層', *[f'recall {n}' for n in names],
                        *([f'OvR AUROC {n}' for n in names] if len(names) > 2 else [])], group_rows)
        lines.append('')

    out = os.path.join(args.probe_dir, 'tables.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'wrote {out}')


if __name__ == '__main__':
    main(parser.parse_args())
