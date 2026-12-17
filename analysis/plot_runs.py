"""Plot learning curves and timing of every run in experiments/.

Usage (from the repo root):
    python analysis/plot_runs.py            # all runs in experiments/
    python analysis/plot_runs.py n1 n2      # only runs whose folder name contains these strings

Reads per run: lc.csv (learning curve), log.sevenn (world size, batch times), input.yaml (batch_size per GPU).
Writes:
    analysis/learning_curves.png  validation (solid) and train (dotted) MAE vs structures seen
    analysis/timing.png           cumulative training time and throughput vs structures seen
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / 'experiments'
OUT = ROOT / 'analysis'

# Categorical slots in fixed order (validated default palette, light mode). A run keeps its colour
# through every figure: known names first, other runs take the next free slot in sorted order.
SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
KNOWN = ['test1g', 'n1', 'n2', 'n4']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'

METRICS = [('Energy_MAE', 'Energy MAE (eV/atom)'), ('Force_MAE', 'Force MAE (eV/Å)'),
           ('Stress_MAE', 'Stress MAE (kbar)')]


def hms(s):
    h, m, sec = s.split(':')
    return int(h) * 3600 + int(m) * 60 + float(sec)


def load_run(d):
    lc = pd.read_csv(d / 'lc.csv')
    log = (d / 'log.sevenn').read_text(errors='replace')
    m = re.search(r'total world size is (\d+)', log)
    world = int(m.group(1)) if m else 1
    bs = yaml.safe_load((d / 'input.yaml').read_text())['data']['batch_size']
    gbatch = bs * world
    # time per segment: "Batch N elapsed: h:mm:ss" = training since the previous record + this record's
    # validation and checkpoint writing (processing_by_batch.py: timer restarts after the checkpoint)
    seg = [(int(b), hms(t)) for b, t in re.findall(r'Batch (\d+) elapsed: ([\d:.]+)', log)]
    t = pd.DataFrame(seg, columns=['batch', 'sec'])
    if len(t):
        # a resumed leg starts its own log; keep the last record of each batch
        t = t.drop_duplicates('batch', keep='last').sort_values('batch')
        t['frames'] = t['batch'] * gbatch
        t['cum_h'] = t['sec'].cumsum() / 3600
        dframes = t['frames'].diff().fillna(t['frames'])
        t['throughput'] = dframes / t['sec']
    lc['frames'] = lc['batch'] * gbatch
    return {'lc': lc, 'time': t, 'world': world, 'gbatch': gbatch}


def colour_map(names):
    cmap, free = {}, list(SLOTS)
    for k in KNOWN:
        for n in names:
            if n not in cmap and (n == k or n.startswith(k + '_')):
                cmap[n] = free.pop(0) if free else '#9c9c9c'
    for n in sorted(names):
        if n not in cmap:
            cmap[n] = free.pop(0) if free else '#9c9c9c'
    return cmap


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color('#bbbbbb')
    ax.tick_params(colors=TEXT2)


def label(name, r):
    return f"{name} ({r['world']} GPU, batch {r['gbatch']})"


def main(filters):
    runs = {}
    for d in sorted(p for p in EXP.iterdir() if p.is_dir()):
        if filters and not any(f in d.name for f in filters):
            continue
        if (d / 'lc.csv').exists() and (d / 'log.sevenn').exists():
            runs[d.name] = load_run(d)
    if not runs:
        sys.exit('no runs with lc.csv and log.sevenn in experiments/')
    cmap = colour_map(list(runs))

    # learning curves: one panel per metric, validation solid, train dotted
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for (key, ylab), ax in zip(METRICS, axes):
        for name, r in runs.items():
            lc = r['lc']
            vcol = [c for c in lc.columns if c.endswith('_' + key) and 'valid' in c]
            tcol = [c for c in lc.columns if c == 'trainset_' + key]
            for c in vcol:
                ax.plot(lc['frames'], lc[c], color=cmap[name], lw=2, marker='o', ms=8,
                        mec='white', mew=2, label=label(name, r))
            for c in tcol:
                ax.plot(lc['frames'], lc[c], color=cmap[name], lw=2, ls=':', alpha=0.8)
        style(ax, 'structures seen', ylab)
    axes[0].plot([], [], color=TEXT2, lw=2, label='validation (solid)')
    axes[0].plot([], [], color=TEXT2, lw=2, ls=':', label='train (dotted)')
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle('SevenNet-l3i5 fine-tune on MPtrj: learning curves', color=TEXT)
    fig.savefig(OUT / 'learning_curves.png', dpi=150)

    # timing: two panels (no dual axis)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for name, r in runs.items():
        t = r['time']
        if not len(t):
            continue
        axes[0].plot([0, *t['frames']], [0, *(t['cum_h'] * 60)], color=cmap[name], lw=2, marker='o', ms=8,
                     mec='white', mew=2, label=label(name, r))
        axes[1].plot(t['frames'], t['throughput'], color=cmap[name], lw=2, marker='o', ms=8,
                     mec='white', mew=2, label=label(name, r))
    style(axes[0], 'structures seen', 'cumulative training time (min)')
    style(axes[1], 'structures seen', 'throughput (structures/s)')
    axes[1].set_ylim(bottom=0)
    if len(runs) > 1:
        axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    else:
        axes[0].set_title(label(*next(iter(runs.items()))), color=TEXT2, fontsize=10)
    fig.suptitle('Training time (sum of "Batch N elapsed" in log.sevenn: training + validation + checkpoints; no start-up)',
                 color=TEXT)
    fig.savefig(OUT / 'timing.png', dpi=150)

    for name, r in runs.items():
        t = r['time']
        tot = f"{t['sec'].sum():.1f} s, {t['frames'].iloc[-1] / t['sec'].sum():.0f} structures/s" if len(t) else '-'
        print(f"{name}: world {r['world']}, global batch {r['gbatch']}, {len(r['lc'])} lc rows, train time {tot}")


if __name__ == '__main__':
    main(sys.argv[1:])
