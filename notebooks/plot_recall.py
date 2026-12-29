"""Reproducible static research figures from the exported recall summary CSV."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
pd.options.mode.string_storage = 'python'

ORDER = ['kmeans', 'herding', 'kcenter', 'kmedoids']
NAMES = {'kmeans': 'K-means', 'herding': 'Herding', 'kcenter': 'K-center', 'kmedoids': 'K-medoids'}
COLORS = {'kmeans': '#0072B2', 'herding': '#D55E00', 'kcenter': '#009E73', 'kmedoids': '#CC79A7'}
MARKERS = {'kmeans': 'o', 'herding': 's', 'kcenter': '^', 'kmedoids': 'D'}


def validate(table):
    required = ['bank', 'n', 'score', 'beta', 'noise', 'read', 'tested_rows', 'complete',
                'top1_row', 'target_weight', 'relative_l2', 'within_tolerance']
    if not set(required).issubset(table):
        raise ValueError('Missing required recall columns')
    complete = table.complete.astype(str).str.lower().eq('true')
    if not complete.all() or not table.tested_rows.eq(table.n).all():
        raise ValueError('Only fully evaluated conditions may be plotted')
    keys = ['bank', 'n', 'score', 'beta', 'noise', 'read']
    if table.duplicated(keys).any():
        raise ValueError('Duplicate experimental conditions; do not silently average')
    if table.score.unique().tolist() != ['centered_cosine']:
        raise ValueError('This figure set expects one centered-cosine experiment')
    for name in ORDER:
        if table.loc[table.bank.eq(name), 'n'].unique().tolist() != [80]:
            raise ValueError(f'{name} must contain the declared 80-vector bank')


def style_axis(ax, percent=False):
    ax.grid(alpha=.2, linewidth=.7)
    ax.set_axisbelow(True)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(-.025, 1.025)


def bank_lines(ax, frame, x, metric):
    for name in ORDER:
        values = frame[frame.bank.eq(name)].sort_values(x)
        if values[x].duplicated().any():
            raise ValueError('Figure filter contains more than one condition per x value')
        ax.plot(values[x], values[metric], label=NAMES[name], color=COLORS[name],
                marker=MARKERS[name], markersize=5, linewidth=1.8)


def legend(fig):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .925), ncol=4, frameon=False)


def footnote(fig, text):
    fig.text(.5, .015, text, ha='center', va='bottom', fontsize=9, color='#52525B')


def create_figures(table, output):
    banks = table[table.bank.isin(ORDER)]
    # Figure 1: four scientifically distinct endpoints at a fixed beta/read.
    panel = banks[banks.beta.eq(200) & banks.read.eq(3)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle('Frozen memory self-recall under noisy cues', fontsize=18, y=.985)
    fig.text(.5, .947, '80 memories per method  |  beta = 200  |  read 3', ha='center', color='#52525B')
    specs = [('top1_row', 'Correct stored-row selection', True),
             ('target_weight', 'Mean attention on the target row', True),
             ('relative_l2', 'Mean relative L2 reconstruction error', False),
             ('within_tolerance', 'Reconstruction within relative L2 = 0.001', True)]
    for ax, (metric, title, percent) in zip(axes.flat, specs):
        bank_lines(ax, panel, 'noise', metric)
        ax.set_title(title, loc='left', fontsize=11, pad=10)
        ax.set_xlabel('Initial cue noise / target L2 norm')
        ax.set_xticks([0, .15, .35])
        style_axis(ax, percent)
        if metric == 'relative_l2':
            ax.set_yscale('log'); ax.set_ylabel('Relative L2 error (log scale; lower is better)')
        else:
            ax.set_ylabel('Fraction (higher is better)')
    legend(fig)
    footnote(fig, 'Each bank recalls its own stored vectors. K-means stores synthetic centroids. Single exported run; no uncertainty estimates.')
    fig.tight_layout(rect=(.025, .055, .99, .875))
    yield '01_memory_comparison', fig

    # Figure 2: attention identity and vector error can move differently.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6))
    fig.suptitle('What changes with repeated reads?', fontsize=18, y=.985)
    fig.text(.5, .947, '80 memories per method  |  beta = 200  |  noise fixed within each column', ha='center', color='#52525B')
    for column, noise in enumerate([0, .15, .35]):
        frame = banks[banks.beta.eq(200) & np.isclose(banks.noise, noise)]
        for row, metric in enumerate(['top1_row', 'relative_l2']):
            ax = axes[row, column]
            bank_lines(ax, frame, 'read', metric)
            ax.set_xticks([1, 2, 3]); ax.set_xlabel('Read step')
            if row == 0:
                ax.set_title(f'Relative cue noise = {noise:g}', fontsize=12)
                style_axis(ax, True)
                if column == 0: ax.set_ylabel('Correct stored-row selection')
            else:
                style_axis(ax); ax.set_yscale('log')
                if column == 0: ax.set_ylabel('Mean relative L2 error (log scale)')
    legend(fig)
    footnote(fig, 'Returned vectors become the next queries. Original memory values and the full-training center remain fixed.')
    fig.tight_layout(rect=(.02, .055, .99, .875))
    yield '02_repeated_reads', fig

    # Figure 3: annotate values so very high row accuracy is not mistaken for reconstruction.
    exact = banks[banks.noise.eq(0) & banks.read.eq(3)]
    betas = sorted(exact.beta.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.suptitle('Exact cues: beta controls selection and reconstruction', fontsize=17, y=.98)
    for ax, metric, title in zip(axes, ['top1_row', 'relative_l2'],
                                  ['Correct stored-row selection (%)', 'Mean relative L2 error (log color scale)']):
        values = exact.pivot(index='bank', columns='beta', values=metric).reindex(index=ORDER, columns=betas).to_numpy()
        if not np.isfinite(values).all(): raise ValueError('Missing heatmap conditions')
        if metric == 'top1_row':
            shown = values*100
            im = ax.imshow(shown, cmap='Blues', vmin=0, vmax=100, aspect='auto')
        else:
            shown = np.maximum(values, 1e-8)
            im = ax.imshow(shown, cmap='magma_r', norm=LogNorm(vmin=1e-8, vmax=1), aspect='auto')
        for i in range(len(ORDER)):
            for j in range(len(betas)):
                rgba = im.cmap(im.norm(shown[i, j]))
                brightness = .2126*rgba[0] + .7152*rgba[1] + .0722*rgba[2]
                label = f'{values[i,j]*100:.1f}' if metric == 'top1_row' else f'{values[i,j]:.1e}'
                ax.text(j, i, label, ha='center', va='center', fontsize=8.5,
                        color='white' if brightness < .55 else '#111111')
        ax.set_xticks(range(len(betas)), [f'{b:g}' for b in betas])
        ax.set_yticks(range(len(ORDER)), [NAMES[n] for n in ORDER])
        ax.set_xlabel('Beta'); ax.set_title(title, fontsize=11, pad=12)
        fig.colorbar(im, ax=ax, fraction=.045, pad=.04)
    footnote(fig, '80 memories per method; exact cue; read 3. Reconstruction uses original vector values. Single exported run.')
    fig.tight_layout(rect=(.01, .075, .99, .91), w_pad=3)
    yield '03_beta_sensitivity', fig

    # Figure 4: nested original-bank counts are kept out of the 80-row comparison.
    original = table[table.bank.eq('original') & table.noise.eq(0)]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.8))
    fig.suptitle('Original embeddings: nested-bank size sweep', fontsize=18, y=.985)
    fig.text(.5, .947, f'Exact cues  |  Nested original banks up to N={int(original.n.max()):,}', ha='center', color='#52525B')
    palette = plt.colormaps['viridis'](np.linspace(.05, .9, len(betas)))
    sizes = sorted(original.n.unique())
    for column, read in enumerate([1, 2, 3]):
        for row, metric in enumerate(['top1_row', 'relative_l2']):
            ax = axes[row, column]
            for color, beta in zip(palette, betas):
                frame = original[original.beta.eq(beta) & original.read.eq(read)].sort_values('n')
                vals = frame[metric].to_numpy()
                if row == 1: vals = np.maximum(vals, 1e-10)
                ax.plot(frame.n, vals, color=color, marker='o', markersize=4, label=f'beta = {beta:g}')
            ax.set_xscale('log'); ax.set_xticks(sizes, [str(s) for s in sizes]); ax.set_xlabel('Stored vectors N (log scale)')
            if row == 0:
                ax.set_title(f'Read {read}'); style_axis(ax, True)
                if column == 0: ax.set_ylabel('Correct stored-row selection')
            else:
                style_axis(ax); ax.set_yscale('log')
                if column == 0: ax.set_ylabel('Mean relative L2 error (log scale)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .925), ncol=6, frameon=False)
    footnote(fig, 'Correct first-read selection with an exact cue can coexist with a mixed returned vector. Error values below 1e-10 are plotted at 1e-10.')
    fig.tight_layout(rect=(.02, .055, .99, .875))
    yield '04_original_bank_scaling', fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.csv)
    validate(table)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'medium', 'figure.facecolor': 'white',
                         'savefig.facecolor': 'white', 'svg.fonttype': 'none',
                         'pdf.fonttype': 42})
    if args.csv.resolve() != (args.output/'summary.csv').resolve():
        shutil.copyfile(args.csv, args.output/'summary.csv')
    with PdfPages(args.output/'recall_figures.pdf') as pdf:
        for name, fig in create_figures(table, args.output):
            fig.savefig(args.output/f'{name}.png', dpi=200)
            fig.savefig(args.output/f'{name}.svg')
            pdf.savefig(fig)
            plt.close(fig)
            print('Saved:', name)
    selected = table[table.bank.isin(ORDER) & table.beta.eq(200) & table.read.eq(3)].sort_values(['noise', 'bank'])
    selected.to_csv(args.output/'beta200_read3.csv', index=False)
    manifest = {'input_sha256': hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                'rows': len(table), 'complete_rows': int(table.complete.sum()),
                'scope': f'Original banks up to N={int(table[table.bank.eq("original")].n.max()):,}; four 80-vector representative banks; single exported run',
                'uncertainty': 'Not available: CSV contains aggregate means with no replicate-level samples',
                'selection': 'Beta 200/read 3 shown descriptively, not selected through validation',
                'figures': 4}
    (args.output/'figure_provenance.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf8')
    (args.output/'README.md').write_text('''# Recall figures

Four figure sets, exported as PNG, editable SVG, and one combined PDF.

1. Memory comparison: noise response at beta 200, read 3.
2. Repeated reads: row-selection accuracy and reconstruction at beta 200.
3. Beta sensitivity: exact cues, read 3, four 80-row banks.
4. Original-bank scaling: exact cues, all beta values, reads 1 to 3.

The copied summary.csv is the sole plotted data source. Only complete summary rows are plotted. Check figure_provenance.json for the
actual maximum original-bank size and input file identity.
Methods recall their own stored sets, so this is not a paired test on identical
original examples. K-means stores synthetic centroids. No confidence intervals
are available from this single aggregate CSV. Beta 200 is shown descriptively,
not as a validated optimal beta. Reconstruction tolerance 0.001 comes from the
experiment defaults; it is not encoded separately in the CSV.

Rerun with:

```bash
python plot_recall.py summary.csv --output .
```

Requires numpy, pandas, matplotlib. See figure_provenance.json for input hash.
''', encoding='utf8')


if __name__ == '__main__':
    main()
