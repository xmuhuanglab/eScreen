"""Panel renderers for Extended Data Fig. 2.

Each renderer reads ONLY the generated Source Data workbook (pandas/openpyxl),
never raw cluster files. matplotlib Agg backend.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DEFAULT_WB = HERE / 'source_data' / 'Source_Data_Extended_Data_Fig02.xlsx'
RENDERS = HERE / 'renders'
RENDERS.mkdir(parents=True, exist_ok=True)


def _wb(path=None):
    return Path(path) if path else DEFAULT_WB


def _meta_dict(wb, panel):
    m = pd.read_excel(wb, sheet_name=f'{panel}_meta')
    return dict(zip(m['key'].astype(str), m['value'].astype(str)))


def _read_sheet(wb, name, **kw):
    return pd.read_excel(wb, sheet_name=name, **kw)


def render_ed2a(workbook_path=None, out_png=None):
    wb = _wb(workbook_path)
    df = _read_sheet(wb, 'ED2a_ratios')
    st = _read_sheet(wb, 'ED2a_stats')
    meta = _meta_dict(wb, 'ED2a')
    order = json.loads(meta['category_order'])
    hue_order = json.loads(meta['hue_order'])
    colors = {k.replace('color:', ''): str(v).strip("'\"") for k, v in meta.items() if k.startswith('color:')}

    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    # box plot
    data = [df.loc[df['category'] == c, 'ratio'].to_numpy() for c in order]
    box = ax.boxplot(data, positions=np.arange(1, len(order) + 1), widths=0.6,
                     patch_artist=True, showfliers=False, zorder=1,
                     boxprops=dict(facecolor='white', edgecolor='black', linewidth=1.0),
                     medianprops=dict(color='black', linewidth=1.2),
                     whiskerprops=dict(color='black', linewidth=1.0),
                     capprops=dict(color='black', linewidth=1.0))
    # deterministic strip offsets (faithful to hue-ordered seaborn stripplot)
    rng = np.random.default_rng(42)
    for j, c in enumerate(order, start=1):
        sub = df[df['category'] == c].copy()
        sub['hue_rank'] = sub['cell_line'].map({v: i for i, v in enumerate(hue_order)})
        sub = sub.sort_values('hue_rank')
        n = len(sub)
        # structured jitter: centred per cell line so all 22 points remain visible
        x = j + rng.uniform(-0.24, 0.24, size=n)
        ax.scatter(x, sub['ratio'], c=[colors.get(v, '#888888') for v in sub['cell_line']],
                   s=26, edgecolors='black', linewidths=0.4, alpha=0.85, zorder=3)

    # Mann-Whitney annotation brackets
    ymax = float(df['ratio'].max())
    positions = {c: i + 1 for i, c in enumerate(order)}
    y_base = ymax + 0.035
    for k, row in st.iterrows():
        cat = str(row['comparison']).replace('PLS vs ', '')
        x1, x2 = sorted([positions['PLS'], positions[cat]])
        y = y_base + 0.045 * k
        ax.plot([x1, x1, x2, x2], [y - 0.012, y, y, y - 0.012], color='black', lw=0.9)
        ax.text((x1 + x2) / 2, y + 0.005, str(row['significance']),
                ha='center', va='bottom', fontsize=9)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, fontsize=9)
    ax.set_ylabel('Ratio of cCREs', fontsize=9)
    ax.set_ylim(-0.02, y_base + 0.14)
    ax.set_title('a  ENCODE cCRE composition', loc='left', fontweight='bold', fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    out = Path(out_png) if out_png else RENDERS / 'ED2a.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return out


def render_ed2b(workbook_path=None, out_png=None):
    wb = _wb(workbook_path)
    df = _read_sheet(wb, 'ED2b_profiles')
    meta = _read_sheet(wb, 'ED2b_meta')
    fig, axes = plt.subplots(1, 4, figsize=(12, 2.7), dpi=150, sharex=True)
    marks = ['DNase', 'ATAC', 'H3K27ac', 'H3K4me3']
    for ax, mark in zip(axes, marks):
        sub = df[df['mark'] == mark].sort_values('offset_bp')
        x = sub['offset_bp'].to_numpy() / 1000.0
        ax.plot(x, sub['functional_signal'].to_numpy(), color='#F04E2A', lw=1.8, label='Functional CREs')
        ax.plot(x, sub['nonfunctional_signal'].to_numpy(), color='#7DB6DC', lw=1.8, label='Non-functional CREs')
        ax.axvline(0, color='#888888', ls='--', lw=0.7)
        ax.set_title(mark, fontsize=9)
        ax.set_xticks([-1, 0, 1])
        ax.set_xticklabels(['-1 kb', 'Center', '+1 kb'], fontsize=7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', labelsize=7)
        if ax == axes[0]:
            ax.set_ylabel('Mean bigWig signal', fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.10),
               ncol=2, frameon=False, fontsize=8)
    fig.suptitle('b  Normalized average signal around CRE centers (K562)',
                 x=0.02, ha='left', fontweight='bold', fontsize=10, y=1.18)
    fig.tight_layout()
    out = Path(out_png) if out_png else RENDERS / 'ED2b.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return out


def render_ed2c(workbook_path=None, out_png=None):
    wb = _wb(workbook_path)
    pts = _read_sheet(wb, 'ED2c_points')
    st = _read_sheet(wb, 'ED2c_stats')
    features = ['cons', 'eQTL', 'GWAS']
    labels = {'cons': 'DNA conservation', 'eQTL': 'eQTL', 'GWAS': 'GWAS'}
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), dpi=150, sharey=False)
    for ax, feat in zip(axes, features):
        sub = pts[pts['feature'] == feat]
        srow = st[st['feature'] == feat].iloc[0]
        x = [0, 1]
        means = [srow['functional_mean'], srow['nonfunctional_mean']]
        sems = [srow['functional_sem'], srow['nonfunctional_sem']]
        bars = ax.bar(x, means, width=0.52, color=['#F04E2A', '#7DB6DC'],
                      edgecolor='black', linewidth=0.7, zorder=1)
        ax.errorbar(x, means, yerr=sems, fmt='none', ecolor='black', capsize=3, lw=0.9, zorder=2)
        ax.scatter(np.full(len(sub), 0) + np.random.default_rng(7).uniform(-0.13, 0.13, len(sub)),
                   sub['functional_ratio'], s=14, color='#F04E2A', edgecolors='black',
                   linewidths=0.4, alpha=0.8, zorder=3)
        ax.scatter(np.full(len(sub), 1) + np.random.default_rng(8).uniform(-0.13, 0.13, len(sub)),
                   sub['nonfunctional_ratio'], s=14, color='#7DB6DC', edgecolors='black',
                   linewidths=0.4, alpha=0.8, zorder=3)
        p = float(srow['wilcoxon_p_value'])
        ax.text(0.5, 0.96, f'P = {p:.3g}', transform=ax.transAxes,
                ha='center', va='top', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(['Functional', 'Non-functional'], fontsize=7.5)
        ax.set_title(labels[feat], fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', labelsize=7)
        if feat == 'cons':
            ax.set_ylabel('Fraction above threshold', fontsize=8)
        else:
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    fig.suptitle('c  Enrichment for conservation, eQTL and GWAS (Wilcoxon paired by experiment)',
                 x=0.02, ha='left', fontweight='bold', fontsize=10, y=1.04)
    fig.tight_layout()
    out = Path(out_png) if out_png else RENDERS / 'ED2c.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return out


def render_ed2d(workbook_path=None, out_png=None):
    wb = _wb(workbook_path)
    df = _read_sheet(wb, 'ED2d_values')
    summary = _read_sheet(wb, 'ED2d_summary')
    metrics = ['AUROC', 'AUPRC']
    cats = ['All', 'No PLS']
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), dpi=150, sharey=True)
    point_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    for ax, metric in zip(axes, metrics):
        sub = df[df['metric'] == metric]
        cells = sub['cell_line'].unique().tolist()
        xi = np.arange(len(cats))
        for ci, cat in enumerate(cats):
            sm = summary[(summary['metric'] == metric) & (summary['category'] == cat)].iloc[0]
            ax.bar(ci, sm['mean_value'], width=0.55,
                   color=['#eb4d4b', '#f0932b'][ci], edgecolor='black', linewidth=0.7, zorder=1)
            vals = sub[sub['category'] == cat].sort_values('cell_line')['value'].to_numpy()
            jitter = (np.arange(len(vals)) - (len(vals) - 1) / 2) * 0.045
            ax.scatter(ci + jitter, vals, c=point_colors[:len(vals)], s=24, edgecolors='black',
                       linewidths=0.4, zorder=3)
            ax.text(ci, 0.92, f"{sm['mean_value']:.3f}",
                    ha='center', va='top', fontsize=9, fontweight='bold')
        ax.set_xticks(xi)
        ax.set_xticklabels(cats, fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.set_title(metric, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Performance', fontsize=9)
    fig.suptitle('d  All vs No PLS across five cell lines',
                 x=0.02, ha='left', fontweight='bold', fontsize=10, y=1.02)
    fig.tight_layout()
    out = Path(out_png) if out_png else RENDERS / 'ED2d.png'
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return out


RENDERERS = {
    'a': render_ed2a, 'ed2a': render_ed2a, 'ED2a': render_ed2a,
    'b': render_ed2b, 'ed2b': render_ed2b, 'ED2b': render_ed2b,
    'c': render_ed2c, 'ed2c': render_ed2c, 'ED2c': render_ed2c,
    'd': render_ed2d, 'ed2d': render_ed2d, 'ED2d': render_ed2d,
}


def render_panel(panel_id, workbook_path=None, out_png=None):
    key = str(panel_id).replace('02', '').upper() if '02' in str(panel_id) else str(panel_id)
    if key not in RENDERERS:
        key = str(panel_id).lower()
    fn = RENDERERS.get(key) or RENDERERS.get(str(panel_id))
    if fn is None:
        raise ValueError(f'Unknown panel_id: {panel_id}')
    return fn(workbook_path=workbook_path, out_png=out_png)


if __name__ == '__main__':
    for p in ['ED2a', 'ED2b', 'ED2c', 'ED2d']:
        print('rendered', render_panel(p))
