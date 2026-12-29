"""Render Extended Data Fig. 3 from its standardized Source Data workbook only.

The four numeric panels follow the published visual grammar:
  a  five side-by-side horizontal stacked chromosome bars (U / NF / F);
  b  stacked vertical bars for retained positive and negative observations;
  c  four feature panels of paired orange (positive) / blue (negative) boxplots;
  e  pale-blue AUROC and pale-orange AUPRC bars with per-cell markers, SEM and
     the published three-decimal mean labels.

The workbook is the only input read at render time.  ED3d was a summary table in
the published figure and, per the revision request, is intentionally not drawn.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
DEFAULT_WB = REPRO / "source_data" / "Source_Data_Extended_Data_Fig03.xlsx"

# Published left-to-right orders (verified against the original page-40 figure).
A_ORDER = ["K562", "HepG2", "hPSC", "A375", "HT29"]
BC_ORDER = ["K562", "HepG2", "HT29", "hPSC", "A375"]
DE_ORDER = ["A375", "HT29", "HepG2", "K562", "hPSC"]
TRACKS = ["ATAC", "H3K4me3", "H3K27ac", "GC"]
STRATEGIES = [f"S{i}" for i in range(1, 8)]

# Colours sampled from the original rasterized page at 4x (see report provenance).
COL_A = {"U": "#9FA1A0", "NF": "#3B82C4", "F": "#E9481A"}
COL_B = {"negative": "#6E99D0", "positive": "#EE723E"}
COL_C = {"positive": "#EF8553", "negative": "#83A5D5"}
COL_E = {
    "AUROC": {"bar": "#A3C9DC", "marker": "#3877AD"},
    "AUPRC": {"bar": "#F5BA6E", "marker": "#D63523"},
}
MARKERS = {"K562": "o", "HepG2": "s", "HT29": "^", "hPSC": "D", "A375": "P"}
# Fixed horizontal offsets (in x-axis units) reproduce the compact, slightly
# jittered strip of the five cell-line markers centred on each published bar.
MARKER_DX = {"K562": -0.19, "HepG2": -0.055, "HT29": 0.02, "hPSC": 0.088, "A375": 0.20}
MARKER_MS = {"K562": 9.5, "HepG2": 10.5, "HT29": 12.5, "hPSC": 12.5, "A375": 12.0}


def load(wb_path: Path, sheet: str) -> pd.DataFrame:
    return pd.read_excel(wb_path, sheet_name=sheet, engine="openpyxl")


def _plain_axes(ax, *, left_bottom=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if left_bottom:
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#333333")
            ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors="#222222")


def _render_ed3a(wb_path: Path, out_png: Path):
    """Five side-by-side chromosome plots, each with 24 horizontal stacked bars."""
    df = load(wb_path, "ED3a_chromosome_counts")
    totals = load(wb_path, "ED3a_totals").set_index("cell_type")
    chroms = [f"chr{i}" for i in range(1, 23)] + ["chrX", "chrY"]
    fig, axes = plt.subplots(1, 5, figsize=(13.2, 4.55), dpi=180, sharey=True)
    y = np.arange(len(chroms))
    for ci, (ax, cl) in enumerate(zip(axes, A_ORDER)):
        d = df[df["cell_type"] == cl].set_index("chromosome").loc[chroms]
        # U is the left grey segment, NF the central blue segment, F the orange tip.
        ax.barh(y, d["U"], height=0.86, color=COL_A["U"], edgecolor="none", label="Unperturbed")
        ax.barh(y, d["NF"], left=d["U"], height=0.86, color=COL_A["NF"], edgecolor="none", label="Non-functional")
        ax.barh(y, d["F"], left=d["U"] + d["NF"], height=0.86, color=COL_A["F"], edgecolor="none", label="Functional")
        ax.set_ylim(len(chroms) - 0.4, -0.6)  # chr1 at the top, chrY at the bottom
        ax.set_xlim(0, float(d[["U", "NF", "F"]].sum(axis=1).max()) * 1.05)
        ax.set_xticks([0, 40000, 80000], ["0", "40,000", "80,000"])
        ax.tick_params(axis="x", labelsize=8.2, length=3, width=0.8, pad=2)
        _plain_axes(ax)
        t = totals.loc[cl]
        ax.set_title(f"F={int(t['F']):,}  NF={int(t['NF']):,}  T={int(t['T']):,}", fontsize=8.3, pad=10, color="#222222")
        ax.set_xlabel(cl, fontsize=10, labelpad=6)
        if ci == 0:
            ax.set_yticks(y, [c.replace("chr", "") for c in chroms])
            ax.tick_params(axis="y", labelsize=8, length=0, pad=3)
            ax.set_ylabel("Chromosome", fontsize=10, labelpad=6)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
    handles = [Patch(facecolor=COL_A["U"], label="Unperturbed"),
               Patch(facecolor=COL_A["NF"], label="Non-functional"),
               Patch(facecolor=COL_A["F"], label="Functional")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.525, 0.985), ncol=3,
               frameon=False, fontsize=9.5, handlelength=1.3, handleheight=0.9, columnspacing=1.35)
    fig.text(0.018, 0.955, "a", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.subplots_adjust(left=0.073, right=0.992, bottom=0.155, top=0.775, wspace=0.105)
    return fig


def _render_ed3b(wb_path: Path, out_png: Path):
    """Stacked vertical bars: blue negative observations below orange positives."""
    df = load(wb_path, "ED3b_retained_counts").set_index("cell_type").loc[BC_ORDER]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=180)
    x = np.arange(len(BC_ORDER))
    neg = df["negative"].to_numpy(float)
    pos = df["positive"].to_numpy(float)
    ax.bar(x, neg, width=0.80, color=COL_B["negative"], edgecolor="none", label="negative")
    ax.bar(x, pos, width=0.80, bottom=neg, color=COL_B["positive"], edgecolor="none", label="positive")
    for i, (n, p) in enumerate(zip(neg, pos)):
        ax.text(i, n / 2.0, f"{int(n):,}", ha="center", va="center", fontsize=10.2, color="#222222")
        ax.text(i, n + p / 2.0, f"{int(p):,}", ha="center", va="center", fontsize=10.2, color="#222222")
    ax.set_xticks(x, BC_ORDER)
    ax.tick_params(axis="x", labelsize=10.5, length=3)
    ax.set_ylim(0, 70000)
    ax.set_yticks([10000, 30000, 50000, 70000], ["10,000", "30,000", "50,000", "70,000"])
    ax.tick_params(axis="y", labelsize=10.2, length=3.5, width=0.9, pad=3)
    ax.set_ylabel("Count", fontsize=11.5, labelpad=6)
    ax.set_title("Sample number by RRA Threshold\n(after down-sampling)", fontsize=11.5, pad=9, color="#222222")
    _plain_axes(ax)
    handles = [Patch(facecolor=COL_B["positive"], label="positive"),
               Patch(facecolor=COL_B["negative"], label="negative")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.955, 0.945), frameon=False,
              fontsize=10.8, handlelength=1.45, handleheight=0.72, labelspacing=0.55, borderaxespad=0.0)
    fig.text(0.028, 0.955, "b", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.subplots_adjust(left=0.165, right=0.975, bottom=0.145, top=0.845)
    return fig


def _read_boxplot_series(wb_path: Path):
    """One streaming pass over the four 207,313-row feature sheets."""
    wb_ro = openpyxl.load_workbook(wb_path, read_only=True, data_only=True)
    series = {}
    for track in TRACKS:
        ws = wb_ro[f"ED3c_{track}"]
        rows = ws.iter_rows(min_row=2, values_only=True)
        for cl in BC_ORDER:
            series[(cl, "positive", track)] = []
            series[(cl, "negative", track)] = []
        for cl, label, _idx, val in rows:
            if cl in BC_ORDER and val is not None:
                series[(cl, label, track)].append(float(val))
    wb_ro.close()
    return series


def _render_ed3c(wb_path: Path, out_png: Path):
    """Four side-by-side feature panels of paired positive/negative boxplots."""
    series = _read_boxplot_series(wb_path)
    titles = {"ATAC": "ATAC Distribution", "H3K4me3": "H3K4me3 Distribution",
              "H3K27ac": "H3K27ac Distribution", "GC": "GC Distribution"}
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.75), dpi=180)
    for ax, track in zip(axes, TRACKS):
        data, positions, facecolors = [], [], []
        for i, cl in enumerate(BC_ORDER):
            data.append(np.asarray(series[(cl, "positive", track)], dtype=float))
            positions.append(i - 0.19)
            facecolors.append(COL_C["positive"])
            data.append(np.asarray(series[(cl, "negative", track)], dtype=float))
            positions.append(i + 0.19)
            facecolors.append(COL_C["negative"])
        bp = ax.boxplot(data, positions=positions, widths=0.355, whis=1.5, showfliers=False,
                        patch_artist=True, manage_ticks=False,
                        boxprops=dict(linewidth=0.7, edgecolor="#777777"),
                        whiskerprops=dict(color="#8C8C8C", linewidth=0.85),
                        capprops=dict(color="#8C8C8C", linewidth=0.85),
                        medianprops=dict(color="#222222", linewidth=1.25))
        for patch, color in zip(bp["boxes"], facecolors):
            patch.set_facecolor(color)
            patch.set_edgecolor("#777777")
        ax.set_xlim(-0.62, len(BC_ORDER) - 0.38)
        ax.set_xticks(np.arange(len(BC_ORDER)), BC_ORDER, rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", labelsize=10.5, length=3)
        ax.tick_params(axis="y", labelsize=9.8, length=3, pad=2)
        ax.set_title(titles[track], fontsize=11.5, pad=10, color="#222222")
        _plain_axes(ax)
    fig.text(0.016, 0.955, "c", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.subplots_adjust(left=0.055, right=0.992, bottom=0.25, top=0.80, wspace=0.31)
    return fig


def _render_ed3e(wb_path: Path, out_png: Path):
    """Paired pale-blue/pale-orange bars with five per-cell markers and SEM."""
    tables = {"AUROC": load(wb_path, "ED3e_auroc"), "AUPRC": load(wb_path, "ED3e_auprc")}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.15), dpi=180)
    x = np.arange(len(STRATEGIES))
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        df = tables[metric]
        cols = COL_E[metric]
        means = df.groupby("Strategy")["mean_full_precision"].first().loc[STRATEGIES].to_numpy(float)
        sems = np.array([df.loc[df["Strategy"] == s, metric].std(ddof=1) / np.sqrt((df["Strategy"] == s).sum())
                         for s in STRATEGIES])
        ax.grid(axis="y", color="#E7E7E7", linewidth=0.65, alpha=0.9, zorder=0)
        ax.set_axisbelow(True)
        ax.bar(x, means, width=0.64, color=cols["bar"], edgecolor="#333333", linewidth=1.05, zorder=2)
        ax.errorbar(x, means, yerr=sems, fmt="none", ecolor="#333333", elinewidth=1.25,
                    capsize=3.4, capthick=1.25, zorder=4)
        for s_idx, s in enumerate(STRATEGIES):
            sub = df[df["Strategy"] == s].set_index("cell_type")
            for cl in BC_ORDER:
                ax.plot(s_idx + MARKER_DX[cl], float(sub.loc[cl, metric]), linestyle="none", marker=MARKERS[cl],
                        markersize=MARKER_MS[cl], markerfacecolor=cols["marker"], markeredgecolor=cols["marker"],
                        markeredgewidth=0.8, zorder=5, clip_on=False)
            ymax = max(float(means[s_idx] + sems[s_idx]), float(sub[metric].max()))
            ax.text(s_idx, ymax + 0.030, f"{float(sub['figure_mean_3dp'].iloc[0]):.3f}", ha="center", va="bottom",
                    fontsize=10.2, color="#222222", zorder=6)
        ax.set_xticks(x, STRATEGIES)
        ax.set_xlim(-0.62, len(STRATEGIES) - 0.38)
        ax.set_ylim(0, 0.9)
        ax.set_yticks(np.arange(0, 0.81, 0.2), [f"{v:.1f}" for v in np.arange(0, 0.81, 0.2)])
        ax.tick_params(axis="x", labelsize=10.5, length=3.2, pad=3)
        ax.tick_params(axis="y", labelsize=10.2, length=3.2, pad=2)
        ax.set_ylabel(metric, fontsize=10.5, labelpad=4)
        _plain_axes(ax)
    legend_handles = [Line2D([0], [0], linestyle="none", marker=MARKERS[cl], markersize=7.2,
                             markerfacecolor="none", markeredgecolor="#222222", markeredgewidth=1.05, label=cl)
                      for cl in BC_ORDER]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.515, 0.995), ncol=5,
               frameon=False, fontsize=9.8, handlelength=0.9, handletextpad=0.45, columnspacing=1.25,
               title=None, borderaxespad=0.0)
    # The original puts a small bold panel letter at the far left of the shared legend row.
    fig.text(0.016, 0.965, "e", fontsize=15, fontweight="bold", va="top", ha="left")
    fig.subplots_adjust(left=0.085, right=0.988, bottom=0.15, top=0.805, wspace=0.265)
    return fig


def render_panel(panel_id: str, workbook_path: str | Path, out_png: str | Path) -> Path:
    """Render one numeric ED3 panel (ED3a, ED3b, ED3c or ED3e) from workbook_path."""
    wb_path = Path(workbook_path)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    if not wb_path.is_file():
        raise FileNotFoundError(wb_path)
    pid = panel_id.upper()
    if pid == "ED3A":
        fig = _render_ed3a(wb_path, out_png)
    elif pid == "ED3B":
        fig = _render_ed3b(wb_path, out_png)
    elif pid == "ED3C":
        fig = _render_ed3c(wb_path, out_png)
    elif pid == "ED3E":
        fig = _render_ed3e(wb_path, out_png)
    elif pid == "ED3D":
        raise ValueError("ED3d is a published summary table and is intentionally not rendered in this revision")
    else:
        raise ValueError(f"Unknown panel_id: {panel_id}")
    fig.savefig(out_png, dpi=180, facecolor="white")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=["ED3a", "ED3b", "ED3c", "ED3e"])
    ap.add_argument("--workbook", default=str(DEFAULT_WB))
    ap.add_argument("--out", default=str(REPRO / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.suffix.lower() != ".png":
        out = out / f"{args.panel}.png"
    print(render_panel(args.panel, args.workbook, out))
