"""Render ED8a-e and ED13a-b panels from the generated Source Data workbooks ONLY.

Public API:
    render_panel(panel_id, workbook_path, out_png)

panel_id: 'ED8a'..'ED8e', 'ED13a', 'ED13b'
workbook_path: path to the corresponding Source_Data_Extended_Data_Fig*.xlsx
out_png: destination PNG path
"""
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import openpyxl

HERE = Path(__file__).resolve().parent
DEFAULT_WB8 = HERE / "source_data" / "Source_Data_Extended_Data_Fig08.xlsx"
DEFAULT_WB13 = HERE / "source_data" / "Source_Data_Extended_Data_Fig13.xlsx"

# Display labels matching the published figure captions (notebook keys differ)
LABEL_MAP = {
    "NVWACE": "NvwaCE",
    "Sei(non-converged)": "DeepSEA",
    "Enformer(leakage-aware)": "Enformer\n(CRE-centered)",
    "Enformer(embedding-aware)": "Enformer\n(Genomic-block)",
    "Enformer(in silico mask)": "Enformer\n(in silico mask)",
    "Alphagenome(in silico mask)": "Alphagenome\n(in silico mask)",
    "Alphagenome(in silico shuffle)": "Alphagenome\n(in silico shuffle)",
}

PANEL_SHEETS = {
    "ED8a": "ED8a_ReTrain",
    "ED8b": "ED8b_EmbeddingFineTune",
    "ED8c": "ED8c_InSilicoPerturb",
    "ED8d": "ED8d_MPRABaseline",
    "ED8e": "ED8e_GeneExpressionScreen",
    "ED13a": "ED13a_HyenaDNACorrelation",
    "ED13b": "ED13b_eScreenVsHyenaDNA",
}


def _read_sheet(workbook_path, sheet_name):
    """Read data sheet via openpyxl, preserving cached values for formulas."""
    wb = openpyxl.load_workbook(workbook_path, data_only=True)
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    header = list(rows[0])
    return pd.DataFrame(rows[1:], columns=header)


def _style_ax(ax, ylabel, ylim, yticks=None):
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_ylim(*ylim)
    if yticks is not None:
        ax.set_yticks(yticks)
    ax.tick_params(axis="y", labelsize=8, length=3)
    ax.tick_params(axis="x", labelsize=8, length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


def _grouped_two_metrics(df, title, bracket, figsize=(3.45, 3.55), ncols_legend=4,
                         fontsize_legend=6.0, gap_before=None, group_spacing=1.0,
                         legend_bbox=(0.5, 0.945), bracket_y=1.02):
    """Render two vertically stacked AUROC/AUPRC grouped bar charts (ED8a-d + ED13b)."""
    cell_lines = list(dict.fromkeys(df["Cell line"]))
    methods = list(dict.fromkeys(df["Method"]))
    colors = {m: df.loc[df["Method"] == m, "Plot color"].iloc[0] for m in methods}
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for ax, metric in zip(axes, ("AUROC", "AUPRC")):
        sub = df[df["Metric"] == metric]
        if gap_before:
            logical_pos = []
            pos = 0.0
            for m in methods:
                if m == gap_before:
                    pos += 1.6
                logical_pos.append(pos)
                pos += 1.0
            logical_pos = np.asarray(logical_pos, dtype=float)
            span = logical_pos.max() - logical_pos.min() + 1.0
            scale = 0.95 / span
            offsets = (logical_pos - logical_pos.mean()) * scale
            bar_width = scale * 0.86
        else:
            bar_width = 0.82 / len(methods)
            offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * bar_width

        for i, m in enumerate(methods):
            vals = [float(sub[(sub["Cell line"] == cl) & (sub["Method"] == m)]["Value"].iloc[0])
                    for cl in cell_lines]
            ax.bar(np.arange(len(cell_lines)) * group_spacing + offsets[i], vals,
                   width=bar_width, color=colors[m], edgecolor="none",
                   label=LABEL_MAP.get(m, m), zorder=2)
        _style_ax(ax, metric, (0, 0.9), [0, 0.2, 0.4, 0.6, 0.8])
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.25, zorder=0)
        ax.set_axisbelow(True)

    axes[1].set_xticks(np.arange(len(cell_lines)) * group_spacing)
    axes[1].set_xticklabels(cell_lines, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=fontsize_legend,
               ncol=ncols_legend, loc="upper center", bbox_to_anchor=legend_bbox,
               handlelength=1.1, columnspacing=0.8)
    if title:
        fig.text(0.5, 0.995, title, ha="center", va="top", fontsize=8.5)
    if bracket:
        ax_top = axes[0]
        y = bracket_y
        x0 = -0.45
        x1 = (len(cell_lines) - 1) * group_spacing + 0.45
        ax_top.plot([x0, x0, x1, x1], [y - 0.03, y, y, y - 0.03],
                    transform=ax_top.get_xaxis_transform(), clip_on=False,
                    color="black", linewidth=0.7)
        ax_top.text((x0 + x1) / 2, y + 0.01, bracket,
                    transform=ax_top.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=7.5)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.80, bottom=0.11, hspace=0.28)
    return fig


def render_ed8a(wb, out_png):
    df = _read_sheet(wb, PANEL_SHEETS["ED8a"])
    return _grouped_two_metrics(df, None, "Re-train", ncols_legend=4, fontsize_legend=6.0,
                                legend_bbox=(0.5, 0.98), bracket_y=1.02)


def render_ed8b(wb, out_png):
    df = _read_sheet(wb, PANEL_SHEETS["ED8b"])
    # No gap_before: figure shows 4 contiguous bars per group
    return _grouped_two_metrics(df, None, "Fine-tune (extract embedding)",
                                figsize=(3.45, 3.55), ncols_legend=2, fontsize_legend=5.4,
                                legend_bbox=(0.5, 1.03), bracket_y=1.02)


def render_ed8c(wb, out_png):
    df = _read_sheet(wb, PANEL_SHEETS["ED8c"])
    return _grouped_two_metrics(df, None, "in silico perturb (RNA-seq prediction head)",
                                figsize=(3.45, 3.55), ncols_legend=2, fontsize_legend=5.0,
                                legend_bbox=(0.5, 1.03), bracket_y=1.02)


def render_ed8d(wb, out_png):
    df = _read_sheet(wb, PANEL_SHEETS["ED8d"])
    return _grouped_two_metrics(df, None, "Re-train (baseline model for MPRA)",
                                ncols_legend=4, fontsize_legend=6.0,
                                legend_bbox=(0.5, 0.98), bracket_y=1.02)


def render_ed8e(wb, out_png):
    """Mean bars + K562/hPSC scatter points, two vertically stacked metrics."""
    df = _read_sheet(wb, PANEL_SHEETS["ED8e"])
    # Preserve method order from the workbook
    methods = list(dict.fromkeys(df["Method"]))
    colors = {m: df.loc[df["Method"] == m, "Plot color"].iloc[0] for m in methods}
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.0), sharex=False)
    for ax, metric, ylim in zip(axes, ("AUROC", "AUPRC"), ((0, 0.9), (0, 0.7))):
        sub = df[df["Metric"] == metric]
        x = np.arange(len(methods))
        means = [float(sub[sub["Method"] == m]["Mean (bar height)"].iloc[0]) for m in methods]
        ax.bar(x, means, width=0.45, color=[colors[m] for m in methods],
               edgecolor="none", alpha=0.7, zorder=1)
        for xi, val in zip(x, means):
            # Place mean value above each bar's scatter points so nothing overlaps
            hi = max(float(sub[sub["Method"] == methods[xi]][
                ["K562 value", "hPSC value"]].iloc[0].max()), val)
            ax.text(xi, hi + ylim[1] * 0.025, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=7.5)
        for i, m in enumerate(methods):
            row = sub[sub["Method"] == m].iloc[0]
            ax.scatter([i - 0.12], [float(row["K562 value"])], s=24, marker="o",
                       color=colors[m], edgecolor="black", linewidth=0.6, zorder=3)
            ax.scatter([i + 0.12], [float(row["hPSC value"])], s=24, marker="s",
                       color=colors[m], edgecolor="black", linewidth=0.6, zorder=3)
        _style_ax(ax, metric, (0, ylim[1] * 1.05),
                  [0, 0.2, 0.4, 0.6, 0.8] if metric == "AUROC" else [0, 0.2, 0.4, 0.6])
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.3, zorder=0)
        ax.set_axisbelow(True)

    axes[1].set_xticks(np.arange(len(methods)))
    short_labels = {
        "Sei(non-converged)": "DeepSEA",
        "Enformer(in silico mask)": "Enformer\n(in silico mask)",
        "Alphagenome(in silico mask)": "Alphagenome\n(in silico mask)",
        "Alphagenome(in silico shuffle)": "Alphagenome\n(in silico shuffle)",
    }
    axes[1].set_xticklabels([short_labels.get(m, LABEL_MAP.get(m, m)) for m in methods],
                            fontsize=7.0, ha="center")
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markeredgecolor="black", markersize=6, label="K562"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="gray",
               markeredgecolor="black", markersize=6, label="hPSC"),
    ]
    axes[0].legend(handles=legend_elements, loc="upper left",
                   bbox_to_anchor=(0.0, 1.10), frameon=False, fontsize=8, ncol=2)
    ax_top = axes[0]
    x0, x1 = -0.5, len(methods) - 0.5
    y = 1.20
    ax_top.plot([x0, x0, x1, x1], [y - 0.03, y, y, y - 0.03],
                transform=ax_top.get_xaxis_transform(), clip_on=False,
                color="black", linewidth=0.7)
    ax_top.text((x0 + x1) / 2, y + 0.015, "CRISPR gene expression screen",
                transform=ax_top.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.18, hspace=0.42)
    return fig


def render_ed13a(wb, out_png):
    df = _read_sheet(wb, PANEL_SHEETS["ED13a"])
    fig, ax = plt.subplots(figsize=(2.7, 2.5))
    x = np.arange(len(df))
    vals = df["Correlation"].astype(float).tolist()
    bars = ax.bar(x, vals, color=df["Plot color"].tolist(), edgecolor="white",
                  linewidth=1.2, width=0.45)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(df["Metric"].tolist(), fontsize=8)
    _style_ax(ax, "Correlation", (0, 0.5), [0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_title("Performance of HyenaDNA fine-tune", fontsize=8.5)
    fig.tight_layout()
    return fig


def render_ed13b(wb, out_png):
    """Two side-by-side AUROC/AUPRC grouped bar charts (ED13b), per R2 cell 6."""
    df = _read_sheet(wb, PANEL_SHEETS["ED13b"])
    cell_lines = list(dict.fromkeys(df["Cell line"]))
    methods = list(dict.fromkeys(df["Method"]))
    colors = {m: df.loc[df["Method"] == m, "Plot color"].iloc[0] for m in methods}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    width = 0.32
    for ax, metric in zip(axes, ("AUROC", "AUPRC")):
        sub = df[df["Metric"] == metric]
        for i, m in enumerate(methods):
            vals = [float(sub[(sub["Cell line"] == cl) & (sub["Method"] == m)]["Value"].iloc[0])
                    for cl in cell_lines]
            offset = (i - (len(methods) - 1) / 2) * width
            bars = ax.bar(np.arange(len(cell_lines)) + offset, vals, width,
                          label=m, color=colors[m], edgecolor="white", linewidth=0.6)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=6.5)
        ax.set_title(metric, fontsize=9, weight="bold")
        ax.set_ylabel("Score", fontsize=8)
        ax.set_xticks(np.arange(len(cell_lines)))
        ax.set_xticklabels(cell_lines, fontsize=7.5, ha="center")
        _style_ax(ax, "Score", (0, 0.9), [0, 0.2, 0.4, 0.6, 0.8])
        ax.yaxis.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, zorder=0)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=True, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    return fig


RENDERERS = {
    "ED8a": render_ed8a,
    "ED8b": render_ed8b,
    "ED8c": render_ed8c,
    "ED8d": render_ed8d,
    "ED8e": render_ed8e,
    "ED13a": render_ed13a,
    "ED13b": render_ed13b,
}


def render_panel(panel_id, workbook_path, out_png):
    """Read workbook only, render `panel_id`, save PNG, and return the output path."""
    if panel_id not in RENDERERS:
        raise KeyError(f"Unknown panel {panel_id}; choose from {list(RENDERERS)}")
    wb = Path(workbook_path).resolve()
    if not wb.exists():
        raise FileNotFoundError(wb)
    fig = RENDERERS[panel_id](wb, Path(out_png))
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out)


if __name__ == "__main__":
    for pid, wb in [(f"ED8{c}", DEFAULT_WB8) for c in "abcde"] + [
        ("ED13a", DEFAULT_WB13), ("ED13b", DEFAULT_WB13)
    ]:
        p = render_panel(pid, wb, HERE / "renders" / f"{pid}.png")
        print("RENDERED", p)
