"""Faithful matplotlib renderers for Extended Data Fig. 4-7 panels.

Contract: render_panel(panel_id, workbook_path, out_png) reads ONLY the generated
Source Data .xlsx workbook (no notebook, pickle, or hardcoded plotting arrays).
Supported panel IDs: ED4a, ED4b, ED5, ED6a, ED6b, ED6c, ED7a, ED7b.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl

PANEL_TO_FIGURE = {
    "ED4a": "04", "ED4b": "04",
    "ED5": "05",
    "ED6a": "06", "ED6b": "06", "ED6c": "06",
    "ED7a": "07", "ED7b": "07",
}


def read_sheet(wb, name):
    """Read a generated sheet (optional row 1 note, header row, data rows) as list of dicts."""
    ws = wb[name]
    for hrow in (1, 2):
        headers = [c.value for c in ws[hrow]]
        if headers and all(isinstance(h, str) and h for h in headers):
            break
    else:
        raise ValueError(f"No header row in {name}")
    out = []
    for row in ws.iter_rows(min_row=hrow + 1, values_only=True):
        if all(v is None for v in row):
            continue
        out.append(dict(zip(headers, row)))
    return out


def read_style(wb, name):
    rows = read_sheet(wb, name)
    key = next(k for k in ("Element", "Setting / property", "Setting") if k in rows[0])
    return {r[key]: r["Value"] for r in rows}


def close_loop(values):
    return list(values) + [values[0]]


def radar_angles(n):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    return a + a[:1]


def style_radar(ax, cell_lines, rmax, rticks, ticksize=11, title=None, titlepad=18, grid_alpha=0.35):
    angles = radar_angles(len(cell_lines))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cell_lines, fontsize=ticksize)
    ax.set_ylim(0, rmax)
    ax.set_yticks(rticks)
    ax.set_yticklabels([f"{x:.1f}" for x in rticks], fontsize=9)
    ax.set_rlabel_position(90)
    ax.grid(linestyle="-", linewidth=0.8, alpha=grid_alpha)
    ax.spines["polar"].set_alpha(0.4)
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold", pad=titlepad)


def render_ED4a(wb, out_png):
    rows = read_sheet(wb, "ED4a_Radar")
    st = read_style(wb, "ED4a_Style")
    cell_lines = [r["Cell line"] for r in rows if r["Order"] == 0]
    order = [r["Cell line"] for r in sorted(rows, key=lambda r: r["Order"]) if r["Embedding"] == "Geneformer embedding"]
    geneformer = {r["Embedding"]: {} for r in rows}
    series = {}
    for r in rows:
        series.setdefault(r["Embedding"], {"AUROC": {}, "AUPRC": {}, "Color": r["Color"]})
        series[r["Embedding"]]["AUROC"][r["Cell line"]] = r["AUROC"]
        series[r["Embedding"]]["AUPRC"][r["Cell line"]] = r["AUPRC"]
    gf = series["Geneformer embedding"]
    dn = series["de novo embedding"]
    angles = radar_angles(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.5), subplot_kw=dict(polar=True))
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        rmax = float(st[f"{metric} rmax"])
        rticks = np.linspace(0, rmax, 6)
        style_radar(ax, order, rmax, rticks, ticksize=12, title=metric, titlepad=20, grid_alpha=0.4)
        for tag, info in [("Geneformer embedding", gf), ("de novo embedding", dn)]:
            vals = close_loop([info[metric][c] for c in order])
            ax.plot(angles, vals, color=info["Color"], linewidth=2.5, label=tag)
            ax.fill(angles, vals, color=info["Color"], alpha=0.15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05),
               ncol=2, frameon=False, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_ED4b(wb, out_png):
    rows = read_sheet(wb, "ED4b_Unseen")
    st = read_style(wb, "ED4b_TableLayout")
    n = len(rows)
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.35, n - 0.35)
    ax.invert_yaxis()
    ax.axis("off")
    x_cell, x_n, x_pos = st["x_cell"], st["x_n"], st["x_pos"]
    x_er, x_ep, x_ar, x_ap = st["x_escreen_roc"], st["x_escreen_pr"], st["x_atac_roc"], st["x_atac_pr"]
    gy, cy, hy = st["group_header_y"], st["column_header_y"], st["header_line_y"]
    for x, text, fs in [(x_cell, "Cell line", 12), (x_n, r"$n$", 12), (x_pos, "Pos. rate", 12)]:
        ax.text(x, cy, text, fontsize=fs, fontweight="bold", ha="left" if x == x_cell else "center", va="center")
    ax.text((x_er + x_ep) / 2, gy, "eScreen", fontsize=12.5, fontweight="bold", ha="center", va="center")
    ax.text((x_ar + x_ap) / 2, gy, "ATAC", fontsize=12.5, fontweight="bold", ha="center", va="center")
    for x, text in [(x_er, "AUROC"), (x_ep, "AUPRC"), (x_ar, "AUROC"), (x_ap, "AUPRC")]:
        ax.text(x, cy, text, fontsize=11.5, fontweight="bold", ha="center", va="center")
    ax.hlines(gy + 0.18, x_er - 0.055, x_ep + 0.055, color="black", linewidth=0.8)
    ax.hlines(gy + 0.18, x_ar - 0.055, x_ap + 0.035, color="black", linewidth=0.8)
    ax.hlines(hy, 0, 1, color="black", linewidth=1)
    for i, r in enumerate(rows):
        ax.text(x_cell, i, r["Display cell line"], fontsize=11.5, ha="left", va="center")
        ax.text(x_n, i, f'{int(r["n_samples"]):,}', fontsize=11.5, ha="center", va="center")
        ax.text(x_pos, i, f'{r["Pos. rate (%)"]:.1f}%', fontsize=11.5, ha="center", va="center")
        for x, val in [(x_er, r["eScreen AUROC"]), (x_ep, r["eScreen AUPRC"]),
                       (x_ar, r["ATAC AUROC"]), (x_ap, r["ATAC AUPRC"])]:
            ax.text(x, i, f"{val:.3f}", fontsize=11.5, ha="center", va="center")
    for i in range(1, n):
        ax.hlines(i - 0.5, 0, 1, color="#D9D9D9", linewidth=0.5, zorder=0)
    plt.subplots_adjust(top=0.95, left=0.04, right=0.98, bottom=0.05)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_ED5(wb, out_png):
    rows = read_sheet(wb, "ED5_Radar")
    st = read_style(wb, "ED5_Style")
    order = [r["Cell line"] for r in rows if r["Order"] == 0]
    keys = list(dict.fromkeys(r["Setting key"] for r in rows))
    cell_lines = [r["Cell line"] for r in sorted(rows, key=lambda r: r["Order"]) if r["Setting key"] == keys[0]]
    by_key = {}
    for r in rows:
        by_key.setdefault(r["Setting key"], {"AUROC": {}, "AUPRC": {}, "mean_AUROC": r["Mean AUROC"],
                                              "mean_AUPRC": r["Mean AUPRC"], "label": r["Code label"],
                                              "color": r["Color"], "marker": r["Marker"]})
        by_key[r["Setting key"]]["AUROC"][r["Cell line"]] = r["AUROC"]
        by_key[r["Setting key"]]["AUPRC"][r["Cell line"]] = r["AUPRC"]
    angles = radar_angles(len(cell_lines))
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.5), subplot_kw=dict(polar=True))
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        rmax = float(st[f"{metric} rmax"])
        rticks = [float(x) for x in str(st[f"{metric} rticks"]).split(",")]
        style_radar(ax, cell_lines, rmax, rticks, ticksize=11, title=metric, titlepad=18, grid_alpha=0.35)
        for key in keys:
            info = by_key[key]
            vals = close_loop([info[metric][c] for c in cell_lines])
            label = f"{info['label']} ({info['mean_' + metric]:.4f})"
            ax.plot(angles, vals, color=info["color"], linewidth=2.0,
                    marker=info["marker"], markersize=5, label=label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3,
               frameon=False, fontsize=9, title="Ablation setting (mean score)", title_fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_ED6a(wb, out_png):
    rows = read_sheet(wb, "ED6a_Bars")
    st = read_style(wb, "ED6a_Style")
    cell_lines = [x.strip() for x in st["Cell line order"].split(",")]
    methods = [x.strip() for x in st["Method order"].split(",")]
    metrics = [x.strip() for x in st["Metrics"].split(",")]
    width = float(st["bar width"])
    lookup = {(r["Cell line"], r["Variant"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.5))
    x = np.arange(len(cell_lines))
    for ax, metric in zip(axes, metrics):
        for i, method in enumerate(methods):
            vals = [lookup[(c, method)][metric] for c in cell_lines]
            ax.bar(x + i * width, vals, width, label=method, color=lookup[(cell_lines[0], method)]["Color"])
        ax.set_title(metric)
        ax.set_xticks(x + width)
        ax.set_xticklabels(cell_lines)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_ED6b(wb, out_png):
    rows = read_sheet(wb, "ED6b_CurveSummary")
    st = read_style(wb, "ED6b_Style")
    colors = {"Vierstra motifs": st["Vierstra motifs color"], "Convolution": st["Convolution color"]}
    fig = plt.figure(figsize=(6, 4))
    for series in ["Vierstra motifs", "Convolution"]:
        srows = sorted([r for r in rows if r["Series"] == series], key=lambda r: r["Pickle key (0-based)"])
        x = [r["Plotted epoch (1-based)"] for r in srows]
        y = [r["Mean AUROC"] for r in srows]
        yerr = [r["Sample SD (ddof=1)"] for r in srows]
        color = colors[series]
        plt.errorbar(x, y, yerr=yerr, fmt="none", ecolor="grey", capsize=2, capthick=1, elinewidth=0.5)
        plt.plot(x[:-1], y[:-1], marker="o", markersize=5, color=color, linewidth=1, label=series)
        plt.plot(x[-1], y[-1], "*", markersize=10, color=color)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("AUROC", fontsize=12)
    plt.title("AUROC Comparison with Error Bars", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(False)
    ylo, yhi = [float(v) for v in str(st["ylim"]).split(" - ")]
    xlo, xhi = [float(v) for v in str(st["xlim"]).split(" - ")]
    plt.xticks([int(v) for v in st["xticks"].split(",")])
    plt.ylim(ylo, yhi)
    plt.xlim(xlo, xhi)
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_ED6c(wb, out_png):
    rows = read_sheet(wb, "ED6c_Bars")
    st = read_style(wb, "ED6c_Style")
    width = float(st["bar width"])
    cats = [r["Method"] for r in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
    x_pos = np.arange(len(cats))
    for ax, metric in zip((ax1, ax2), ["AUROC", "AUPRC"]):
        bars = ax.bar(x_pos, [r[metric] for r in rows], width,
                      color=[r["Color"] for r in rows], edgecolor="white", linewidth=1.2)
        for bar, val in zip(bars, [r[metric] for r in rows]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(metric, fontsize=13)
        ax.set_ylabel("Score")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(cats, rotation=0, ha="center")
        ax.set_ylim(0, 0.85)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_ED7a(wb, out_png):
    rows = read_sheet(wb, "ED7a_Bars")
    st = read_style(wb, "ED7a_Style")
    cell_lines = [x.strip() for x in st["Cell line order"].split(",")]
    width = float(st["bar width"])
    lookup = {(r["Cell line"], r["Training strategy"]): r for r in rows}
    x = np.arange(len(cell_lines))
    fig, ax = plt.subplots(figsize=(6, 4))
    for offset, strat in [(-width / 2, "End-to-end"), (width / 2, "Distillation")]:
        vals = [lookup[(c, strat)]["AUROC"] for c in cell_lines]
        bars = ax.bar(x + offset, vals, width, label=strat,
                      color=lookup[(cell_lines[0], strat)]["Color"], edgecolor="black", linewidth=1)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.4f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_title("AUROC Comparison: End-to-end vs Distillation", fontsize=12)
    ax.set_xlabel("Cell Line")
    ax.set_ylabel("AUROC")
    ax.set_xticks(x)
    ax.set_xticklabels(cell_lines)
    ax.set_ylim(0.6, 0.9)
    ax.legend(frameon=True, fontsize=9, loc="upper right")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def render_ED7b(wb, out_png):
    rows = read_sheet(wb, "ED7b_Bars")
    st = read_style(wb, "ED7b_Style")
    width = float(st["bar width"])
    cats = [r["Readout stratum"] for r in rows]
    pos = {r["Readout stratum"]: r["Pos. rate annotation"] for r in rows if r["Pos. rate annotation"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3))
    x_pos = np.arange(len(cats))
    for ax, metric, offset in [(ax1, "AUROC", 0.1), (ax2, "AUPRC", 0.02)]:
        vals = [r[metric] for r in rows]
        bars = ax.bar(x_pos, vals, width, color=[r["Color"] for r in rows],
                      edgecolor="white", linewidth=1.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + offset,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.set_title(f"{metric} (K562)", fontsize=14, fontweight="bold", pad=15)
        ax.set_ylabel("Score")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(cats)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)
        for i, cat in enumerate(cats):
            if cat in pos:
                ax.text(i, -0.08, pos[cat], ha="center", va="top", fontsize=9,
                        color="gray", transform=ax.get_xaxis_transform())
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.patch.set_facecolor("white")
    plt.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


RENDERERS = {
    "ED4a": render_ED4a, "ED4b": render_ED4b,
    "ED5": render_ED5,
    "ED6a": render_ED6a, "ED6b": render_ED6b, "ED6c": render_ED6c,
    "ED7a": render_ED7a, "ED7b": render_ED7b,
}


def render_panel(panel_id, workbook_path, out_png):
    """Render one panel using ONLY the generated xlsx workbook."""
    panel_id = str(panel_id).upper()
    key = next((k for k in PANEL_TO_FIGURE if k.upper() == panel_id), None)
    if key is None:
        raise KeyError(panel_id)
    expected = "Source_Data_Extended_Data_Fig" + PANEL_TO_FIGURE[key] + ".xlsx"
    if Path(workbook_path).name != expected:
        raise ValueError(f"panel {key} expects workbook {expected}, got {Path(workbook_path).name}")
    wb = openpyxl.load_workbook(workbook_path, data_only=True)
    try:
        RENDERERS[key](wb, Path(out_png))
    finally:
        wb.close()
    return Path(out_png)
