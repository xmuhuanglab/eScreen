"""Render FOUND Extended Data panels strictly from Source_Data xlsx workbooks.

Entry point:
    render_panel(panel_id, workbook_path, out_png)

panel_id accepts e.g. 'ED9a', 'ED9b', 'ED10b', 'ED12a', 'ED12a_ATAC', 'ED12a_MPRA',
or 'ED9'/'ED10'/'ED12' (renders all found panels from that workbook into out_png parent).
Only the workbook is read; no source CSV/notebook/data path is accessed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _save(fig, out_png: Path) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_png


def _render_ed9a(xl: pd.ExcelFile, out_png: Path) -> Path:
    df = pd.read_excel(xl, sheet_name="ED9a_replicate_correlations")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    colors = ['#ff6b81', '#ff5e57', '#ff3f34', '#eccc68', '#f6b93b', '#ffa502']
    for ax, (mod, title) in zip(axes, [
        ("CRISPRi", "ED9a CRISPRi — biological replicate correlation"),
        ("dual-SpCas9", "ED9a dual-SpCas9 — biological replicate correlation"),
    ]):
        sub = df[df["modality"] == mod].sort_values("x_position")
        bars = ax.bar(np.arange(len(sub)), sub["pearson_R"], color=colors, width=0.6)
        for bar, val in zip(bars, sub["pearson_R"]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.4f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(sub)))
        ax.set_xticklabels(sub["cell_line"] + "\n" + sub["day"], rotation=0, fontsize=8)
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("Pearson's R")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.2, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_png)


def _render_ed9b(xl: pd.ExcelFile, out_png: Path) -> Path:
    all_df = pd.read_excel(xl, sheet_name="ED9b_RRA_all")
    hits = pd.read_excel(xl, sheet_name="ED9b_labeled_hits")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, cell in zip(axes, ["K562", "A549"]):
        sub = all_df[all_df["cell_line"] == cell].sort_values("rank")
        high = sub[sub["tRRA"] > 2]
        ax.scatter(sub["rank"], sub["tRRA"], facecolors="none", edgecolors="#b2bec3",
                   s=24, linewidths=0.45, label="tRRA <= 2")
        ax.scatter(high["rank"], high["tRRA"], facecolors="none", edgecolors="#e17055",
                   s=28, linewidths=0.8, label="tRRA > 2")
        ax.axhline(2, linestyle="--", color="#0984e3", linewidth=1)
        sub_hits = hits[(hits["cell_line"] == cell) & (hits["tRRA"] > 2)].sort_values("rank", ascending=False)
        y_data = float(max(8.5, sub["tRRA"].max() + 1)) - 1.0
        for row in sub_hits.itertuples():
            label = row.id
            if isinstance(row.paper_gene_symbol_read_from_page_46_png, str) and row.paper_gene_symbol_read_from_page_46_png:
                label += " " + row.paper_gene_symbol_read_from_page_46_png
            ax.annotate(label, xy=(row.rank, row.tRRA), xytext=(75, y_data), textcoords="offset points",
                        fontsize=6.2, color="#2d3436", ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", linewidth=0.5, color="#636e72"))
            y_data -= 1.25
        ax.set_xlim(0, 1650)
        ax.set_ylim(-0.25, max(8.5, float(sub["tRRA"].max()) + 1))
        ax.set_xlabel("Rank (sorted by tRRA)")
        ax.set_ylabel("tRRA = -log10(neg|score)")
        ax.set_title(f"ED9b {cell} CRISPRi RRA (n={len(sub)})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", fontsize=6.5, frameon=False)
    fig.tight_layout()
    return _save(fig, out_png)


def _render_ed10b(xl: pd.ExcelFile, out_png: Path) -> Path:
    pts = pd.read_excel(xl, sheet_name="ED10b_saliency_points")
    settings = pd.read_excel(xl, sheet_name="ED10b_tf_settings")
    cells = ["K562", "hPSC", "HepG2"]
    colors = dict(zip(
        settings.loc[settings["tf"] == settings["tf"].iloc[0], "cell_order"].iloc[0].split(","),
        [settings.loc[settings["tf"] == settings["tf"].iloc[0], f"color_{c}"].iloc[0] for c in cells],
    ))
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, (_, cfg) in zip(axes.flat, settings.iterrows()):
        tf = cfg["tf"]
        sub = pts[pts["tf"] == tf]
        for i, cell in enumerate(cells):
            vals = sub.loc[sub["cell_line"] == cell, "value"].to_numpy(dtype=float)
            x = np.full(len(vals), i) + rng.normal(0, 0.055, len(vals))
            ax.scatter(x, vals, s=12, color=colors[cell], alpha=0.75, edgecolors="none")
            med = float(np.median(vals))
            mean = float(np.mean(vals))
            ax.hlines(med, i - 0.25, i + 0.25, color="#2d3436", linewidth=1.6)
            ax.scatter([i], [mean], marker="D", s=26, color="#2d3436", zorder=5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(cells, fontsize=8)
        ax.set_title(f"{tf} (target: {cfg['target_cell']}, n={len(sub)//3})", fontsize=9)
        ax.set_ylabel("Gradient saliency (norm_mean)", fontsize=8)
        ax.grid(axis="y", alpha=0.2, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_png)


def _render_ed12a_atac(xl: pd.ExcelFile, out_png: Path) -> Path:
    df = pd.read_excel(xl, sheet_name="ED12a_ATAC_published")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for ax, metric in zip(axes, ["AUPRC", "AUROC"]):
        bars = ax.bar(np.arange(len(df)), df[metric], color=df["color"], width=0.6, edgecolor="white", linewidth=1.2)
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(df)))
        ax.set_xticklabels(df["published_label"], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric)
        ax.set_title("K562 ATAC-summit classification", fontsize=9)
        ax.grid(axis="y", alpha=0.2, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_png)


def _render_ed12a_combined(xl: pd.ExcelFile, out_png: Path) -> Path:
    atac = pd.read_excel(xl, sheet_name="ED12a_ATAC_published")
    mpra = pd.read_excel(xl, sheet_name="ED12a_MPRA_published")
    fig = plt.figure(figsize=(10.5, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.55, wspace=0.28)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    for ax, metric in zip(axes[:2], ["AUPRC", "AUROC"]):
        bars = ax.bar(np.arange(len(atac)), atac[metric], color=atac["color"], width=0.6,
                      edgecolor="white", linewidth=1.2)
        for bar, val in zip(bars, atac[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(np.arange(len(atac)))
        ax.set_xticklabels(atac["published_label"], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric)
        ax.set_title("K562 ATAC-summit classification", fontsize=9)
        ax.grid(axis="y", alpha=0.2, linestyle="--")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    bars = axes[2].bar(np.arange(len(mpra)), mpra["pearson_R"], color=mpra["color"],
                       width=0.35, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, mpra["pearson_R"]):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}",
                     ha="center", va="bottom", fontsize=9)
    axes[2].set_xticks(np.arange(len(mpra)))
    axes[2].set_xticklabels(mpra["method"], fontsize=9)
    axes[2].set_ylim(0, 1.0)
    axes[2].set_ylabel("Pearson's correlation")
    axes[2].set_title("K562 MPRA prediction", fontsize=9)
    axes[2].grid(axis="y", alpha=0.2, linestyle="--")
    axes[2].set_axisbelow(True)
    axes[2].spines[["top", "right"]].set_visible(False)
    fig.suptitle("ED12a cross-task benchmark (K562)", fontsize=11, fontweight="bold", y=0.98)
    return _save(fig, out_png)


def _render_ed12a_mpra(xl: pd.ExcelFile, out_png: Path) -> Path:
    df = pd.read_excel(xl, sheet_name="ED12a_MPRA_published")
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    bars = ax.bar(np.arange(len(df)), df["pearson_R"], color=df["color"], width=0.45, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, df["pearson_R"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(df)))
    ax.set_xticklabels(df["method"], fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Pearson's correlation")
    ax.set_title("ED12a K562 MPRA prediction", fontsize=9)
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_png)


def render_panel(panel_id: str, workbook_path: str | Path, out_png: str | Path) -> Path | list[Path]:
    """Render one panel (or all found panels of a figure) from an xlsx workbook."""
    workbook_path = Path(workbook_path)
    out_png = Path(out_png)
    xl = pd.ExcelFile(workbook_path)
    key = str(panel_id).upper().replace("EXTENDED_DATA_FIG", "ED").replace("ED_", "ED")
    if key in ("ED9A",):
        return _render_ed9a(xl, out_png)
    if key in ("ED9B",):
        return _render_ed9b(xl, out_png)
    if key in ("ED9",):
        return [_render_ed9a(xl, out_png.parent / (out_png.stem + "_ED9a.png")),
                _render_ed9b(xl, out_png.parent / (out_png.stem + "_ED9b.png"))]
    if key in ("ED10B",):
        return _render_ed10b(xl, out_png)
    if key in ("ED10",):
        return _render_ed10b(xl, out_png)
    if key in ("ED12A_ATAC", "ED12A-ATAC"):
        return _render_ed12a_atac(xl, out_png)
    if key in ("ED12A_MPRA", "ED12A-MPRA"):
        return _render_ed12a_mpra(xl, out_png)
    if key in ("ED12A",):
        return _render_ed12a_combined(xl, out_png)
    if key in ("ED12",):
        return _render_ed12a_combined(xl, out_png)
    raise ValueError(f"Unsupported panel_id {panel_id!r}; expected ED9a/ED9b/ED10b/ED12a")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    src = here / "source_data"
    dst = here / "renders"
    for pid, book, name in [
        ("ED9a", "Source_Data_Extended_Data_Fig09.xlsx", "ED9a.png"),
        ("ED9b", "Source_Data_Extended_Data_Fig09.xlsx", "ED9b.png"),
        ("ED10b", "Source_Data_Extended_Data_Fig10.xlsx", "ED10b.png"),
        ("ED12a", "Source_Data_Extended_Data_Fig12.xlsx", "ED12a.png"),
    ]:
        res = render_panel(pid, src / book, dst / name)
        print(pid, res if isinstance(res, list) else [res])
