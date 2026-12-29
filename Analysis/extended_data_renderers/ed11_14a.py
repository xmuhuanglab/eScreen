"""Workbook-only panel renderers for Extended Data Fig. 11a/e and 14a-d.

Usage:
    from panel_renderers import render_panel
    render_panel("ED11a", "source_data/Source_Data_Extended_Data_Fig11.xlsx", "renders/ED11a.png")

Each renderer reads ONLY the passed .xlsx workbook; no original source files or scratch data.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG11 = "Source_Data_Extended_Data_Fig11.xlsx"
FIG14 = "Source_Data_Extended_Data_Fig14.xlsx"

HIGHLIGHTS = {
    "K562": ["GATA1", "GATA2", "GATA3", "TAL1", "NFE2", "KLF15", "KLF1", "KLF12", "AHR", "SP5"],
    "HepG2": ["HNF1A", "HNF1B", "HNF4A", "HNF4G", "SP5", "KLF5", "TCF7L1", "SATB1", "FOXB1", "SOX4"],
    "hPSC": ["SP1", "SP4", "POU5F1", "SOX2", "KLF7", "TEAD1", "MYCN", "YY1", "NANOG"],
}
COLORS = {"K562": "#e41a1c", "HepG2": "#377eb8", "hPSC": "#4daf4a"}


def _save(fig, out_png: str | Path):
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out)


def _read(p):
    return pd.read_excel(p, sheet_name=None)


def _ed11a(wb, out_png):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for col, ct in enumerate(["K562", "HepG2", "hPSC"]):
        for row, (suffix, title) in enumerate([("gradient", "functionality-defined gradient"), ("HOMER", "HOMER ranking")]):
            df = wb[f"ED11a_{ct}_{suffix}"]
            ax = axes[row, col]
            x = df["rank"].to_numpy()
            y = df["score_minmax"].to_numpy()
            ax.plot(x, y, color=COLORS[ct], lw=1.5)
            hits = df[df["motif"].isin(HIGHLIGHTS[ct])] if "motif" in df else df[df["Motif Name"].isin(HIGHLIGHTS[ct])]
            name_col = "motif" if "motif" in df else "Motif Name"
            for r in hits.itertuples():
                ax.scatter(r.rank, r.score_minmax, s=28, color="#ff7f00", edgecolor="black", linewidth=0.4, zorder=4)
            ax.set_title(f"{ct} — {title}", fontsize=10)
            ax.set_ylabel("Min-max normalized score" if col == 0 else "")
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlim(0, len(df))
            ax.grid(alpha=0.2)
            if row == 1:
                ax.set_xlabel("Motif rank")
            if len(hits):
                ax.legend(["Ranking curve", "Highlighted motifs"], fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Extended Data Fig. 11a (approximate extraction)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_png)


def _ed11e(wb, out_png):
    panels = [
        ("ED11e_K562_AlphaGenome", "K562 AlphaGenome"),
        ("ED11e_MOLM13_AlphaGenome", "MOLM13 AlphaGenome"),
        ("ED11e_K562_Enformer", "K562 Enformer"),
        ("ED11e_MOLM13_Enformer", "MOLM13 Enformer"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (sheet, title) in zip(axes.flat, panels):
        df = wb[sheet]
        x = df["Rescaled predicted effect (plotted x)"].to_numpy(dtype=float)
        y = df["Experimental LFC (mean of lowest n)"].to_numpy(dtype=float)
        r = np.corrcoef(x, y)[0, 1] if len(x) > 2 else np.nan
        ax.scatter(x, y, s=7, color="#2b6cb0", alpha=0.55, edgecolors="none")
        ax.set_title(f"{title} (r={r:.3f})", fontsize=10)
        ax.set_xlabel("Predicted effect (rescaled)")
        ax.set_ylabel("Experimental LFC")
        ax.grid(alpha=0.2)
    fig.suptitle("Extended Data Fig. 11e (source-workbook values)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_png)


def _ed14a(wb, out_png):
    """ED14a: horizontal violins of the recovered guide-level LFC distributions.

    Rows follow the paper top-to-bottom gene order. Each gene has two distinct
    distributions (local top-10% score vs predicted-functional top 10% within
    its enhancer cluster), shown as stacked violins in the same lane. The
    bottom grey violin is the all-guide background reference (density only).
    Only workbook values are used; no fabricated points or summaries.
    """
    from matplotlib.patches import Patch

    dist = wb["ED14a_distributions"]
    summ = wb["ED14a_summary"].set_index("gene")
    genes = ["GATA1", "ZMYND8", "MYB", "HBS1L", "MIR6746", "FTH1", "TMEM258", "FEN1", "YRF"]
    colors = {
        "Core+Func*": "#F28E8E",
        "Functional": "#E7CA92",
        "Background": "#A6A6A6",
    }
    edges = {
        "Core+Func*": "#B95B5B",
        "Functional": "#B49A63",
        "Background": "#777777",
    }

    fig, ax = plt.subplots(figsize=(6.4, 6.1))
    # top gene -> highest y; leave a gap before the background row
    ymap = {g: float(len(genes) - 1 - i) for i, g in enumerate(genes)}
    for gene in genes:
        y = ymap[gene]
        for group, offset in [("Core+Func*", 0.175), ("Functional", -0.175)]:
            vals = dist.loc[(dist["gene"] == gene) & (dist["group"] == group), "lfc"].to_numpy(dtype=float)
            parts = ax.violinplot(
                [vals], positions=[y + offset], vert=False, widths=0.31,
                showmeans=False, showmedians=False, showextrema=False,
                points=180, bw_method="scott",
            )
            for body in parts["bodies"]:
                body.set_facecolor(colors[group])
                body.set_edgecolor(edges[group])
                body.set_linewidth(0.65)
                body.set_alpha(0.92)
        star = str(summ.loc[gene, "significance"])
        ax.text(1.035, y, star, ha="left", va="center", fontsize=9.5, color="#333333")

    # background reference: one grey violin centred in its own lane
    bg = dist.loc[dist["group"] == "Background", "lfc"].to_numpy(dtype=float)
    ybg = -1.12
    parts = ax.violinplot(
        [bg], positions=[ybg], vert=False, widths=0.56,
        showmeans=False, showmedians=False, showextrema=False,
        points=220, bw_method="scott",
    )
    for body in parts["bodies"]:
        body.set_facecolor(colors["Background"])
        body.set_edgecolor(edges["Background"])
        body.set_linewidth(0.65)
        body.set_alpha(0.80)

    ax.set_yticks([ymap[g] for g in genes] + [ybg])
    ax.set_yticklabels(genes + ["Background"], fontsize=9)
    ax.set_ylim(-1.85, 8.65)
    ax.set_xlim(-0.015, 1.115)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Sigmoid LFC", fontsize=10)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.55, linestyle=":", alpha=0.85)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    handles = [Patch(facecolor=colors[k], edgecolor=edges[k], label=k) for k in ("Core+Func*", "Functional", "Background")]
    ax.legend(
        handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.005),
        ncol=3, frameon=False, fontsize=8, handlelength=1.25,
        handletextpad=0.45, columnspacing=1.5,
        title="Editing efficiency (enhancer clusters)", title_fontsize=8.5,
        alignment="left",
    )
    fig.tight_layout()
    return _save(fig, out_png)


def _ed14c(wb, out_png):
    """ED14c: ROC curves for the eQTL-associated CRE interaction list."""
    df = wb["ED14c_ROC"]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for lab, color in [("P<0.01", "#FEA47F"), ("P<0.001", "#ff7f50"), ("P<0.0001", "#ff6348")]:
        s = df[df["label"] == lab]
        auc = float(s["AUC"].iloc[0])
        ax.plot(s["FPR"], s["TPR"], color=color, lw=2, label=f"AUC ({lab}) = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves for eQTL-associated CRE interaction list", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save(fig, out_png)


def _ed14b(wb, out_png):
    """ED14b: EPHA2-locus AUROC/AUPRC bars and top-k precision curves."""
    metrics = wb["ED14b_metrics"]
    topk = wb["ED14b_topk"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.2, 6.2), gridspec_kw={"height_ratios": [1, 1.15], "hspace": 0.42})
    x = np.arange(2)
    w = 0.34
    for offset, method, color in [(-w/2, "Necessity", "#78C679"), (w/2, "Sufficiency", "#9EA7B3")]:
        vals = metrics[metrics["method"] == method].set_index("metric").loc[["AUROC", "AUPRC"], "value"].to_numpy()
        bars = ax1.bar(x + offset, vals, w, label=method, color=color, edgecolor="black", linewidth=0.7, alpha=0.9)
        for b in bars:
            ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.018, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["AUROC", "AUPRC"])
    ax1.set_ylabel("Score")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("EPHA2 locus", fontsize=13, fontweight="bold", pad=8)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")
    ax2.plot(topk["Top_K"], topk["Necessity_precision"], marker="o", markersize=6, lw=1.8, label="Necessity", color="#78C679", markeredgecolor="black", markeredgewidth=0.5)
    ax2.plot(topk["Top_K"], topk["Sufficiency_precision"], marker="s", markersize=6, lw=1.8, label="Sufficiency", color="#9EA7B3", markeredgecolor="black", markeredgewidth=0.5)
    ax2.set_xlabel("Top-K")
    ax2.set_ylabel("Precision")
    ax2.set_ylim(0, 1.0)
    ax2.set_xticks(topk["Top_K"])
    ax2.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linewidth=0.5, alpha=0.25)
        ax.set_axisbelow(True)
    fig.suptitle("Extended Data Fig. 14b — EPHA2 locus", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out_png)


def _ed14d(wb, out_png):
    st = wb["ED14d_stats"].set_index("statistic")["value"]
    high_pos, high_n = int(st["High_pos"]), int(st["High_n"])
    rest_pos, rest_n = int(st["Rest_pos"]), int(st["Rest_n"])
    or_, fp = float(st["Fisher_odds_ratio"]), float(st["Fisher_P_greater"])
    mw_p = float(st["MannWhitney_P_greater"])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    vals = [high_pos / high_n, rest_pos / rest_n]
    bars = ax.bar([0, 1], vals, width=0.58, color=["#EC2F4B", "#808080"], edgecolor="black", linewidth=0.7)
    for b, v, c in zip(bars, vals, [f"{high_pos}/{high_n}", f"{rest_pos}/{rest_n}"]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.015, c, ha="center", va="bottom", fontsize=9)
    ax.plot([0, 0, 1, 1], [max(vals)+0.04, max(vals)+0.055, max(vals)+0.055, max(vals)+0.04], color="black", lw=1)
    ax.text(0.5, max(vals)+0.055, "***", ha="center", va="bottom", fontsize=13)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["High", "Background"])
    ax.set_ylabel("Fraction of eQTL-associated interactions")
    ax.set_xlabel("Prediction group")
    ax.set_ylim(0, min(1.0, max(vals)+0.16))
    ax.set_title("Extended Data Fig. 14d — eQTL interaction enrichment", fontsize=11, fontweight="bold")
    ax.text(0.5, ax.get_ylim()[1]*0.92, f"OR = {or_:.2f}\nP = {fp:.1e}", ha="center", va="top", fontsize=8)
    ax.yaxis.grid(True, linewidth=0.5, alpha=0.25)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return _save(fig, out_png)


RENDERERS = {
    "ED11a": (_ed11a, FIG11),
    "ED11e": (_ed11e, FIG11),
    "ED14a": (_ed14a, FIG14),
    "ED14b": (_ed14b, FIG14),
    "ED14c": (_ed14c, FIG14),
    "ED14d": (_ed14d, FIG14),
}


def render_panel(panel_id: str, workbook_path: str | Path, out_png: str | Path) -> str:
    """Render one panel from its source-data workbook only."""
    key = panel_id.upper().replace("EXTENDED_DATA_FIG", "").replace("FIG", "").replace("_", "")
    lookup = {k.upper(): k for k in RENDERERS}
    if key not in lookup:
        raise KeyError(f"Unknown panel_id {panel_id!r}; expected one of {sorted(RENDERERS)}")
    fn, expected = RENDERERS[lookup[key]]
    wb_path = Path(workbook_path)
    if not wb_path.is_file():
        raise FileNotFoundError(wb_path)
    return fn(_read(wb_path), out_png)
