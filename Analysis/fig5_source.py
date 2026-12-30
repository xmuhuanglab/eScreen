"""Read-only renderers for Figure 5 panels from Source_Data_Fig5.xlsx.

Every plotted value is read from ../data/source_data/Source_Data_Fig5.xlsx.
Only visual/layout parameters (colours, limits, labels, ranks to annotate) are
hardcoded; no experimental values or statistical conclusions are hardcoded.
"""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Rectangle
import numpy as np
import pandas as pd
import openpyxl
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
SOURCE_XLSX = ROOT / "data" / "source_data" / "Source_Data_Fig5.xlsx"


def _out(name):
    """Relative output path, matching the notebook launched from Analysis/."""
    path = Path("figures") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class _WorkbookCache:
    """Read each worksheet once and cache its rows for section lookup."""

    def __init__(self, path):
        if not path.exists():
            raise FileNotFoundError(path)
        self.path = path
        self.sheets = {}

    def _find(self, sheet, title_prefix):
        if sheet not in self.sheets:
            wb = openpyxl.load_workbook(self.path, read_only=True, data_only=True)
            try:
                self.sheets[sheet] = list(wb[sheet].values)
            finally:
                wb.close()
        rows = self.sheets[sheet]
        for i, row in enumerate(rows):
            if row and isinstance(row[0], str) and row[0].startswith(title_prefix):
                header = rows[i + 1]
                ncol = sum(1 for c in header if c is not None)
                values = []
                for r in rows[i + 2:]:
                    if all(v is None for v in r[:ncol]):
                        break
                    values.append(r[:ncol])
                return header[:ncol], values
        raise ValueError(f"Section '{title_prefix}' not found in {sheet}")

    def frame(self, sheet, title_prefix):
        header, values = self._find(sheet, title_prefix)
        return pd.DataFrame(values, columns=header)

    def stats(self, sheet, title_prefix):
        _, values = self._find(sheet, title_prefix)
        return {str(r[0]): r[1] for r in values}


@lru_cache(maxsize=1)
def _cached_source(path, modified_ns):
    return _WorkbookCache(path)


def _source():
    return _cached_source(SOURCE_XLSX, SOURCE_XLSX.stat().st_mtime_ns)


def _norm01(a):
    a = np.nan_to_num(np.asarray(a, dtype=float))
    hi = np.percentile(a, 99.5)
    a = np.clip(a, 0, hi if hi > 0 else 1)
    return a / (a.max() if a.max() > 0 else 1.0)


def _norm_minmax(x):
    x = np.asarray(x, float)
    return (x - x.min()) / (x.max() - x.min())


def render_5b_se():
    """Figure 5b top: SE validation screen violin."""
    src = _source()
    df = src.frame("Fig5b", "Super-enhancer validation")
    df["LFC_normalized"] = df["LFC_normalized"].astype(float)
    # Same concatenation order as the original npz arrays: nf, f, cf.
    order = ["Non-Functional", "Functional", "Core&Functional"]
    plot_df = pd.DataFrame({
        "LFC": np.concatenate([df.loc[df["group"] == g, "LFC_normalized"].values for g in order]),
        "Group": sum(([g] * int((df["group"] == g).sum()) for g in order), []),
    })
    plt.figure(figsize=(5, 4))
    sns.violinplot(
        data=plot_df, x="Group", y="LFC", order=order,
        palette=["#c6dbef", "#fdd0a2", "#c7e9c0"], cut=0, inner=None, linewidth=1,
    )
    sns.stripplot(
        data=plot_df, x="Group", y="LFC", order=order,
        color="#b2bec3", size=3, alpha=0.1, jitter=True, rasterized=True,
    )
    plt.yticks([0, 0.5, 1], ["0", "0.5", "1"])
    plt.ylim([-0.2, 1.5])
    plt.ylabel("Normalized LFC")
    plt.xlabel("")
    plt.xticks(rotation=0)
    plt.title("SE validation screen")
    plt.tight_layout()
    plt.savefig(_out("Fig5b_SE_validation.pdf"))
    plt.savefig(_out("Fig5b_SE_validation.png"), dpi=300)
    plt.show()


def render_5b_tfrc():
    """Figure 5b bottom: TFRC validation screen violin."""
    src = _source()
    df = src.frame("Fig5b", "TFRC perturbation validation")
    df["LFC_normalized"] = df["LFC_normalized"].astype(float)
    # This block is already in plotting order. Core observations are present
    # once in Functional and once in Core&Functional. Do not expand them again.
    order = ["Non-Functional", "Functional", "Core&Functional"]
    keys = ["assay", "sgrna", "Gene"]
    if set(df['group']) != set(order) or df.duplicated(keys + ['group']).any():
        raise ValueError('Unexpected TFRC groups or repeated observation within group')
    by_group = [df.loc[df.group == g].set_index(keys).LFC_normalized for g in order]
    non, functional, core = by_group
    if not non.index.intersection(functional.index).empty or not functional.reindex(core.index).equals(core):
        raise ValueError('Unexpected TFRC group overlap or conflicting measurements')
    plot_df = df.rename(columns={'group': 'Group', 'LFC_normalized': 'LFC'})
    plt.figure()
    sns.violinplot(
        data=plot_df, x="Group", y="LFC", order=order,
        palette=["#c6dbef", "#fdd0a2", "#c7e9c0"], cut=0, inner=None, linewidth=1,
    )
    sns.stripplot(
        data=plot_df, x="Group", y="LFC", order=order,
        color="#b2bec3", size=3, alpha=0.6, jitter=0.15,
    )
    plt.ylim([-0.2, 1.5])
    plt.yticks([0, 0.5, 1], ["0", "0.5", "1"])
    plt.xlabel("")
    plt.ylabel("LFC")
    plt.title("TFRC validation screen")
    plt.tight_layout()
    plt.savefig(_out("Fig5b_TFRC_validation.pdf"))
    plt.savefig(_out("Fig5b_TFRC_validation.png"), dpi=300)
    plt.show()


def render_5c():
    """Figure 5c: EPHA2 locus necessity/sufficiency and epigenomic tracks."""
    src = _source()
    cre = src.frame("Fig5c", "EPHA2 locus CRE")
    tracks = src.frame("Fig5c", "EPHA2 locus raw epigenetic tracks")
    start, end = 16153000, 16183000
    dnase = tracks["DNase_raw"].to_numpy(float)
    k27ac = tracks["H3K27ac_raw"].to_numpy(float)
    p300 = tracks["EP300_raw"].to_numpy(float)
    positions = np.arange(start, end)
    fig = plt.figure(figsize=(8, 3))
    plt.scatter(cre["start"], cre["necessity"], color="grey", s=15)
    plt.scatter(cre["start"], cre["sufficiency"], color="green", s=15)
    plt.plot(cre["start"], cre["necessity"], color="grey", label="necessity")
    plt.plot(cre["start"], cre["sufficiency"], color="green", label="sufficiency")
    plt.fill_between(positions, -1.0, dnase / dnase.max() - 1.0, color="#95afc0", alpha=0.35)
    plt.fill_between(positions, -1.5, k27ac / k27ac.max() - 1.5, color="#95afc0", alpha=0.35)
    plt.fill_between(positions, -2.0, p300 / p300.max() - 2.0, color="#95afc0", alpha=0.35)
    plt.xlim([start, end])
    plt.ylim([-2.5, 1.0])
    ax = plt.gca()
    ax.tick_params(axis="both", which="both", length=0)
    plt.xticks([16153000, 16163000, 16173000, 16183000],
               ["16153000", "16163000", "16173000", "16183000"])
    plt.yticks([-1.8, -1.3, -0.8, 0.5],
               ["P300 signal", "H3K27ac signal", "DNase signal", "Necessity\n/Sufficiency"])
    plt.title("EphA2 locus: Necessity / Sufficiency Signal", fontsize=10)
    plt.legend(loc="upper left")
    plt.savefig(_out("Fig5c_EphA2.png"), dpi=300, bbox_inches="tight")
    plt.show()


def _style_box(ax, values, labels, colors, p_for_stars, y_line, ylim, yticks, ylabel, title):
    rng = np.random.default_rng(0)
    for i, v in enumerate(values):
        ax.scatter(i + rng.normal(0, 0.055, len(v)), v, s=4, color="#8a9bb0",
                   alpha=0.35, linewidths=0, zorder=1)
    bp = ax.boxplot(values, positions=[0, 1], widths=0.6, patch_artist=True,
                    showmeans=False, showfliers=False, whis=1.5,
                    boxprops={"linewidth": 1.5}, whiskerprops={"linewidth": 1.5},
                    capprops={"linewidth": 1.5}, medianprops={"linewidth": 2, "color": "black"},
                    zorder=3)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    s = "***" if p_for_stars < 0.001 else ("**" if p_for_stars < 0.01 else ("*" if p_for_stars < 0.05 else "ns"))
    ax.plot([0, 1], [y_line, y_line], color="k", linewidth=1)
    ax.plot([0, 0], [y_line - 0.015 * (ylim[1] - ylim[0]), y_line], color="k", linewidth=1)
    ax.plot([1, 1], [y_line - 0.015 * (ylim[1] - ylim[0]), y_line], color="k", linewidth=1)
    ax.text(0.5, y_line + 0.01 * (ylim[1] - ylim[0]), s, va="bottom", ha="center", fontsize=13)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_xlim([-0.5, 1.5])
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis="both", labelsize=10)
    ax.set_title(title, fontsize=10)


def render_5e():
    """Figure 5e: NAR and Gasperini eQTL/enhancer effect enrichment."""
    src = _source()
    nar = src.frame("Fig5e", "NAR enhancer-gene interaction predictions")
    nar_stats = src.stats("Fig5e", "NAR high-vs-background statistics")
    gas = src.frame("Fig5e", "Gasperini high/low experimental effects")
    gas_stats = src.stats("Fig5e", "Gasperini High-vs-Low statistics")
    q75 = float(nar_stats["ipscore_q75"])
    high = nar.loc[nar["ipscore"].astype(float) > q75]
    high_values = -np.log10(high["Pvalue"].astype(float).values)
    random_values = -np.log10(nar["Pvalue"].astype(float).values)
    g_high = gas.loc[gas["group"] == "High", "experimental_effect_exp_beta"].to_numpy(float)
    g_low = gas.loc[gas["group"] == "Low", "experimental_effect_exp_beta"].to_numpy(float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 4.5))
    _style_box(ax1, [high_values, random_values], ["High", "Background"], ["#ec2F4B", "#808080"],
               float(nar_stats["mannwhitney_p_greater"]), 6.3, (-0.5, 7.2), [0, 2, 4, 6],
               "-log10(eQTL Pvalue)", "NAR, Lin et al., 2025")
    ax1.set_xlabel("Association strength", fontsize=10)
    _style_box(ax2, [g_high, g_low], ["High", "Low"], ["#ec2F4B", "#b0b0b0"],
               float(gas_stats["mannwhitney_p_two_sided"]), 45, (-5, 55), [0, 10, 20, 30, 40, 50],
               "Experimental effect size (exp(beta))", "Cell, Gasperini et al., 2019")
    ax2.set_xlabel("Prediction group", fontsize=10)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    plt.tight_layout()
    plt.savefig(_out("Fig5e_eQTL_enrichment.png"), dpi=300, bbox_inches="tight")
    plt.show()


def render_5f():
    """Figure 5f: SMYD3 hub locus, tracks, loops and interaction matrix."""
    src = _source()
    tracks = src.frame("Fig5f", "SMYD3 hub raw epigenetic tracks")
    matrix_df = src.frame("Fig5f", "SMYD3 chromatin interaction matrix")
    conns_df = src.frame("Fig5f", "Chromatin loop anchors")
    genes_df = src.frame("Fig5f", "Gene model coordinates")
    START, END = 246136000, 246196000
    SPAN, COL_BP, NBIN = END - START, 2000, 3000
    matrix = np.asarray(
        [[matrix_df[f"bin_{j}"].iloc[i] for j in range(30)] for i in range(len(matrix_df))],
        dtype=float,
    )
    TRACKS = [("H3K4me3", "#6c7ae0", "H3K4me3_raw"),
              ("H3K27ac", "#e27d9b", "H3K27ac_raw"),
              ("DNase", "#b59a3a", "DNase_raw"),
              ("GATA1", "#e895b4", "GATA1_raw"),
              ("CTCF", "#3d5a80", "CTCF_raw")]
    LWS = [4.97, 4.32, 1.3, 1.17, 0.98]
    HUB_COL = 8
    fig = plt.figure(figsize=(4.4, 3.8), dpi=300)
    left, width = 0.28, 0.66
    track_h, track_gap = 0.046, 0.016
    y0 = 0.58
    pos = np.linspace(0, SPAN, NBIN)

    ax_top = fig.add_axes([left, y0 + 5 * (track_h + track_gap) + 0.005, width, 0.085])
    ax_top.set_xlim(START, END)
    ax_top.set_ylim(0, 1.9)
    body_row = genes_df.loc[genes_df["feature_type"] == "gene_body"].iloc[0]
    body_lo = int(body_row["start_bp"])
    body_hi = int(body_row["end_bp"])
    ax_top.plot([body_lo, body_hi], [0.28, 0.28], color="#7f8c8d", lw=0.7)
    for _, r in genes_df.loc[genes_df["feature_type"] == "exon"].iterrows():
        a, b = int(r["start_bp"]), int(r["end_bp"])
        ax_top.add_patch(Rectangle((a, 0.17), b - a, 0.22, facecolor="#b2bec3",
                                   edgecolor="#7f8c8d", linewidth=0.3))
    for gx in np.linspace(START + 6000, body_hi - 3000, 9):
        ax_top.annotate("", xy=(gx - 1200, 0.28), xytext=(gx, 0.28),
                        arrowprops=dict(arrowstyle="->", color="#636e72", lw=0.6))
    ax_top.text((START + END) / 2, 0.62, "SMYD3", ha="center", va="bottom", fontsize=6.5, fontstyle="italic")
    ax_top.plot([START + 0.02 * SPAN, START + 0.34 * SPAN], [1.30, 1.30], color="#636e72", lw=0.8)
    ax_top.plot([START + 0.37 * SPAN, END - 0.01 * SPAN], [1.30, 1.30], color="#636e72", lw=0.8)
    ax_top.text(START + 0.16 * SPAN, 1.38, "Hub", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax_top.text(START + 0.64 * SPAN, 1.38, "Non-Hub", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax_top.axis("off")

    axes_tr = []
    for i, (name, color, col) in enumerate(TRACKS):
        ax = fig.add_axes([left, y0 + (4 - i) * (track_h + track_gap), width, track_h])
        arr = _norm01(tracks[col].to_numpy(float))
        ax.fill_between(pos, 0, arr, color=color, alpha=0.85, linewidth=0)
        ax.set_xlim(0, SPAN)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([])
        ax.set_xticks([])
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_linewidth(0.5)
            ax.spines[s].set_color("#636e72")
        ax.text(-0.02, 0.5, name, transform=ax.transAxes, ha="right", va="center", fontsize=6)
        axes_tr.append(ax)
        ax.axvspan(HUB_COL * COL_BP, (HUB_COL + 1) * COL_BP, color="#d63031", alpha=0.12, zorder=0)
    for ax in axes_tr:
        ax.axvspan(18 * COL_BP, 19 * COL_BP, color="#0984e3", alpha=0.12, zorder=0)

    ax_arc = fig.add_axes([left, 0.385, width, 0.085])
    ax_arc.set_xlim(0, SPAN)
    ax_arc.set_ylim(0, 1.0)
    for idx, r in conns_df.iterrows():
        x1, x2 = int(r["x1_bp_from_START"]), int(r["x2_bp_from_START"])
        lo, hi = min(x1, x2), max(x1, x2)
        w = hi - lo
        h = min(0.95, 0.22 + 0.75 * (w / SPAN))
        ax_arc.add_patch(Arc(((lo + hi) / 2, 0.05), width=w, height=h * 2, theta1=0, theta2=180,
                             color="#d63031", alpha=0.65, linewidth=LWS[int(idx)]))
    ax_arc.axis("off")
    ax_arc.axvspan(HUB_COL * COL_BP, (HUB_COL + 1) * COL_BP, color="#b2bec3", alpha=0.45)

    ax_hm = fig.add_axes([left, 0.10, width, 0.27])
    cmap = mcolors.ListedColormap(["white", "#6c3483"])
    ax_hm.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=max(1.0, float(matrix.max())),
                 extent=[0, SPAN, 0, matrix.shape[0]], interpolation="nearest", rasterized=True)
    ax_hm.axvspan(HUB_COL * COL_BP, (HUB_COL + 1) * COL_BP, color="#7f8c8d", alpha=0.35)
    ax_hm.set_xlim(0, SPAN)
    ax_hm.set_xticks([0, SPAN / 2, SPAN])
    ax_hm.set_xticklabels(["chr1: 246,136,000", "", "246,196,000"], fontsize=6)
    ax_hm.get_xticklabels()[0].set_ha("left")
    ax_hm.get_xticklabels()[2].set_ha("right")
    ax_hm.set_yticks([])
    for s in ["top", "right", "left"]:
        ax_hm.spines[s].set_visible(False)
    ax_hm.spines["bottom"].set_linewidth(0.5)
    ax_hm.text(-0.08, 0.5, "Necessary elements\ncombination affect rank",
               transform=ax_hm.transAxes, rotation=90, ha="center", va="center", fontsize=6)
    fig.savefig(_out("Fig5f_SMYD3.png"), dpi=300)
    fig.savefig(_out("Fig5f_SMYD3.pdf"), dpi=300)
    plt.show()


def _draw_genes(ax, genes, startpoint=0, promoter_params=(1000, 0.2, 1000), gene_ylim=(-4.5, -3.5)):
    gene_block = [gene_ylim[0], 0.8 * gene_ylim[1] + 0.2 * gene_ylim[0]]
    prom_height = [gene_block[1], gene_ylim[1]]
    for gene in genes:
        exon_starts = [s - startpoint for s, e in gene["exons"]]
        exon_ends = [e - startpoint for s, e in gene["exons"]]
        direction = 1 if gene["strand"] == "+" else -1
        if exon_starts and exon_ends:
            ax.hlines(y=np.mean(gene_block), xmin=min(exon_starts), xmax=max(exon_ends), color="#34ace0")
            for s, e in zip(exon_starts, exon_ends):
                ax.fill_betweenx(gene_block, [s, s], [e, e], facecolor="black")
            x_loc = exon_starts[0] if direction == 1 else exon_ends[-1]
            ax.vlines(x=x_loc, ymin=prom_height[0], ymax=prom_height[1], color="black", linewidth=0.5)
            ax.arrow(x=x_loc, y=prom_height[1], dx=direction * promoter_params[0], dy=0, linewidth=0.5,
                     head_width=promoter_params[1], head_length=promoter_params[2], fc="k", ec="k")


def render_5g():
    """Figure 5g: TFRC local landscape with top-10 CRE lollipops."""
    src = _source()
    ccres = src.frame("Fig5g", "ENCODE cCREs in the TFRC window")
    bins = src.frame("Fig5g", "TFRC prediction bins")
    top10 = src.frame("Fig5g", "Top 10 CREs ranked by raw prediction")
    tracks = src.frame("Fig5g", "TFRC locus raw epigenetic tracks")
    transcripts = src.frame("Fig5g", "TFRC transcripts")
    exons = src.frame("Fig5g", "TFRC transcript exons")
    eloci = src.frame("Fig5g", "Enhancer loci annotations")
    WS, WE = 196_054_000, 196_214_000
    BASE, AMP = -0.4, 1.0
    MID, TOP = BASE + 0.5 * AMP, BASE + AMP
    MIN_GAP = 2200
    COL_NESS, COL_SUFF = "#7f8c8d", "#1e8e3e"
    REF_N_TOP = 10

    o_flat = bins["raw_prediction_o_flat"].to_numpy(float)
    pred = _norm_minmax(o_flat)
    positions = np.arange(WS, WE)
    signals = {
        name: tracks[col].to_numpy(float)
        for name, col in [("CTCF", "CTCF_raw"), ("DNase", "DNase_raw"), ("ATAC", "ATAC_raw"),
                          ("H3K27ac", "H3K27ac_raw"), ("H3K4me3", "H3K4me3_raw")]
    }
    genes = []
    for _, r in transcripts.iterrows():
        idx = int(r["transcript_index"])
        genes.append({
            "name": r["name"], "start": int(r["start"]), "end": int(r["end"]),
            "strand": r["strand"],
            "exons": [(int(e["exon_start"]), int(e["exon_end"]))
                      for _, e in exons.loc[exons["transcript_index"] == idx].iterrows()],
        })
    eloci["summit"] = (eloci["start"].astype(int) + eloci["end"].astype(int)) // 2

    # Original selection rule: rank cCREs by the raw prediction of the single
    # 200-bp bin containing each CRE start (mapped_loci), then min-max normalize
    # the top-10 necessity/sufficiency values within the selected set.
    tfrclist = ccres.copy()
    loci = (tfrclist["start"].astype(int).to_numpy() - WS) // 200
    assert np.all((loci >= 0) & (loci < len(o_flat)))
    tfrclist["pred_loci"] = o_flat[loci]
    reftop = (tfrclist.sort_values("pred_loci", ascending=False, kind="stable")
              .head(REF_N_TOP).copy().reset_index(drop=True))
    reftop.insert(0, "rank", np.arange(1, len(reftop) + 1))
    reftop["ness_norm"] = _norm_minmax(reftop["ness"].to_numpy(float))
    reftop["suff_norm"] = _norm_minmax(reftop["suff"].to_numpy(float))
    reftop = reftop.sort_values("start").reset_index(drop=True)
    # Cross-check the derived selection against the stored curation table.
    assert set(reftop["id"]) == set(top10["id"])
    assert dict(zip(reftop["id"], reftop["rank"])) == dict(
        zip(top10["id"], top10["rank_by_raw_startbin_prediction"].astype(int))
    )

    ref_x = reftop["start"].to_numpy(float).copy()
    for i in range(1, len(ref_x)):
        if ref_x[i] - ref_x[i - 1] < MIN_GAP:
            ref_x[i] = ref_x[i - 1] + MIN_GAP
    orange_cre_ids = set(reftop["id"])

    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(12, 6.3))
    fig.subplots_adjust(left=0.08, right=0.91, bottom=0.15, top=0.91)
    flag = 0
    # The original staggered rows use genomic order, not workbook row order.
    for (s, e, name), _ in ccres.groupby(['start', 'end', 'id'], sort=True):
        c = "#e67e22" if name in orange_cre_ids else "#747d8c"
        ax.add_patch(patches.Rectangle((s, 2.5 - flag * 0.2), 500, 0.2, edgecolor=None,
                                       facecolor=c, alpha=1.0, linewidth=1.5, zorder=3))
        flag = 0 if flag == 4 else flag + 1
    random.seed(0)
    for _, rw in eloci.iterrows():
        if WS < rw["summit"] < WE:
            ax.text(x=rw["summit"] - 250, y=2.0 + random.random() * 0.5, s=rw["id"], fontsize=8, zorder=6)
    for i in range(800):
        ax.add_patch(patches.Rectangle((i * 200 + WS, 0.8), 500, pred[i] * 0.8,
                                       edgecolor=None, facecolor="#1e90ff", alpha=1.0, linewidth=1.5, zorder=2))
    for y_base, name in [(-1.0, "CTCF"), (-1.5, "DNase"), (-2.0, "ATAC"),
                         (-2.5, "H3K27ac"), (-3.0, "H3K4me3")]:
        sig = signals[name]
        ax.fill_between(positions, y_base, sig / sig.max() / 2 + y_base, color="#95afc0", alpha=0.4)
    _draw_genes(ax, genes, startpoint=0, gene_ylim=(-4.5, -3.5))

    y_ness = MID + 0.5 * AMP * reftop["ness_norm"].to_numpy()
    y_suff = BASE + 0.5 * AMP * reftop["suff_norm"].to_numpy()
    ranks = reftop["rank"].to_numpy()
    for xi, yn, ys in zip(ref_x, y_ness, y_suff):
        ax.vlines(xi, yn, TOP, color=COL_NESS, lw=1.3, alpha=0.95, zorder=4)
        ax.scatter(xi, yn, color=COL_NESS, s=34, zorder=5, edgecolor="white", linewidth=0.4)
        ax.vlines(xi, BASE, ys, color=COL_SUFF, lw=1.3, alpha=0.95, zorder=4)
        ax.scatter(xi, ys, color=COL_SUFF, s=34, zorder=6, edgecolor="white", linewidth=0.4)
    for i, (xi, r) in enumerate(zip(ref_x, ranks)):
        ax.text(xi, TOP + 0.04 + (i % 3) * 0.065, f"#{int(r)}", ha="center", va="bottom",
                fontsize=6, color="#333333", zorder=7)
    ax.set_yticks([2.2, 1.0, MID, -0.9, -1.4, -1.9, -2.4, -2.9, -4.0])
    ax.set_yticklabels(["ENCODE CRE", "Prediction", "Necessity/Sufficiency", "CTCF", "DNase",
                        "ATAC", "H3K27ac", "H3K4me3", "Transcript"])
    ax.set_xlim(WS, WE)
    ax.set_ylim(-5.0, 3.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("TFRC local landscape | CRE start-bin prediction top-10: normalized necessity / sufficiency (lollipops)",
                 loc="left", fontsize=10.5)
    axr = ax.twinx()
    axr.set_ylim(-5.0, 3.0)
    axr.set_yticks([BASE, MID, TOP])
    axr.set_yticklabels(["0", "0.5", "1"])
    axr.tick_params(axis="y", labelsize=7, length=2, pad=2)
    axr.set_ylabel("normalized score", fontsize=7, rotation=270, labelpad=10)
    axr.spines["top"].set_visible(False)
    handles = [
        Line2D([0], [0], color=COL_NESS, marker="o", markersize=5, lw=1.3, label="Necessity"),
        Line2D([0], [0], color=COL_SUFF, marker="o", markersize=5, lw=1.3, label="Sufficiency"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.006), frameon=False,
              fontsize=8, handlelength=1.5, borderaxespad=0, ncol=2, columnspacing=1.2, handletextpad=0.5)
    notes = [
        "Orange ENCODE CRE bars: the 10 selected CREs; #rank = rank by raw prediction at the CRE start bin (mapped_loci).",
        "Selection uses the single 200 bp bin at (CRE.start - WS) // 200, not the mean over the CRE-covered bins; normalization is plotting only.",
        "ness/suff min-max within top-10; grey hangs from 1.0, green rises from 0; lollipops nudged when closer than 2.2 kb.",
    ]
    for k, note in enumerate(notes):
        fig.text(0.01, 0.042 - k * 0.0155, note, fontsize=7, color="#666666")
    out_png = _out("Fig5g_TFRC_landscape.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.show()
    return out_png


def _rra_plot(df, score_col, label_ids, title, out_name, y_offsets=None):
    df = df.copy()
    df["log_score_plot"] = -np.log10(df[score_col].astype(float))
    df_rank = df.sort_values(by="log_score_plot", ascending=False).reset_index(drop=True)
    df_rank["rank"] = df_rank.index + 1
    threshold = 1.3
    plt.figure(figsize=(5, 4))
    plt.scatter(df_rank["rank"], df_rank["log_score_plot"], facecolors="none",
                edgecolors="#b2bec3", s=60, linewidths=0.5)
    highlight = df_rank["log_score_plot"] > threshold
    plt.scatter(df_rank.loc[highlight, "rank"], df_rank.loc[highlight, "log_score_plot"],
                facecolors="none", edgecolors="#e17055", s=60, linewidths=1)
    plt.axhline(y=threshold, linestyle="--", linewidth=1)
    plt.xlabel("Rank (sorted by log_score_plot)")
    plt.ylabel("log_score_plot")
    plt.title(title)
    df_label = df_rank[df_rank["id"].isin(label_ids)]
    for i, (_, row) in enumerate(df_label.iterrows()):
        y_offset = y_offsets[i] if y_offsets is not None else 5
        plt.annotate(row["id"], xy=(row["rank"], row["log_score_plot"]),
                     xytext=(20, y_offset), textcoords="offset points", fontsize=8,
                     ha="left", va="center" if y_offset > 0 else "top",
                     arrowprops=dict(arrowstyle="->", linewidth=0.6, color="#636e72"))
    plt.tight_layout()
    plt.savefig(_out(out_name), dpi=300)
    plt.show()


def render_5i_facs():
    """Figure 5i left: TFRC FACS RRA rank plot."""
    src = _source()
    df = src.frame("Fig5i", "TFRC FACS screen")
    label_ids = ["SEC61G", "MRPL39", "CARS", "SEC61A1", "ATP5B", "HARS", "NonTarget",
                 "AML_TFRC-E37", "AML_TFRC-E31", "AML_TFRC-E11", "AML_TFRC-E34",
                 "AML_TFRC-E35", "AML_TFRC-E55"]
    _rra_plot(df, "pos_score", label_ids, "TFRC FACS", "TFRC_FACS_RRAplot.pdf")


def render_5i_pro():
    """Figure 5i right: TFRC proliferation RRA rank plot."""
    src = _source()
    df = src.frame("Fig5i", "TFRC proliferation screen")
    label_ids = ["SEC61G", "MRPL39", "CARS", "SEC61A1", "ATP5B", "HARS", "NonTarget",
                 "AML_TFRC-E38", "AML_TFRC-E37", "AML_TFRC-E51"]
    y_offsets = [40 - 5 * i for i in range(len(label_ids))]
    _rra_plot(df, "neg_score", label_ids, "TFRC Proliferation", "TFRCPro_RRAplot.pdf", y_offsets=y_offsets)


def render_all():
    """Render every Figure 5 panel from Source_Data_Fig5.xlsx."""
    for fn in [render_5b_se, render_5b_tfrc, render_5c, render_5e, render_5f,
               render_5g, render_5i_facs, render_5i_pro]:
        fn()
