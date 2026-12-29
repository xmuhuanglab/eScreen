"""ED12b — Strategy 3 (the rightmost subplot) from the Siraj MPRA notebook.

Original plotting cell:
  /cluster2/huanglab/liquan/data/eSCREEN/202604_rebuttal/20260627-SirajMPRAdata.ipynb
  cell index 21 (last non-empty/executed code cell; index 22 is empty)

This renderer reads ONLY the local reproduction workbook. The original long-format
selection is reconstructed from all 227,046 stored predictions in ED12b_plot_data:
  Top 1%     = |log2FC| where eScreen > quantile(eScreen, 0.99)
  Top 10%    = |log2FC| where eScreen > quantile(eScreen, 0.90)
  Background = |log2FC| for all rows
Top 10% is deliberately not disjoint from Top 1%, exactly as in the original.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from openpyxl import load_workbook
from scipy.stats import mannwhitneyu


GROUPS = ["Top 1%", "Top 10%", "Background"]
PALETTE = {"Top 1%": "#c0392b", "Top 10%": "#e67e22", "Background": "#7f8c8d"}
EXPECTED_P = {
    "top1_vs_background": "9.9984e-01",
    "top10_vs_background": "2.6583e-78",
    "top1_vs_top10": "1.0000e+00",
}


def _read_values(workbook_path: Path):
    wb = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        stats_ws = wb["ED12b_statistics"]
        stat_rows = list(stats_ws.iter_rows(values_only=True))
        assert list(stat_rows[0]) == ["quantity", "value", "notes"]
        stats = {str(r[0]): r[1] for r in stat_rows[1:] if r and r[0] is not None}
        n = int(stats["n_rows"])

        ws = wb["ED12b_plot_data"]
        it = ws.iter_rows(values_only=True)
        header = list(next(it))
        wanted = ["source_row", "eScreen", "log2FC", "abs_log2FC", "in_top10", "in_top1"]
        assert all(k in header for k in wanted), header
        ci = {k: header.index(k) for k in wanted}
        score = np.empty(n, dtype=float)
        log2fc = np.empty(n, dtype=float)
        abs_lfc = np.empty(n, dtype=float)
        in_top10 = np.empty(n, dtype=np.int8)
        in_top1 = np.empty(n, dtype=np.int8)
        row_count = 0
        for row_count, row in enumerate(it, start=1):
            i = row_count - 1
            assert i < n and int(row[ci["source_row"]]) == i
            score[i] = float(row[ci["eScreen"]])
            log2fc[i] = float(row[ci["log2FC"]])
            abs_lfc[i] = float(row[ci["abs_log2FC"]])
            in_top10[i] = int(row[ci["in_top10"]])
            in_top1[i] = int(row[ci["in_top1"]])
        assert row_count == n
    finally:
        wb.close()
    return stats, score, log2fc, abs_lfc, in_top10, in_top1


def render_panel(panel_id: str, workbook_path: str | Path, out_png: str | Path) -> Path:
    assert str(panel_id).upper() == "ED12B", panel_id
    workbook_path = Path(workbook_path)
    out_png = Path(out_png)
    stats, score, log2fc, abs_lfc, flag10, flag1 = _read_values(workbook_path)

    # Integrity and selection checks against the independently saved reference statistics.
    assert len(score) == 227046
    assert np.isfinite(score).all() and np.isfinite(log2fc).all() and np.isfinite(abs_lfc).all()
    assert np.allclose(abs_lfc, np.abs(log2fc), rtol=0.0, atol=1e-14)
    q99 = float(np.quantile(score, 0.99))
    q90 = float(np.quantile(score, 0.90))
    assert np.isclose(q99, float(stats["eScreen_q99"]), rtol=0.0, atol=1e-14)
    assert np.isclose(q90, float(stats["eScreen_q90"]), rtol=0.0, atol=1e-14)
    mask1 = score > q99
    mask10 = score > q90
    assert np.array_equal(mask1, flag1.astype(bool))
    assert np.array_equal(mask10, flag10.astype(bool))
    assert (int(mask1.sum()), int(mask10.sum()), len(abs_lfc)) == (2271, 22705, 227046)

    groups = [abs_lfc[mask1], abs_lfc[mask10], abs_lfc]
    tests = {
        "top1_vs_background": mannwhitneyu(groups[0], groups[2], alternative="greater"),
        "top10_vs_background": mannwhitneyu(groups[1], groups[2], alternative="greater"),
        "top1_vs_top10": mannwhitneyu(groups[0], groups[1], alternative="greater"),
    }
    for key, result in tests.items():
        assert format(float(result.pvalue), ".4e") == EXPECTED_P[key]
        assert np.isclose(float(result.pvalue), float(stats[key + "_pvalue"]), rtol=0.0, atol=1e-15)
        assert np.isclose(float(result.statistic), float(stats[key + "_U"]), rtol=0.0, atol=1e-6)

    # Rebuild the original long-format Strategy 3 table: full data, no sampling.
    df_plot = pd.DataFrame({
        "Group": np.repeat(np.asarray(GROUPS, dtype=object), [len(v) for v in groups]),
        "value": np.concatenate(groups),
    })
    p_hh_bg = float(tests["top1_vs_background"].pvalue)
    p_h_bg = float(tests["top10_vs_background"].pvalue)
    p_hh_h = float(tests["top1_vs_top10"].pvalue)

    # The paper shows only the rightmost, third strategy from the original 1x3 figure.
    # It crops the original subplot title and overall suptitle, so neither is added here.
    fig, ax = plt.subplots(figsize=(6.1, 6.2))
    with warnings.catch_warnings():
        # Upstream seaborn compatibility notice only; keep the original plotting call.
        warnings.simplefilter("ignore", category=FutureWarning)
        sns.violinplot(data=df_plot, x="Group", y="value", order=GROUPS,
                       palette=PALETTE, inner="box", linewidth=1.2, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("value", fontsize=12)

    ymax = float(df_plot["value"].max())
    ymin = float(df_plot["value"].min())
    yr = ymax - ymin

    # Top 1% vs Background (red text, bracket groups 0-2).
    y1 = ymax + yr * 0.04
    ax.plot([0, 2], [y1, y1], color="gray", lw=0.8)
    ax.text(1, y1 + yr * 0.01, f"p = {p_hh_bg:.4e}",
            ha="center", va="bottom", fontsize=8.5, color="#c0392b")

    # Top 10% vs Background (orange text, bracket groups 1-2).
    y2 = ymax + yr * 0.12
    ax.plot([1, 2], [y2, y2], color="gray", lw=0.8)
    ax.text(1.5, y2 + yr * 0.01, f"p = {p_h_bg:.4e}",
            ha="center", va="bottom", fontsize=8.5, color="#e67e22")

    # Top 1% vs Top 10% (gray text, bracket groups 0-1).
    y3 = ymax + yr * 0.20
    ax.plot([0, 1], [y3, y3], color="gray", lw=0.8)
    ax.text(0.5, y3 + yr * 0.01, f"p = {p_hh_h:.4e}",
            ha="center", va="bottom", fontsize=8.5, color="gray")

    # Sample sizes, printed below each violin at the exact original positions.
    for gi, group in enumerate(GROUPS):
        n = int((df_plot["Group"] == group).sum())
        ax.text(gi, ymin - yr * 0.1, f"n={n:,}", ha="center", va="top", fontsize=8, color="gray")

    ax.set_ylim(ymin - yr * 0.18, y3 + yr * 0.06)
    ax.tick_params(axis="x", labelsize=10)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    print(render_panel("ED12b", here.parent / "source_data" / "Source_Data_Extended_Data_Fig12.xlsx",
                       here / "renders" / "ED12b.png"))
