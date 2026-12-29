"""Render numeric panels ED11b and ED11c from the local source-data workbook only.

Public API:
    render_panel(panel_id, workbook_path, out_png)
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from openpyxl import load_workbook

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

MOTIF_LIST = {
    "MXI1", "MAX", "MNT", "MAX::MYC", "BCL11A", "FLI1::FOXI1",
    "MYB", "RUNX3", "GATA1",
}
THRESHOLD = 1.3
RED = "#d66e5d"
GRAY = "#a6b5bc"
BAR = "#dc9397"


def _rows(wb, sheet_name: str) -> list[dict]:
    rows = list(wb[sheet_name].values)
    header = [str(h) for h in rows[0]]
    return [dict(zip(header, r)) for r in rows[1:]]


def _render_ed11b(wb, out_png: Path) -> None:
    entries = _rows(wb, "ED11b_Replicate_Corr")
    by_cond = {e["condition"]: e for e in entries}
    labels = ["day28\n(K562)", "day28\n(MOLM-13)"]
    values = [float(by_cond["K562"]["pearson_r"]), float(by_cond["MOLM-13"]["pearson_r"])]
    colors = ["#eeaaa2", "#f6c77c"]

    fig, ax = plt.subplots(figsize=(4.2, 4.0), dpi=220)
    bars = ax.bar(labels, values, width=0.62, color=colors, edgecolor="none", zorder=3)
    ax.set_ylim(0, 0.88)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Pearson's r", fontsize=11)
    ax.set_title("Correlation between\nbiological replicates", fontsize=11, pad=10)
    ax.yaxis.grid(True, color="#e7e9ec", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, labelsize=9.5)
    ax.tick_params(axis="y", labelsize=9)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.2f}",
                ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _label_with_leader(ax, x: float, y: float, text: str, xoff: float = 20,
                       yoff: float = 0.0, color: str = "black") -> None:
    # Point to label offset using the notebook's x+20 shift convention.
    ax.annotate(text, xy=(x, y), xytext=(x + xoff, y + yoff),
                fontsize=8.5, color=color, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="black", lw=0.6,
                                shrinkA=1, shrinkB=2),
                annotation_clip=False)


def _render_ed11c(wb, out_png: Path) -> None:
    motif = _rows(wb, "ED11c_Motif_Rank")
    pathway = sorted(_rows(wb, "ED11c_GO_Selected"),
                     key=lambda r: float(r["Adjusted P-value"]))

    fig = plt.figure(figsize=(11.6, 3.75), dpi=220, facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.25], wspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    ranks = [int(r["rank"]) for r in motif]
    rras = [float(r["RRA"]) for r in motif]
    ids = [str(r["id"]) for r in motif]
    high_x, high_y = [], []
    low_x, low_y = [], []
    for i, value in zip(ranks, rras):
        if value > THRESHOLD:
            high_x.append(i); high_y.append(value)
        else:
            low_x.append(i); low_y.append(value)
    ax.scatter(low_x, low_y, s=28, facecolors="none", edgecolors=GRAY, linewidths=0.9, zorder=2)
    ax.scatter(high_x, high_y, s=46, facecolors="none", edgecolors=RED, linewidths=1.15, zorder=3)
    ax.axhline(THRESHOLD, color="#a4b0be", linestyle="--", linewidth=0.8, zorder=1)

    # Exact notebook labeling rules (cell 1). Alternate vertical offsets to reduce overlap.
    special_positions = []
    for i, (rid, value) in enumerate(zip(ids, rras)):
        if "ess" in rid:
            yoff = -0.16 if rid == "splice_nonessential_pang" else 0.0
            _label_with_leader(ax, i, value, rid, xoff=20, yoff=yoff)
            special_positions.append((i + 20, value + yoff))
        elif rid in MOTIF_LIST and value > THRESHOLD:
            sign = {0: 1, 1: 0, 2: -1}[i % 3]
            _label_with_leader(ax, i, value, rid, xoff=20, yoff=0.12 * sign)
            special_positions.append((i + 20, value + 0.12 * sign))
        elif "AAVS1" in rid and value <= THRESHOLD:
            _label_with_leader(ax, i, value, rid, xoff=20, yoff=0.0)
            special_positions.append((i + 20, value))

    ax.set_xlim(-10, 610)
    ax.set_ylim(-0.05, 4.95)
    ax.set_xticks([0, 100, 200, 300, 400, 500, 600])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Rank", fontsize=10)
    ax.set_ylabel("tRRA", fontsize=10)
    ax.set_title("MOLM13 cell line (ABE)", fontsize=11, pad=8)

    ax2 = fig.add_subplot(gs[0, 1])
    y = list(range(len(pathway)))[::-1]
    scores = [-math.log10(float(r["Adjusted P-value"])) for r in pathway]
    ax2.barh(y, scores, height=0.72, color=BAR, edgecolor="none", zorder=2)
    for yi, score, rec in zip(y, scores, pathway):
        ax2.text(0.06, yi, str(rec["Term"]), va="center", ha="left",
                 fontsize=8.3, color="black", zorder=3)
    ax2.set_xlim(0, 3.05)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_yticks([])
    ax2.set_xlabel("-log10(Adjusted P-value)", fontsize=10)
    ax2.set_ylabel("Gene Ontology", fontsize=10)
    ax2.set_title("MOLM13 cell line (ABE)", fontsize=11, pad=8)
    for spine in ("left", "bottom"):
        ax2.spines[spine].set_linewidth(0.8)

    fig.subplots_adjust(left=0.055, right=0.99, top=0.90, bottom=0.15, wspace=0.30)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_panel(panel_id: str, workbook_path: str | Path, out_png: str | Path) -> Path:
    """Render one panel from a local workbook; returns the written PNG path."""
    key = str(panel_id).strip().upper()
    if key not in {"ED11B", "ED11C"}:
        raise ValueError(f"Unsupported panel_id: {panel_id}")
    wb_path = Path(workbook_path)
    if not wb_path.is_file():
        raise FileNotFoundError(wb_path)
    wb = load_workbook(wb_path, read_only=True, data_only=True)
    try:
        out = Path(out_png)
        if key == "ED11B":
            _render_ed11b(wb, out)
        else:
            _render_ed11c(wb, out)
        return out
    finally:
        wb.close()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    workbook = root / "Source_Data_Extended_Data_Fig11bc.xlsx"
    for pid in ("ED11b", "ED11c"):
        render_panel(pid, workbook, root / "renders" / f"{pid}.png")
