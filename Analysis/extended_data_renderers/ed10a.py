"""Render Extended Data Fig. 10a gradient-saliency tracks from its workbook.

Entry point:
    render_panel(panel_id, workbook_path, out_png)

Only the local Source_Data workbook is read. The vendored logomaker 0.8.7 is
loaded from ``Reproduction/vendor``. The original pipeline's JASPAR motif logo
headers are intentionally shown as TF/JASPAR/CRE text labels, as requested by
the user; the three cell-line gradient tracks below them are redrawn from the
recovered absolute selected-base gradient-attribution values.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd

PACKAGE = Path(__file__).resolve().parent
VENDOR = PACKAGE / "vendor"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))
import logomaker  # noqa: E402


EXPECTED_CASES = [
    ("POU5F1", "hPSC"),
    ("SOX2", "hPSC"),
    ("TAL1", "K562"),
    ("HNF4A", "HepG2"),
    ("NANOG", "hPSC"),
    ("NFE2", "K562"),
    ("CEBPA", "HepG2"),
    ("GATA1", "K562"),
    ("HNF1A", "HepG2"),
]
CASES = ("K562", "hPSC", "HepG2")


def _rows(ws) -> list[list]:
    iterator = ws.iter_rows(values_only=True)
    header = [str(v) for v in next(iterator)]
    return header, [dict(zip(header, row)) for row in iterator if any(v is not None for v in row)]


def render_panel(panel_id: str, workbook_path, out_png) -> Path:
    if panel_id.upper() != "ED10A":
        raise ValueError(f"ed10a renderer only handles ED10A, got {panel_id!r}")
    workbook_path = Path(workbook_path)
    out_png = Path(out_png)
    wb = openpyxl.load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        case_header, case_rows = _rows(wb["ED10a_case_studies"])
        track_header, track_rows = _rows(wb["ED10a_tracks"])
    finally:
        wb.close()

    assert len(case_rows) == len(EXPECTED_CASES) == 9
    assert len(track_rows) == 9 * len(CASES) * 200
    for row, expected in zip(case_rows, EXPECTED_CASES):
        assert (row["tf"], row["target_cell_line"]) == expected, (row["tf"], expected)
        assert len(row["window_sequence"]) == 200
        assert row["motif_hi_in_window"] - row["motif_lo_in_window"] + 1 > 0

    by_key: dict[tuple[str, str], dict[int, tuple[str, float]]] = {}
    for row in track_rows:
        key = (row["cre_id"], row["cell_line"])
        i = int(row["position_index"])
        by_key.setdefault(key, {})[i] = (str(row["base"]).strip().upper(), float(row["contribution_abs"]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
    fig = plt.figure(figsize=(13.4, 11.2), dpi=180)
    outer = fig.add_gridspec(
        3, 3, left=0.075, right=0.985, bottom=0.055, top=0.935,
        wspace=0.29, hspace=0.42,
    )
    base_idx = {"A": 0, "C": 1, "G": 2, "T": 3}

    for k, case in enumerate(case_rows):
        r, c = divmod(k, 3)
        inner = outer[r, c].subgridspec(4, 1, height_ratios=[1.14, 1.0, 1.0, 1.0], hspace=0.13)
        header_ax = fig.add_subplot(inner[0])
        track_axes = [fig.add_subplot(inner[j + 1]) for j in range(3)]
        tf, jaspar, cre = case["tf"], case["jaspar_id"], case["cre_id"]
        seq = str(case["window_sequence"]).strip().upper()
        lo = int(case["motif_lo_in_window"])
        hi = int(case["motif_hi_in_window"])

        header_ax.axis("off")
        header_ax.text(0.5, 0.68, f"{tf}  ·  {jaspar}", ha="center", va="center",
                       fontsize=12.5, fontweight="bold", color="#20263a")
        header_ax.text(0.5, 0.18, f"CRE {cre}   |   motif window {lo}–{hi}",
                       ha="center", va="center", fontsize=7.8, color="#4a5060")
        header_ax.set_xlim(-0.5, 199.5)
        header_ax.set_ylim(0, 1)
        header_ax.plot([lo, hi], [0.00, 0.00], color="#777777", lw=1.0, solid_capstyle="butt")
        for x in (lo, hi):
            header_ax.axvline(x, color="#999999", lw=0.7, ls="--", ymin=0.0, ymax=0.24)

        mats = {}
        ymax = 0.0
        for cl in CASES:
            trk = by_key.get((cre, cl), {})
            assert set(trk) == set(range(200)), (cre, cl, len(trk))
            mat = np.zeros((200, 4), dtype=float)
            for i in range(200):
                base, value = trk[i]
                assert base == seq[i], (cre, cl, i, base, seq[i])
                assert value > 0
                mat[i, base_idx[base]] = value
            mats[cl] = mat
            ymax = max(ymax, float(mat.max()))

        for j, (ax, cl) in enumerate(zip(track_axes, CASES)):
            df = pd.DataFrame(mats[cl], index=np.arange(200), columns=["A", "C", "G", "T"])
            logo = logomaker.Logo(df, ax=ax, color_scheme="classic")
            logo.style_spines(visible=False)
            y_top = ymax * 1.15
            ax.set_ylim(0, y_top)
            ax.set_xlim(-0.5, 199.5)
            # Only two clean shared-scale ticks per track; the panel is already
            # dense, and the paper's own tracks use small, sparse y annotations.
            ax.set_yticks([0.0, ymax])
            ax.set_yticklabels(["0", f"{ymax:.2f}"], fontsize=6.0)
            ax.set_ylabel(cl, fontsize=8, rotation=0, labelpad=21, va="center")
            ax.tick_params(axis="y", labelsize=6.2, length=2, pad=1.5)
            ax.tick_params(axis="x", labelsize=6.2, length=2, pad=1.5)
            for x in (lo, hi):
                ax.axvline(x, color="#777777", ls="--", lw=0.75, zorder=0)
            # A faint baseline makes the very small contributions readable.
            ax.plot([-0.5, 199.5], [0, 0], color="#d5d5d5", lw=0.45, zorder=0)
            if j < 2:
                ax.tick_params(labelbottom=False)
            else:
                tick_pos = np.array([0, 50, 100, 150, 199])
                g0, g1 = int(case["g_start"]), int(case["g_end"])
                tick_val = [int(round(g0 + (g1 - g0) * p / 199)) for p in tick_pos]
                ax.set_xticks(tick_pos)
                ax.set_xticklabels([f"{v:,}" for v in tick_val], fontsize=6.0)
                ax.set_xlabel(f"{case['chr']}:  genomic coordinate (5′-3′)", fontsize=7.0, labelpad=2.5)
                ax.tick_params(labelbottom=True)

    fig.suptitle("Extended Data Fig. 10a  |  Gradient-informed TF motif patterns",
                 fontsize=13, fontweight="bold", y=0.982)
    fig.text(0.013, 0.982, "a", fontsize=18, fontweight="bold", ha="left", va="center")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return out_png


if __name__ == "__main__":
    print(render_panel("ED10A", PACKAGE / "source_data" / "Source_Data_Extended_Data_Fig10.xlsx",
                       PACKAGE / "figures" / "ED10a.png"))
