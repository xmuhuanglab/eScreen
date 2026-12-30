"""Read-only loader for Figure 4 plotting data.

All experimental values used by Figure4.ipynb come from
``../data/source_data/Source_Data_Fig4.xlsx``.  The legacy files under
``../data/fig4/`` are development references only and are never read here.
Plotting parameters (colors, font sizes, axis limits, layout) stay in the
notebook.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl

SOURCE_XLSX = Path(__file__).resolve().parent.parent / "data" / "source_data" / "Source_Data_Fig4.xlsx"

CELL_ORDER = ("K562", "hPSC", "HepG2")
CELL_LINEAGES = {
    "KLF1": "K562", "GATA1": "K562", "TAL1": "K562", "NFE2": "K562",
    "POU5F1": "hPSC", "SOX2": "hPSC", "NANOG": "hPSC",
    "CEBPA": "HepG2", "HNF4A": "HepG2", "HNF1A": "HepG2",
    "FOXA1": "HepG2", "FOXA2": "HepG2",
}
TF_ORDER = list(CELL_LINEAGES)
BOXPLOT_TFS = ("KLF1", "GATA1", "TAL1", "NFE2", "NANOG", "CEBPA")
# Number of CREs in each of the three consecutive cell blocks of the per-CRE
# Fig4c table.  Structural metadata (not an experimental value); it also lets
# us verify that the table is complete.
BOXPLOT_N_HITS = {
    "KLF1": 632, "GATA1": 190, "TAL1": 158,
    "NFE2": 76, "NANOG": 54, "CEBPA": 71,
}

# 1-based row addresses of the section headers in each sheet.  Only titles and
# column names are hardcoded; every numeric value is read from the workbook.
_SECTIONS = {
    "Fig4b": {"info": (1, 2, 3, 5), "logo": (7, 8, 9, 4664)},
    "Fig4c": {
        "heatmap": (1, 2, 3, 38),
        "cre_lineage": (40, 41, 42, 1454),
        "per_cre": (1456, 1457, 1458, 5000),
        "stats": (5002, 5003, 5004, 5015),
    },
    "Fig4d": {"points": (1, 2, 3, 78), "stats": (80, 81, 82, 84)},
    "Fig4f": {"scores": (1, 2, 3, 614), "go": (616, 617, 618, 627)},
        "Fig4g": {
            "locus": (1, 2, 3, 4),
            "snp": (6, 7, 8, 37),
            "cre": (39, 40, 41, 92),
            "dnase": (94, 95, 96, 85095),
            "genes": (85097, 85098, 85099, 85137),
            "logo_meta": (85139, 85140, 85141, 85142),
            "logo_values": (85144, 85145, 85146, 85175),
        },
}


def _sheet_rows(wb, sheet, section):
    """Return the data rows of one section as a DataFrame with exact headers."""
    title_row, header_row, first_row, last_row = _SECTIONS[sheet][section]
    actual_title = _sheet_title(wb, sheet, title_row)
    # read_only sheets do not support random .cell() access; use row iterators
    # and infer the true width from the section header row.
    ws = wb[sheet]
    headers = list(next(ws.iter_rows(min_row=header_row, max_row=header_row,
                                     values_only=True)))
    while headers and headers[-1] is None:
        headers.pop()
    data = list(ws.iter_rows(min_row=first_row, max_row=last_row,
                             max_col=len(headers), values_only=True))
    df = pd.DataFrame(data, columns=headers)
    return df, str(actual_title)


def _sheet_title(wb, sheet, title_row):
    ws = wb[sheet]
    actual_title = next(ws.iter_rows(min_row=title_row, max_row=title_row,
                                     max_col=1, values_only=True))[0]
    if not actual_title:
        raise ValueError(f"{sheet}:{title_row} is not a section title")
    return str(actual_title)


def _to_numeric(df, columns):
    out = df.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="raise")
    return out


def _scan_fig4g(wb):
    """Consume inclusive Excel ranges once; never treat a data row as a header."""
    rows = enumerate(wb['Fig4g'].values, 1)
    blocks = {}
    for name, (title, header, start, end) in _SECTIONS['Fig4g'].items():
        values = []
        for i, row in rows:
            if i == header:
                columns = [x for x in row if x is not None]
            elif start <= i <= end:
                if row[0] is None:
                    raise ValueError(f'Fig4g {name}: empty row {i}')
                values.append(row[:len(columns)])
            if i == end:
                break
        if len(values) != end - start + 1:
            raise ValueError(f'Fig4g {name}: missing data')
        blocks[name] = pd.DataFrame(values, columns=columns)
    return blocks


def load_all(xlsx_path=None):
    """Load every Figure 4 dataset from the source workbook (read-only)."""
    path = Path(xlsx_path) if xlsx_path is not None else SOURCE_XLSX
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    output = {"source_xlsx": str(path)}
    try:
        # ---- Fig4b: JASPAR reference + cell-line motif contribution logos ----
        info, _ = _sheet_rows(wb, "Fig4b", "info")
        info = _to_numeric(info, ["display_start", "display_end",
                                  "motif_begin_win", "motif_stop_win"])
        logo, _ = _sheet_rows(wb, "Fig4b", "logo")
        logo = _to_numeric(logo, ["position", "value"])
        fig4b = {}
        for row in info.itertuples(index=False):
            sub = logo[(logo["tf"] == row.tf) & (logo["cre_id"] == row.cre_id)]
            series = {}
            for series_name, group in sub.groupby("series", sort=False):
                mat = group.pivot_table(index="position", columns="base",
                                        values="value", aggfunc="first")
                mat = mat.reindex(columns=list("ACGT"), fill_value=0.0)
                n_pos = int(row.motif_stop_win - row.motif_begin_win + 1)
                # Matrix width is fixed by the 97 positions in the source table
                # (the display_start/display_end annotation uses a 95-bp span).
                window = int(sub["position"].max()) + 1
                mat = mat.reindex(range(window), fill_value=0.0).fillna(0.0)
                series[series_name] = mat
            # Shared y-axis upper bound: 1.15x the maximum contribution height
            # across the three cell-line tracks (display parameter; matches the
            # old preprocessed display bound).
            ymax = 1.15 * max(float(series[cl].to_numpy().max())
                              for cl in CELL_ORDER if cl in series)
            fig4b[row.tf] = {
                "tf": row.tf, "jaspar_id": row.jaspar_id, "cre_id": row.cre_id,
                "chr": row.chr, "display_start": int(row.display_start),
                "display_end": int(row.display_end),
                "window_size": window,
                "motif_begin_win": int(row.motif_begin_win),
                "motif_stop_win": int(row.motif_stop_win),
                "pwm_padded": series["JASPAR"],
                "logo_dfs": {cl: series[cl] for cl in CELL_ORDER if cl in series},
                "ymax": ymax,
            }
        output["fig4b"] = fig4b

        # ---- Fig4c: z-scored heatmap, CRE lineage bars, per-CRE values, stats ----
        heatmap, _ = _sheet_rows(wb, "Fig4c", "heatmap")
        heatmap = heatmap.set_index("tf_lineage")
        heatmap = heatmap.apply(pd.to_numeric, errors="raise")
        assert heatmap.shape == (36, 1413), f"unexpected Fig4c heatmap shape {heatmap.shape}"
        desired_rows = [f"{tf}|{ct}" for tf in TF_ORDER for ct in CELL_ORDER]
        remaining_rows = [r for r in heatmap.index if r not in desired_rows]
        heatmap = heatmap.loc[desired_rows + remaining_rows]
        output["fig4c_heatmap"] = heatmap

        cre_lineage, _ = _sheet_rows(wb, "Fig4c", "cre_lineage")
        output["fig4c_cre_lineage"] = cre_lineage

        per_cre, _ = _sheet_rows(wb, "Fig4c", "per_cre")
        per_cre = _to_numeric(per_cre, ["motif_spec_norm_mean"])
        plot_values = {}
        for tf in BOXPLOT_TFS:
            sub = per_cre[per_cre["tf"] == tf].reset_index(drop=True)
            n = BOXPLOT_N_HITS[tf]
            if len(sub) != 3 * n:
                raise ValueError(f"Fig4c per-CRE rows for {tf}: expected {3*n}, got {len(sub)}")
            plot_values[tf] = {
                cl: sub["motif_spec_norm_mean"].iloc[j * n:(j + 1) * n].astype(float).values
                for j, cl in enumerate(CELL_ORDER)
            }
        output["fig4c_plot_values"] = plot_values

        stats, _ = _sheet_rows(wb, "Fig4c", "stats")
        stats = _to_numeric(stats, ["n_target", "n_comparison", "median_target",
                                    "median_comparison", "mean_target", "mean_comparison",
                                    "delta_median", "mannwhitney_p_greater"])
        # The observation block lacks a scan-cell column. Verify the three
        # contiguous blocks against the independent summary before labelling.
        for row in stats.itertuples(index=False):
            for cell, avg in [(row.target_cell, row.mean_target), (row.comparison_cell, row.mean_comparison)]:
                np.testing.assert_allclose(plot_values[row.tf][cell].mean(), avg, rtol=1e-9)
        output["fig4c_stats"] = stats

        # ---- Fig4d: TF-level mean delta gradient vs median delta log2 ChIP ----
        points, _ = _sheet_rows(wb, "Fig4d", "points")
        points = _to_numeric(points, ["agg_delta_grad", "agg_delta_chip_log2", "n_hits"])
        output["fig4d_points"] = points

        # ---- Fig4f: base-editing gene scores and GO enrichment ----
        scores, _ = _sheet_rows(wb, "Fig4f", "scores")
        scores = _to_numeric(scores, ["neg_score", "pos_score", "neg_tRRA", "pos_tRRA"])
        output["fig4f_scores"] = scores
        go, _ = _sheet_rows(wb, "Fig4f", "go")
        output["fig4f_go"] = go

        # ---- Fig4g: loci, variants, CREs, DNase, genes, logo contributions ----
        g = _scan_fig4g(wb)
        locus_meta = g["locus"]
        locus_meta = _to_numeric(locus_meta, ["START", "p1", "p2", "max_abs_VE",
                                               "Q90_LFC_percentile20", "MIN_LFC",
                                               "dnase_max", "VE_field", "LFC_field"])
        snp = g["snp"]
        snp = _to_numeric(snp, ["start", "LFC", "VE", "is_highlight_gene"])
        cre = g["cre"]
        cre = _to_numeric(cre, ["start", "end", "wt", "mut"])
        dnase = g["dnase"]
        dnase = _to_numeric(dnase, ["position_bp", "DNase_raw"])
        genes = g["genes"]
        genes = _to_numeric(genes, ["start", "end"])
        logo_meta = g["logo_meta"]
        logo_meta = _to_numeric(logo_meta, ["n_guides_per_state", "slice_start",
                                            "slice_stop", "edit_pos_in_crop"])
        logo_values = g["logo_values"]
        logo_values = _to_numeric(logo_values, ["position_in_crop", "sequence_position",
                                                "contribution_value"])

        loci = {}
        for row in locus_meta.itertuples(index=False):
            lid = row.locus_id
            snp_df = snp[snp["locus_id"] == lid].copy()
            cre_df = cre[cre["locus_id"] == lid].copy()
            dnase_df = dnase[dnase["locus_id"] == lid].sort_values("position_bp").copy()
            gene_df = genes[genes["locus_id"] == lid].copy()
            if len(dnase_df) != int(row.p2 - row.p1):
                raise ValueError(f"DNase length mismatch for {lid}: {len(dnase_df)}")
            if not np.array_equal(dnase_df["position_bp"].values,
                               np.arange(int(row.p1), int(row.p2))):
                raise ValueError(f"DNase positions are not contiguous for {lid}")
            loci[lid] = {
                "locus_id": lid, "tf_name": row.tf_name,
                "highlight_gene": row.highlight_gene, "CHR": row.CHR,
                "START": int(row.START), "p1": int(row.p1), "p2": int(row.p2),
                "max_abs_VE": float(row.max_abs_VE),
                "Q90_LFC_percentile20": float(row.Q90_LFC_percentile20),
                "MIN_LFC": float(row.MIN_LFC),
                "dnase_max": float(row.dnase_max),
                "ORI": row.ORI, "ALT": row.ALT,
                "VE": float(row.VE_field), "LFC": float(row.LFC_field),
                "SNP": snp_df.drop(columns=["locus_id"]).reset_index(drop=True),
                "CREwt": cre_df.drop(columns=["locus_id"]).reset_index(drop=True),
                "DNase": dnase_df["DNase_raw"].values.astype(float),
                "genes": gene_df.drop(columns=["locus_id"]).reset_index(drop=True),
            }
        output["fig4g_loci"] = loci
        output["fig4g_logo_meta"] = logo_meta
        output["fig4g_logo_values"] = logo_values
    finally:
        wb.close()
    return output
