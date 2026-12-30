"""Format eScreen Source Data Fig4/5 for submission from the existing notebook-matched export.

The input workbooks under data/main_figure_source were generated from the packaged inputs with
the final notebook expressions. This formatter does not recompute values: it only selects
experimentally meaningful columns/tables, groups each subfigure into one sheet, and applies the
Fig3 workbook's format (Songti 11, merged title row with bottom rule, header row with bottom rule).
"""
from __future__ import annotations

from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data" / "main_figure_source"
OUT = ROOT / "data" / "source_data"

FONT = Font(name="宋体", size=11)
RULE = Border(bottom=Side(style="thin", color="FF000000"))

WIDTHS = {
    "tf": 12, "cre_id": 17, "jaspar_id": 14, "id": 22, "Gene": 16, "Gene_set": 24,
    "Term": 62, "Genes": 34, "eqtl": 54, "category": 28, "comparison": 22, "comparison_cell": 16,
    "target_cell": 12, "tf_lineage": 22, "col_lineage": 14, "source_kind": 16, "series": 12,
    "label": 22, "name": 22, "transcript_name": 22, "wt_seq_crop": 16, "mut_seq_crop": 16,
    "eqtl": 54, "feature_type": 18, "group": 22, "assay": 14, "sgrna": 18,
    "gene_name": 14, "base": 8, "statistic": 34, "parameter": 22,
}


def text_width(value) -> int:
    s = str(value)
    return sum(2 if ord(ch) > 127 else 1 for ch in s)


def write_simple_sheet(wb, name, headers, rows, widths):
    ws = wb.create_sheet(name)
    ws.append(headers)
    for c in ws[1]:
        c.font = FONT
    for row in rows:
        ws.append(row)
    for i, h in enumerate(headers, 1):
        ws.column_dimensions[get_column_letter(i)].width = widths[i - 1]
    return ws


def add_block(wb_src, ws_out, sheet_name, title, columns, row_filter=None):
    """Copy selected columns from an old export sheet into one titled block."""
    ws_src = wb_src[sheet_name]
    it = ws_src.iter_rows(values_only=True)
    header = tuple(next(it))
    missing = [c for c in columns if c not in header]
    if missing:
        raise KeyError(f"{sheet_name}: missing columns {missing}")
    idx = [header.index(c) for c in columns]
    ncols = len(columns)
    r = ws_out.max_row + 1 if ws_out.max_row > 1 or ws_out["A1"].value is not None else 1
    # Put one blank row between blocks, but not before the first block.
    if r > 1:
        r += 1
    c = ws_out.cell(row=r, column=1, value=title)
    c.font = FONT
    c.alignment = Alignment(horizontal="left")
    for j in range(1, ncols + 1):
        ws_out.cell(row=r, column=j).font = FONT
        ws_out.cell(row=r, column=j).border = RULE
    if ncols > 1:
        ws_out.merge_cells(start_row=r, start_column=1, end_row=r, end_column=ncols)
    # Re-apply after merging: openpyxl resets the style of the absorbed (MergedCell) cells.
    for j in range(1, ncols + 1):
        tc = ws_out.cell(row=r, column=j)
        tc.font = FONT
        tc.border = RULE
    ws_out.cell(row=r, column=1).alignment = Alignment(horizontal="left")
    hrow = r + 1
    for j, name in enumerate(columns, 1):
        hc = ws_out.cell(row=hrow, column=j, value=name)
        hc.font = FONT
        hc.border = RULE
    n = 0
    for vals in it:
        if vals is None or all(v is None for v in vals):
            continue
        if row_filter is not None and not row_filter(vals, header):
            continue
        rr = hrow + 1 + n
        for j, k in enumerate(idx, 1):
            dc = ws_out.cell(row=rr, column=j, value=vals[k])
            dc.font = FONT
        n += 1
    for j, name in enumerate(columns, 1):
        if name in WIDTHS:
            width = WIDTHS[name]
        else:
            width = max(10, min(24, len(str(name)) + 2))
        col = get_column_letter(j)
        old_width = ws_out.column_dimensions[col].width or 0
        if width > old_width:
            ws_out.column_dimensions[col].width = width
    return n


def readme_sheet(wb, rows):
    ws = write_simple_sheet(wb, "README", ["Item", "Description"], rows, [32, 120])
    ws["A1"].font = FONT
    ws["B1"].font = FONT


def index_sheet(wb, rows):
    ws = write_simple_sheet(wb, "Sheet_Index", ["Sheet", "Content"], rows, [18, 105])
    ws["A1"].font = FONT
    ws["B1"].font = FONT


def finish(wb, src_path, out_path, sheet_rows, readme_rows, index_rows):
    index_sheet(wb, [[s, d] for s, d in sheet_rows])
    readme_sheet(wb, readme_rows)
    # Match Fig3: reading notes first, then the sheet index, then one sheet per subfigure.
    wb._sheets = [wb["README"], wb["Sheet_Index"]] + [s for s in wb._sheets if s.title not in ("README", "Sheet_Index")]
    wb.calculation.fullCalcOnLoad = False
    wb.save(out_path)
    print(f"wrote {out_path} ({out_path.stat().st_size/1024/1024:.2f} MiB), read from {src_path}")


def build_fig4():
    src_path = SRC / "Source_Data_Fig4.xlsx"
    wb_src = load_workbook(src_path, read_only=True, data_only=True)
    wb = Workbook()
    wb.remove(wb.active)
    summary = {}
    ws = wb.create_sheet("Fig4b")
    summary["Fig4b"] = []
    summary["Fig4b"].append(add_block(wb_src, ws, "Fig4b_metadata", "TF motif and CRE information",
        ["tf", "jaspar_id", "cre_id", "chr", "display_start", "display_end", "motif_begin_win", "motif_stop_win"]))
    summary["Fig4b"].append(add_block(wb_src, ws, "Fig4b_logos", "JASPAR reference and cell-line contribution logo values",
        ["tf", "cre_id", "series", "position", "base", "value", "source_kind"]))

    ws = wb.create_sheet("Fig4c")
    summary["Fig4c"] = []
    h = [c for c in next(wb_src["Fig4c_heatmap_matrix"].iter_rows(max_row=1, values_only=True))]
    summary["Fig4c"].append(add_block(wb_src, ws, "Fig4c_heatmap_matrix", "Normalized motif specificity (z-score) heatmap: TF-lineage by CRE", h))
    summary["Fig4c"].append(add_block(wb_src, ws, "Fig4c_heatmap_columns", "CRE lineage annotations",
        ["cre_id", "col_lineage"]))
    summary["Fig4c"].append(add_block(wb_src, ws, "Fig4c_boxplot_values", "Per-TF, per-CRE normalized motif specificity values",
        ["tf", "target_cell", "cre_id", "motif_spec_norm_mean"]))
    summary["Fig4c"].append(add_block(wb_src, ws, "Fig4c_boxplot_stats", "Boxplot summary statistics and one-sided Mann-Whitney U tests",
        ["tf", "target_cell", "comparison_cell", "n_target", "n_comparison", "median_target", "median_comparison", "mean_target", "mean_comparison", "delta_median", "mannwhitney_p_greater"]))

    ws = wb.create_sheet("Fig4d")
    summary["Fig4d"] = []
    summary["Fig4d"].append(add_block(wb_src, ws, "Fig4d_tf_pairs", "TF-level mean delta gradient versus median delta log2 ChIP",
        ["comparison", "cl1", "cl2", "tf", "agg_delta_grad", "agg_delta_chip_log2", "n_hits"]))
    summary["Fig4d"].append(add_block(wb_src, ws, "Fig4d_stats", "Correlation statistics for each lineage comparison",
        ["comparison", "n_tfs", "n_hits_total", "spearman_r", "spearman_p", "pearson_r", "pearson_p"]))

    ws = wb.create_sheet("Fig4f")
    summary["Fig4f"] = []
    summary["Fig4f"].append(add_block(wb_src, ws, "Fig4f_BE_rank", "Base-editing screen gene scores",
        ["id", "neg_score", "pos_score", "neg_tRRA", "pos_tRRA"]))
    summary["Fig4f"].append(add_block(wb_src, ws, "Fig4f_BE_GO", "Top 10 Gene Ontology enrichment terms",
        ["Gene_set", "Term", "Overlap", "P_value", "Adjusted_P_value", "Odds_Ratio", "Combined_Score", "Genes"]))

    ws = wb.create_sheet("Fig4g")
    summary["Fig4g"] = []
    summary["Fig4g"].append(add_block(wb_src, ws, "Fig4g_locus_metadata", "Locus metadata",
        ["locus_id", "tf_name", "highlight_gene", "CHR", "START", "p1", "p2", "max_abs_VE", "Q90_LFC_percentile20", "MIN_LFC", "dnase_max", "ORI", "ALT", "VE_field", "LFC_field"]))
    summary["Fig4g"].append(add_block(wb_src, ws, "Fig4g_SNP", "Variant measurements",
        ["locus_id", "Gene", "label", "chr", "start", "ORISEQ", "ALTSEQ", "LFC", "VE", "is_highlight_gene"]))
    summary["Fig4g"].append(add_block(wb_src, ws, "Fig4g_CRE", "CRE wild-type and mutant measurements",
        ["locus_id", "id", "chr", "start", "end", "wt", "mut", "is_start_containing_CRE"]))
    summary["Fig4g"].append(add_block(wb_src, ws, "Fig4g_DNase", "DNase accessibility at 1-bp resolution",
        ["locus_id", "position_bp", "DNase_raw"]))
    summary["Fig4g"].append(add_block(wb_src, ws, "Fig4g_genes", "Genes in each locus window",
        ["locus_id", "chr", "start", "end", "gene_name", "strand"]))
    summary["Fig4g"].append(add_block(wb_src, ws, "Fig4g_logo_metadata", "Logo crop and guide metadata",
        ["tf_name", "weight_file", "n_guides_per_state", "slice_start", "slice_stop", "edit_pos_in_crop", "wt_seq_crop", "mut_seq_crop"]))
    summary["Fig4g"].append(add_block(wb_src, ws, "Fig4g_logo_values", "Wild-type and mutant per-base contribution logo values",
        ["tf_name", "state", "position_in_crop", "sequence_position", "base", "contribution_value", "is_edited_base"]))

    readme = [
        ("Figure", "Figure 4 - eScreen motif analysis and base-editing screen"),
        ("Source notebook", "Analysis/Figure4.ipynb"),
        ("Input data directory", "data/fig4/"),
        ("Workbook scope", "All data-bearing panels present in the Figure4 notebook: 4b, 4c, 4d, 4f, 4g. One sheet per subfigure; related tables are stacked as titled blocks."),
        ("Panels not in notebook", "Panels 4a and 4e have no cells in Analysis/Figure4.ipynb and are not represented in this workbook."),
        ("Value fidelity", "Values are carried over without rounding from the existing notebook-matched export. Only experiment-bearing columns and tables were selected; values were not recomputed in this formatting step. Plot styling, drawing coordinates and derived display heights are not stored and remain in the notebook code."),
        ("4b notes", "Three CREs are shown: GATA1 (EH38E2886262, chr10:11874761-11874856), SOX2 (EH38E3066936, chr13:51069915-51070010) and CEBPA (EH38E1778289, chr15:75112316-75112411). Metadata gives JASPAR ID, window and motif offsets. Logo values give the reference PWM and per-lineage contribution heights at each position; logomaker y-limits and redundant entry keys are omitted."),
        ("4c notes", "Heatmap: 36 TF x cell-line rows by 1413 CREs, normalized motif specificity z-scores. Column annotations give each CRE's lineage. Boxplot values are per-TF, per-CRE normalized specificity; summary statistics give group sizes, median/mean, median difference and one-sided Mann-Whitney U P (greater). Source-row indices, colours and preformatted P labels are omitted."),
        ("4d notes", "One row per TF in each of three lineage comparisons (K562-HepG2, K562-hPSC, hPSC-HepG2): aggregated mean delta gradient, median delta log2 ChIP and number of hits. Correlation statistics are stored separately. Colour, aggregation implementation metadata, filter ID and axis-label strings are omitted; sign handling is unchanged from the notebook."),
        ("4f notes", "Rank table stores gene ID, negative/positive selection scores and their -log10 tRRA values. Highlighted genes and colours are hard-coded in notebook cell 11. GO table stores the top 10 terms, overlap counts, P and adjusted P, odds ratio, combined score and genes; the bar length is -log10(P_value) and is recomputed in notebook cell 12. Legacy Old_P columns and preformatted display text are omitted."),
        ("4g notes", "Loci: rs2079604/SNAI2 on chr19 (highlighted AMLmut4300; 17 variants, 25 CREs, 28 genes, 60,000 DNase points) and rs77630707/TCF7 on chr9 (highlighted AMLmut9779; 13 variants, 27 CREs, 11 genes, 25,000 DNase points). Variant measurements are LFC and VE (raw effect), CRE measurements are wild-type and mutant activities, DNase is raw signal. Logo values are wild-type and mutant per-base contributions derived from the group-mean absolute weights. Bar heights, PCHIP display coordinates, colours, locus offsets, axis limits and logo y-limits are drawing parameters and remain in the notebook."),
    ]
    sheet_rows = [
        ("Fig4b", "TF motif/CRE metadata and JASPAR + lineage contribution logo values for GATA1, SOX2 and CEBPA."),
        ("Fig4c", "Normalized motif specificity heatmap (36 x 1413), CRE lineage annotations, per-TF/CRE boxplot values and summary statistics."),
        ("Fig4d", "TF-level delta gradient vs delta log2 ChIP for three lineage comparisons and correlation statistics."),
        ("Fig4f", "Base-editing screen gene scores and top 10 Gene Ontology enrichment terms."),
        ("Fig4g", "rs2079604/SNAI2 and rs77630707/TCF7 locus measurements, raw DNase tracks, genes and WT/mutant contribution logos."),
    ]
    out = OUT / "Source_Data_Fig4.xlsx"
    finish(wb, src_path, out, sheet_rows, readme, None)
    wb_src.close()
    return summary


def build_fig5():
    src_path = SRC / "Source_Data_Fig5.xlsx"
    wb_src = load_workbook(src_path, read_only=True, data_only=True)
    wb = Workbook()
    wb.remove(wb.active)
    summary = {}
    ws = wb.create_sheet("Fig5b")
    summary["Fig5b"] = []
    summary["Fig5b"].append(add_block(wb_src, ws, "Fig5b_SE_violin", "Super-enhancer validation: normalized LFC by group",
        ["point_index", "group", "LFC_normalized"]))
    summary["Fig5b"].append(add_block(wb_src, ws, "Fig5b_TFRC_violin", "TFRC perturbation validation: sgRNA-level normalized and raw LFC",
        ["point_index", "group", "LFC_normalized", "assay", "sgrna", "Gene", "raw_LFC"]))

    ws = wb.create_sheet("Fig5c")
    summary["Fig5c"] = []
    summary["Fig5c"].append(add_block(wb_src, ws, "Fig5c_necessity_sufficiency", "EPHA2 locus CRE necessity and sufficiency scores with matched perturbation annotations",
        ["chr", "start", "necessity", "sufficiency", "id", "RRA", "p"]))
    summary["Fig5c"].append(add_block(wb_src, ws, "Fig5c_tracks", "EPHA2 locus raw epigenetic tracks",
        ["position_bp", "DNase_raw", "H3K27ac_raw", "EP300_raw"]))

    ws = wb.create_sheet("Fig5e")
    summary["Fig5e"] = []
    summary["Fig5e"].append(add_block(wb_src, ws, "Fig5e_NAR_points", "NAR enhancer-gene interaction predictions",
        ["gene", "eqtl", "Beta", "Se", "Pvalue", "chr", "loci1", "loci2", "range", "label", "ipscore"]))
    skip_stats = {"significance_stars", "y_bracket_line", "y_axis_limits"}
    sidx = {"NAR": 0, "Gasperini": 0}
    for key, sh in [("NAR", "Fig5e_NAR_stats"), ("Gasperini", "Fig5e_Gasperini_stats")]:
        hdr = next(wb_src[sh].iter_rows(max_row=1, values_only=True))
        sidx[key] = hdr.index("statistic")
    summary["Fig5e"].append(add_block(wb_src, ws, "Fig5e_NAR_stats", "NAR high-vs-background statistics",
        ["statistic", "value"], row_filter=lambda v, h: v[sidx["NAR"]] not in skip_stats))
    summary["Fig5e"].append(add_block(wb_src, ws, "Fig5e_Gasperini_points", "Gasperini high/low experimental effects",
        ["group", "experimental_effect_exp_beta"]))
    summary["Fig5e"].append(add_block(wb_src, ws, "Fig5e_Gasperini_stats", "Gasperini High-vs-Low statistics",
        ["statistic", "value"], row_filter=lambda v, h: v[sidx["Gasperini"]] not in skip_stats))

    ws = wb.create_sheet("Fig5f")
    summary["Fig5f"] = []
    summary["Fig5f"].append(add_block(wb_src, ws, "Fig5f_tracks", "SMYD3 hub raw epigenetic tracks",
        ["position_bp_from_START", "H3K4me3_raw", "H3K27ac_raw", "DNase_raw", "GATA1_raw", "CTCF_raw"]))
    fh = list(next(wb_src["Fig5f_interaction_matrix"].iter_rows(max_row=1, values_only=True)))
    summary["Fig5f"].append(add_block(wb_src, ws, "Fig5f_interaction_matrix", "SMYD3 chromatin interaction matrix (100 x 30 bins)",
        fh))
    summary["Fig5f"].append(add_block(wb_src, ws, "Fig5f_connections", "Chromatin loop anchors",
        ["connection_index", "x1_bp_from_START", "x2_bp_from_START"]))
    summary["Fig5f"].append(add_block(wb_src, ws, "Fig5f_gene_model", "Gene model coordinates",
        ["feature_type", "start_bp", "end_bp"]))

    ws = wb.create_sheet("Fig5g")
    summary["Fig5g"] = []
    summary["Fig5g"].append(add_block(wb_src, ws, "Fig5g_ENCODE_CREs", "ENCODE cCREs in the TFRC window",
        ["chr", "start", "end", "id", "category", "mapped_loci", "ness", "suff", "pred_loci"]))
    summary["Fig5g"].append(add_block(wb_src, ws, "Fig5g_prediction_bins", "TFRC prediction bins",
        ["bin_index", "bar_x_start_bp", "raw_prediction_o_flat"]))
    summary["Fig5g"].append(add_block(wb_src, ws, "Fig5g_reftop_lollipops", "Top 10 CREs ranked by raw prediction at the CRE start bin",
        ["rank_by_raw_startbin_prediction", "id", "chr", "start", "end", "category", "mapped_loci", "bin_start", "pred_loci", "ness", "suff"]))
    summary["Fig5g"].append(add_block(wb_src, ws, "Fig5g_tracks", "TFRC locus raw epigenetic tracks",
        ["position_bp", "CTCF_raw", "DNase_raw", "ATAC_raw", "H3K27ac_raw", "H3K4me3_raw"]))
    summary["Fig5g"].append(add_block(wb_src, ws, "Fig5g_transcripts", "TFRC transcripts",
        ["transcript_index", "name", "start", "end", "strand", "n_exons"]))
    summary["Fig5g"].append(add_block(wb_src, ws, "Fig5g_exons", "TFRC transcript exons",
        ["transcript_index", "transcript_name", "strand", "exon_index", "exon_start", "exon_end"]))
    summary["Fig5g"].append(add_block(wb_src, ws, "Fig5g_enhancer_labels", "Enhancer loci annotations",
        ["chr", "start", "end", "id", "length", "summit", "in_window"]))

    ws = wb.create_sheet("Fig5i")
    summary["Fig5i"] = []
    raw_rank_cols = ["plot_rank", "id", "num", "neg_score", "neg_p_value", "neg_fdr", "neg_rank", "neg_goodsgrna", "neg_lfc", "pos_score", "pos_p_value", "pos_fdr", "pos_rank", "pos_goodsgrna", "pos_lfc"]
    summary["Fig5i"].append(add_block(wb_src, ws, "Fig5i_FACS_rank", "TFRC FACS screen: genes ranked by positive-selection score",
        raw_rank_cols))
    summary["Fig5i"].append(add_block(wb_src, ws, "Fig5i_Proliferation_rank", "TFRC proliferation screen: genes ranked by negative-selection score",
        raw_rank_cols))

    readme = [
        ("Figure", "Figure 5 - eScreen experimental validation and endogenous locus analyses"),
        ("Source notebook", "Analysis/Figure5.ipynb"),
        ("Input data directory", "data/fig5/"),
        ("Workbook scope", "All data-bearing panels present in the Figure5 notebook: 5b, 5c, 5e, 5f, 5g, 5i. One sheet per subfigure; related tables are stacked as titled blocks."),
        ("Panels not in notebook", "Panels 5a, 5d, 5h and 5j (if present in the assembled figure) have no numeric cells in Analysis/Figure5.ipynb and are not represented in this workbook."),
        ("Value fidelity", "Values are carried over without rounding from the existing notebook-matched export. Only experiment-bearing columns and tables were selected; values were not recomputed in this formatting step. Plotting offsets, colours, bracket heights, axis limits and other display-only quantities are omitted and remain in the notebook code."),
        ("5b notes", "SE validation stores one normalized LFC per tested element/sgRNA in the three plotted groups (Non-Functional, Functional, Core&Functional); TFRC validation additionally stores assay (FACS or proliferation), sgRNA, gene and raw LFC. A Core&Functional gene appears in both Functional and Core&Functional as in the notebook plot. The normalized value is the plotted scaled LFC (FACS: clipped LFC divided by maximum; proliferation: clipped negative LFC divided by maximum). Group sizes are counts of rows; significance brackets are no longer stored and are hard-coded in the notebook."),
        ("5c notes", "EPHA2 locus chr1:16153000-16183000. Table gives 53 CREs with chr, start, necessity and sufficiency scores; where available it also keeps the matched perturbation annotation (id, RRA, p; -1 marks an unavailable entry). Raw tracks give 30,000 bp positions for DNase, H3K27ac and EP300. Row order is the source plot order. Track maximum values, vertical display offsets, y-limits and title strings are plotting parameters and remain in the notebook."),
        ("5e notes", "NAR: 37,841 enhancer-gene interactions with gene, eQTL ID, effect Beta, standard error, P value, enhancer/contact coordinates, label, range and ipscore (computed from the two allele results as sum(result[0] - result[1])). NAR statistics summarise the ipscore-high group (above the 75th percentile) versus background. Gasperini: exp(beta) for 101 High and 860 Low effects; statistics include group sizes, medians, means, two-sided Mann-Whitney U and the High threshold. Precomputed -log10 plotting columns, group flags, normalized display values, stars, bracket positions and axis limits are omitted."),
        ("5f notes", "SMYD3 hub chr1:246136000-246196000 (60,000 bp). Tracks: 3,000 positions for H3K4me3, H3K27ac, DNase, GATA1 and CTCF raw signals. Interaction matrix is 100 rows by 30 columns of binary interaction calls. Five loop-anchor pairs and gene-model intervals are stored. Column highlight indices (hub 8, non-hub 18), track order/colours, arc heights, line widths, alpha and normalized display tracks are drawing parameters and remain in the notebook."),
        ("5g notes", "TFRC locus chr3:196054000-196214000 (160 kb). Tables: 154 ENCODE cCREs in the window with category, mapped loci, ness, suff and pred_loci; 800 prediction bins with raw prediction; top 10 CREs ranked by raw prediction at the single 200-bp start bin (not a CRE-wide mean); raw tracks at 160,000 bp; 30 transcripts, 130 exons and 73 eLoci annotations with in-window flag. Stability ranking, x-nudging (minimum gap 2.2 kb), min-max display normalization, plot heights/positions, bar colours and window constants are applied in the notebook."),
        ("5i notes", "Both panels contain 65 genes with rank, element ID, guide number and the complete positive- and negative-selection score, P value, FDR, rank, good-sgRNA count and LFC. FACS plots -log10(pos_score) (the positive-selection arm) and proliferation plots -log10(neg_score) (the negative-selection arm); log_pvalue columns are -log10(raw P value). Derived log columns, threshold flags (1.3), gene label IDs and sorting are reproducible from the stored raw columns and remain in notebook cells 16-17."),
    ]
    sheet_rows = [
        ("Fig5b", "SE validation and TFRC FACS/proliferation sgRNA-level normalized and raw LFC values by group."),
        ("Fig5c", "EPHA2 CRE necessity/sufficiency scores and raw DNase, H3K27ac and EP300 tracks."),
        ("Fig5e", "NAR and Gasperini enhancer-gene interaction effects and their summary statistics."),
        ("Fig5f", "SMYD3 hub raw tracks, binary interaction matrix, loop anchors and gene model."),
        ("Fig5g", "TFRC ENCODE cCREs, prediction bins, top-10 CREs, raw tracks, transcripts/exons and enhancer annotations."),
        ("Fig5i", "TFRC FACS and proliferation gene-level screen scores and ranks."),
    ]
    out = OUT / "Source_Data_Fig5.xlsx"
    finish(wb, src_path, out, sheet_rows, readme, None)
    wb_src.close()
    return summary


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("Fig4 blocks:", build_fig4())
    print("Fig5 blocks:", build_fig5())
