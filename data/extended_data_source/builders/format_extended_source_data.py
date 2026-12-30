"""Build submission-formatted Extended Data source-data workbooks.

Only formatting, workbook assembly and row-binding are changed. Every numerical
value is copied verbatim from the read-only originals in data/extended_data_source/.
For Extended Data Fig. 3, panel c is stacked into one long-format feature sheet
and panel e AUROC/AUPRC are stacked into one long-format metric sheet.
The resulting workbooks are written to data/source_data/.

Run:
    python data/extended_data_source/builders/format_extended_source_data.py
"""

from __future__ import annotations

import math
import os
import textwrap
from itertools import chain
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Callable, Iterator

import xlsxwriter
from openpyxl import load_workbook

REPO = Path(__file__).resolve().parents[3]
RAW = REPO / "data" / "extended_data_source"
OUT = REPO / "data" / "source_data"

FONT = "宋体"
NAVY = "#1F4E78"
WHITE = "#FFFFFF"
PALE_BLUE = "#D9E1F2"
VERY_PALE_BLUE = "#EAF1F8"
GRID = "#7F7F7F"


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def cell_text_width(value: Any) -> int:
    """Approximate displayed width in Excel character units."""
    if value is None:
        return 0
    if isinstance(value, bool):
        return 5
    text = str(value)
    return sum(2 if ord(ch) > 127 else 1 for ch in text)


def readme_row_height(text: str, total_width: int = 114) -> int:
    units = sum(2 if ord(ch) > 127 else 1 for ch in str(text))
    lines = max(1, math.ceil(units / total_width))
    return max(18, lines * 15 + 3)


def column_widths(rows: list[tuple[Any, ...]], ncols: int) -> list[int]:
    """Pick readable widths from the header plus a sample of data rows."""
    widths: list[int] = []
    for col in range(ncols):
        header = "" if not rows or rows[0][col] is None else str(rows[0][col])
        header_word = max((cell_text_width(w) for w in header.split()), default=0) if header else 0
        data_units = 0
        for row in rows[1:]:
            if col < len(row):
                value = row[col]
                if value is not None:
                    data_units = max(data_units, min(cell_text_width(value), 58))
        width = max(12.0, min(data_units + 2.0, 58.0))
        if header:
            width = max(width, min(len(header) + 2.0, 28.0))
            width = max(width, min(float(header_word) + 2.0, 28.0))
        widths.append(round(width, 1))
    return widths


def header_height(rows: list[tuple[Any, ...]], widths: list[int]) -> int:
    if not rows:
        return 20
    lines = 1
    for col, value in enumerate(rows[0]):
        if value is None:
            continue
        wrapped = textwrap.wrap(str(value), width=max(8, int(widths[col] * 0.92)))
        lines = max(lines, len(wrapped) or 1)
    return max(22, lines * 15 + 6)


def write_value(ws, row: int, col: int, value: Any, fmt) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        ws.write_boolean(row, col, value, fmt)
    elif isinstance(value, int):
        ws.write_number(row, col, value, fmt)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite number at row {row + 1}, col {col + 1}: {value!r}")
        ws.write_number(row, col, value, fmt)
    elif isinstance(value, (datetime, date, time)):
        ws.write_datetime(row, col, value, fmt)
    elif isinstance(value, str):
        if value.startswith("="):
            raise ValueError(f"Unexpected formula-like text at row {row + 1}, col {col + 1}: {value!r}")
        ws.write_string(row, col, value, fmt)
    else:
        raise TypeError(f"Unsupported cell type at row {row + 1}, col {col + 1}: {type(value)!r}")


# ---------------------------------------------------------------------------
# README sheet
# ---------------------------------------------------------------------------

class Readme:
    def __init__(self, workbook, title: str, subtitle: str):
        self.ws = workbook.add_worksheet("README")
        self.ws.hide_gridlines(2)
        self.ws.set_column("A:A", 32)
        self.ws.set_column("B:B", 118)
        self.row = 0

        self.title_fmt = workbook.add_format({
            "font_name": FONT, "font_size": 14, "bold": True,
            "font_color": WHITE, "bg_color": NAVY, "align": "left",
            "valign": "vcenter", "indent": 1,
        })
        self.subtitle_fmt = workbook.add_format({
            "font_name": FONT, "font_size": 11, "italic": True,
            "font_color": NAVY, "bg_color": VERY_PALE_BLUE,
            "align": "left", "valign": "vcenter", "text_wrap": True, "indent": 1,
        })
        self.section_fmt = workbook.add_format({
            "font_name": FONT, "font_size": 12, "bold": True,
            "font_color": NAVY, "bg_color": PALE_BLUE,
            "align": "left", "valign": "vcenter", "indent": 1,
        })
        self.label_fmt = workbook.add_format({
            "font_name": FONT, "font_size": 11, "bold": True,
            "font_color": "#1A1A1A", "align": "left", "valign": "top",
            "text_wrap": True,
        })
        self.value_fmt = workbook.add_format({
            "font_name": FONT, "font_size": 11, "font_color": "#1A1A1A",
            "align": "left", "valign": "top", "text_wrap": True,
        })
        self.map_label_fmt = workbook.add_format({
            "font_name": FONT, "font_size": 11, "bold": True,
            "font_color": "#1A1A1A", "align": "left", "valign": "top",
            "text_wrap": True,
        })
        self.table_head_fmt = workbook.add_format({
            "font_name": FONT, "font_size": 11, "bold": True,
            "font_color": WHITE, "bg_color": NAVY,
            "align": "left", "valign": "vcenter", "text_wrap": True,
            "bottom": 1, "bottom_color": NAVY,
        })

        self.title(title)
        self.subtitle(subtitle)
        self.blank()

    def _row_height(self, left: str, right: str) -> int:
        left_units = sum(2 if ord(ch) > 127 else 1 for ch in str(left))
        right_units = sum(2 if ord(ch) > 127 else 1 for ch in str(right))
        lines_left = max(1, math.ceil(left_units / 29))
        lines_right = max(1, math.ceil(right_units / 112))
        return max(18, max(lines_left, lines_right) * 15 + 3)

    def title(self, text: str) -> None:
        self.ws.merge_range(self.row, 0, self.row, 1, text, self.title_fmt)
        self.ws.set_row(self.row, 30)
        self.row += 1

    def subtitle(self, text: str) -> None:
        self.ws.merge_range(self.row, 0, self.row, 1, text, self.subtitle_fmt)
        self.ws.set_row(self.row, readme_row_height(text, 145) + 6)
        self.row += 1

    def blank(self) -> None:
        self.row += 1

    def section(self, text: str) -> None:
        self.ws.merge_range(self.row, 0, self.row, 1, text, self.section_fmt)
        self.ws.set_row(self.row, 22)
        self.row += 1

    def kv(self, label: str, value: str) -> None:
        self.ws.write_string(self.row, 0, label, self.label_fmt)
        self.ws.write_string(self.row, 1, value, self.value_fmt)
        self.ws.set_row(self.row, self._row_height(label, value))
        self.row += 1

    def map_header(self, left: str, right: str) -> None:
        self.ws.write_string(self.row, 0, left, self.table_head_fmt)
        self.ws.write_string(self.row, 1, right, self.table_head_fmt)
        self.ws.set_row(self.row, 22)
        self.row += 1

    def map_row(self, sheet: str, description: str) -> None:
        self.ws.write_string(self.row, 0, sheet, self.map_label_fmt)
        self.ws.write_string(self.row, 1, description, self.value_fmt)
        self.ws.set_row(self.row, self._row_height(sheet, description))
        self.row += 1


# ---------------------------------------------------------------------------
# Workbook content
# ---------------------------------------------------------------------------

def panel11_readme(readme: Readme, dims: dict[str, tuple[int, int]]) -> list[str]:
    """Populate README for Extended Data Fig. 11. Returns final data-sheet order."""
    order = [
        "ED11a_K562_gradient", "ED11a_K562_HOMER",
        "ED11a_HepG2_gradient", "ED11a_HepG2_HOMER",
        "ED11a_hPSC_gradient", "ED11a_hPSC_HOMER",
        "ED11b_Replicate_Corr", "ED11b_K562_Log2CorrMatrix", "ED11b_MOLM13_Log2CorrMatrix",
        "ED11c_Motif_Rank", "ED11c_GO_Selected",
        "ED11e_K562_AlphaGenome", "ED11e_MOLM13_AlphaGenome",
        "ED11e_K562_Enformer", "ED11e_MOLM13_Enformer",
    ]
    descriptions = {
        "ED11a_K562_gradient": "K562 functionality-gradient motif ranking: 489 motifs, rank 1-489, with raw gradient, mean gradient and min-max normalized score.",
        "ED11a_K562_HOMER": "K562 HOMER motif ranking: 754 motifs, rank 1-754, with p-value and min-max normalized score.",
        "ED11a_HepG2_gradient": "HepG2 functionality-gradient motif ranking: 635 motifs, rank 1-635, with raw gradient, mean gradient and min-max normalized score.",
        "ED11a_HepG2_HOMER": "HepG2 HOMER motif ranking: 754 motifs, rank 1-754, with p-value and min-max normalized score.",
        "ED11a_hPSC_gradient": "hPSC functionality-gradient motif ranking: 622 motifs, rank 1-622, with raw gradient, mean gradient and min-max normalized score.",
        "ED11a_hPSC_HOMER": "hPSC HOMER motif ranking: 754 motifs, rank 1-754, with p-value and min-max normalized score.",
        "ED11b_Replicate_Corr": "Replicate-level Pearson correlation for K562 and MOLM-13 at day 28 (2 rows), including source count tables, replicate columns, transform and paper rounding.",
        "ED11b_K562_Log2CorrMatrix": "K562 4 x 4 Pearson correlation matrix of log2(count + 1) across four replicate libraries (day 0 and day 28).",
        "ED11b_MOLM13_Log2CorrMatrix": "MOLM-13 3 x 3 Pearson correlation matrix across the profiled day-0 and day-28 replicate libraries.",
        "ED11c_Motif_Rank": "MAGeCK motif-level statistics for 555 motifs ordered by 0-based rank, including neg|score, neg|lfc and derived RRA.",
        "ED11c_GO_Selected": "Ten selected GO/pathway enrichment terms with overlap, P-value, adjusted P-value, odds ratio, combined score, member genes and derived plotting values.",
        "ED11e_K562_AlphaGenome": "K562 motif-activity scatter data with AlphaGenome predictions: 548 motifs with screen-entry counts, experimental LFC, predicted absolute effect and rescaled predicted effect.",
        "ED11e_MOLM13_AlphaGenome": "MOLM-13 motif-activity scatter data with AlphaGenome predictions: 548 motifs with screen-entry counts, experimental LFC, predicted absolute effect and rescaled predicted effect.",
        "ED11e_K562_Enformer": "K562 motif-activity scatter data with Enformer predictions: 548 motifs with screen-entry counts, experimental LFC, predicted absolute effect and rescaled predicted effect.",
        "ED11e_MOLM13_Enformer": "MOLM-13 motif-activity scatter data with Enformer predictions: 548 motifs with screen-entry counts, experimental LFC, predicted absolute effect and rescaled predicted effect.",
    }

    readme.section("FIGURE AND SCOPE")
    readme.kv("Workbook", "Extended Data Fig. 11 - Source Data (panels 11a, 11b, 11c and 11e).")
    readme.kv("Scope", "Functionality-defined versus HOMER motif rankings, replicate reproducibility, motif-level CRISPR screen statistics, selected pathway enrichment, and motif-activity scatter plots.")
    readme.kv("Excluded panel", "Extended Data Fig. 11d is a schematic, non-quantitative diagram and is not represented in this workbook.")
    readme.blank()

    readme.section("PANEL NOTES")
    readme.kv("ED11a", "Three cell types (K562, HepG2 and hPSC). For each cell type, the functionality-gradient ranking and the HOMER motif ranking are stored as separate tidy tables with rank and min-max normalized score.")
    readme.kv("ED11a source", "Derived read-only from .repro_staging/src/supp/figadj_20250828.ipynb cells 12-20, 31, 41-45, 48/50/52 and remote eSCREEN motif/gradient files.")
    readme.kv("ED11a caveat", "Approximate: extracted ranking curves and highlighted motif sets differ in part from the published caption/legend; exact original intermediate ranking tables were not retained. Do not claim exact numeric reproduction of ED11a.")
    readme.kv("ED11b", "Day-28 biological-replicate Pearson correlations for K562 and MOLM-13, together with the full log2(count + 1) correlation matrices across the profiled replicate libraries.")
    readme.kv("ED11b source", "xNian_BE/20260801.ipynb cells 11 (K562) and 12 (MOLM13). Count tables: xNian_BE/MAGECK_merged_1/spRY_ABE.txt (K562; 22,608 rows) and yLiu_BE/batch2/day28/spRY_M_A/BE_batch2_spRY_M_A_day28.count.txt (MOLM-13; 22,608 rows). Statistic: Pearson correlation of log2(count + 1) for day-28 biological-replicate pairs.")
    readme.kv("ED11c", "MAGeCK motif-level summary statistics for 555 motifs ranked by RRA, and 10 selected GO/pathway enrichment terms for MOLM-13 ABE (2026-10-18).")
    readme.kv("ED11c definitions", "RRA = -log10(neg|score), as in notebook cell 1; rank is the 0-based row order. Red points and highlighted TF labels in the figure use RRA > 1.3 (notebook cell 1).")
    readme.kv("ED11c source", "xNian_BE/20261018.ipynb cells 1 (motif rank) and 4 (GO/pathway enrichment). Motif table: yLiu_BE/MAGeCK/MotifLevelABE_AAVS1sep/_.gene_summary.txt (555 rows). Pathway table: xNian_BE/pathway/MOLM13_ABE_20261018/selected.txt (10 rows).")
    readme.kv("ED11e", "Four motif-activity scatter panels, 548 motif rows each, repackaged from existing Source_Data_Extended_Data_Fig11e.xlsx without modification.")
    readme.kv("ED11e Pearson r", "K562 AlphaGenome 0.4559397; MOLM13 AlphaGenome 0.4116087; K562 Enformer 0.2850066; MOLM13 Enformer 0.3260936.")
    readme.blank()

    readme.section("PROVENANCE AND CAVEATS")
    readme.kv("External source root", "/cluster2/huanglab/liquan/data/eSCREEN (READ-ONLY; outside target revision root).")
    readme.kv("Assembly", "This submission workbook combines the original Extended Data Fig. 11 tables (panels 11a and 11e) with the separately packaged Extended Data Fig. 11b,c tables. Numerical values are unchanged; only workbook assembly and formatting were standardized.")
    readme.kv("Caveat (11b, 11c)", "Paper final typography/colors may differ from near-final notebook output; rendered panels approximate the published layout from exact numeric arrays.")
    readme.kv("Precision", "Full precision is retained as supplied. Rounding used for display is kept only in explicitly labelled columns (for example, paper_rounding in ED11b_Replicate_Corr).")
    readme.kv("Workbook use", "panel_renderers.py reads only this workbook.")
    readme.blank()

    readme.section("SHEET MAP")
    readme.map_header("Sheet", "Contents")
    for sheet in order:
        nrows, ncols = dims[sheet]
        readme.map_row(sheet, f"{descriptions[sheet]} ({nrows - 1} data rows x {ncols} columns.)")
    return order


FIG03_RAW = RAW / "Source_Data_Extended_Data_Fig03.xlsx"
FIG03_ED3C_OBSERVATIONS = 207_313
FIG03_ED3E_COMBINATIONS = 35


def _iter_xlsx_sheet(path: Path, sheet_name: str) -> Iterator[tuple[Any, ...]]:
    """Stream one source sheet and always close its workbook."""
    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        worksheet = workbook[sheet_name]
        for row in worksheet.iter_rows(values_only=True):
            yield tuple(row)
    finally:
        workbook.close()


def _fig03_ed3c_feature_rows() -> Iterator[tuple[Any, ...]]:
    """Row-bind the four feature sheets into one tidy long table."""
    yield ("cell_type", "label", "observation_index", "feature", "value")
    for feature in ("ATAC", "H3K4me3", "H3K27ac", "GC"):
        rows = _iter_xlsx_sheet(FIG03_RAW, f"ED3c_{feature}")
        header = tuple(next(rows))
        expected = ("cell_type", "label", "observation_index", feature)
        if header != expected:
            raise ValueError(f"Unexpected header for ED3c_{feature}: {header!r}")
        for row in rows:
            values = row + (None,) * max(0, len(expected) - len(row))
            yield (values[0], values[1], values[2], feature, values[3])


def _fig03_ed3e_metric_rows() -> Iterator[tuple[Any, ...]]:
    """Row-bind AUROC and AUPRC into one tidy long table."""
    yield ("Strategy", "cell_type", "metric", "value", "mean_full_precision", "figure_mean_3dp")
    for metric in ("AUROC", "AUPRC"):
        rows = _iter_xlsx_sheet(FIG03_RAW, f"ED3e_{metric.lower()}")
        header = tuple(next(rows))
        expected = ("Strategy", "cell_type", metric, "mean_full_precision", "figure_mean_3dp")
        if header != expected:
            raise ValueError(f"Unexpected header for ED3e_{metric.lower()}: {header!r}")
        for row in rows:
            values = row + (None,) * max(0, len(expected) - len(row))
            yield (values[0], values[1], metric, values[2], values[3], values[4])


FIG03_CUSTOM_SHEETS: dict[str, tuple[tuple[int, int], Callable[[], Iterator[tuple[Any, ...]]]]] = {
    "ED3c_features": ((1 + 4 * FIG03_ED3C_OBSERVATIONS, 5), _fig03_ed3c_feature_rows),
    "ED3e_auroc_auprc": ((1 + 2 * FIG03_ED3E_COMBINATIONS, 6), _fig03_ed3e_metric_rows),
}


def panel03_readme(readme: Readme, dims: dict[str, tuple[int, int]]) -> list[str]:
    order = [
        "ED3a_chromosome_counts", "ED3a_totals", "ED3b_retained_counts",
        "ED3c_features", "ED3d_strategies", "ED3e_auroc_auprc", "ED3e_means", "ED3e_test_sizes",
    ]
    descriptions = {
        "ED3a_chromosome_counts": "Chromosome-level counts of Unperturbed (U), Non-functional (NF), Functional (F) and total (T) CREs for five cell lines (five cell lines x 24 chromosomes).",
        "ED3a_totals": "Genome-wide U, NF, F and total CRE counts per cell line (five cell lines).",
        "ED3b_retained_counts": "Retained positive and negative CRE-cell-type observations after down-sampling, with totals (five cell lines).",
        "ED3c_features": "Row-bound long-format table of per-observation feature values for retained positive and selected negative CRE observations: 829,252 data rows = four features x 207,313 observations. Columns: cell_type, label, observation_index, feature, value. ATAC, H3K4me3 and H3K27ac are z-normalized (H3K4me3 is the maximum over the locus); GC is a fraction.",
        "ED3d_strategies": "Negative-sampling strategies S1-S7 exactly as labelled in the published figure (seven strategies).",
        "ED3e_auroc_auprc": "Row-bound long-format table of per-cell-type AUROC and AUPRC after retraining under strategies S1-S7: 70 data rows = two metrics x 35 strategy-cell combinations. Columns: Strategy, cell_type, metric, value, mean_full_precision, figure_mean_3dp.",
        "ED3e_means": "Strategy-level AUROC and AUPRC means at published, four-decimal and full precision, together with the values printed in the figure (seven strategies).",
        "ED3e_test_sizes": "Per-cell-type positive and negative observation counts and positive ratios for S1-S7, plus the reference row R1 (eight strategy rows). S7 counts and ratios were unavailable in the source and are left blank; they have not been imputed.",
    }

    readme.section("FIGURE AND SCOPE")
    readme.kv("Workbook", "Extended Data Fig. 3 - Source Data (panels a-e).")
    readme.kv("Title", "Definition and downsampling of positive and negative CRE observations.")
    readme.kv("Source page", "Reproduction/pages/page_40.png.")
    readme.kv("Panel a", "Genome-wide chromosome distribution of Unperturbed (U), Non-functional (NF) and Functional (F) CREs in five cell lines. GRCh38 cCRE midpoints +/-256 bp; RRA < 0 -> U, 0 <= RRA <= 2 -> NF, RRA > 2 -> F.")
    readme.kv("Panel b", "Retained gold-standard positive (RRA >= 2) and high-confidence negative (RRA < 2) CRE-cell-type examples after down-sampling.")
    readme.kv("Panel c", "Per-observation z-normalized ATAC, H3K4me3 and H3K27ac distributions (bigWig header z-normalization; H3K4me3 is the maximum over the locus) and GC fraction for retained positives and selected negatives.")
    readme.kv("Panel d", "Summary of negative-sampling strategies S1-S7 exactly as printed in the published figure.")
    readme.kv("Panel e", "AUROC and AUPRC of eScreen after retraining under S1-S7. Per-cell values come from 20260608-draw.ipynb and the corresponding *_test_results.csv files; cell order is A375, HT29, HepG2, K562, hPSC.")
    readme.blank()

    readme.section("DATA SOURCES")
    readme.kv("Panels a-c", "Exact values from the prior exact reproduction, .repro_staging/extra/_ext3_data.pkl (SHA-256 f55f90958788577d6ff155ab1375a59a45c8124ee56835b4621a85489e705a9b).")
    readme.kv("Panels d-e", "Exact values from the original author verification workbook negative_sampling_S1-S7.xlsx, copied read-only from remote node3 /cluster2/huanglab/liquan/data/eSCREEN/202604_rebuttal/完全复现/data/ (SHA-256 91b1f2317126c927a6b808a3070f15fcc0593ab95b56c93d0b370a332d9c98cd).")
    readme.blank()

    readme.section("REPRODUCTION STATUS AND CAVEATS")
    readme.kv("Status", "Reproduced: panels a-c are exact values from the prior reproduction pickle; panels d-e are exact values from the author verification workbook.")
    readme.kv("Panel d labels", "As printed in the published figure, the S4 and S5 labels do not match the plotted values. Labels are preserved exactly as published.")
    readme.kv("Corrected cell order", "A previous rendering, Ext3_reproduced.png, had scrambled scatter-point cell identities because it used the panel a/b/c cell order instead of the strategy CSV order. The tables here use the corrected strategy CSV order.")
    readme.kv("Panel e rounding", "The 14 published labels for S1-S7 match the means of per-cell values rounded to four decimals in 20260608-draw.ipynb after rounding those means to three decimals; 13 of 14 also match the full-precision *_test_results.csv means exactly. For S2 AUROC, the figure prints 0.581 versus the full-precision mean 0.581510 (conventional rounding 0.582); the 0.001 difference comes from intermediate rounding to four decimals before taking the mean.")
    readme.kv("Panel e source labels", "AUROC: 0.609, 0.581, 0.594, 0.613, 0.636, 0.586, 0.744. AUPRC: 0.174, 0.573, 0.586, 0.592, 0.669, 0.614, 0.539.")
    readme.kv("Reference row R1", "FLAG3 3-bottom_quant (RRA < 2, RRA ascending): 0.631598 / 0.609796 -> 0.632 / 0.610. R1 was not used in the figure and is included only for label verification.")
    readme.kv("Panel e S7 sample sizes", "The S7 row in ED3e_test_sizes is present for completeness, but its positive/negative counts and ratios were blank in the source workbook. They are left blank and have not been imputed.")
    readme.kv("Panel c layout", "ED3c_features row-binds the four feature sheets into one tidy sheet, in the order ATAC, H3K4me3, H3K27ac, GC. Each block retains the original row order and all 207,313 observations (54,508 positives and 152,805 selected negatives). The sheet has 829,252 data rows plus one header row (829,253 rows total), below Excel's 1,048,576-row limit. The feature name and its value are stored in the feature and value columns.")
    readme.kv("Panel e layout", "ED3e_auroc_auprc row-binds the AUROC and AUPRC sheets into one tidy sheet, AUROC first and then AUPRC. Each block retains 35 rows (seven strategies x five cell lines), with the metric-specific per-cell value, strategy-level full-precision mean and figure-rounded mean in value, mean_full_precision and figure_mean_3dp. The metric name is stored in the metric column; per-cell values and both mean columns are unchanged.")
    readme.kv("Values", "All numerical values are unchanged from the supplied source workbooks. Only workbook layout, row binding (adding the feature and metric identifier columns) and formatting were standardized for submission. The internal Chinese audit sheet of the working workbook is represented by the QC notes in this README rather than as a separate data sheet.")
    readme.blank()

    readme.section("SHEET MAP")
    readme.map_header("Sheet", "Contents")
    for sheet in order:
        nrows, ncols = dims[sheet]
        readme.map_row(sheet, f"{descriptions[sheet]} ({nrows - 1} data rows x {ncols} columns.)")
    return order


# ---------------------------------------------------------------------------
# Workbook writer
# ---------------------------------------------------------------------------

def build_workbook(
    output_path: Path,
    title: str,
    subtitle: str,
    sources: list[tuple[Path, str]],
    readme_builder,
    custom_sheets: dict[str, tuple[tuple[int, int], Callable[[], Iterator[tuple[Any, ...]]]]] | None = None,
) -> None:
    """Read raw sheets, write a formatted workbook to output_path.

    ``custom_sheets`` maps an output sheet name to its (rows, columns) shape
    and a row-iterator factory. Those sheets are generated from raw inputs;
    all remaining sheets are copied one-to-one from ``sources``.
    """
    custom_sheets = custom_sheets or {}
    dims: dict[str, tuple[int, int]] = {}
    for source_path, sheet_name in sources:
        if sheet_name in custom_sheets:
            continue
        wb = load_workbook(source_path, read_only=True, data_only=False)
        ws = wb[sheet_name]
        dims[sheet_name] = (ws.max_row, ws.max_column)
        wb.close()
    for sheet_name, (shape, _factory) in custom_sheets.items():
        dims[sheet_name] = shape

    workbook = xlsxwriter.Workbook(str(output_path), {
        "constant_memory": True,
        "strings_to_formulas": False,
        "strings_to_urls": False,
        "strings_to_numbers": False,
    })
    workbook.set_properties({
        "title": title,
        "subject": "eScreen submission source data",
        "author": "eScreen",
        "comments": "Numerical values copied verbatim from the supplied source workbook(s); formatting standardized for submission.",
    })

    header_fmt = workbook.add_format({
        "font_name": FONT, "font_size": 11, "bold": True,
        "font_color": "#000000", "align": "center", "valign": "vcenter",
        "text_wrap": True, "bottom": 1, "bottom_color": GRID,
    })
    data_fmt = workbook.add_format({
        "font_name": FONT, "font_size": 11, "font_color": "#000000",
        "valign": "vcenter",
    })

    readme = Readme(workbook, title, subtitle)
    order = readme_builder(readme, dims)

    source_map = {sheet: path for path, sheet in sources if sheet not in custom_sheets}
    expected_sheets = set(source_map) | set(custom_sheets)
    assert len(order) == len(expected_sheets), "README order must list every data sheet exactly once"
    assert set(order) == expected_sheets, "README order does not match source/custom sheets"

    for sheet_name in order:
        ncols = dims[sheet_name][1]
        if sheet_name in custom_sheets:
            rows_iter = iter(custom_sheets[sheet_name][1]())
        else:
            rows_iter = _iter_xlsx_sheet(source_map[sheet_name], sheet_name)

        sample: list[tuple[Any, ...]] = []
        for idx, row in enumerate(rows_iter):
            sample.append(tuple(row) + (None,) * max(0, ncols - len(row)))
            if idx >= 400:
                break
        widths = column_widths(sample, ncols)
        hh = header_height(sample, widths)

        ws = workbook.add_worksheet(sheet_name)
        for col, width in enumerate(widths):
            ws.set_column(col, col, width, data_fmt)
        ws.set_row(0, hh)

        for r_idx, row in enumerate(chain(sample, rows_iter)):
            values = tuple(row) + (None,) * max(0, ncols - len(row))
            if r_idx == 0:
                for c_idx, value in enumerate(values[:ncols]):
                    if value is not None:
                        ws.write_string(r_idx, c_idx, str(value), header_fmt)
            else:
                for c_idx, value in enumerate(values[:ncols]):
                    write_value(ws, r_idx, c_idx, value, data_fmt)

    workbook.close()


# ---------------------------------------------------------------------------
# Builds
# ---------------------------------------------------------------------------

def build_fig11() -> None:
    a = RAW / "Source_Data_Extended_Data_Fig11.xlsx"
    bc = RAW / "Source_Data_Extended_Data_Fig11bc.xlsx"
    sources: list[tuple[Path, str]] = []
    for name in [
        "ED11a_K562_gradient", "ED11a_K562_HOMER",
        "ED11a_HepG2_gradient", "ED11a_HepG2_HOMER",
        "ED11a_hPSC_gradient", "ED11a_hPSC_HOMER",
        "ED11b_Replicate_Corr", "ED11b_K562_Log2CorrMatrix", "ED11b_MOLM13_Log2CorrMatrix",
        "ED11c_Motif_Rank", "ED11c_GO_Selected",
        "ED11e_K562_AlphaGenome", "ED11e_MOLM13_AlphaGenome",
        "ED11e_K562_Enformer", "ED11e_MOLM13_Enformer",
    ]:
        sources.append((bc if name.startswith(("ED11b_", "ED11c_")) else a, name))
    target = OUT / "Source_Data_Extended_Data_Fig11.xlsx"
    tmp = OUT / ".~Source_Data_Extended_Data_Fig11.formatted.tmp.xlsx"
    build_workbook(
        tmp,
        "Source Data  |  Extended Data Fig. 11",
        "Motif rankings, replicate reproducibility, pathway enrichment and motif-activity relationships",
        sources,
        panel11_readme,
    )
    os.replace(tmp, target)


def build_fig03() -> None:
    a = FIG03_RAW
    names = [
        "ED3a_chromosome_counts", "ED3a_totals", "ED3b_retained_counts",
        "ED3d_strategies", "ED3e_means", "ED3e_test_sizes",
    ]
    target = OUT / "Source_Data_Extended_Data_Fig03.xlsx"
    tmp = OUT / ".~Source_Data_Extended_Data_Fig03.formatted.tmp.xlsx"
    build_workbook(
        tmp,
        "Source Data  |  Extended Data Fig. 3",
        "Definition and downsampling of positive and negative CRE observations",
        [(a, name) for name in names],
        panel03_readme,
        custom_sheets=FIG03_CUSTOM_SHEETS,
    )
    os.replace(tmp, target)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Building Fig11 ...", flush=True)
    build_fig11()
    print("Building Fig03 ...", flush=True)
    build_fig03()
    print("Done. Outputs in", OUT)


if __name__ == "__main__":
    main()
