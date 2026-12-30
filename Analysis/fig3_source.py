"""Read-only Source_Data_Fig3.xlsx helpers.

Nothing in this module writes data or output files. Only plotting parameters
(colors, limits, labels, file names, layout constants) are hardcoded here.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl

SOURCE_XLSX = Path(__file__).resolve().parent.parent / "data" / "source_data" / "Source_Data_Fig3.xlsx"


def _sheet_rows(sheet: str) -> list[tuple]:
    wb = openpyxl.load_workbook(SOURCE_XLSX, read_only=True, data_only=True)
    try:
        ws = wb[sheet]
        return list(ws.iter_rows(values_only=True))
    finally:
        wb.close()


def _sections(sheet: str) -> dict[str, pd.DataFrame]:
    """Split a stacked source sheet into per-section DataFrames.

    A section has a single non-empty string cell in column A followed by a
    header row; section titles are deduplicated by appending '#2', '#3', ...
    """
    rows = _sheet_rows(sheet)
    out: dict[str, pd.DataFrame] = {}
    n = len(rows)
    i = 0
    while i < n:
        row = rows[i]
        vals = [v for v in row if v is not None]
        if (
            len(vals) == 1
            and isinstance(vals[0], str)
            and i + 1 < n
            and any(v is not None for v in rows[i + 1])
        ):
            title = vals[0].strip()
            header = [str(v).strip() if v is not None else "" for v in rows[i + 1]]
            ncol = len(header)
            while ncol > 0 and header[ncol - 1] == "":
                ncol -= 1
            header = header[:ncol]
            j = i + 2
            data = []
            while j < n and any(v is not None for v in rows[j]):
                data.append(rows[j][:ncol])
                j += 1
            df = pd.DataFrame(data, columns=header)
            key = title
            k = 2
            while key in out:
                key = f"{title}#{k}"
                k += 1
            out[key] = df
            i = j
        else:
            i += 1
    return out


def _header_table(rows: list[tuple], header_row: int, end_row: int) -> pd.DataFrame:
    header = [str(v).strip() if v is not None else "" for v in rows[header_row]]
    ncol = len(header)
    while ncol > 0 and header[ncol - 1] == "":
        ncol -= 1
    header = header[:ncol]
    data = [r[:ncol] for r in rows[header_row + 1 : end_row] if any(v is not None for v in r)]
    return pd.DataFrame(data, columns=header)


def _table_from_header(sheet: str, match: list[str]) -> pd.DataFrame:
    rows = _sheet_rows(sheet)
    header = [str(v).strip() if v is not None else "" for v in rows[0]]
    ncol = len(header)
    while ncol > 0 and header[ncol - 1] == "":
        ncol -= 1
    header = header[:ncol]
    if header[: len(match)] != match:
        raise ValueError(f"Unexpected header in {sheet}: {header[: len(match)]}")
    data = [r[:ncol] for r in rows[1:] if any(v is not None for v in r)]
    return pd.DataFrame(data, columns=header)


def sec(sheet: str, title: str) -> pd.DataFrame:
    return _sections(sheet)[title]


def fig3a() -> tuple[pd.DataFrame, pd.DataFrame]:
    s = _sections("Fig3a")
    return s["Fig. 3a finetune result"], s["Fig. 3a in silico result"]


def fig3b() -> dict[str, pd.DataFrame]:
    return _sections("Fig3b")


def fig3c() -> dict[str, pd.DataFrame]:
    return _sections("Fig3c")


def fig3d() -> dict[str, pd.DataFrame]:
    return _sections("Fig3d")


def fig3g() -> dict[str, pd.DataFrame]:
    return _sections("Fig3g")


def fig3h() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows = _sheet_rows("Fig3h")
    info = _header_table(rows, 1, 7)
    s = _sections("Fig3h")
    return info, s


def fig3i() -> dict[str, pd.DataFrame]:
    return _sections("Fig3i")


def fig3j() -> pd.DataFrame:
    return _table_from_header("Fig3j", ["venn_region_code", "count", "color"])


def fig3k() -> pd.DataFrame:
    return _table_from_header("Fig3k", ["top_k", "method", "precision", "baseline_precision", "color", "marker"])


def fnum(df: pd.DataFrame, col: str) -> np.ndarray:
    return df[col].to_numpy(dtype=float)


def fstr(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].astype(str)
