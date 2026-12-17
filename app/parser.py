"""Robust daily-returns CSV parser and validator for portfolio optimization."""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass

import numpy as np

MAX_CSV_BYTES = 10 * 1024 * 1024  # 10 MB hard guard
MAX_ASSETS = 250  # Synchronous SLSQP guardrail against cubic CPU DoS
MAX_ROWS = 20_000  # ~80 years of daily data
MAX_TICKER_LEN = 80
MAX_ABS_DAILY_RETURN = 1e4  # Reject overflow-prone/corrupted non-return values
MIN_OBSERVATIONS = 2

_DATE_HEADER_NAMES = frozenset({"", "date", "fecha", "timestamp", "datetime", "unnamed: 0"})
_DATE_VALUE_RE = re.compile(
    r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})$"
)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


class CSVValidationError(ValueError):
    """Raised when the uploaded returns CSV cannot be parsed into a valid return matrix."""


@dataclass(frozen=True)
class ReturnsDataset:
    tickers: list[str]
    returns: np.ndarray  # shape (T, N), float64, finite
    total_rows_read: int
    dropped_empty_rows: int
    dropped_partial_rows: int
    date_column_detected: bool


def _is_finite_float(raw: str) -> bool:
    s = raw.strip()
    if not s:
        return False
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False


def _looks_like_date(raw: str) -> bool:
    return bool(_DATE_VALUE_RE.match(raw.strip()))


def _detect_delimiter(sample_text: str) -> str:
    first_lines = "\n".join(sample_text.splitlines()[:5])
    if first_lines.count(";") > first_lines.count(","):
        return ";"
    return ","


def parse_returns_csv(raw_bytes: bytes) -> ReturnsDataset:
    """Parse a ticker/date daily-returns CSV into a clean float64 matrix.

    Handles real-world market CSV quirks cleanly:
    - UTF-8 with or without BOM, CRLF or LF line endings
    - Comma or semicolon delimiters
    - Unnamed first date column (e.g. `,SPY US Equity,FTEC US Equity,...`) or named Date column
    - Leading all-empty rows produced by pct_change() on price histories
    - Whitespace around ticker names and numeric entries
    """
    if not raw_bytes:
        raise CSVValidationError("Uploaded CSV file is empty.")
    if len(raw_bytes) > MAX_CSV_BYTES:
        raise CSVValidationError(
            f"CSV file exceeds maximum allowed size of {MAX_CSV_BYTES // (1024 * 1024)} MB."
        )
    if b"\x00" in raw_bytes:
        raise CSVValidationError("CSV file contains NUL bytes and is not valid plain text.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CSVValidationError("CSV file must be valid UTF-8 text.") from exc

    delimiter = _detect_delimiter(text)
    try:
        reader = csv.reader(io.StringIO(text), delimiter=delimiter)
        rows = [row for row in reader if any(cell.strip() for cell in row)]
    except csv.Error as exc:
        raise CSVValidationError(f"Malformed CSV format: {exc}") from exc

    if len(rows) < 2:
        raise CSVValidationError("CSV must contain a header row and at least two return rows.")

    raw_header = [cell.strip() for cell in rows[0]]
    data_rows = rows[1:]

    if len(data_rows) > MAX_ROWS:
        raise CSVValidationError(
            f"CSV has {len(data_rows)} data rows, exceeding the maximum allowed ({MAX_ROWS})."
        )
    if len(raw_header) < 1:
        raise CSVValidationError("CSV header row is empty.")

    # Detect whether column 0 is a date/index column without dropping legitimate tickers
    # like "TIME" (when numeric) or silently masking corrupted numeric columns.
    first_col_name = raw_header[0].lower()
    first_col_samples = [r[0].strip() for r in data_rows[:25] if len(r) > 0 and r[0].strip()]
    numeric_ratio = (
        sum(1 for v in first_col_samples if _is_finite_float(v)) / len(first_col_samples)
        if first_col_samples
        else 0.0
    )
    date_ratio = (
        sum(1 for v in first_col_samples if _looks_like_date(v)) / len(first_col_samples)
        if first_col_samples
        else 0.0
    )

    if first_col_name in ("", "unnamed: 0"):
        date_column_detected = True
    elif first_col_name in _DATE_HEADER_NAMES:
        date_column_detected = numeric_ratio < 0.5
    else:
        date_column_detected = date_ratio >= 0.8 and numeric_ratio < 0.2

    start_col = 1 if date_column_detected else 0
    tickers = [t for t in raw_header[start_col:]]

    if not tickers or any(not t for t in tickers):
        raise CSVValidationError(
            "All asset columns must have non-empty ticker names in the header row."
        )
    if len(tickers) > MAX_ASSETS:
        raise CSVValidationError(
            f"CSV has {len(tickers)} assets, exceeding the synchronous API limit ({MAX_ASSETS})."
        )
    for ticker in tickers:
        if len(ticker) > MAX_TICKER_LEN:
            raise CSVValidationError(
                f"Ticker name exceeds maximum length of {MAX_TICKER_LEN} characters."
            )
        if _CONTROL_CHARS_RE.search(ticker):
            raise CSVValidationError("Ticker names must not contain control characters.")
    if len(set(tickers)) != len(tickers):
        raise CSVValidationError("Duplicate ticker names found in CSV header.")

    n_assets = len(tickers)
    clean_rows: list[list[float]] = []
    dropped_empty_rows = 0
    dropped_partial_rows = 0

    for row_idx, row in enumerate(data_rows, start=2):
        if len(row) > start_col + n_assets:
            extra = [c.strip() for c in row[start_col + n_assets :] if c.strip()]
            if extra:
                raise CSVValidationError(
                    f"Row {row_idx} has more columns ({len(row)}) than header ({start_col + n_assets})."
                )
        cells = [
            row[col].strip() if col < len(row) else ""
            for col in range(start_col, start_col + n_assets)
        ]

        if all(c == "" or c.lower() in ("nan", "na", "null", "none") for c in cells):
            dropped_empty_rows += 1
            continue

        parsed: list[float] = []
        has_missing = False
        for col_idx, cell in enumerate(cells):
            if cell == "" or cell.lower() in ("nan", "na", "null", "none"):
                has_missing = True
                break
            try:
                val = float(cell)
            except ValueError as exc:
                raise CSVValidationError(
                    f"Non-numeric return '{cell}' at row {row_idx}, column '{tickers[col_idx]}'."
                ) from exc
            if not math.isfinite(val):
                raise CSVValidationError(
                    f"Non-finite return '{cell}' at row {row_idx}, column '{tickers[col_idx]}'."
                )
            if abs(val) > MAX_ABS_DAILY_RETURN:
                raise CSVValidationError(
                    f"Daily return '{cell}' at row {row_idx}, column '{tickers[col_idx]}' "
                    f"exceeds plausible magnitude limit ({MAX_ABS_DAILY_RETURN:g})."
                )
            parsed.append(val)

        if has_missing:
            dropped_partial_rows += 1
            continue

        clean_rows.append(parsed)

    if len(clean_rows) < MIN_OBSERVATIONS:
        raise CSVValidationError(
            f"Need at least {MIN_OBSERVATIONS} complete return observations; found {len(clean_rows)}."
        )

    matrix = np.asarray(clean_rows, dtype=np.float64)
    return ReturnsDataset(
        tickers=tickers,
        returns=matrix,
        total_rows_read=len(data_rows),
        dropped_empty_rows=dropped_empty_rows,
        dropped_partial_rows=dropped_partial_rows,
        date_column_detected=date_column_detected,
    )
