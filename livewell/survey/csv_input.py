"""Read tabular analysis inputs with field and row diagnostics."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, Iterator, Sequence, Tuple


def read_rows(path: Path, columns: Sequence[str]) -> Iterator[Tuple[int, Dict[str, str]]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            for column in columns:
                if column not in (reader.fieldnames or []):
                    raise ValueError(f"missing required column {column!r}")
            for row in reader:
                for column in columns:
                    if row[column] is None:
                        raise ValueError(f"missing {column!r} on line {reader.line_num}")
                yield reader.line_num, row
    except (OSError, UnicodeError, csv.Error):
        raise ValueError("cannot read input as UTF-8 CSV") from None


def numeric_field(row: Dict[str, str], column: str, line: int) -> float:
    try:
        return float(row[column])
    except ValueError:
        raise ValueError(f"expected a number in {column!r} on line {line}") from None
