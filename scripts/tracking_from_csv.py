"""Compute per-run tracking error from measured/setpoint long-form CSV records."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from livewell.survey.csv_input import numeric_field, read_rows
from livewell.survey.tracking import tracking_error

CHANNELS = ("IL6", "VEGF", "TGFB1", "TEER", "O2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--steps", type=int, default=144)
    args = parser.parse_args()
    rows: dict[tuple[str, str], dict[tuple[float, str, str], float]] = defaultdict(dict)
    units: dict[tuple[str, str], str] = {}
    columns = ("run_id", "arm", "t_h", "analyte", "kind", "unit", "value")
    for line, row in read_rows(args.csv, columns):
        run, arm = row["run_id"], row["arm"]
        if not run.strip() or not arm.strip():
            raise ValueError(f"run_id and arm are required on line {line}")
        key = (numeric_field(row, "t_h", line), row["analyte"], row["kind"])
        if not np.isfinite(key[0]):
            raise ValueError(f"non-finite time on line {line}")
        if key[1] not in CHANNELS or key[2] not in ("measured", "setpoint"):
            raise ValueError(f"unexpected channel or kind on line {line}")
        if key in rows[run, arm]:
            raise ValueError(f"duplicate record on line {line}")
        unit_key = (run, key[1])
        if not row["unit"] or (unit_key in units and units[unit_key] != row["unit"]):
            raise ValueError(f"inconsistent or missing unit on line {line}")
        units[unit_key] = row["unit"]
        rows[run, arm][key] = numeric_field(row, "value", line)
    if not rows:
        raise ValueError("no records")
    result = []
    for group_number, ((run, arm), records) in enumerate(sorted(rows.items()), 1):
        times = sorted({key[0] for key in records})
        if len(times) != args.steps:
            raise ValueError(f"group {group_number}: expected {args.steps} time points, got {len(times)}")
        if not np.allclose(np.diff(times), 0.5, rtol=0.0, atol=1e-9):
            raise ValueError(f"group {group_number}: expected 0.5-hour spacing")
        try:
            measured = np.array([[records[t, c, "measured"] for c in CHANNELS] for t in times])
            setpoints = np.array([[records[t, c, "setpoint"] for c in CHANNELS] for t in times])
        except KeyError:
            raise ValueError(f"group {group_number}: missing a measurement or setpoint") from None
        result.append(
            {"run_id": run, "arm": arm, "tracking_error_pct": tracking_error(measured, setpoints)}
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
