"""Compute per-run tracking error from measured/setpoint long-form CSV records."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from livewell.survey.tracking import tracking_error

CHANNELS = ("IL6", "VEGF", "TGFB1", "TEER", "O2")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--steps", type=int, default=144)
    args = parser.parse_args()
    rows: dict[str, dict[tuple[float, str, str], float]] = defaultdict(dict)
    units: dict[tuple[str, str], str] = {}
    arms: dict[str, str] = {}
    with args.csv.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            run = row["run_id"]
            arm = row["arm"]
            if run in arms and arms[run] != arm:
                raise ValueError(f"inconsistent arm for {run}")
            arms[run] = arm
            key = (float(row["t_h"]), row["analyte"], row["kind"])
            if not np.isfinite(key[0]):
                raise ValueError(f"non-finite time in {run}")
            if key[1] not in CHANNELS or key[2] not in ("measured", "setpoint"):
                raise ValueError(f"unexpected channel or kind in {run}: {key}")
            if key in rows[run]:
                raise ValueError(f"duplicate record in {run}: {key}")
            unit_key = (run, key[1])
            if not row["unit"] or (unit_key in units and units[unit_key] != row["unit"]):
                raise ValueError(f"inconsistent or missing unit for {run}, {key[1]}")
            units[unit_key] = row["unit"]
            rows[run][key] = float(row["value"])
    if not rows:
        raise ValueError("no records")
    result = []
    for run, records in sorted(rows.items()):
        times = sorted({key[0] for key in records})
        if len(times) != args.steps:
            raise ValueError(f"{run}: expected {args.steps} time points, got {len(times)}")
        if not np.allclose(np.diff(times), 0.5, rtol=0.0, atol=1e-9):
            raise ValueError(f"{run}: expected 0.5-hour spacing")
        try:
            measured = np.array([[records[t, c, "measured"] for c in CHANNELS] for t in times])
            setpoints = np.array([[records[t, c, "setpoint"] for c in CHANNELS] for t in times])
        except KeyError as exc:
            raise ValueError(f"{run}: missing measurement or setpoint {exc}") from exc
        result.append(
            {"run_id": run, "arm": arms[run], "tracking_error_pct": tracking_error(measured, setpoints)}
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
