"""Calculate donor-clustered statistics from a caller-supplied simulated pairs.csv."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from livewell.survey.metrics import auroc, cohen_kappa
from livewell.survey.report import paired_cluster_analysis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--simulated", action="store_true", required=True,
                        help="declare that the supplied records are simulated")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with args.csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("no pairs")
    pair_ids = [r["pair_id"] for r in rows]
    ids = [r["patient_id"] for r in rows]
    if any(not x or x != x.strip() for x in pair_ids + ids) or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("pair IDs must be unique and all patient and pair IDs must be nonempty")
    labels = {"non_responder": 0, "responder": 1}
    calls = {"call_negative": 0, "call_positive": 1}
    try:
        truth = np.array([labels[r["response_documented"]] for r in rows])
        dynamic = np.array([calls[r["model_call"]] for r in rows])
        endpoint = np.array([labels[r["response_endpoint"]] for r in rows])
    except KeyError as exc:
        raise ValueError(f"missing column or unrecognized label: {exc}") from exc
    ds = np.array([float(r["readout_dynamics"]) for r in rows])
    es = np.array([float(r["readout_endpoint"]) for r in rows])
    if not np.isfinite(ds).all() or not np.isfinite(es).all():
        raise ValueError("scores must be finite")
    intervals, counts, delta_p = paired_cluster_analysis(
        truth, ds, es, dynamic, endpoint, np.array(ids), args.draws, args.seed
    )
    names = ("dynamics_auroc", "endpoint_auroc", "dynamics_kappa", "endpoint_kappa",
             "dynamics_concordance", "endpoint_concordance", "paired_auroc_delta")
    estimates = (auroc(ds, truth), auroc(es, truth), cohen_kappa(dynamic, truth),
                 cohen_kappa(endpoint, truth), float(np.mean(dynamic == truth)),
                 float(np.mean(endpoint == truth)), auroc(ds, truth) - auroc(es, truth))
    result = {name: {"estimate": value, "ci_low": float(ci[0]), "ci_high": float(ci[1]),
                     "valid_draws": count}
              for name, value, ci, count in zip(names, estimates, intervals, counts)}
    result["paired_auroc_delta"]["p_value"] = delta_p
    print(json.dumps({"pairs": len(rows), "simulated_donors": len(set(ids)), "data_origin": "simulation", "draws": args.draws,
                      "seed": args.seed, "metrics": result}, indent=2))


if __name__ == "__main__":
    main()
