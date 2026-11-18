from __future__ import annotations

import json

import numpy as np
import pytest

from livewell.hatchery.cohort import CohortRecordError, load_cohort
from livewell.survey.inference import cluster_bootstrap_indices
from livewell.survey.report import assemble
from livewell.survey.tracking import tracking_error


def test_tracking_is_equal_weight_channel_percentage_at_each_step() -> None:
    reference = np.array([[1, 10, 100, 2, 4], [2, 20, 200, 4, 8]], dtype=float)
    measured = reference * np.array([[1.1, 0.8, 1.0, 1.0, 1.0], [1.3, 1, 1, 1, 1]])
    assert tracking_error(measured, reference) == pytest.approx(6.0)
    assert tracking_error(measured * 7, reference * 7) == pytest.approx(6.0)


@pytest.mark.parametrize("bad", [0, 1e-10, float("nan"), -1])
def test_tracking_rejects_invalid_setpoints(bad: float) -> None:
    reference = np.ones((2, 5))
    reference[0, 1] = bad
    with pytest.raises(ValueError):
        tracking_error(np.ones((2, 5)), reference)


def test_patient_bootstrap_keeps_entire_clusters_and_duplicates() -> None:
    ids = np.array(["a", "a", "b", "c", "c", "c"])
    draws = cluster_bootstrap_indices(ids, draws=100, seed=17)
    assert all(np.array_equal(a, b) for a, b in zip(draws, cluster_bootstrap_indices(ids, 100, 17)))
    assert any(np.sum(ids[idx] == "a") == 4 for idx in draws)
    for idx in draws:
        counts = np.bincount(idx, minlength=len(ids))
        assert counts[0] == counts[1]
        assert counts[3] == counts[4] == counts[5]
        assert counts[0] + counts[2] + counts[3] == 3


def test_records_require_pair_mapping_and_report_cluster_intervals(tmp_path) -> None:
    data = {
        "patient_id": ["p1", "p1", "p2", "p3", "p3", "p4"],
        "label": [0, 1, 0, 1, 0, 1],
        "dynamics_score": [0.1, 0.8, 0.2, 0.7, 0.6, 0.9],
        "endpoint_score": [0.3, 0.6, 0.4, 0.8, 0.2, 0.7],
        "dynamics_call": [0, 1, 0, 1, 1, 1],
        "endpoint_call": [0, 1, 0, 1, 0, 1],
        "center": [1] * 6, "region": [1] * 6,
        "survival_time": [1, 2, 3, 4], "survival_event": [1, 1, 1, 1],
        "survival_group": [0, 1, 0, 1], "lead_times": [1, 2, 3],
    }
    path = tmp_path / "records.json"
    path.write_text(json.dumps(data))
    report = assemble(load_cohort(path), bootstrap_draws=100, seed=42)
    assert report.dynamics_auroc_ci_low <= report.dynamics_auroc_ci_high
    assert report.bootstrap_valid_auroc <= 100
    assert report.dynamics_concordance == pytest.approx(5 / 6)
    assert report == assemble(load_cohort(path), bootstrap_draws=100, seed=42)
    del data["patient_id"]
    path.write_text(json.dumps(data))
    with pytest.raises(CohortRecordError, match="patient_id"):
        load_cohort(path)
    data["patient_id"] = ["p1"]
    path.write_text(json.dumps(data))
    with pytest.raises(CohortRecordError, match="one key per pair"):
        load_cohort(path)
