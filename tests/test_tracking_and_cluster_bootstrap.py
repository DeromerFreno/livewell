from __future__ import annotations

import json

import numpy as np
import pytest

from livewell.hatchery.cohort import CohortRecordError, load_cohort
from livewell.survey.inference import cluster_bootstrap_indices
from livewell.survey.metrics import auroc
from livewell.survey.report import assemble, paired_cluster_analysis
from livewell.survey.tracking import tracking_error


def test_tracking_is_equal_weight_channel_percentage_at_each_step() -> None:
    rng = np.random.default_rng(3)
    reference = rng.uniform(1, 10, size=(8, 5))
    deviations = rng.uniform(-0.5, 0.5, size=reference.shape)
    measured = reference * (1 + deviations)
    expected = 100 * np.abs(deviations).mean()
    assert tracking_error(measured, reference) == pytest.approx(expected)
    assert tracking_error(measured * 7, reference * 7) == pytest.approx(expected)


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
    rng = np.random.default_rng(7)
    donors = np.arange(10)
    ids = np.repeat(donors, rng.integers(1, 4, size=donors.size))
    label = rng.integers(2, size=ids.size)
    dynamics, endpoint = rng.normal(size=(2, ids.size))
    calls = dynamics > 0
    data = {
        "data_origin": "simulation",
        "patient_id": ids.astype(str).tolist(), "label": label.tolist(),
        "dynamics_score": dynamics.tolist(), "endpoint_score": endpoint.tolist(),
        "dynamics_call": calls.astype(int).tolist(), "endpoint_call": (endpoint > 0).astype(int).tolist(),
        "center": [1] * ids.size, "region": [1] * ids.size,
        "survival_time": rng.permutation(donors + 1).tolist(), "survival_event": [1] * donors.size,
        "survival_group": (donors % 2).tolist(), "lead_times": rng.uniform(size=donors.size).tolist(),
    }
    path = tmp_path / "records.json"
    path.write_text(json.dumps(data))
    report = assemble(load_cohort(path), bootstrap_draws=100, seed=42)
    assert report.dynamics_auroc_ci_low <= report.dynamics_auroc_ci_high
    assert report.bootstrap_valid_auroc <= 100
    assert report.dynamics_concordance == pytest.approx(np.mean(label == calls))
    assert report == assemble(load_cohort(path), bootstrap_draws=100, seed=42)
    data["survival_patient_id"] = [str(donors[0])] * donors.size
    path.write_text(json.dumps(data))
    with pytest.raises(CohortRecordError, match="each simulated donor once"):
        load_cohort(path)
    del data["survival_patient_id"]
    del data["patient_id"]
    path.write_text(json.dumps(data))
    with pytest.raises(CohortRecordError, match="patient_id"):
        load_cohort(path)
    data["patient_id"] = ["p1"]
    path.write_text(json.dumps(data))
    with pytest.raises(CohortRecordError, match="one key per pair"):
        load_cohort(path)


def test_paired_delta_uses_common_donor_resamples() -> None:
    ids = np.array(["a", "a", "a", "b", "c", "c", "d"])
    y = np.array([1, 0, 1, 0, 0, 1, 1])
    a, b = np.random.default_rng(4).uniform(size=(2, len(y)))
    samples = cluster_bootstrap_indices(ids, 100, 7)
    deltas = np.array([auroc(a[i], y[i]) - auroc(b[i], y[i]) for i in samples if np.unique(y[i]).size == 2])
    delta = auroc(a, y) - auroc(b, y)
    intervals, counts, p = paired_cluster_analysis(y, a, b, a > .5, b > .5, ids, 100, 7)
    np.testing.assert_allclose(intervals[6], np.quantile(deltas, [.025, .975]))
    assert counts[6] == len(deltas)
    assert p == pytest.approx((1 + np.sum(np.abs(deltas - delta) >= abs(delta))) / (len(deltas) + 1))
