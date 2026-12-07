from __future__ import annotations

import numpy as np
import pytest

from livewell.gear.schema import ExperimentSpec
from livewell.lens.affine import fit_affine_koopman
from livewell.probes.array import SensorArray
from livewell.pumps.loop import ClosedLoop, LoopReport
from livewell.reef.plant import Plant


def _evaluate(seed: int, resistance: float) -> LoopReport:
    spec = ExperimentSpec(device="cpu")
    plant = Plant(spec.plant)
    sensors = SensorArray(spec.probe, spec.plant.n_output, spec.plant.dt_hours)
    model = fit_affine_koopman(plant, spec.safety, resistance, np.random.default_rng(100 + seed))
    loop = ClosedLoop(spec, plant, sensors, model)
    return loop.evaluate(resistance=resistance, seed=seed, steps=plant.horizon_steps())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_tracking_is_computed_from_both_measured_trajectories(seed: int) -> None:
    report = _evaluate(seed, 0.6)
    for arm, actual in ((report.open_arm, report.open_track), (report.closed_arm, report.closed_track)):
        channel_errors = np.abs(arm.measured / report.reference - 1).mean(axis=0)
        assert actual == pytest.approx(100 * channel_errors.mean())
    assert report.reduction == pytest.approx(1 - report.closed_track / report.open_track)


def test_repeating_a_seed_reproduces_the_paired_commands() -> None:
    first = _evaluate(0, 0.6)
    repeat = _evaluate(0, 0.6)
    np.testing.assert_array_equal(first.open_arm.inputs, repeat.open_arm.inputs)
    np.testing.assert_array_equal(first.closed_arm.inputs, repeat.closed_arm.inputs)
