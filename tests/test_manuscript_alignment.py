from pathlib import Path

import numpy as np
import torch

from livewell.cycling.dataset import transition_tensors
from livewell.cycling.trainer import run_cycle
from livewell.gear.schema import ExperimentSpec
from livewell.gear.settings import build_experiment
from livewell.lens.checkpoint import CheckpointModel
from livewell.probes.array import SensorArray
from livewell.reef.plant import Plant


def test_barrier_and_stiffness_derivatives_follow_state_order() -> None:
    spec = ExperimentSpec(device="cpu")
    plant = Plant(spec.plant)
    x = np.array([0.4, 0.8, 1.0, 0.2])
    nxt = plant.step(x, np.array([0.5, 0.5, 0.0]))
    assert nxt[2] < x[2]  # barrier decays
    assert nxt[3] > x[3]  # matrix stiffens


def test_zone_average_and_seven_day_mean_sensitivity_loss() -> None:
    spec = ExperimentSpec(device="cpu")
    sensor = SensorArray(spec.probe, 5, 0.5)
    clean = np.ones(5)
    baseline = sensor.measure(clean)
    later = sensor.measure(clean, drift_fraction=7.0)
    np.testing.assert_allclose(later / baseline, 0.906)
    assert baseline[3] == 842.0
    assert baseline[4] == 2.0


def test_cycle_checkpoint_contains_ridge_fit_usable_by_loop(tmp_path: Path) -> None:
    spec = build_experiment(Path("configs/experiment/_smoke.yaml"))
    record = run_cycle(spec, tmp_path, step_budget=2)
    plant = Plant(spec.plant)
    model = CheckpointModel(spec, plant, Path(record.checkpoint))
    x, u, xn = transition_tensors(spec, spec.train.seed, spec.train.trajectories)
    with torch.no_grad():
        features = torch.cat((model.model.lift(x), u), dim=1)
        residual = features @ torch.cat((model.model.transition, model.model.control), dim=1).T
        residual -= model.model.lift(xn)
        gradient = features.T @ residual + spec.lift.ridge * torch.cat(
            (model.model.transition, model.model.control), dim=1
        ).T
    assert float(gradient.abs().max()) < 1e-3
    assert model.lift(np.ones(4)).shape == (spec.lift.n_observable,)
