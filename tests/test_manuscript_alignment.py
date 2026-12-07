from pathlib import Path

import numpy as np
import pytest
import torch

from livewell.cycling.dataset import transition_tensors
from livewell.cycling.trainer import run_cycle
from livewell.gear.schema import ExperimentSpec, ProbeSpec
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


def test_sensor_uses_supplied_calibration_and_zone_average() -> None:
    rng = np.random.default_rng(7)
    scales = rng.uniform(2, 5, size=3)
    teer = rng.uniform(2, 5)
    retention = rng.uniform(0.5, 1)
    spec = ProbeSpec(cytokine_scales=tuple(scales), teer_baseline=teer, retention_profile=((2, retention),))
    sensor = SensorArray(spec, 5, 0.5)
    clean = rng.uniform(0.5, 1, size=5)
    physical = clean * np.array([*scales, teer, 2])
    noise = np.random.default_rng(9).normal(size=(spec.zone_count, 5)) * sensor.noise_floor()
    expected = np.maximum(physical * (1 + retention) / 2 + noise, 0).mean(axis=0)
    np.testing.assert_allclose(sensor.measure(clean, np.random.default_rng(9), drift_fraction=1), expected)
    np.testing.assert_allclose(sensor.to_state_units(sensor.measure(clean, drift_fraction=3)), clean * retention)


def test_sensor_linear_drift_and_supplied_detection_limits() -> None:
    rng = np.random.default_rng(5)
    floors = rng.uniform(0, 1, size=3)
    rate = rng.uniform(0, 0.1)
    sensor = SensorArray(ProbeSpec(lod=tuple(floors), drift_per_day=rate), 5, 0.5)
    clean = np.ones(5)
    expected = np.maximum(sensor.measure(clean) * (1 - rate), [*floors, 0, 0])
    np.testing.assert_allclose(sensor.measure(clean, drift_fraction=1), expected)
    np.testing.assert_allclose(sensor.measure(np.zeros(5))[:3], floors)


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


def test_calibration_and_main_neural_lift_apply_the_same_affine_readout() -> None:
    from livewell.lens.observables import KoopmanModel

    spec = build_experiment(Path("configs/experiment/main.yaml"))
    plant = Plant(spec.plant)
    model = KoopmanModel(spec.lift, spec.plant, plant.output_matrix)
    x = np.random.default_rng(4).random(spec.plant.n_state)
    hypoxia, secretion, barrier, stiffness = x
    expected = [secretion, 0.30 * hypoxia + 0.70 * secretion, stiffness, barrier, 1 - 0.595 * hypoxia]
    np.testing.assert_allclose(plant.observe(x), expected)
    with torch.no_grad():
        z = model.lift(torch.from_numpy(x).float())
        assert z.shape == (12,)
        assert sum(isinstance(m, torch.nn.Linear) for m in model.dictionary.net) == 2
        np.testing.assert_allclose(model.emit(z).numpy(), expected, atol=1e-7)


def test_arrival_prior_tracks_the_same_epoch_and_runs_are_paired(monkeypatch) -> None:
    from livewell.lens.affine import fit_affine_koopman
    from livewell.pumps.loop import ClosedLoop
    from livewell.survey.tracking import tracking_error

    spec = build_experiment(Path("configs/experiment/main.yaml"), ["horizon.estimation=3"])
    plant = Plant(spec.plant)
    sensor = SensorArray(spec.probe, 5, plant.dt)
    model = fit_affine_koopman(plant, spec.safety, 0.6, np.random.default_rng(3), samples=500)
    loop = ClosedLoop(spec, plant, sensor, model)
    solve = loop.estimator.estimate
    expected_prior = model.lift(plant.initial_state())

    def check_window(y, u, prior):
        nonlocal expected_prior
        np.testing.assert_allclose(prior, expected_prior)
        state, window = solve(y, u, prior)
        expected_prior = model.lift(model.select @ window[int(len(window) == 3)])
        return state, window

    monkeypatch.setattr(loop.estimator, "estimate", check_window)
    ref = np.tile(loop.target_output, (7, 1))
    ref[:, 0] *= np.linspace(1, 0.75, 7)
    run = loop.evaluate(0.6, 1, steps=7, reference=ref)
    assert run.closed_track == pytest.approx(tracking_error(run.closed_arm.measured, ref))
    open_only = ClosedLoop(spec, plant, sensor, model, frozenset({"safety_mpc"}))
    matched = open_only.evaluate(0.6, 1, steps=7, reference=ref)
    np.testing.assert_array_equal(matched.open_arm.inputs, matched.closed_arm.inputs)
    np.testing.assert_array_equal(matched.open_arm.measured, matched.closed_arm.measured)
    assert matched.closed_arm.inputs[0, 2] == pytest.approx(open_only.steering.safety.step_cap)


def test_individual_ablation_keeps_nominal_identification_and_fixed_noise() -> None:
    from livewell.cycling.ablation import evaluation_plant
    from livewell.lens.affine import fit_affine_koopman
    from livewell.pumps.loop import ClosedLoop

    nominal = build_experiment(Path("configs/experiment/main.yaml"))
    spec = build_experiment(Path("configs/experiment/ablation_no_hypoxia_chamber.yaml"),
                            ["horizon.adapt_noise=false"])
    assert spec.plant == nominal.plant
    removals = frozenset(spec.ablate)
    modified = Plant(evaluation_plant(spec.plant, removals))
    assert modified.spec.secretion_gain != nominal.plant.secretion_gain
    model = fit_affine_koopman(Plant(nominal.plant), spec.safety, 0.6, np.random.default_rng(0), samples=500)
    loop = ClosedLoop(spec, modified, SensorArray(spec.probe, 5, modified.dt), model, removals)
    loop.evaluate(0.6, seed=0, steps=4)
    np.testing.assert_array_equal(loop.estimator.rv, loop.initial_rv)
