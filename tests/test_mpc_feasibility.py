from __future__ import annotations

import numpy as np
import pytest

from livewell.gear.schema import HorizonSpec, SafetySpec
from livewell.keeper.mpc import SteeringCore


def _model(seed: int, n: int = 5, m: int = 3, p: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gen = np.random.default_rng(seed)
    a = gen.normal(size=(n, n))
    a *= 0.85 / (np.max(np.abs(np.linalg.eigvals(a))) + 1.0e-9)
    b = gen.normal(size=(n, m)) * 0.3
    c = gen.normal(size=(p, n))
    return a, b, c


def test_actions_stay_inside_safety_set() -> None:
    safety = SafetySpec()
    horizon = HorizonSpec(control=12)
    for seed in range(25):
        a, b, c = _model(seed)
        core = SteeringCore(a, b, c, horizon, safety)
        gen = np.random.default_rng(1000 + seed)
        z0 = gen.normal(size=a.shape[0])
        target = gen.normal(size=c.shape[0])
        _, high = core.safety.input_box(1)
        prev_drug = float(gen.uniform(0.0, high[2]))
        u = core.solve(z0, target, prev_drug)
        assert core.safety.contains(u, prev_drug)
        assert u.shape == (3,)


def test_impossible_first_drug_command_is_reported() -> None:
    core = SteeringCore(*_model(2), HorizonSpec(control=2), SafetySpec())
    with pytest.raises(ValueError, match="box and ramp"):
        core.solve(np.zeros(5), np.zeros(5), prev_drug=1.0)


def test_first_move_projection_and_infeasible_predictive_guard(monkeypatch) -> None:
    from livewell.keeper import mpc

    a = np.eye(5)
    b = np.zeros((5, 3))
    b[3, 0] = 1
    core = SteeringCore(a, b, np.eye(5), HorizonSpec(control=1), SafetySpec())
    monkeypatch.setattr(mpc, "solve_box_qp_info", lambda *args: (np.zeros(3), False))
    u = core.solve(np.zeros(5), np.zeros(5))
    safety = core.safety.spec
    assert u[0] == pytest.approx(safety.teer_guard * (1 - safety.teer_margin_fraction))
    assert core.last_teer_feasible and not core.last_converged
    u = core.solve(np.array([0, 0, 0, -1, 0]), np.zeros(5))
    assert u[0] == pytest.approx(safety.shear_ceiling * (1 - safety.shear_margin_fraction))
    assert not core.last_teer_feasible


def test_independent_viability_guard_in_horizon_and_first_move(monkeypatch) -> None:
    from livewell.keeper import mpc
    from livewell.gear.schema import ViabilityMap

    control = np.zeros((5, 3))
    control[3, 0] = control[0, 1] = 1
    spec = SafetySpec(viability_map=ViabilityMap(weights=(1, 0, 0, 0), offset=0))
    core = SteeringCore(np.eye(5), control, np.eye(5), HorizonSpec(control=2), spec)
    state = np.zeros(5)
    rows, floors, _ = core._constraints(state)
    plan = np.random.default_rng(5).random((core.hc, 3))
    predicted = np.cumsum(plan @ control.T, axis=0)
    margin = predicted[:, :4] @ spec.viability_map.weights + spec.viability_map.offset - spec.viability_guard
    np.testing.assert_allclose(rows[-core.hc:] @ plan.ravel() - floors[-core.hc:], margin)
    monkeypatch.setattr(mpc, "solve_box_qp_info", lambda *args: (np.zeros(plan.size), False))
    projected = core.solve(state, np.zeros(5))
    assert projected[0] == pytest.approx(spec.teer_guard * (1 - spec.teer_margin_fraction))
    assert projected[1] == pytest.approx(spec.viability_guard)
    state[0] = -2 * spec.oxygen_ceiling
    with pytest.raises(ValueError, match="both TEER and viability"):
        core.solve(state, np.zeros(5))
