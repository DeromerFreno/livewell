from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import Bounds, LinearConstraint, minimize

from livewell.gear.schema import HorizonSpec, SafetySpec
from livewell.keeper.qp import solve_box_qp_info
from livewell.pumps.safety import SafetySet

Array = npt.NDArray[np.float64]


class SteeringCore:
    def __init__(
        self,
        transition: Array,
        control: Array,
        readout: Array,
        horizon: HorizonSpec,
        safety: SafetySpec,
        dt_hours: float = 0.5,
        output_offset: Array | None = None,
    ) -> None:
        self.a = transition.astype(np.float64)
        self.b = control.astype(np.float64)
        self.c = readout.astype(np.float64)
        self.hc = horizon.control
        self.safety = SafetySet(safety, dt_hours)
        self.offset = np.zeros(readout.shape[0]) if output_offset is None else output_offset
        self.last_converged = False
        self.n_obs = self.a.shape[0]
        self.n_input = self.b.shape[1]
        self.n_output = self.c.shape[0]
        self._track_w = safety.track_weight
        self._effort_w = safety.effort_weight
        self._guard = safety.teer_guard * (1 - safety.teer_margin_fraction)
        self._teer_row = 3
        self._phi, self._gamma = self._condense(self.c)
        self._viability_prediction = None
        if safety.viability_map is not None:
            weights = np.zeros((1, self.n_obs))
            # Both lift dictionaries keep the four physical states first.
            weights[0, :4] = safety.viability_map.weights
            self._viability_prediction = self._condense(weights)

    def _condense(self, readout: Array) -> tuple[Array, Array]:
        channels = readout.shape[0]
        rows = self.hc * channels
        phi = np.zeros((rows, self.n_obs), dtype=np.float64)
        gamma = np.zeros((rows, self.hc * self.n_input), dtype=np.float64)
        powers = [np.eye(self.n_obs)]
        for _ in range(self.hc):
            powers.append(powers[-1] @ self.a)
        for k in range(1, self.hc + 1):
            r0 = (k - 1) * channels
            phi[r0 : r0 + channels] = readout @ powers[k]
            for j in range(k):
                block = readout @ powers[k - 1 - j] @ self.b
                c0 = j * self.n_input
                gamma[r0 : r0 + channels, c0 : c0 + self.n_input] = block
        return phi, gamma

    def _cost(self, z0: Array, target: Array) -> tuple[Array, Array]:
        ref = np.tile(target, self.hc) if target.ndim == 1 else target.reshape(-1)
        q_diag = np.full(self.hc * self.n_output, self._track_w)
        r_diag = np.full(self.hc * self.n_input, self._effort_w)
        offset = self._phi @ z0 + np.tile(self.offset, self.hc) - ref
        p_mat = 2.0 * (self._gamma.T * q_diag) @ self._gamma + 2.0 * np.diag(r_diag)
        q_vec = 2.0 * (self._gamma.T * q_diag) @ offset
        return p_mat, q_vec

    def _constraints(self, z0: Array, prev_drug: float = 0.0) -> tuple[Array, Array, Array]:
        dim = self.hc * self.n_input
        box = np.eye(dim)
        low, high = self.safety.input_box(self.hc)
        low[2] = max(low[2], prev_drug - self.safety.step_cap)
        high[2] = min(high[2], prev_drug + self.safety.step_cap)
        if not np.isfinite(prev_drug) or low[2] > high[2]:
            raise ValueError("previous drug command is incompatible with the box and ramp limits")
        slew, slew_lo, slew_hi = self.safety.drug_slew(self.hc)
        teer_rows = self._gamma[self._teer_row :: self.n_output]
        teer_offset = (self._phi @ z0)[self._teer_row :: self.n_output] + self.offset[self._teer_row]
        guard_lo = self._guard - teer_offset
        guard_hi = np.full(teer_rows.shape[0], np.inf)
        a_mat = np.vstack([box, slew, teer_rows])
        lower = np.concatenate([low, slew_lo, guard_lo])
        upper = np.concatenate([high, slew_hi, guard_hi])
        mapping = self.safety.spec.viability_map
        if self._viability_prediction is not None and mapping is not None:
            phi, gamma = self._viability_prediction
            a_mat = np.vstack([a_mat, gamma])
            lower = np.concatenate([lower, self.safety.spec.viability_guard - mapping.offset - phi @ z0])
            upper = np.concatenate([upper, np.full(self.hc, np.inf)])
        return a_mat, lower, upper

    def solve(self, z0: Array, target: Array, prev_drug: float = 0.0) -> Array:
        p_mat, q_vec = self._cost(z0, target)
        a_mat, lower, upper = self._constraints(z0, prev_drug)
        plan, self.last_converged = solve_box_qp_info(p_mat, q_vec, a_mat, lower, upper)
        first = plan[: self.n_input]
        lo, hi = lower[:self.n_input], upper[:self.n_input]
        command = np.clip(first, lo, hi)
        if self._viability_prediction is not None:
            # The last two horizon blocks correspond to TEER and viability.
            first_steps = [-2 * self.hc, -self.hc]
            guards = a_mat[first_steps, :self.n_input]
            floors = lower[first_steps]
            if np.any(guards @ command < floors):
                projection = minimize(
                    lambda u: 0.5 * np.sum((u - first) ** 2), command,
                    jac=lambda u: u - first, method="SLSQP", bounds=Bounds(lo, hi),
                    constraints=[LinearConstraint(guards, floors, np.inf)], options={"ftol": 1e-12},
                )
                command = np.clip(projection.x, lo, hi)
                if (not projection.success or not np.isfinite(command).all()
                        or np.any(guards @ command < floors - 1e-8)):
                    raise ValueError("could not project a command satisfying both TEER and viability guards")
            self.last_teer_feasible = True
            return command
        # First TEER row depends only on the first move. Project the last
        # iterate onto its half-space intersected with the input box and slew.
        row = self._gamma[self._teer_row, :self.n_input]
        required = lower[-self.hc]
        if row @ command >= required:
            self.last_teer_feasible = True
            return command
        best = np.where(row > 0, hi, np.where(row < 0, lo, command))
        self.last_teer_feasible = bool(row @ best >= required)
        if not self.last_teer_feasible:
            return best
        active = row != 0
        upper_step = float(np.max((best[active] - first[active]) / row[active]))
        lower_step = 0.0
        for _ in range(55):
            mid = (lower_step + upper_step) / 2
            if row @ np.clip(first + mid * row, lo, hi) < required:
                lower_step = mid
            else:
                upper_step = mid
        return np.clip(first + upper_step * row, lo, hi)
