from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from livewell.gear.schema import ExperimentSpec
from livewell.keeper.mpc import SteeringCore
from livewell.probes.array import SensorArray
from livewell.reef.plant import Plant
from livewell.sounding.mhe import MovingHorizonEstimator
from livewell.survey.tracking import tracking_error

Array = npt.NDArray[np.float64]


class LiftedModel(Protocol):
    @property
    def transition(self) -> Array: ...

    @property
    def control(self) -> Array: ...

    @property
    def readout(self) -> Array: ...

    @property
    def select(self) -> Array: ...

    def lift(self, x: Array) -> Array: ...


@dataclass(frozen=True)
class ArmTrace:
    measured: Array
    model_outputs: Array
    inputs: Array
    inputs_feasible: bool
    cap_steps: int
    unreachable_teer_steps: int


@dataclass(frozen=True)
class LoopReport:
    closed_track: float
    open_track: float
    feasible: bool
    open_arm: ArmTrace
    closed_arm: ArmTrace
    reference: Array

    @property
    def reduction(self) -> float:
        if self.open_track <= 0.0:
            return 0.0
        return (self.open_track - self.closed_track) / self.open_track


class ClosedLoop:
    def __init__(
        self,
        spec: ExperimentSpec,
        plant: Plant,
        sensors: SensorArray,
        model: LiftedModel,
        ablations: frozenset[str] = frozenset(),
    ) -> None:
        self.spec = spec
        self.plant = plant
        self.sensors = sensors
        self.model = model
        self.ablations = ablations
        self.channels = np.ones(plant.spec.n_output, dtype=bool)
        if "multimodal_fusion" in ablations:
            self.channels[[2, 3]] = False
        self._readout_pinv = np.linalg.pinv(model.readout[self.channels])
        self.steering = SteeringCore(
            model.transition, model.control, model.readout, spec.horizon, spec.safety,
            plant.dt, plant.output_offset,
        )
        self.estimator = MovingHorizonEstimator(
            model.transition, model.control, model.readout, model.select, spec.horizon,
            sensors.to_state_units(sensors.noise_floor()) / np.sqrt(spec.probe.zone_count),
            plant.output_offset, self.channels,
        )
        self.initial_rv = self.estimator.rv.copy()
        # The original five-channel trajectory is unavailable. Keep the demo's
        # constant four targets and use the documented normalized oxygen setpoint.
        self.target_output = plant.observe(np.array([0.3, 0.35, 0.85, 0.15]))
        self.target_output[4] = plant.observe(np.ones(plant.spec.n_state))[4]

    def _run_arm(self, resistance: float, gen: np.random.Generator, reference: Array,
                 feedback: bool) -> ArmTrace:
        steps = len(reference)
        x = self.plant.initial_state()
        initial = self.sensors.to_state_units(self.sensors.measure(self.plant.observe(x), gen))
        measurements = np.empty((steps + 1, self.plant.spec.n_output))
        measurements[0] = initial
        inputs = np.empty((steps, self.plant.spec.n_input))
        model_outputs = np.empty_like(reference)
        cap_steps = 0
        unreachable_teer_steps = 0
        inputs_feasible = True
        prev_drug = 0.0
        he = self.spec.horizon.estimation
        self.estimator.rv = self.initial_rv.copy()
        prior = self.model.lift(x)
        for k in range(steps):
            if feedback and "safety_mpc" not in self.ablations:
                start = max(0, k + 1 - he)
                if "koopman_mhe" in self.ablations:
                    centered = (measurements[k] - self.plant.output_offset)[self.channels]
                    x_hat = self.model.select @ (self._readout_pinv @ centered)
                else:
                    x_hat, window = self.estimator.estimate(
                        measurements[start:k + 1], inputs[start:k], prior,
                    )
                    # Both growing and sliding windows use the smoothed estimate
                    # for the next window's *start*, lifted via the fixed dictionary.
                    next_index = int(len(window) == he)
                    prior = self.model.lift(self.model.select @ window[next_index])
                end = np.minimum(k + np.arange(self.spec.horizon.control), steps - 1)
                u = self.steering.solve(self.model.lift(x_hat), reference[end], prev_drug)
                cap_steps += int(not self.steering.last_converged)
                unreachable_teer_steps += int(not self.steering.last_teer_feasible)
            else:
                u = self.steering.safety.enforce(np.array([0.5, 0.55, 0.2]), prev_drug)
            inputs_feasible &= self.steering.safety.contains(u, prev_drug)
            prev_drug = float(u[2])
            inputs[k] = u
            x = self.plant.step(x, u, resistance) + self.plant.dt * gen.normal(
                0.0, self.plant.spec.process_noise, self.plant.spec.n_state
            )
            x = np.clip(x, 0.0, 1.5)
            model_outputs[k] = self.plant.observe(x)
            elapsed_days = (k + 1) * self.plant.dt / 24.0
            measurements[k + 1] = self.sensors.to_state_units(
                self.sensors.measure(model_outputs[k], gen, elapsed_days)
            )
        return ArmTrace(measurements[1:], model_outputs, inputs, inputs_feasible, cap_steps, unreachable_teer_steps)

    def _reference(self, steps: int, reference: Array | None = None) -> Array:
        if steps < 1:
            raise ValueError("the run must contain at least one control step")
        if reference is None:
            return np.broadcast_to(self.target_output, (steps, self.plant.spec.n_output))
        ref = np.asarray(reference, dtype=float)
        if ref.shape != (steps, self.plant.spec.n_output) or not np.isfinite(ref).all() or np.any(ref < 1e-8):
            raise ValueError("reference must contain one row of five positive finite setpoints per step")
        return ref

    def run_open(self, resistance: float, gen: np.random.Generator, steps: int) -> Array:
        return self._run_arm(resistance, gen, self._reference(steps), False).measured

    def run_closed(self, resistance: float, gen: np.random.Generator, steps: int) -> tuple[Array, bool]:
        arm = self._run_arm(resistance, gen, self._reference(steps), True)
        return arm.measured, arm.inputs_feasible

    def evaluate(self, resistance: float, seed: int, steps: int | None = None,
                 reference: Array | None = None) -> LoopReport:
        horizon = self.plant.horizon_steps() if steps is None else steps
        ref = self._reference(horizon, reference)
        open_arm = self._run_arm(resistance, np.random.default_rng(seed), ref, False)
        closed_arm = self._run_arm(resistance, np.random.default_rng(seed), ref, True)
        return LoopReport(
            closed_track=tracking_error(closed_arm.measured, ref),
            open_track=tracking_error(open_arm.measured, ref),
            feasible=closed_arm.inputs_feasible,
            open_arm=open_arm, closed_arm=closed_arm, reference=ref,
        )
