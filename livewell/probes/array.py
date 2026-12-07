from __future__ import annotations

import numpy as np
import numpy.typing as npt

from livewell.gear.schema import ProbeSpec

Array = npt.NDArray[np.float64]


class SensorArray:
    def __init__(self, spec: ProbeSpec, n_output: int, dt_hours: float) -> None:
        self.spec = spec
        self.n_output = n_output
        self.dt = dt_hours
        self._scale = self._channel_scale()
        self._floor = self._channel_floor()
        self._days, self._retention = np.asarray(((0.0, 1.0), *spec.retention_profile)).T

    def _channel_scale(self) -> Array:
        return np.array([*self.spec.cytokine_scales, spec_teer(self.spec), 2.0], dtype=np.float64)

    def _channel_floor(self) -> Array:
        lod = np.array(self.spec.lod, dtype=np.float64)
        return np.concatenate([lod, np.array([0.0, 0.0], dtype=np.float64)])

    def noise_floor(self) -> Array:
        base = np.full(self.n_output, self.spec.measurement_noise, dtype=np.float64)
        return base * self._scale

    def measure(
        self,
        clean: Array,
        gen: np.random.Generator | None = None,
        drift_fraction: float = 0.0,
    ) -> Array:
        physical = clean * self._scale
        # Identical nominal response in each zone, with independent sensor noise.
        # No spatial transport or per-channel drift rates are specified here.
        if not np.isfinite(drift_fraction) or drift_fraction < 0:
            raise ValueError("elapsed days must be nonnegative")
        if self.spec.retention_profile:
            retention = float(np.interp(drift_fraction, self._days, self._retention))
        else:
            retention = max(0.0, 1.0 - drift_fraction * self.spec.drift_per_day)
        noise = (
            gen.normal(0.0, 1.0, (self.spec.zone_count, self.n_output)) * self.noise_floor()
            if gen is not None
            else np.zeros((self.spec.zone_count, self.n_output), dtype=np.float64)
        )
        measured = physical * retention + noise
        return np.asarray(np.maximum(measured, self._floor).mean(axis=0), dtype=np.float64)

    def to_state_units(self, measured: Array) -> Array:
        return measured / self._scale


def spec_teer(spec: ProbeSpec) -> float:
    return spec.teer_baseline
