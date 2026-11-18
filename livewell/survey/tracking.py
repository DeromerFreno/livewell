from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]


def tracking_error(measured: Array, setpoints: Array, min_setpoint: float = 1e-8) -> float:
    """Mean absolute percentage error across five channels and control steps.

    Both arrays are (steps, 5), in matching units. A constant five-channel
    setpoint may be broadcast explicitly by the caller. Near-zero references
    are rejected rather than silently regularized.
    """
    measured = np.asarray(measured, dtype=np.float64)
    setpoints = np.asarray(setpoints, dtype=np.float64)
    if measured.ndim != 2 or measured.shape[1] != 5 or measured.shape[0] == 0:
        raise ValueError("measured must have shape (steps, 5) with at least one step")
    if setpoints.shape != measured.shape:
        raise ValueError("setpoints must have the same shape as measured")
    if not np.isfinite(min_setpoint) or min_setpoint <= 0:
        raise ValueError("min_setpoint must be finite and positive")
    if not np.isfinite(measured).all() or not np.isfinite(setpoints).all():
        raise ValueError("measurements and setpoints must be finite")
    if np.any(setpoints < min_setpoint):
        raise ValueError("setpoints must be positive and not near zero")
    return float(100.0 * np.mean(np.abs(measured - setpoints) / setpoints))
