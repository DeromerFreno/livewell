from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.linalg import cho_factor, cho_solve

Array = npt.NDArray[np.float64]


def solve_box_qp_info(
    p_mat: Array,
    q_vec: Array,
    a_mat: Array,
    lower: Array,
    upper: Array,
    rho: float = 1.0,
    sigma: float = 1.0e-6,
    alpha: float = 1.6,
    iters: int = 400,
    tol: float = 1.0e-7,
) -> tuple[Array, bool]:
    dim = p_mat.shape[0]
    proximal = p_mat + sigma * np.eye(dim)
    constraint_gram = a_mat.T @ a_mat
    factor = cho_factor(proximal + rho * constraint_gram, lower=True, check_finite=False)
    x = np.zeros(dim, dtype=np.float64)
    z = np.zeros(a_mat.shape[0], dtype=np.float64)
    y = np.zeros(a_mat.shape[0], dtype=np.float64)
    for iteration in range(iters):
        rhs = sigma * x - q_vec + a_mat.T @ (rho * z - y)
        x_new = cho_solve(factor, rhs, check_finite=False)
        ax = a_mat @ x_new
        relaxed = alpha * ax + (1.0 - alpha) * z
        z_new = np.clip(relaxed + y / rho, lower, upper)
        y = y + rho * (relaxed - z_new)
        primal = float(np.max(np.abs(ax - z_new)))
        dual = float(np.max(np.abs(p_mat @ x_new + q_vec + a_mat.T @ y)))
        x = x_new
        z = z_new
        if primal < tol and dual < tol:
            return x, True
        if (iteration + 1) % 25 == 0:
            # Residual balancing uses the unscaled dual y, which stays fixed
            # across penalty updates. The objective and tolerance are unchanged.
            new_rho = rho
            if primal > 10 * dual:
                new_rho = min(2 * rho, 1e5)
            elif dual > 10 * primal:
                new_rho = max(rho / 2, 1e-5)
            if new_rho != rho:
                rho = new_rho
                factor = cho_factor(proximal + rho * constraint_gram, lower=True, check_finite=False)
    return x, False


def solve_box_qp(p_mat: Array, q_vec: Array, a_mat: Array, lower: Array, upper: Array,
                 rho: float = 1.0, sigma: float = 1.0e-6, alpha: float = 1.6,
                 iters: int = 400, tol: float = 1.0e-7) -> Array:
    return solve_box_qp_info(p_mat, q_vec, a_mat, lower, upper, rho, sigma, alpha, iters, tol)[0]


def project_box(a_mat: Array, x: Array, lower: Array, upper: Array) -> Array:
    return np.clip(a_mat @ x, lower, upper)
