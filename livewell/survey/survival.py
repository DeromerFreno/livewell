from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

Array = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int_]


@dataclass(frozen=True)
class CoxFit:
    coef: Array
    se: Array

    def hazard_ratio(self) -> Array:
        return np.exp(self.coef)

    def ci(self, index: int = 0, level: float = 0.95) -> tuple[float, float]:
        z = float(stats.norm.ppf(0.5 + level / 2.0))
        lo = self.coef[index] - z * self.se[index]
        hi = self.coef[index] + z * self.se[index]
        return float(np.exp(lo)), float(np.exp(hi))


def cox_ph(time: Array, event: IntArray, covariates: Array, iters: int = 50, tol: float = 1.0e-8) -> CoxFit:
    if covariates.ndim == 1:
        covariates = covariates[:, None]
    p = covariates.shape[1]
    order = np.argsort(-time)
    e = event[order] == 1
    x = covariates[order]
    # Breslow ties include everyone observed at the event time in its risk set.
    risk_end = np.searchsorted(-time[order], -time[order][e], side="right") - 1
    undefined = CoxFit(np.full(p, np.nan), np.full(p, np.nan))
    if not e.any():
        return undefined
    beta = np.zeros(p, dtype=np.float64)
    outer_x = x[:, :, None] * x[:, None, :]
    for _ in range(iters):
        eta = x @ beta
        weights = np.exp(eta - np.max(eta))
        risk = np.cumsum(weights)[risk_end]
        if np.any(risk == 0):
            return undefined
        mean = np.cumsum(weights[:, None] * x, axis=0)[risk_end] / risk[:, None]
        second = np.cumsum(weights[:, None, None] * outer_x, axis=0)[risk_end] / risk[:, None, None]
        info = np.sum(second - mean[:, :, None] * mean[:, None, :], axis=0)
        # All-censored, constant-group and separated data have no finite estimable HR.
        if np.min(np.linalg.eigvalsh(info)) <= 1e-12:
            return undefined
        score = (x[e] - mean).sum(axis=0)
        step = np.linalg.solve(info, score)
        if np.max(np.abs(step)) < tol:
            return CoxFit(coef=beta, se=np.sqrt(np.diag(np.linalg.inv(info))))
        beta += step
    return undefined


def log_rank(time: Array, event: IntArray, group: IntArray) -> tuple[float, float]:
    times = np.unique(time[event == 1])
    obs = 0.0
    exp = 0.0
    var = 0.0
    for tau in times:
        at_risk = time >= tau
        n_total = float(np.sum(at_risk))
        n_one = float(np.sum(at_risk & (group == 1)))
        d_total = float(np.sum((time == tau) & (event == 1)))
        d_one = float(np.sum((time == tau) & (event == 1) & (group == 1)))
        if n_total <= 1:
            continue
        obs += d_one
        exp += d_total * n_one / n_total
        var += d_total * (n_one / n_total) * (1.0 - n_one / n_total) * (n_total - d_total) / (n_total - 1.0)
    if var <= 0.0:
        return float("nan"), float("nan")
    chi = (obs - exp) ** 2 / var
    return float(chi), float(stats.chi2.sf(chi, 1))
