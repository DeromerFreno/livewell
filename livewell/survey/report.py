from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from livewell.hatchery.cohort import Cohort
from livewell.survey.inference import cluster_bootstrap_indices, mcnemar
from livewell.survey.leadtime import summarize_lead_time
from livewell.survey.metrics import auroc, balanced_accuracy, cohen_kappa, delong_test
from livewell.survey.survival import cox_ph, log_rank


@dataclass(frozen=True)
class ClinicalReport:
    dynamics_auroc: float
    endpoint_auroc: float
    delong_p: float
    delong_delta: float
    dynamics_kappa: float
    endpoint_kappa: float
    dynamics_balacc: float
    endpoint_balacc: float
    hazard_ratio: float
    hr_ci_low: float
    hr_ci_high: float
    logrank_p: float
    mcnemar_b: int
    mcnemar_c: int
    mcnemar_p: float
    mcnemar_or: float
    lead_time_mean: float
    lead_time_ci_low: float
    lead_time_ci_high: float
    dynamics_auroc_ci_low: float
    dynamics_auroc_ci_high: float
    endpoint_auroc_ci_low: float
    endpoint_auroc_ci_high: float
    dynamics_kappa_ci_low: float
    dynamics_kappa_ci_high: float
    endpoint_kappa_ci_low: float
    endpoint_kappa_ci_high: float
    dynamics_concordance: float
    endpoint_concordance: float
    dynamics_concordance_ci_low: float
    dynamics_concordance_ci_high: float
    endpoint_concordance_ci_low: float
    endpoint_concordance_ci_high: float
    bootstrap_draws: int
    bootstrap_valid_auroc: int
    bootstrap_valid_dynamics_kappa: int
    bootstrap_valid_endpoint_kappa: int
    paired_auroc_delta: float
    paired_auroc_delta_ci_low: float
    paired_auroc_delta_ci_high: float
    paired_auroc_delta_p: float

    def as_dict(self) -> dict[str, float | int | None]:
        return {k: v if np.isfinite(v) else None for k, v in asdict(self).items()}


def assemble(cohort: Cohort, bootstrap_draws: int = 2000, seed: int = 0) -> ClinicalReport:
    label = cohort.label
    if np.unique(label).size != 2:
        raise ValueError("cohort analysis requires both response classes")
    dyn_auc, end_auc, delong_p = delong_test(cohort.dynamics_score, cohort.endpoint_score, label)
    dyn_kappa = cohen_kappa(cohort.dynamics_call, label)
    end_kappa = cohen_kappa(cohort.endpoint_call, label)
    dyn_bal = balanced_accuracy(label, cohort.dynamics_call)
    end_bal = balanced_accuracy(label, cohort.endpoint_call)
    fit = cox_ph(cohort.survival_time, cohort.survival_event, cohort.survival_group.astype(float))
    hr = float(fit.hazard_ratio()[0])
    lo, hi = fit.ci(0)
    _, lr_p = log_rank(cohort.survival_time, cohort.survival_event, cohort.survival_group)
    discord = cohort.dynamics_call != cohort.endpoint_call
    b = int(np.sum(discord & (cohort.dynamics_call == label)))
    c = int(np.sum(discord & (cohort.endpoint_call == label)))
    mc_p, mc_or = mcnemar(b, c)
    lead = summarize_lead_time(cohort.lead_times, draws=bootstrap_draws, seed=seed)
    intervals, counts, delta_p = paired_cluster_analysis(
        label, cohort.dynamics_score, cohort.endpoint_score, cohort.dynamics_call,
        cohort.endpoint_call, cohort.patient_id, bootstrap_draws, seed,
    )
    return ClinicalReport(
        dynamics_auroc=dyn_auc,
        endpoint_auroc=end_auc,
        delong_p=delong_p,
        delong_delta=dyn_auc - end_auc,
        dynamics_kappa=dyn_kappa,
        endpoint_kappa=end_kappa,
        dynamics_balacc=dyn_bal,
        endpoint_balacc=end_bal,
        hazard_ratio=hr,
        hr_ci_low=lo,
        hr_ci_high=hi,
        logrank_p=lr_p,
        mcnemar_b=b,
        mcnemar_c=c,
        mcnemar_p=mc_p,
        mcnemar_or=mc_or,
        lead_time_mean=lead.mean,
        lead_time_ci_low=lead.ci_low,
        lead_time_ci_high=lead.ci_high,
        dynamics_auroc_ci_low=float(intervals[0][0]),
        dynamics_auroc_ci_high=float(intervals[0][1]),
        endpoint_auroc_ci_low=float(intervals[1][0]),
        endpoint_auroc_ci_high=float(intervals[1][1]),
        dynamics_kappa_ci_low=float(intervals[2][0]),
        dynamics_kappa_ci_high=float(intervals[2][1]),
        endpoint_kappa_ci_low=float(intervals[3][0]),
        endpoint_kappa_ci_high=float(intervals[3][1]),
        dynamics_concordance=float(np.mean(cohort.dynamics_call == label)),
        endpoint_concordance=float(np.mean(cohort.endpoint_call == label)),
        dynamics_concordance_ci_low=float(intervals[4][0]),
        dynamics_concordance_ci_high=float(intervals[4][1]),
        endpoint_concordance_ci_low=float(intervals[5][0]),
        endpoint_concordance_ci_high=float(intervals[5][1]),
        bootstrap_draws=bootstrap_draws,
        bootstrap_valid_auroc=counts[0],
        bootstrap_valid_dynamics_kappa=counts[2],
        bootstrap_valid_endpoint_kappa=counts[3],
        paired_auroc_delta=dyn_auc - end_auc,
        paired_auroc_delta_ci_low=float(intervals[6][0]),
        paired_auroc_delta_ci_high=float(intervals[6][1]),
        paired_auroc_delta_p=delta_p,
    )


def pair_cluster_intervals(
    label: np.ndarray, dynamics_score: np.ndarray, endpoint_score: np.ndarray,
    dynamics_call: np.ndarray, endpoint_call: np.ndarray, patient_id: np.ndarray,
    draws: int = 2000, seed: int = 0,
) -> tuple[list[np.ndarray], list[int]]:
    """Donor-cluster percentile intervals for pair-level discrimination and agreement."""
    intervals, counts, _ = paired_cluster_analysis(
        label, dynamics_score, endpoint_score, dynamics_call, endpoint_call, patient_id, draws, seed,
    )
    return intervals[:6], counts[:6]


def paired_cluster_analysis(
    label: np.ndarray, dynamics_score: np.ndarray, endpoint_score: np.ndarray,
    dynamics_call: np.ndarray, endpoint_call: np.ndarray, patient_id: np.ndarray,
    draws: int = 2000, seed: int = 0,
) -> tuple[list[np.ndarray], list[int], float]:
    """Paired percentile intervals and a two-sided, null-centred AUROC-difference test."""
    if np.unique(label).size != 2 or not np.all(np.isin(label, [0, 1])):
        raise ValueError("cohort analysis requires both binary response classes")
    if any(len(x) != len(label) for x in
           (dynamics_score, endpoint_score, dynamics_call, endpoint_call, patient_id)):
        raise ValueError("pair-level columns must have the same length")
    values: list[list[float]] = [[] for _ in range(7)]
    for idx in cluster_bootstrap_indices(patient_id, draws, seed):
        y = label[idx]
        dc, ec = dynamics_call[idx], endpoint_call[idx]
        if np.unique(y).size == 2:
            values[0].append(auroc(dynamics_score[idx], y))
            values[1].append(auroc(endpoint_score[idx], y))
            values[6].append(values[0][-1] - values[1][-1])
        # Kappa is undefined when both observed and predicted labels are constant and equal.
        for dest, call in ((2, dc), (3, ec)):
            if not (np.unique(y).size == 1 and np.all(call == y[0])):
                values[dest].append(cohen_kappa(call, y))
        values[4].append(float(np.mean(dc == y)))
        values[5].append(float(np.mean(ec == y)))
    if any(not v for v in values):
        raise ValueError("no valid patient bootstrap replicates for at least one statistic")
    intervals = [np.quantile(v, [0.025, 0.975]) for v in values]
    observed = auroc(dynamics_score, label) - auroc(endpoint_score, label)
    differences = np.asarray(values[6])
    extreme = np.count_nonzero(np.abs(differences - observed) >= abs(observed))
    return intervals, [len(v) for v in values], float((1 + extreme) / (1 + len(differences)))
