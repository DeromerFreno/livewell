from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

from livewell.survey.inference import bootstrap_ci

Array = npt.NDArray[np.float64]


@dataclass(frozen=True)
class LeadTimeSummary:
    mean: float
    ci_low: float
    ci_high: float
    t_stat: float
    p_value: float


def summarize_lead_time(values: Array, level: float = 0.95, draws: int = 2000, seed: int = 0) -> LeadTimeSummary:
    mean = float(np.mean(values))
    low, high = bootstrap_ci(np.mean, values, draws, seed, level)
    result = stats.ttest_1samp(values, 0.0)
    return LeadTimeSummary(
        mean=mean,
        ci_low=low,
        ci_high=high,
        t_stat=float(result.statistic),
        p_value=float(result.pvalue),
    )
