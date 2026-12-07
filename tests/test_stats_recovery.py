from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize, stats

from livewell.survey.inference import benjamini_hochberg, holm, mcnemar
from livewell.survey.metrics import auroc, cohen_kappa, delong_test, lin_ccc
from livewell.survey.survival import cox_ph, log_rank


def test_auroc_matches_pairwise_rank_comparisons() -> None:
    gen = np.random.default_rng(0)
    labels = gen.integers(2, size=100)
    scores = gen.integers(10, size=len(labels))
    gaps = scores[labels == 1, None] - scores[labels == 0]
    assert auroc(scores, labels) == pytest.approx(np.mean((gaps > 0) + 0.5 * (gaps == 0)))


def test_delong_matches_paired_influence_variance() -> None:
    gen = np.random.default_rng(1)
    labels = gen.integers(2, size=100)
    strong = labels + gen.normal(size=len(labels))
    weak = gen.normal(size=len(labels))
    auc_a, auc_b, p = delong_test(strong, weak, labels)
    comparisons = [(s[labels == 1, None] > s[labels == 0]).astype(float) for s in (strong, weak)]
    diff = comparisons[0] - comparisons[1]
    pos, neg = diff.shape
    variance = diff.mean(axis=1).var(ddof=1) / pos + diff.mean(axis=0).var(ddof=1) / neg
    assert auc_a == pytest.approx(comparisons[0].mean())
    assert auc_b == pytest.approx(comparisons[1].mean())
    assert p == pytest.approx(2 * stats.norm.sf(abs(diff.mean()) / np.sqrt(variance)))


def test_cox_and_log_rank_match_independent_risk_set_calculations() -> None:
    gen = np.random.default_rng(4)
    group = gen.integers(2, size=80)
    time = gen.exponential(scale=np.exp(-group))
    event = gen.integers(2, size=len(time))
    failures = np.flatnonzero(event)
    risk_sets = [group[time >= time[i]] for i in failures]

    def neg_log_likelihood(beta):
        return sum(np.log(np.exp(beta * risk).sum()) for risk in risk_sets) - beta * group[failures].sum()

    beta = optimize.minimize_scalar(neg_log_likelihood).x
    fit = cox_ph(time, event, group)
    assert fit.coef[0] == pytest.approx(beta, abs=1e-6)
    probabilities = np.array([np.mean(risk) for risk in risk_sets])
    chi_ref = (group[failures].sum() - probabilities.sum())**2 / np.sum(probabilities * (1 - probabilities))
    chi, p = log_rank(time, event, group)
    assert chi == pytest.approx(chi_ref)
    assert p == pytest.approx(stats.chi2.sf(chi_ref, 1))


def test_mcnemar_and_ccc_and_kappa() -> None:
    gen = np.random.default_rng(3)
    b, c = gen.integers(1, 30, size=2)
    p, odds = mcnemar(b, c)
    assert p == pytest.approx(stats.binomtest(int(b), int(b + c)).pvalue)
    assert odds == pytest.approx(b / c)
    x = np.linspace(0.0, 1.0, 200)
    assert lin_ccc(x, x) == pytest.approx(1)
    a = gen.integers(2, size=30)
    assert cohen_kappa(a, a) == pytest.approx(1)


def test_multiplicity_corrections_are_monotone() -> None:
    raw = np.random.default_rng(8).uniform(size=10)
    assert np.all(holm(raw) >= raw)
    assert np.all(benjamini_hochberg(raw) >= raw - 1.0e-12)
    assert np.all(np.diff(np.sort(holm(raw))) >= -1.0e-12)


def test_cox_breslow_ties_and_nonestimable_survival() -> None:
    # One failure per group at the tied event time.
    time = np.array([1., 1., 1., 2., 3.])
    event = np.array([1, 1, 0, 0, 0])
    group = np.array([0, 1, 1, 0, 1])
    for i in (np.arange(5), np.array([2, 0, 1, 4, 3])):
        expected = np.sum(group == 0) / np.sum(group == 1)
        assert np.isclose(cox_ph(time[i], event[i], group[i]).hazard_ratio()[0], expected)
    assert np.isnan(cox_ph(time, np.zeros(5), group).hazard_ratio()[0])
