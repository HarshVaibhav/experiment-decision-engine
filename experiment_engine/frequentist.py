"""Frequentist statistical tests for A/B tests."""

import numpy as np
from scipy import stats


def proportion_test(successes_a: int, n_a: int,
                    successes_b: int, n_b: int,
                    alpha: float = 0.05) -> dict:
    """
    Two-proportion z-test (two-sided).

    Returns test statistic, p-value, CI for difference, and verdict.
    """
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    p_pooled = (successes_a + successes_b) / (n_a + n_b)

    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/n_a + 1/n_b))
    z = (p_b - p_a) / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    # CI for difference
    se_diff = np.sqrt(p_a * (1-p_a) / n_a + p_b * (1-p_b) / n_b)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    uplift = p_b - p_a
    ci_low = uplift - z_crit * se_diff
    ci_high = uplift + z_crit * se_diff

    verdict = "SHIP" if p_value < alpha and uplift > 0 else \
              "DON'T SHIP" if p_value < alpha and uplift < 0 else \
              "KEEP RUNNING"

    return {
        'z_stat': z,
        'p_value': p_value,
        'uplift': uplift,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'verdict': verdict
    }


def continuous_test(values_a: np.ndarray, values_b: np.ndarray,
                    alpha: float = 0.05) -> dict:
    """
    Two-sample t-test for continuous metrics.

    Returns test statistic, p-value, CI, and verdict.
    """
    t_stat, p_value = stats.ttest_ind(values_a, values_b)

    n_a, n_b = len(values_a), len(values_b)
    mean_a, mean_b = np.mean(values_a), np.mean(values_b)
    var_a, var_b = np.var(values_a, ddof=1), np.var(values_b, ddof=1)

    # Welch's SE
    se = np.sqrt(var_a/n_a + var_b/n_b)
    t_crit = stats.t.ppf(1 - alpha/2, min(n_a, n_b) - 1)

    uplift = mean_b - mean_a
    ci_low = uplift - t_crit * se
    ci_high = uplift + t_crit * se

    verdict = "SHIP" if p_value < alpha and uplift > 0 else \
              "DON'T SHIP" if p_value < alpha and uplift < 0 else \
              "KEEP RUNNING"

    return {
        't_stat': t_stat,
        'p_value': p_value,
        'uplift': uplift,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'verdict': verdict
    }


def relative_lift(baseline: float, treatment: float) -> float:
    """Compute relative lift (uplift / baseline)."""
    if baseline == 0:
        return float('inf') if treatment != 0 else 0.0
    return (treatment - baseline) / baseline


def confidence_interval_proportion(successes: int, n: int,
                                   alpha: float = 0.05) -> tuple:
    """
    Wilson score interval for a proportion.

    Returns (lower, upper) bounds.
    """
    p = successes / n
    z = stats.norm.ppf(1 - alpha/2)

    denominator = 1 + z**2 / n
    center = (p + z**2/(2*n)) / denominator
    margin = z * np.sqrt((p*(1-p) + z**2/(4*n))/n) / denominator

    return max(0, center - margin), min(1, center + margin)