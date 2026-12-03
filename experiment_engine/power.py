"""Power analysis: sample size, MDE, and power curves."""

import numpy as np
from scipy import stats


def sample_size(p1: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """
    Compute required sample size per variant for detecting a difference.

    p1: baseline conversion rate
    mde: minimum detectable effect (absolute uplift)
    alpha: significance level
    power: desired statistical power
    """
    p2 = p1 + mde
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    pooled = (p1 + p2) / 2
    n = 2 * pooled * (1 - pooled) * (z_alpha + z_beta) ** 2 / mde**2
    return int(np.ceil(n))


def compute_mde(p1: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """
    Compute minimum detectable effect given sample size.

    Returns MDE as absolute uplift.
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    # Approximate formula
    mde = (z_alpha + z_beta) * np.sqrt(2 * p1 * (1 - p1) / n)
    return mde


def power_at_n(p1: float, mde: float, n: int, alpha: float = 0.05) -> float:
    """
    Compute achieved power given sample size and effect.

    p1: baseline rate
    mde: expected difference to detect
    n: sample size per variant
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(2 * p1 * (1 - p1) / n)
    z = mde / se - z_alpha
    return stats.norm.cdf(z)


def power_curve(p1: float, mde: float, n_range: tuple = (100, 100000),
                num_points: int = 100) -> tuple:
    """
    Generate power curve data.

    Returns (sample_sizes, powers) arrays.
    """
    n_values = np.linspace(n_range[0], n_range[1], num_points)
    powers = [power_at_n(p1, mde, int(n)) for n in n_values]
    return n_values, np.array(powers)


# Convenience functions for common baseline rates
def sample_size_for_retention(baseline: float, mde: float) -> int:
    """Sample size for retention uplift (binomial outcome)."""
    return sample_size(baseline, mde)


def sample_size_ttest(effect: float, std: float, alpha: float = 0.05,
                      power: float = 0.8) -> int:
    """
    Sample size per variant for t-test (continuous outcome).

    effect: expected difference in means
    std: pooled standard deviation
    """
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)

    n = 2 * (std / effect) ** 2 * (z_alpha + z_beta) ** 2
    return int(np.ceil(n))