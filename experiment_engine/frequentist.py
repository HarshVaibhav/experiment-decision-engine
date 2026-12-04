"""Frequentist statistical tests for A/B experiments."""
import numpy as np
from scipy import stats


def _validate_alpha(alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")


def proportion_test(successes_a, n_a, successes_b, n_b, alpha=0.05):
    """Two-sided pooled two-proportion z-test and unpooled Wald CI for B - A."""
    _validate_alpha(alpha)
    if n_a <= 0 or n_b <= 0:
        raise ValueError("Both sample sizes must be positive")
    if not (0 <= successes_a <= n_a and 0 <= successes_b <= n_b):
        raise ValueError("Success counts must be between zero and their sample sizes")
    p_a, p_b = successes_a / n_a, successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    se_test = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    uplift = p_b - p_a
    if se_test == 0:
        z_stat, p_value = 0.0, 1.0
    else:
        z_stat = uplift / se_test
        p_value = float(2 * stats.norm.sf(abs(z_stat)))
    se_ci = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    critical = stats.norm.ppf(1 - alpha / 2)
    verdict = "SHIP" if p_value < alpha and uplift > 0 else "DON'T SHIP" if p_value < alpha and uplift < 0 else "KEEP RUNNING"
    return {"z_stat": float(z_stat), "p_value": float(p_value), "uplift": float(uplift),
            "ci_low": float(uplift - critical * se_ci), "ci_high": float(uplift + critical * se_ci),
            "verdict": verdict, "rate_a": p_a, "rate_b": p_b, "n_a": n_a, "n_b": n_b, "alpha": alpha}


def continuous_test(values_a, values_b, alpha=0.05):
    """Welch two-sample t-test and matching Welch-Satterthwaite confidence interval."""
    _validate_alpha(alpha)
    a, b = np.asarray(values_a, dtype=float), np.asarray(values_b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        raise ValueError("Each group needs at least two finite observations")
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    var_a, var_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se2 = var_a / len(a) + var_b / len(b)
    uplift = mean_b - mean_a
    if se2 == 0:
        t_stat, p_value, df = 0.0, (1.0 if uplift == 0 else 0.0), float("inf")
        critical = stats.norm.ppf(1 - alpha / 2)
    else:
        se = np.sqrt(se2)
        denom = (var_a / len(a)) ** 2 / (len(a) - 1) + (var_b / len(b)) ** 2 / (len(b) - 1)
        df = se2 ** 2 / denom if denom else float("inf")
        t_stat = uplift / se
        p_value = float(2 * stats.t.sf(abs(t_stat), df))
        critical = stats.t.ppf(1 - alpha / 2, df)
    se = np.sqrt(se2)
    verdict = "SHIP" if p_value < alpha and uplift > 0 else "DON'T SHIP" if p_value < alpha and uplift < 0 else "KEEP RUNNING"
    return {"t_stat": float(t_stat), "p_value": float(p_value), "uplift": float(uplift),
            "ci_low": float(uplift - critical * se), "ci_high": float(uplift + critical * se),
            "verdict": verdict, "mean_a": mean_a, "mean_b": mean_b, "n_a": len(a), "n_b": len(b),
            "degrees_freedom": float(df), "alpha": alpha}


def relative_lift(baseline, treatment):
    """Compute relative uplift over baseline."""
    if baseline == 0:
        return float("inf") if treatment != 0 else 0.0
    return (treatment - baseline) / baseline


def confidence_interval_proportion(successes, n, alpha=0.05):
    """Wilson score confidence interval for one proportion."""
    _validate_alpha(alpha)
    if n <= 0 or not 0 <= successes <= n:
        raise ValueError("Require n > 0 and 0 <= successes <= n")
    p = successes / n
    z = stats.norm.ppf(1 - alpha / 2)
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denominator
    margin = z * np.sqrt((p*(1-p) + z**2/(4*n))/n) / denominator
    return max(0.0, float(center - margin)), min(1.0, float(center + margin))
