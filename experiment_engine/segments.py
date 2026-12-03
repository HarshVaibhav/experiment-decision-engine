"""Segment-level analysis for A/B tests."""

import pandas as pd
import numpy as np
from scipy import stats


def analyze_segment(df: pd.DataFrame, segment_col: str,
                    segment_val: str, metric: str,
                    control: str = 'gate_30', treatment: str = 'gate_40',
                    alpha: float = 0.05) -> dict:
    """
    Analyze a single segment.

    Returns test results for this segment.
    """
    seg_df = df[df[segment_col] == segment_val]

    group_a = seg_df[seg_df['version'] == control][metric]
    group_b = seg_df[seg_df['version'] == treatment][metric]

    if len(group_a) < 10 or len(group_b) < 10:
        return {
            'segment': segment_val,
            'status': 'INSUFFICIENT_DATA',
            'n_control': len(group_a),
            'n_treatment': len(group_b)
        }

    # Proportion test if binary, t-test otherwise
    if seg_df[metric].nunique() <= 2:
        successes_a = int(group_a.sum())
        successes_b = int(group_b.sum())
        result = proportion_segment_test(successes_a, len(group_a),
                                         successes_b, len(group_b), alpha)
    else:
        result = continuous_segment_test(group_a.values, group_b.values, alpha)

    result['segment'] = segment_val
    return result


def proportion_segment_test(s_a: int, n_a: int, s_b: int, n_b: int,
                            alpha: float = 0.05) -> dict:
    """Proportion test for segment analysis."""
    p_a = s_a / n_a
    p_b = s_b / n_b
    p_pool = (s_a + s_b) / (n_a + n_b)

    se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
    z = (p_b - p_a) / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    uplift = p_b - p_a

    if p_value < alpha:
        verdict = "SHIP" if uplift > 0 else "DON'T SHIP"
    else:
        verdict = "KEEP RUNNING"

    return {
        'status': 'ANALYZED',
        'uplift': uplift,
        'relative_uplift': (uplift / p_a) if p_a > 0 else 0,
        'p_value': p_value,
        'verdict': verdict,
        'n_control': n_a,
        'n_treatment': n_b
    }


def continuous_segment_test(a: np.ndarray, b: np.ndarray,
                              alpha: float = 0.05) -> dict:
    """T-test for continuous segment metrics."""
    t_stat, p_value = stats.ttest_ind(a, b)
    t_crit = stats.t.ppf(1 - alpha/2, min(len(a), len(b)) - 1)

    se = np.sqrt(np.var(a, ddof=1)/len(a) + np.var(b, ddof=1)/len(b))
    uplift = np.mean(b) - np.mean(a)
    ci_low = uplift - t_crit * se
    ci_high = uplift + t_crit * se

    if p_value < alpha:
        verdict = "SHIP" if uplift > 0 else "DON'T SHIP"
    else:
        verdict = "KEEP RUNNING"

    return {
        'status': 'ANALYZED',
        'uplift': uplift,
        'p_value': p_value,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'verdict': verdict
    }


def segment_analysis(df: pd.DataFrame, segment_cols: list,
                     metric: str, alpha: float = 0.05) -> pd.DataFrame:
    """
    Run full segment analysis across specified columns.

    Returns DataFrame with results per segment.
    """
    results = []

    for seg_col in segment_cols:
        for seg_val in df[seg_col].unique():
            result = analyze_segment(df, seg_col, seg_val, metric,
                                     alpha=alpha)
            results.append(result)

    return pd.DataFrame(results)


def segment_summary(segment_df: pd.DataFrame) -> dict:
    """
    Compute summary statistics for segment results.

    Identifies heterogeneous treatment effects.
    """
    analyzed = segment_df[segment_df['status'] == 'ANALYZED']

    if len(analyzed) == 0:
        return {'n_analyzed': 0}

    uplifts = analyzed['uplift'].values
    p_values = analyzed['p_value'].values if 'p_value' in analyzed.columns else np.zeros(len(analyzed))

    # Heterogeneity check: coefficient of variation of segment uplifts.
    # If the spread of uplifts is large relative to their mean, effects
    # differ meaningfully across segments.
    if len(uplifts) >= 3:
        mean_uplift = np.mean(uplifts)
        cv = np.std(uplifts) / max(abs(mean_uplift), 1e-9)
        is_heterogeneous = cv > 0.5
    else:
        is_heterogeneous = False

    significant_count = int(np.sum(np.array(p_values) < 0.05))

    return {
        'n_analyzed': len(analyzed),
        'n_significant': significant_count,
        'uplift_mean': float(np.mean(uplifts)),
        'uplift_std': float(np.std(uplifts)),
        'is_heterogeneous': bool(is_heterogeneous)
    }