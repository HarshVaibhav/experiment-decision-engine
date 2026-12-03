"""CUPED (Control Variable) variance reduction for A/B tests."""

import numpy as np
import pandas as pd
from scipy import stats


def compute_cuped_multiplier(df: pd.DataFrame, metric: str,
                             control: str = 'gate_30', treatment: str = 'gate_40',
                             pre_metric: str = None) -> dict:
    """
    Compute CUPED adjustment multiplier.

    Uses pre-period metric to reduce variance in post-period test metric.

    Formula: Y_cuped = Y - theta * (X_pre - X_pre_mean)
    where theta = Cov(Y, X_pre) / Var(X_pre)
    """
    if pre_metric and pre_metric in df.columns:
        # Compute theta using combined data
        cov = np.cov(df[metric], df[pre_metric])[0, 1]
        var_pre = np.var(df[pre_metric])

        if var_pre > 0:
            theta = cov / var_pre
        else:
            theta = 0
    else:
        theta = 0

    # Theoretical variance reduction
    var_a = np.var(df[metric])
    var_b = np.var(df[metric])

    reduction = (1 - abs(theta)) * 100 if theta != 0 else 0

    return {
        'theta': theta,
        'variance_reduction_pct': reduction,
        'var_before': (var_a + var_b) / 2,
        'pre_metric_needed': pre_metric is not None and pre_metric in df.columns
    }


def apply_cuped(df: pd.DataFrame, metric: str,
                control: str = 'gate_30', treatment: str = 'gate_40',
                pre_metric: str = None) -> pd.DataFrame:
    """
    Apply CUPED transformation to metric column.

    Returns DataFrame with cuped_{metric} column added.
    """
    theta = compute_cuped_multiplier(df, metric, control, treatment, pre_metric)['theta']

    if theta == 0:
        df[f'cuped_{metric}'] = df[metric]
        return df

    pre_values = df[pre_metric] if pre_metric else 0
    pre_mean = pre_values.mean() if pre_metric else 0

    df[f'cuped_{metric}'] = df[metric] - theta * (pre_values - pre_mean)
    return df


def cuped_test_stats(df: pd.DataFrame, metric: str,
                     control: str = 'gate_30', treatment: str = 'gate_40') -> dict:
    """
    Compute test statistics on a (CUPED-)adjusted metric.

    ``metric`` may be the raw metric name (a ``cuped_``-prefixed column is
    used when present) or the adjusted column name itself.

    Returns t-test results comparing control vs treatment.
    """
    cuped_metric = f'cuped_{metric}' if f'cuped_{metric}' in df.columns else metric
    if cuped_metric not in df.columns:
        raise KeyError(f"Neither 'cuped_{metric}' nor '{metric}' found in DataFrame")

    group_a = df[df['version'] == control][cuped_metric]
    group_b = df[df['version'] == treatment][cuped_metric]

    t_stat, p_value = stats.ttest_ind(group_a, group_b)
    uplift = group_b.mean() - group_a.mean()

    return {
        't_stat': t_stat,
        'p_value': p_value,
        'uplift': uplift,
        'n_control': len(group_a),
        'n_treatment': len(group_b)
    }