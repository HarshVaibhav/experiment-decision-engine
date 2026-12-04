"""CUPED variance reduction using pre-experiment covariates."""
import numpy as np
import pandas as pd


def compute_cuped_multiplier(df, metric, control="gate_30", treatment="gate_40", pre_metric=None):
    """Estimate theta and empirical variance reduction using paired observations."""
    if metric not in df.columns:
        raise KeyError(f"Metric column not found: {metric}")
    if not pre_metric or pre_metric not in df.columns:
        variance = float(df[metric].var(ddof=1))
        return {"theta": 0.0, "variance_reduction_pct": 0.0, "var_before": variance,
                "var_after": variance, "pre_metric_needed": False}
    paired = df[[metric, pre_metric]].dropna()
    if len(paired) < 2:
        raise ValueError("CUPED needs at least two complete metric/pre-metric rows")
    x, y = paired[pre_metric].to_numpy(float), paired[metric].to_numpy(float)
    var_x = float(np.var(x, ddof=1))
    theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x) if var_x > 0 else 0.0
    adjusted = y - theta * (x - np.mean(x))
    var_before, var_after = float(np.var(y, ddof=1)), float(np.var(adjusted, ddof=1))
    reduction = (1 - var_after / var_before) * 100 if var_before > 0 else 0.0
    return {"theta": theta, "variance_reduction_pct": float(reduction),
            "var_before": var_before, "var_after": var_after, "pre_metric_needed": True}


def apply_cuped(df, metric, control="gate_30", treatment="gate_40", pre_metric=None):
    """Return a copy with a CUPED-adjusted metric."""
    result = df.copy()
    info = compute_cuped_multiplier(result, metric, control, treatment, pre_metric)
    if not pre_metric or pre_metric not in result.columns:
        result[f"cuped_{metric}"] = result[metric]
    else:
        result[f"cuped_{metric}"] = result[metric] - info["theta"] * (result[pre_metric] - result[pre_metric].mean())
    return result


def cuped_test_stats(df, metric, control="gate_30", treatment="gate_40"):
    """Compare CUPED-adjusted means with Welch's t-test."""
    from experiment_engine.frequentist import continuous_test
    column = f"cuped_{metric}" if f"cuped_{metric}" in df.columns else metric
    if column not in df.columns:
        raise KeyError(f"Metric column not found: {column}")
    if "version" not in df.columns:
        raise KeyError("Expected group column 'version' not found")
    a, b = df.loc[df.version == control, column], df.loc[df.version == treatment, column]
    result = continuous_test(a.to_numpy(), b.to_numpy())
    result.update({"n_control": len(a), "n_treatment": len(b)})
    return result
