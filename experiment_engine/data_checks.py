"""Data loading and quality checks for A/B tests."""
import pandas as pd
from scipy import stats


def load_and_validate(csv_path, required_columns=None, group_col="version",
                      variants=None, binary_columns=(), non_negative_columns=(),
                      unique_id_col=None):
    """Load CSV and validate the requested experiment schema."""
    df = pd.read_csv(csv_path)
    required = list(required_columns or [])
    if group_col:
        required.append(group_col)
    if unique_id_col:
        required.append(unique_id_col)
    required += list(binary_columns or []) + list(non_negative_columns or [])
    missing = sorted(set(c for c in required if c and c not in df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df.empty:
        raise ValueError("The uploaded dataset is empty")
    if unique_id_col and df[unique_id_col].duplicated().any():
        raise ValueError(f"Duplicate {unique_id_col} values found")
    if group_col and df[group_col].isna().any():
        raise ValueError(f"{group_col} contains missing values")
    if variants is not None:
        unexpected = set(df[group_col].dropna().unique()) - set(variants)
        if unexpected:
            raise ValueError(f"Unexpected values in {group_col}: {sorted(map(str, unexpected))}")
    for col in binary_columns or []:
        if df[col].isna().any() or not df[col].isin([0, 1]).all():
            raise ValueError(f"{col} must contain only 0 or 1 and no missing values")
    for col in non_negative_columns or []:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.isna().any() or (values < 0).any():
            raise ValueError(f"{col} must contain non-negative numeric values")
    return df


def srm_check(df, group_col="version", variant_a="gate_30", variant_b="gate_40",
              expected_ratio=(0.5, 0.5), alpha=0.01):
    """Chi-square SRM check against a configurable expected allocation."""
    if group_col not in df.columns:
        raise ValueError(f"Missing group column: {group_col}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if len(expected_ratio) != 2 or any(x <= 0 for x in expected_ratio):
        raise ValueError("expected_ratio must contain two positive values")
    ratio_sum = sum(expected_ratio)
    p_a, p_b = (x / ratio_sum for x in expected_ratio)
    counts = df[group_col].value_counts()
    n_a, n_b = int(counts.get(variant_a, 0)), int(counts.get(variant_b, 0))
    unexpected = set(counts.index) - {variant_a, variant_b}
    total = n_a + n_b
    if total == 0:
        raise ValueError("No rows found for the configured experiment variants")
    expected = [total * p_a, total * p_b]
    chi2, p_value = stats.chisquare([n_a, n_b], expected)
    if unexpected:
        p_value = 0.0
    return {"chi2": float(chi2), "p_value": float(p_value), "alpha": alpha,
            "verdict": "PASS" if p_value >= alpha else "FAIL",
            "counts": {variant_a: n_a, variant_b: n_b},
            "expected_counts": {variant_a: expected[0], variant_b: expected[1]},
            "unexpected_groups": sorted(map(str, unexpected))}
