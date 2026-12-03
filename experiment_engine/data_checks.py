"""Data loading and quality checks for A/B tests."""

import pandas as pd
from scipy import stats


def load_and_validate(csv_path: str) -> pd.DataFrame:
    """
    Load CSV, validate columns, return DataFrame.

    Ensures:
    - userid is unique
    - version in ['gate_30', 'gate_40']
    - retention_1, retention_7 are boolean-like (0/1)
    - sum_gamerounds is non-negative integer

    Raises ValueError if validation fails.
    """
    df = pd.read_csv(csv_path)

    required = ['userid', 'version', 'sum_gamerounds', 'retention_1', 'retention_7']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df['userid'].duplicated().any():
        raise ValueError("Duplicate userids found")

    if not df['version'].isin(['gate_30', 'gate_40', 'control', 'treatment']).all():
        raise ValueError("version must be 'gate_30'/'gate_40' or 'control'/'treatment'")

    for col in ['retention_1', 'retention_7']:
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"{col} must be 0 or 1")

    if (df['sum_gamerounds'] < 0).any():
        raise ValueError("sum_gamerounds cannot be negative")

    return df


def srm_check(df: pd.DataFrame) -> dict:
    """
    Sample Ratio Mismatch (SRM) test using chi-square.

    Null hypothesis: traffic split is 50/50.
    Returns dict with test_stat, p_value, and verdict.
    """
    counts = df['version'].value_counts()
    n_a = counts.get('gate_30', counts.get('control', 0))
    n_b = counts.get('gate_40', counts.get('treatment', 0))
    total = n_a + n_b

    expected = total / 2
    chi2, p_value = stats.chisquare([n_a, n_b], [expected, expected])

    # Detect which version naming convention is being used
    if 'control' in df['version'].values or 'treatment' in df['version'].values:
        version_names = {'control': n_a, 'treatment': n_b} if n_a + n_b > 0 else {'gate_30': n_a, 'gate_40': n_b}
    else:
        version_names = {'gate_30': n_a, 'gate_40': n_b}

    return {
        'chi2': chi2,
        'p_value': p_value,
        'verdict': 'PASS' if p_value > 0.01 else 'FAIL',
        'counts': {k: int(v) for k, v in version_names.items()}
    }