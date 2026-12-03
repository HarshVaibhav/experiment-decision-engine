"""Pytest configuration and fixtures."""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture
def sample_csv_file(tmp_path):
    """Create a sample valid CSV file for testing."""
    df = pd.DataFrame({
        'userid': range(1000),
        'version': ['gate_30'] * 500 + ['gate_40'] * 500,
        'sum_gamerounds': np.random.randint(0, 100, 1000),
        'retention_1': np.random.binomial(1, 0.10, 1000),
        'retention_7': np.random.binomial(1, 0.15, 1000)
    })

    csv_path = tmp_path / "sample_data.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


@pytest.fixture
def imbalanced_csv_file(tmp_path):
    """Create a CSV file with imbalanced traffic (SRM fail)."""
    df = pd.DataFrame({
        'userid': range(1000),
        'version': ['gate_30'] * 800 + ['gate_40'] * 200,
        'sum_gamerounds': np.random.randint(0, 100, 1000),
        'retention_1': np.random.binomial(1, 0.10, 1000),
        'retention_7': np.random.binomial(1, 0.15, 1000)
    })

    csv_path = tmp_path / "imbalanced_data.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)
