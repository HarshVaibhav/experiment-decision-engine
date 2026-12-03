"""Tests for data_checks module."""

import pytest
import pandas as pd
import numpy as np
import tempfile
import os

from experiment_engine.data_checks import load_and_validate, srm_check


class TestLoadAndValidate:
    """Tests for CSV loading and validation."""

    def test_valid_csv_loads(self, tmp_path):
        """Valid CSV should load successfully."""
        df = pd.DataFrame({
            'userid': range(100),
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'sum_gamerounds': np.random.randint(0, 100, 100),
            'retention_1': np.random.randint(0, 2, 100),
            'retention_7': np.random.randint(0, 2, 100)
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        result = load_and_validate(str(csv_path))
        assert len(result) == 100
        assert 'userid' in result.columns

    def test_missing_column_raises(self, tmp_path):
        """Missing required column should raise ValueError."""
        df = pd.DataFrame({
            'userid': range(100),
            'version': ['gate_30'] * 100
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError, match="Missing columns"):
            load_and_validate(str(csv_path))

    def test_duplicate_userids_raises(self, tmp_path):
        """Duplicate userids should raise ValueError."""
        df = pd.DataFrame({
            'userid': [1, 1, 2, 3] + [0] * 96,
            'version': ['gate_30'] * 100,
            'sum_gamerounds': [0] * 100,
            'retention_1': [0] * 100,
            'retention_7': [0] * 100
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError, match="Duplicate userids"):
            load_and_validate(str(csv_path))

    def test_invalid_version_raises(self, tmp_path):
        """Invalid version values should raise ValueError."""
        df = pd.DataFrame({
            'userid': range(100),
            'version': ['invalid_group'] * 100,
            'sum_gamerounds': [0] * 100,
            'retention_1': [0] * 100,
            'retention_7': [0] * 100
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError, match="version must be"):
            load_and_validate(str(csv_path))

    def test_control_treatment_version_loads(self, tmp_path):
        """control/treatment versions should be accepted as valid."""
        df = pd.DataFrame({
            'userid': range(100),
            'version': ['control'] * 50 + ['treatment'] * 50,
            'sum_gamerounds': [0] * 100,
            'retention_1': [0] * 100,
            'retention_7': [0] * 100
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        result = load_and_validate(str(csv_path))
        assert len(result) == 100

    def test_invalid_retention_raises(self, tmp_path):
        """Non-binary retention values should raise ValueError."""
        df = pd.DataFrame({
            'userid': range(100),
            'version': ['gate_30'] * 100,
            'sum_gamerounds': [0] * 100,
            'retention_1': [0, 2] + [0] * 98,
            'retention_7': [0] * 100
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError, match="retention_1 must be 0 or 1"):
            load_and_validate(str(csv_path))

    def test_negative_gamerounds_raises(self, tmp_path):
        """Negative game rounds should raise ValueError."""
        df = pd.DataFrame({
            'userid': range(100),
            'version': ['gate_30'] * 100,
            'sum_gamerounds': [-1] * 100,
            'retention_1': [0] * 100,
            'retention_7': [0] * 100
        })
        csv_path = tmp_path / "test.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError, match="cannot be negative"):
            load_and_validate(str(csv_path))


class TestSRMCheck:
    """Tests for Sample Ratio Mismatch check."""

    def test_balanced_split_passes(self):
        """Balanced 50/50 split should pass SRM."""
        df = pd.DataFrame({
            'userid': range(1000),
            'version': ['gate_30'] * 500 + ['gate_40'] * 500
        })
        result = srm_check(df)
        assert result['verdict'] == 'PASS'
        assert result['p_value'] > 0.01

    def test_severe_imbalance_fails(self):
        """Severe imbalance should fail SRM."""
        df = pd.DataFrame({
            'userid': range(1000),
            'version': ['gate_30'] * 800 + ['gate_40'] * 200
        })
        result = srm_check(df)
        assert result['verdict'] == 'FAIL'
        assert result['p_value'] < 0.01

    def test_counts_correct(self):
        """Counts should be accurate."""
        df = pd.DataFrame({
            'userid': range(100),
            'version': ['gate_30'] * 70 + ['gate_40'] * 30
        })
        result = srm_check(df)
        assert result['counts']['gate_30'] == 70
        assert result['counts']['gate_40'] == 30

    def test_balanced_split_passes_control_treatment(self):
        """Balanced control/treatment split should pass SRM."""
        df = pd.DataFrame({
            'userid': range(1000),
            'version': ['control'] * 500 + ['treatment'] * 500
        })
        result = srm_check(df)
        assert result['verdict'] == 'PASS'
        assert result['p_value'] > 0.01
        assert 'control' in result['counts']
        assert 'treatment' in result['counts']