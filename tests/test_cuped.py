"""Tests for CUPED variance reduction."""

import pytest
import pandas as pd
import numpy as np

from experiment_engine.cuped import (
    compute_cuped_multiplier,
    apply_cuped,
    cuped_test_stats
)


class TestCUPEDMultiplier:
    """Tests for CUPED multiplier calculation."""

    def test_zero_when_no_pre_metric(self):
        """Should return theta=0 when no pre-metric provided."""
        df = pd.DataFrame({
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': np.random.randn(100)
        })

        result = compute_cuped_multiplier(df, 'metric')

        assert result['theta'] == 0
        assert result['variance_reduction_pct'] == 0

    def test_positive_theta_with_correlation(self):
        """Should detect positive correlation with pre-metric."""
        np.random.seed(42)
        pre = np.random.randn(100)
        metric = pre + np.random.randn(100) * 0.1  # Strong correlation

        df = pd.DataFrame({
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': metric,
            'pre_metric': pre
        })

        result = compute_cuped_multiplier(df, 'metric', pre_metric='pre_metric')

        # Strong positive correlation should give positive theta
        assert result['theta'] > 0.8  # High correlation


class TestApplyCUPED:
    """Tests for CUPED transformation."""

    def test_returns_dataframe_with_cuped_column(self):
        """Should add cuped_ prefixed column."""
        df = pd.DataFrame({
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': np.random.randn(100),
            'pre_metric': np.random.randn(100)
        })

        result = apply_cuped(df, 'metric', pre_metric='pre_metric')

        assert 'cuped_metric' in result.columns

    def test_values_close_to_original_without_correlation(self):
        """Without correlation, CUPED values should be close to original."""
        np.random.seed(42)
        df = pd.DataFrame({
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'metric': np.random.randn(100),
            'pre_metric': np.random.randn(100)  # Independent
        })

        result = apply_cuped(df, 'metric', pre_metric='pre_metric')

        # Should be very similar when theta ~ 0
        correlation = np.corrcoef(result['metric'], result['cuped_metric'])[0, 1]
        assert abs(correlation - 1.0) < 0.01


class TestCUPEDTestStats:
    """Tests for CUPED-adjusted test statistics."""

    def test_returns_dict_with_keys(self):
        """Should return dict with expected keys."""
        np.random.seed(42)
        df = pd.DataFrame({
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'cuped_metric': np.concatenate([
                np.random.randn(50) - 0.5,
                np.random.randn(50) + 0.5
            ])
        })

        result = cuped_test_stats(df, 'cuped_metric')

        assert 't_stat' in result
        assert 'p_value' in result
        assert 'uplift' in result

    def test_detects_difference(self):
        """Should detect difference in CUPED-adjusted data."""
        np.random.seed(42)
        df = pd.DataFrame({
            'version': ['gate_30'] * 50 + ['gate_40'] * 50,
            'cuped_metric': np.concatenate([
                np.random.randn(50) - 1.0,
                np.random.randn(50) + 1.0
            ])
        })

        result = cuped_test_stats(df, 'cuped_metric')

        assert result['p_value'] < 0.05
        assert result['uplift'] > 0