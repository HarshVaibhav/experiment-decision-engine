"""Tests for power analysis functions."""

import pytest
import numpy as np

from experiment_engine.power import (
    sample_size,
    compute_mde,
    power_at_n,
    power_curve,
    sample_size_ttest
)


class TestSampleSize:
    """Tests for sample size calculation."""

    def test_sample_size_increases_with_effect(self):
        """Smaller effect requires larger sample."""
        n_large = sample_size(0.10, 0.01)  # 1% MDE
        n_small = sample_size(0.10, 0.05)  # 5% MDE

        assert n_large > n_small

    def test_sample_size_increases_with_baseline_variance(self):
        """Higher baseline requires larger sample (worst at 50%)."""
        n_50 = sample_size(0.50, 0.05)
        n_10 = sample_size(0.10, 0.05)

        assert n_50 > n_10

    def test_reasonable_sample_size_returns(self):
        """Should return reasonable number for typical case."""
        n = sample_size(0.10, 0.03, alpha=0.05, power=0.8)

        assert 1000 < n < 20000  # Reasonable range

    def test_power_parameter_affects_sample_size(self):
        """Higher power requires larger sample."""
        n_80 = sample_size(0.10, 0.03, power=0.8)
        n_90 = sample_size(0.10, 0.03, power=0.9)

        assert n_90 > n_80


class TestComputeMDE:
    """Tests for MDE computation."""

    def test_mde_decreases_with_sample_size(self):
        """Larger sample enables detecting smaller effects."""
        mde_small = compute_mde(0.10, 10000)
        mde_large = compute_mde(0.10, 1000)

        assert mde_small < mde_large

    def test_mde_is_absolute(self):
        """MDE should be returned as absolute difference."""
        mde = compute_mde(0.10, 10000)

        # MDE should be a small absolute number
        assert 0 < mde < 0.10


class TestPowerAtN:
    """Tests for power calculation at fixed N."""

    def test_power_increases_with_sample(self):
        """Power should increase with sample size."""
        power_small = power_at_n(0.10, 0.03, 1000)
        power_large = power_at_n(0.10, 0.03, 10000)

        assert power_large > power_small

    def test_power_near_0_with_very_small_samples(self):
        """Very small samples should have low power."""
        power = power_at_n(0.50, 0.10, 50, alpha=0.05)

        assert power < 0.3

    def test_power_near_1_with_very_large_samples(self):
        """Very large samples should have high power."""
        power = power_at_n(0.10, 0.03, 50000, alpha=0.05)

        assert power > 0.9


class TestPowerCurve:
    """Tests for power curve generation."""

    def test_returns_correct_types(self):
        """Should return numpy arrays."""
        n_vals, powers = power_curve(0.10, 0.03, n_range=(1000, 10000), num_points=50)

        assert isinstance(n_vals, np.ndarray)
        assert isinstance(powers, np.ndarray)

    def test_monotonic_power_curve(self):
        """Power should increase with sample size."""
        n_vals, powers = power_curve(0.10, 0.03, n_range=(500, 5000), num_points=10)

        # Check monotonic (approximately)
        for i in range(len(powers) - 1):
            assert powers[i+1] >= powers[i] - 0.01  # Allow small numerical error

    def test_correct_number_of_points(self):
        """Should return correct number of points."""
        _, powers = power_curve(0.10, 0.03, num_points=100)

        assert len(powers) == 100


class TestTTestSampleSize:
    """Tests for t-test sample size calculation."""

    def test_positive_sample_size(self):
        """Should return positive sample size."""
        n = sample_size_ttest(effect=0.5, std=1.0)

        assert n > 0

    def test_effect_size_inversely_proportional(self):
        """Larger effect should require smaller sample."""
        n_small = sample_size_ttest(effect=1.0, std=1.0)
        n_large = sample_size_ttest(effect=0.5, std=1.0)

        assert n_large > n_small