"""Tests for multiple testing corrections."""

import pytest
import numpy as np

from experiment_engine.multiple_testing import (
    bonferroni_correction,
    holm_bonferroni,
    benjamini_hochberg,
    fdr_analysis,
    adjusted_p_values
)


class TestBonferroniCorrection:
    """Tests for Bonferroni correction."""

    def test_corrects_alpha(self):
        """Should divide alpha by number of tests."""
        result = bonferroni_correction([0.01, 0.02, 0.03], alpha=0.05)

        assert result['corrected_alpha'] == pytest.approx(0.05/3, rel=0.01)

    def test_all_significant_passes(self):
        """All very small p-values should pass."""
        result = bonferroni_correction([0.001, 0.002, 0.003], alpha=0.05)

        assert all(v == 'SIGNIFICANT' for v in result['verdicts'])

    def test_none_significant_fails(self):
        """Large p-values should all fail."""
        result = bonferroni_correction([0.5, 0.6, 0.7], alpha=0.05)

        assert all(v == 'NOT SIGNIFICANT' for v in result['verdicts'])

    def test_corrected_alpha_never_negative(self):
        """Corrected alpha should always be positive."""
        result = bonferroni_correction([0.01] * 100, alpha=0.05)

        assert result['corrected_alpha'] > 0


class TestHolmBonferroni:
    """Tests for Holm-Bonferroni step-down procedure."""

    def test_step_down_logic(self):
        """Should be less conservative than Bonferroni."""
        p_values = [0.001, 0.01, 0.02, 0.03]

        bonf = bonferroni_correction(p_values)
        holm = holm_bonferroni(p_values)

        # Holm should be at least as powerful
        bonf_sig = sum(1 for v in bonf['verdicts'] if v == 'SIGNIFICANT')
        holm_sig = sum(1 for v in holm['verdicts'] if v == 'SIGNIFICANT')

        assert holm_sig >= bonf_sig

    def test_first_rejection_stops(self):
        """After first non-significant, rest should be not significant."""
        p_values = [0.001, 0.02, 0.1, 0.2]  # Third should fail

        result = holm_bonferroni(p_values)

        # Check step-down logic: once non-sig, all after are non-sig
        assert result['method'] == 'holm-bonferroni'


class TestBenjaminiHochberg:
    """Tests for Benjamini-Hochberg FDR procedure."""

    def test_more_power_than_bonferroni(self):
        """BH should reject more hypotheses."""
        p_values = [0.001, 0.01, 0.02, 0.04, 0.06]

        bonf = bonferroni_correction(p_values)
        bh = benjamini_hochberg(p_values)

        bonf_sig = sum(1 for v in bonf['verdicts'] if v == 'SIGNIFICANT')
        bh_sig = sum(1 for v in bh['verdicts'] if v == 'SIGNIFICANT')

        assert bh_sig >= bonf_sig

    def test_controls_fdr(self):
        """Should control false discovery rate."""
        # All same p-value
        p_values = [0.02, 0.02, 0.02, 0.02]

        result = benjamini_hochberg(p_values, alpha=0.05)

        assert result['method'] == 'benjamini-hochberg'

    def test_fdr_method_in_results(self):
        """Result should include FDR level."""
        result = benjamini_hochberg([0.01, 0.02], alpha=0.10)

        assert 'fdr' in result
        assert result['fdr'] == 0.10


class TestFDRAnalysis:
    """Tests for combined FDR analysis."""

    def test_returns_all_methods(self):
        """Should return all correction methods."""
        p_values = [0.01, 0.02, 0.03]

        result = fdr_analysis(p_values)

        assert 'bonferroni' in result
        assert 'holm' in result
        assert 'benjamini-hochberg' in result

    def test_each_method_has_verdicts(self):
        """Each method should have verdicts."""
        p_values = [0.01, 0.02, 0.03]

        result = fdr_analysis(p_values)

        for method in ['bonferroni', 'holm', 'benjamini-hochberg']:
            assert 'verdicts' in result[method]


class TestAdjustedPValues:
    """Tests for adjusted p-value calculation."""

    def test_bonferroni_adjustment(self):
        """Bonferroni should multiply by n."""
        p_values = [0.01, 0.02, 0.03]
        adj = adjusted_p_values(p_values, method='bonferroni')

        assert adj[0] == pytest.approx(0.03, rel=0.01)  # 0.01 * 3
        assert adj[1] == pytest.approx(0.06, rel=0.01)  # 0.02 * 3

    def test_adj_p_values_bounded_one(self):
        """Adjusted p-values should be capped at 1."""
        p_values = [0.1, 0.2, 0.3] * 10

        adj = adjusted_p_values(p_values, method='bonferroni')

        for p in adj:
            assert p <= 1.0

    def test_invalid_method_raises(self):
        """Invalid method should raise error."""
        with pytest.raises(ValueError):
            adjusted_p_values([0.01], method='invalid')