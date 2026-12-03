"""Tests for memo generation."""

import pytest

from experiment_engine.mem import (
    generate_memo,
    format_uplift_message,
    check_guardrails
)


class TestGenerateMemo:
    """Tests for memo generation."""

    def test_memo_contains_experiment_name(self):
        """Memo should include experiment name."""
        memo = generate_memo(
            experiment_name="Test Experiment",
            n_a=1000, n_b=1000,
            successes_a=100, successes_b=150,
            p_value=0.01, verdict="SHIP"
        )

        assert "Test Experiment" in memo

    def test_memo_contains_verdict(self):
        """Memo should include verdict."""
        memo = generate_memo(
            experiment_name="Test",
            verdict="SHIP",
            p_value=0.01
        )

        assert "SHIP" in memo

    def test_memo_contains_uplift(self):
        """Memo should include uplift information."""
        memo = generate_memo(
            experiment_name="Test",
            uplift=0.05,
            uplift_pct=0.50,
            p_value=0.01
        )

        assert "5%" in memo or "0.05" in memo

    def test_memo_ship_versus_dont_ship(self):
        """SHIP verdict for positive uplift."""
        memo_ship = generate_memo(
            experiment_name="Test",
            uplift=0.05,
            p_value=0.01,
            verdict="SHIP"
        )

        assert "Ship treatment" in memo_ship

    def test_memo_dont_ship_versus_ship(self):
        """DON'T SHIP verdict for negative uplift."""
        memo = generate_memo(
            experiment_name="Test",
            uplift=-0.05,
            p_value=0.01,
            verdict="DON'T SHIP"
        )

        assert "Do not ship" in memo

    def test_memo_keep_running(self):
        """KEEP RUNNING verdict for inconclusive results."""
        memo = generate_memo(
            experiment_name="Test",
            uplift=0.01,
            p_value=0.50,
            verdict="KEEP RUNNING"
        )

        assert "Continue running" in memo

    def test_memo_includes_p_value(self):
        """Memo should include p-value."""
        memo = generate_memo(
            experiment_name="Test",
            p_value=0.023,
            verdict="SHIP"
        )

        assert "0.023" in memo

    def test_memo_includes_confidence_interval(self):
        """Memo should include confidence interval."""
        memo = generate_memo(
            experiment_name="Test",
            ci_low=-0.01,
            ci_high=0.11,
            p_value=0.05
        )

        assert "CI" in memo.upper() or "confidence" in memo.lower()

    def test_memo_includes_bayesian_info(self):
        """Memo should include Bayesian analysis."""
        memo = generate_memo(
            experiment_name="Test",
            bayes_prob=0.95,
            bayes_expected_loss=0.001,
            verdict="SHIP"
        )

        assert "Bayesian" in memo or "P(B > A)" in memo


class TestFormatUpliftMessage:
    """Tests for uplift message formatting."""

    def test_positive_uplift_format(self):
        """Positive uplift should have + sign."""
        result = format_uplift_message(0.05, 0.50)

        assert "+" in result

    def test_negative_uplift_format(self):
        """Negative uplift should show negative."""
        result = format_uplift_message(-0.05, -0.50)

        assert "-" in result

    def test_includes_relative(self):
        """Should include relative lift."""
        result = format_uplift_message(0.05, 0.50)

        assert "relative" in result or "%" in result


class TestCheckGuardrails:
    """Tests for guardrail checking."""

    def test_no_violations(self):
        """Should return PASS when no violations."""
        import pandas as pd

        df = pd.DataFrame({
            'metric': [0.1, 0.2, 0.15]
        })

        result = check_guardrails(df, thresholds={'metric': {'upper': 1.0}})

        assert 'PASS' in result

    def test_detects_upper_violation(self):
        """Should detect upper bound violations."""
        import pandas as pd

        df = pd.DataFrame({
            'metric': [1.5, 1.6, 1.4]
        })

        result = check_guardrails(df, thresholds={'metric': {'upper': 1.0}})

        assert 'PASS' not in result

    def test_detects_lower_violation(self):
        """Should detect lower bound violations."""
        import pandas as pd

        df = pd.DataFrame({
            'metric': [-0.5, -0.3, -0.4]
        })

        result = check_guardrails(df, thresholds={'metric': {'lower': 0.0}})

        assert 'PASS' not in result

    def test_empty_thresholds_returns_empty(self):
        """No thresholds means no guardrails."""
        import pandas as pd

        df = pd.DataFrame({'metric': [0.1]})

        result = check_guardrails(df, thresholds=None)

        assert result == []

    def test_missing_column_in_df(self):
        """Should handle missing column gracefully."""
        import pandas as pd

        df = pd.DataFrame({'other': [1]})

        result = check_guardrails(df, thresholds={'missing': {'upper': 1.0}})

        # Should not crash, returns PASS
        assert 'PASS' in result or [] in [result]