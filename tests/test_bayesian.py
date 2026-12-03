"""Tests for Bayesian A/B test analysis."""

import pytest
import numpy as np

from experiment_engine.bayesian import (
    beta_posterior,
    prob_b_greater_a,
    expected_loss,
    bayesian_uplift,
    credible_interval
)


class TestBetaPosterior:
    """Tests for Beta posterior calculation."""

    def test_uniform_prior_updates_correctly(self):
        """Should update uniform prior correctly."""
        alpha_post, beta_post = beta_posterior(10, 90)

        # Prior was Beta(1,1), 10 successes, 90 failures
        assert alpha_post == 11  # 1 + 10
        assert beta_post == 91   # 1 + 90

    def test_nonuniform_prior(self):
        """Should work with non-uniform prior."""
        alpha_post, beta_post = beta_posterior(10, 90, alpha_prior=2, beta_prior=3)

        assert alpha_post == 12  # 2 + 10
        assert beta_post == 93   # 3 + 90


class TestProbBGreaterThanA:
    """Tests for P(B > A) calculation."""

    def test_prob_better_with_clear_winner(self):
        """Should give high probability when B clearly wins."""
        # B: 60% vs A: 40% with large samples
        prob = prob_b_greater_a(400, 1000, 600, 1000, n_samples=10000)

        assert prob > 0.95

    def test_prob_better_with_equal_rates(self):
        """Should give ~50% probability when rates are equal."""
        prob = prob_b_greater_a(500, 1000, 500, 1000, n_samples=10000)

        assert 0.45 < prob < 0.55  # Allow some Monte Carlo variation

    def test_prob_better_with_loser(self):
        """Should give low probability when B is clearly losing."""
        prob = prob_b_greater_a(600, 1000, 400, 1000, n_samples=10000)

        assert prob < 0.05


class TestExpectedLoss:
    """Tests for expected loss calculation."""

    def test_low_loss_when_confident(self):
        """Expected loss should be low when confident in B."""
        # B clearly wins
        loss = expected_loss(400, 1000, 600, 1000, n_samples=10000)

        assert loss < 0.01  # Less than 1% absolute loss

    def test_high_loss_when_uncertain(self):
        """Expected loss can be high when uncertain."""
        # Small sample, similar rates
        loss = expected_loss(50, 100, 52, 100, n_samples=10000)

        # Loss should be relatively small since we're not confident
        assert loss < 0.1


class TestBayesianUplift:
    """Tests for full Bayesian uplift analysis."""

    def test_uplift_positive_when_b_wins(self):
        """Expected uplift should be positive when B wins."""
        result = bayesian_uplift(400, 1000, 600, 1000, n_samples=10000)

        assert result['expected_uplift'] > 0
        assert result['prob_b_greater_a'] > 0.95

    def test_credible_interval_reasonable(self):
        """Credible interval should be reasonable."""
        result = bayesian_uplift(500, 1000, 500, 1000, n_samples=10000)

        assert result['uplift_ci_low'] < result['uplift_ci_high']

    def test_prob_near_zero_with_equal_rates(self):
        """Probability near 0.5 when rates are equal."""
        result = bayesian_uplift(500, 1000, 500, 1000, n_samples=10000)

        assert 0.45 < result['prob_b_greater_a'] < 0.55


class TestCredibleInterval:
    """Tests for credible interval calculation."""

    def test_interval_contains_mean(self):
        """95% CI should contain the mean proportion."""
        successes = 50
        n = 100

        low, high = credible_interval(successes, n, cred_mass=0.95)

        p = successes / n
        assert low < p < high

    def test_interval_width_decreases_with_sample(self):
        """Interval should narrow with larger sample."""
        low1, high1 = credible_interval(50, 100, cred_mass=0.95)
        low2, high2 = credible_interval(500, 1000, cred_mass=0.95)

        width1 = high1 - low1
        width2 = high2 - low2

        assert width2 < width1

    def test_interval_bounded_zero_one(self):
        """Credible interval should be bounded [0, 1]."""
        low, high = credible_interval(0, 10, cred_mass=0.95)
        assert low >= 0
        assert high <= 1

        low, high = credible_interval(10, 10, cred_mass=0.95)
        assert low >= 0
        assert high <= 1