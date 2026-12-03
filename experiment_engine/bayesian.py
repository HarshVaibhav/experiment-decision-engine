"""Bayesian A/B test analysis using Beta-Binomial model."""

import numpy as np
from scipy import stats


def beta_posterior(successes: int, failures: int,
                   alpha_prior: float = 1.0, beta_prior: float = 1.0) -> tuple:
    """
    Compute Beta posterior parameters.

    Default prior is Beta(1,1) = Uniform(0,1).

    Returns (alpha_post, beta_post).
    """
    alpha_post = alpha_prior + successes
    beta_post = beta_prior + failures
    return alpha_post, beta_post


def prob_b_greater_a(s1: int, n1: int, s2: int, n2: int,
                      n_samples: int = 100000) -> float:
    """
    Monte Carlo estimate of P(B > A).

    s1/n1: successes/trials for variant A
    s2/n2: successes/trials for variant B

    Returns probability that B outperforms A.
    """
    a1, b1 = beta_posterior(s1, n1 - s1)
    a2, b2 = beta_posterior(s2, n2 - s2)

    samples_a = stats.beta.rvs(a1, b1, size=n_samples)
    samples_b = stats.beta.rvs(a2, b2, size=n_samples)

    return np.mean(samples_b > samples_a)


def expected_loss(s1: int, n1: int, s2: int, n2: int,
                  n_samples: int = 100000) -> float:
    """
    Compute expected loss from choosing B when A is actually better.

    If loss is small, we're confident in our choice.
    """
    a1, b1 = beta_posterior(s1, n1 - s1)
    a2, b2 = beta_posterior(s2, n2 - s2)

    samples_a = stats.beta.rvs(a1, b1, size=n_samples)
    samples_b = stats.beta.rvs(a2, b2, size=n_samples)

    loss = np.maximum(samples_a - samples_b, 0)
    return np.mean(loss)


def bayesian_uplift(s1: int, n1: int, s2: int, n2: int,
                    n_samples: int = 100000) -> dict:
    """
    Full Bayesian uplift analysis.

    Returns probability of uplift, expected uplift, and credible interval.
    """
    a1, b1 = beta_posterior(s1, n1 - s1)
    a2, b2 = beta_posterior(s2, n2 - s2)

    samples_a = stats.beta.rvs(a1, b1, size=n_samples)
    samples_b = stats.beta.rvs(a2, b2, size=n_samples)

    uplift_samples = (samples_b - samples_a) / samples_a
    uplift_samples = uplift_samples[np.isfinite(uplift_samples)]

    return {
        'prob_b_greater_a': np.mean(samples_b > samples_a),
        'expected_uplift': np.mean(uplift_samples) if len(uplift_samples) > 0 else 0,
        'uplift_ci_low': np.percentile(uplift_samples, 2.5) if len(uplift_samples) > 0 else 0,
        'uplift_ci_high': np.percentile(uplift_samples, 97.5) if len(uplift_samples) > 0 else 0
    }


def credible_interval(successes: int, n: int, cred_mass: float = 0.95) -> tuple:
    """
    Bayesian credible interval for a proportion.

    Returns (lower, upper) bounds.
    """
    alpha_post, beta_post = beta_posterior(successes, n - successes)
    lower = stats.beta.ppf((1 - cred_mass)/2, alpha_post, beta_post)
    upper = stats.beta.ppf((1 + cred_mass)/2, alpha_post, beta_post)
    return lower, upper