"""Peeking simulation for sequential analysis."""

import numpy as np
from scipy import stats


def simulate_sequential_test(p1: float, p2: float, n_final: int,
                             peek_interval: int = 100,
                             n_sims: int = 1000,
                             alpha: float = 0.05) -> dict:
    """
    Simulate naive peeking behavior.

    p1, p2: true conversion rates for control/treatment
    n_final: total sample size per variant
    peek_interval: how often to check

    Returns probability of early stopping (false positive inflation).
    """
    early_stop_count = 0

    # Alpha spending function approximation for interim analyses
    n_peeks = n_final // peek_interval

    for _ in range(n_sims):
        # Simulate data at each peek
        for peek in range(1, n_peeks + 1):
            n_at_peek = peek * peek_interval

            # Simulate binomial outcomes
            successes_a = np.random.binomial(n_at_peek, p1)
            successes_b = np.random.binomial(n_at_peek, p2)

            # Two-proportion z-test
            p_a = successes_a / n_at_peek
            p_b = successes_b / n_at_peek
            p_pool = (successes_a + successes_b) / (2 * n_at_peek)

            se = np.sqrt(p_pool * (1 - p_pool) * 2 / n_at_peek)
            if se > 0:
                z = (p_b - p_a) / se
                p_value = 2 * (1 - stats.norm.cdf(abs(z)))

                if p_value < alpha:
                    early_stop_count += 1
                    break  # Would stop early

    empirical_alpha = early_stop_count / n_sims

    return {
        'n_peeks': n_peeks,
        'nominal_alpha': alpha,
        'inflated_alpha': empirical_alpha,
        'inflation_factor': empirical_alpha / alpha if alpha > 0 else 0,
        'false_positive_rate': empirical_alpha
    }


def alpha_spending(alpha: float, n_looks: int,
                   method: str = 'obrien_fleming') -> list:
    """
    Compute alpha spending at each look.

    O'Brien-Fleming is conservative early, liberal later.
    Pocock is constant across looks.
    """
    alphas = []

    if method == 'obrien_fleming':
        # O'Brien-Fleming boundaries
        for i in range(1, n_looks + 1):
            # Approximate spending function
            t = i / n_looks
            z = stats.norm.ppf(1 - alpha/2) / np.sqrt(t)
            a = alpha / 2 - stats.norm.cdf(z - stats.norm.ppf(1 - alpha/2))
            alphas.append(max(a, 0.001))
    elif method == 'pocock':
        # Equal spending each look
        a = alpha / n_looks
        alphas = [a] * n_looks
    else:
        raise ValueError(f"Unknown method: {method}")

    return alphas


def corrected_sequential_test(p1: float, p2: float, n_total: int,
                               n_looks: int = 5, alpha: float = 0.05,
                               method: str = 'obrien_fleming') -> dict:
    """
    Apply sequential testing correction.

    Uses alpha spending to control Type I error.
    """
    boundaries = alpha_spending(alpha, n_looks, method)

    results = {
        'boundaries': boundaries,
        'method': method,
        'n_looks': n_looks
    }

    # Expected information fraction at each look
    info_fractions = np.linspace(0.2, 1.0, n_looks)

    results['info_fractions'] = info_fractions.tolist()
    results['cumulative_alpha'] = np.cumsum(boundaries).tolist()

    return results


def peeking_risk_report(p1: float, p2: float, n_final: int,
                        max_intervals: list = None, max_sims: int = 500) -> dict:
    """
    Generate comprehensive peeking risk analysis.

    Shows inflation factor at different peek frequencies.
    Arguments:
        p1, p2: true conversion rates
        n_final: final sample size per variant
        max_intervals: list of peek intervals to test
        max_sims: number of simulations per interval
    """
    if max_intervals is None:
        max_intervals = [100, 500, 1000, 5000]

    report = {}

    for interval in max_intervals:
        if interval > n_final:
            continue
        result = simulate_sequential_test(p1, p2, n_final,
                                          peek_interval=interval,
                                          n_sims=max_sims)
        report[f'peek_every_{interval}'] = {
            'inflated_alpha': result['inflated_alpha'],
            'inflation_factor': f"{result['inflation_factor']:.2f}x"
        }

    return {
        'simulation_results': report,
        'recommendation': 'Use sequential testing correction if >2 peeks planned'
    }