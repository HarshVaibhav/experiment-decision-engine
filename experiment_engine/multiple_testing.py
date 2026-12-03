"""Multiple testing corrections for A/B tests."""

import numpy as np
from scipy import stats


def bonferroni_correction(p_values: list, alpha: float = 0.05) -> dict:
    """
    Apply Bonferroni correction.

    Returns corrected alpha and verdict for each test.
    """
    n_tests = len(p_values)
    corrected_alpha = alpha / n_tests

    verdicts = ['SIGNIFICANT' if p < corrected_alpha else 'NOT SIGNIFICANT'
                for p in p_values]

    return {
        'original_alpha': alpha,
        'corrected_alpha': corrected_alpha,
        'n_tests': n_tests,
        'verdicts': verdicts
    }


def holm_bonferroni(p_values: list, alpha: float = 0.05) -> dict:
    """
    Apply Holm-Bonferroni step-down procedure.

    More powerful than Bonferroni while controlling FWER.
    """
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_idx]

    verdicts = [False] * n
    for i in range(n):
        adjusted_alpha = alpha / (n - i)
        if sorted_p[i] < adjusted_alpha:
            verdicts[sorted_idx[i]] = 'SIGNIFICANT'
        else:
            verdicts[sorted_idx[i]] = 'NOT SIGNIFICANT'
            break

    # After first non-significant, all remaining are not significant
    found_non_sig = False
    final_verdicts = []
    for v in verdicts:
        if v == 'NOT SIGNIFICANT' and not found_non_sig:
            found_non_sig = True
            final_verdicts.append(v)
        elif found_non_sig:
            final_verdicts.append('NOT SIGNIFICANT')
        else:
            final_verdicts.append(v)

    return {
        'method': 'holm-bonferroni',
        'verdicts': final_verdicts,
        'sorted_p_values': sorted_p.tolist()
    }


def benjamini_hochberg(p_values: list, alpha: float = 0.05) -> dict:
    """
    Apply Benjamini-Hochberg FDR procedure.

    Controls false discovery rate - more lenient than FWER methods.
    """
    n = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_idx]

    # Find largest k where p_k <= k * alpha / n
    bh_thresholds = [(i + 1) * alpha / n for i in range(n)]

    significant = [False] * n
    for i in range(n - 1, -1, -1):
        if sorted_p[i] <= bh_thresholds[i]:
            for j in range(i + 1):
                significant[sorted_idx[j]] = 'SIGNIFICANT'
            break

    verdicts = significant if any(significant) else ['NOT SIGNIFICANT'] * n

    return {
        'method': 'benjamini-hochberg',
        'fdr': alpha,
        'verdicts': verdicts,
        'thresholds': bh_thresholds
    }


def fdr_analysis(p_values: list, alpha: float = 0.05) -> dict:
    """
    Full multiple testing analysis with multiple correction methods.
    """
    return {
        'bonferroni': bonferroni_correction(p_values, alpha),
        'holm': holm_bonferroni(p_values, alpha),
        'benjamini-hochberg': benjamini_hochberg(p_values, alpha)
    }


def adjusted_p_values(p_values: list, method: str = 'bonferroni') -> list:
    """
    Compute adjusted p-values for reporting.

    method: 'bonferroni', 'holm', or 'benjamini-hochberg'
    """
    if method == 'bonferroni':
        return [min(p * len(p_values), 1.0) for p in p_values]
    elif method == 'holm':
        n = len(p_values)
        sorted_idx = np.argsort(p_values)
        sorted_p = np.array(p_values)[sorted_idx]
        adj_p = np.minimum.accumulate(sorted_p * (n - np.arange(n)))
        adj_p = np.minimum(adj_p, 1.0)
        # Map back to original order
        result = [0.0] * n
        for i, idx in enumerate(sorted_idx):
            result[idx] = adj_p[i]
        return result
    elif method == 'benjamini-hochberg':
        n = len(p_values)
        sorted_idx = np.argsort(p_values)
        sorted_p = np.array(p_values)[sorted_idx]
        # BH adjustment
        adj_p = np.minimum.accumulate(sorted_p * n / np.arange(1, n + 1)[::-1])
        adj_p = np.minimum(adj_p, 1.0)
        result = [0.0] * n
        for i, idx in enumerate(sorted_idx):
            result[idx] = adj_p[i]
        return result
    else:
        raise ValueError(f"Unknown method: {method}")