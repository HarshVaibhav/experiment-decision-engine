"""Synthetic A/B test data generator.

Generates datasets with known ground truth for testing the engine:
- Pre-period covariate (for CUPED)
- Post-period metric with configurable true effect
- Optional SRM corruption and peeking-friendly timestamps

Usage:
    python data/make_synthetic.py --n 20000 --effect 0.02 --out data/synthetic.csv
"""

import argparse

import numpy as np
import pandas as pd


def make_synthetic(n: int = 20000,
                   baseline: float = 0.10,
                   effect: float = 0.02,
                   srm_split: float = 0.5,
                   seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic A/B test data with known ground truth.

    n: total sample size
    baseline: control conversion rate
    effect: true absolute uplift for treatment
    srm_split: proportion in control (0.5 = balanced)
    seed: random seed
    """
    rng = np.random.default_rng(seed)

    # Assign variants (optionally imbalanced for SRM testing)
    is_control = rng.random(n) < srm_split

    # Pre-period covariate: correlated with latent conversion propensity
    latent = rng.normal(0, 1, n)
    pre_metric = np.clip(latent * 5 + 10 + rng.normal(0, 2, n), 0, None)

    # Conversion probability: baseline + effect for treatment + covariate signal
    logit = np.log(baseline / (1 - baseline)) + 0.05 * latent
    prob = 1 / (1 + np.exp(-logit))
    prob = np.where(is_control, prob, 1 / (1 + np.exp(-(logit + np.log((baseline + effect) / (1 - baseline - effect)) - np.log(baseline / (1 - baseline))))))

    converted = rng.random(n) < prob

    df = pd.DataFrame({
        'userid': np.arange(n),
        'version': np.where(is_control, 'control', 'treatment'),
        'pre_metric': pre_metric.round(2),
        'converted': converted.astype(int),
    })
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic A/B test data")
    parser.add_argument("--n", type=int, default=20000, help="Sample size")
    parser.add_argument("--baseline", type=float, default=0.10, help="Control rate")
    parser.add_argument("--effect", type=float, default=0.02, help="True absolute effect")
    parser.add_argument("--srm-split", type=float, default=0.5, help="Control proportion")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/synthetic.csv")
    args = parser.parse_args()

    df = make_synthetic(args.n, args.baseline, args.effect, args.srm_split, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows to {args.out}")
    print(df.groupby('version')['converted'].agg(['count', 'mean']))


if __name__ == "__main__":
    main()