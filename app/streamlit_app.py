"""Streamlit app: Experiment Decision Engine dashboard.

Run with: streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# Allow imports from project root when running via streamlit
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import streamlit as st

from experiment_engine.data_checks import load_and_validate, srm_check
from experiment_engine.frequentist import proportion_test, continuous_test
from experiment_engine.bayesian import prob_b_greater_a, expected_loss, bayesian_uplift
from experiment_engine.power import sample_size, compute_mde
from experiment_engine.multiple_testing import bonferroni_correction
from experiment_engine.mem import generate_memo

st.set_page_config(page_title="Experiment Decision Engine", page_icon="🧪", layout="wide")

st.title("🧪 Experiment Decision Engine")
st.caption("Upload A/B test data → get a SHIP / DON'T SHIP / KEEP RUNNING recommendation")

# ---------------------------------------------------------------------------
# Sidebar: upload + settings
# ---------------------------------------------------------------------------
st.sidebar.header("1. Data")
uploaded = st.sidebar.file_uploader("Upload experiment CSV", type=["csv"])

st.sidebar.header("2. Configuration")
variant_a = st.sidebar.text_input("Control variant value", value="gate_30")
variant_b = st.sidebar.text_input("Treatment variant value", value="gate_40")
group_col = st.sidebar.text_input("Group column", value="version")
alpha = st.sidebar.slider("Significance level (α)", 0.01, 0.10, 0.05, 0.01)

st.sidebar.header("3. Metrics")
metric_col = st.sidebar.text_input("Metric column", value="retention_7")
metric_type = st.sidebar.selectbox("Metric type", ["binary", "continuous"])

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if uploaded is None:
    st.info("👈 Upload a CSV with an A/B test to begin. Expected columns: a user id, "
            "a group column with two variant values, and at least one metric column.")
    st.markdown(
        "**Tip:** the bundled Cookie Cats dataset (`data/cookie_cats.csv`) works out of the box "
        f"with the default settings (group column `{group_col}`, variants `{variant_a}`/`{variant_b}`, "
        f"metric `{metric_col}`)."
    )
    st.stop()

df = pd.read_csv(uploaded)

st.header("1 · Data preview")
st.write(f"**{len(df):,} rows** loaded.")
st.dataframe(df.head(20), use_container_width=True)

# Basic validation
required = [group_col, metric_col]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"Missing required columns: {missing}. Adjust the sidebar settings.")
    st.stop()

df = df.dropna(subset=[group_col, metric_col])
df[group_col] = df[group_col].astype(str)

counts = df[group_col].value_counts()
if variant_a not in counts.index or variant_b not in counts.index:
    st.error(f"Variants '{variant_a}' / '{variant_b}' not found. "
             f"Found: {list(counts.index)[:5]}")
    st.stop()

# ---------------------------------------------------------------------------
# SRM check
# ---------------------------------------------------------------------------
st.header("2 · Sample Ratio Mismatch (SRM)")

n_a, n_b = int(counts[variant_a]), int(counts[variant_b])
expected = (n_a + n_b) / 2
from scipy import stats as scipy_stats
chi2, srm_p = scipy_stats.chisquare([n_a, n_b], [expected, expected])
srm_pass = srm_p > 0.01

c1, c2, c3 = st.columns(3)
c1.metric("Control n", f"{n_a:,}")
c2.metric("Treatment n", f"{n_b:,}")
c3.metric("SRM p-value", f"{srm_p:.4f}", delta="PASS" if srm_pass else "FAIL",
          delta_color="normal" if srm_pass else "inverse")

if not srm_pass:
    st.error("⚠️ SRM FAILED — the traffic split deviates from expectation. "
             "Results below may be biased. Investigate assignment before trusting any decision.")
else:
    st.success("SRM passed — traffic split looks healthy.")

# ---------------------------------------------------------------------------
# Frequentist analysis
# ---------------------------------------------------------------------------
st.header("3 · Frequentist test")

if metric_type == "binary":
    vals_a = df[df[group_col] == variant_a][metric_col].astype(float)
    vals_b = df[df[group_col] == variant_b][metric_col].astype(float)
    res = proportion_test(int(vals_a.sum()), len(vals_a),
                          int(vals_b.sum()), len(vals_b), alpha=alpha)
    rate_a, rate_b = vals_a.mean(), vals_b.mean()
else:
    vals_a = df[df[group_col] == variant_a][metric_col].astype(float)
    vals_b = df[df[group_col] == variant_b][metric_col].astype(float)
    res = continuous_test(vals_a.values, vals_b.values, alpha=alpha)
    rate_a, rate_b = vals_a.mean(), vals_b.mean()

m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{variant_a} mean", f"{rate_a:.4f}")
m2.metric(f"{variant_b} mean", f"{rate_b:.4f}")
m3.metric("Absolute uplift", f"{res['uplift']:+.4f}")
m4.metric("p-value", f"{res['p_value']:.4f}")

st.write(f"95% CI for uplift: **[{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]**")
if res['verdict'] == 'SHIP':
    st.success(f"Verdict: **SHIP** — significant positive effect (p={res['p_value']:.4f})")
elif res['verdict'] == "DON'T SHIP":
    st.error(f"Verdict: **DON'T SHIP** — significant negative effect (p={res['p_value']:.4f})")
else:
    st.warning(f"Verdict: **KEEP RUNNING** — no significant effect yet (p={res['p_value']:.4f})")

# ---------------------------------------------------------------------------
# Bayesian analysis (binary metrics only)
# ---------------------------------------------------------------------------
if metric_type == "binary":
    st.header("4 · Bayesian analysis (Beta-Binomial)")
    with st.spinner("Sampling posteriors..."):
        bayes = bayesian_uplift(int(vals_a.sum()), len(vals_a),
                                int(vals_b.sum()), len(vals_b),
                                n_samples=20000)
    b1, b2, b3 = st.columns(3)
    b1.metric("P(B > A)", f"{bayes['prob_b_greater_a']:.1%}")
    b2.metric("Expected rel. uplift", f"{bayes['expected_uplift']:+.1%}")
    b3.metric("95% credible interval",
              f"[{bayes['uplift_ci_low']:+.1%}, {bayes['uplift_ci_high']:+.1%}]")

    bayes_prob = bayes['prob_b_greater_a']
    bayes_loss = expected_loss(int(vals_a.sum()), len(vals_a),
                               int(vals_b.sum()), len(vals_b), n_samples=20000)
else:
    st.header("4 · Bayesian analysis")
    st.info("Bayesian Beta-Binomial analysis applies to binary metrics only.")
    bayes_prob, bayes_loss = 0.0, 0.0

# ---------------------------------------------------------------------------
# Power / MDE
# ---------------------------------------------------------------------------
st.header("5 · Power & MDE")
if metric_type == "binary" and 0 < rate_a < 1:
    observed_diff = abs(res['uplift'])
    if observed_diff > 0:
        n_needed = sample_size(rate_a, observed_diff, alpha=alpha)
        mde_now = compute_mde(rate_a, min(n_a, n_b), alpha=alpha)
        p1, p2, p3 = st.columns(3)
        p1.metric("n needed per arm (for this effect)", f"{n_needed:,}")
        p2.metric("Current n per arm", f"{min(n_a, n_b):,}")
        p3.metric("MDE at current n", f"{mde_now:.4f}")
    else:
        st.write("No observed effect — MDE machinery needs a nonzero effect to size against.")
else:
    st.write("Power analysis shown for binary metrics; continuous sizing available via `experiment_engine.power`.")

# ---------------------------------------------------------------------------
# Memo
# ---------------------------------------------------------------------------
st.header("6 · Decision memo")
memo = generate_memo(
    experiment_name=uploaded.name,
    variant_a_name=variant_a,
    variant_b_name=variant_b,
    metric=metric_col,
    n_a=n_a, n_b=n_b,
    successes_a=int(vals_a.sum()) if metric_type == "binary" else 0,
    successes_b=int(vals_b.sum()) if metric_type == "binary" else 0,
    uplift=res['uplift'],
    uplift_pct=res['uplift'] / rate_a if rate_a else 0.0,
    p_value=res['p_value'],
    ci_low=res['ci_low'],
    ci_high=res['ci_high'],
    bayes_prob=bayes_prob,
    bayes_expected_loss=bayes_loss,
    verdict=res['verdict'],
    srm_status='PASS' if srm_pass else 'FAIL',
)
st.markdown(memo)
st.download_button("Download memo (.md)", memo, file_name="decision_memo.md", mime="text/markdown")
