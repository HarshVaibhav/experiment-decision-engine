# Experiment Decision Engine

A Python application for analyzing A/B tests and translating experiment results into a business recommendation: **SHIP**, **DON'T SHIP**, or **KEEP RUNNING**.

## What it does
- Validates uploaded experiment data and checks sample-ratio mismatch (SRM) against a configurable allocation.
- Runs a two-proportion z-test for binary outcomes or Welch's t-test for continuous outcomes.
- Reports effect size, confidence interval, and p-value.
- For binary metrics, estimates Bayesian posterior uplift and expected loss.
- Calculates approximate sample-size and minimum-detectable-effect guidance.
- Produces a downloadable Markdown decision memo.

## Run locally
```bash
pip install -r requirements.txt
python -m pytest tests/ -v
streamlit run app/streamlit_app.py
```

## Input format
Upload a CSV with one row per randomized unit, a group column with exactly two values, and a numeric outcome column. The default configuration expects:
- `version`: `gate_30` (control) and `gate_40` (treatment)
- `retention_7`: binary 0/1 outcome
- `userid`: unique user identifier

For other experiments, change the group, variant, metric, and metric type in the dashboard. The ID field can be left blank when no unique ID is available.

## Interpretation
The frequentist result uses a two-sided test and confidence interval for treatment minus control. The decision is based on the selected alpha and observed effect direction. An SRM failure is a data-quality warning: the app suppresses the decision until allocation issues are investigated.

## Project structure
- `experiment_engine/`: statistical calculations and data-quality helpers
- `app/streamlit_app.py`: Streamlit interface
- `data/`: synthetic data generator
- `examples/`: example analysis memo
- `tests/`: automated tests

## Important limitations
This is an educational portfolio project, not a substitute for a production experimentation platform. The simple power calculations are approximations. The SRM expected allocation must match the randomization design. Segment and sequential-analysis utilities should be treated as exploratory until independently validated for the experiment's design.
