# Experiment Decision Engine

**SHIPS or NO?**  
`experiment-decision-engine` takes raw A/B test data and outputs a data-driven **SHIP / DON'T SHIP / KEEP RUNNING** recommendation with an auto-generated one-page decision memo.

---

## Sample Decision Memo

**Experiment:** Cookie Cats Retention Gate  
**Recommendation:** **DO NOT SHIP** gate_40 (gate_30 is better)  
**Effect:** -0.82pp day-7 retention (gate_40 vs gate_30, p=0.0016)  
**Guardrails:** Day-1 retention failed for gate_40  

Full memo → see `examples/cookie_cats_memo.md`

---

## Architecture

```
Raw CSV → Validation → Metrics (SQL) → Stats (Freq/Bayes) → Decision Rules → Memo
```

---

## Run in 3 Commands

```bash
pip install -r requirements.txt
python -m pytest tests/ -v   # Run validation + stats tests
streamlit run app/streamlit_app.py   # Launch the dashboard
```

---

## Contents

| File | Purpose |
|---|---|
| `experiment_engine/data_checks.py` | Load CSV, validate columns, SRM check |
| `experiment_engine/power.py` | Sample size, MDE, power curves |
| `experiment_engine/frequentist.py` | Z-test, t-test, CI, uplift |
| `experiment_engine/bayesian.py` | Beta-Binomial, P(B>A), expected loss |
| `experiment_engine/cuped.py` | Variance reduction |
| `experiment_engine/mem.py` | Decision memo generator |
| `app/streamlit_app.py` | Upload CSV, pick metrics, view results |
| `tests/` | Unit tests |

---

## Limitations

- Only works on balanced A/B tests (SRM must pass)  
- Guardrails checked at 5% significance  
- Cookie Cats is used only for demonstration; results are illustrative

---

## Data

- **Cookie Cats** (Kaggle): mobile game A/B test, gate_30 vs gate_40  
- **Criteo Uplift**: treatment, conversion, covariates  
- **Synthetic generator**: pre-period covariate, known effect