# Enterprise Risk Analytics & Fraud Intelligence Platform

A card-transaction fraud detection platform: PySpark feature engineering at
scale, three models compared head-to-head (Logistic Regression, Random
Forest, XGBoost), SHAP explainability on the winner, customer/merchant/
country risk-score rollups, and a simulated real-time alerting layer.

**This is a portfolio project built on synthetic data** — see
[Scope &amp; honesty notes](#scope--honesty-notes).

## Business objective

Banks process millions of daily transactions; manual fraud monitoring is
impossible at that scale. This platform scores every transaction in
real time, explains *why* a transaction was flagged (not just that it was),
and rolls scores up to the customer/merchant/country level fraud ops
actually act on.

## Architecture

```
transactions.csv ──┐
customers.csv ─────┼─▶ etl_pipeline.py (PySpark) ─▶ warehouse.db (SQL)
merchants.csv ──────┘   dedupe · quality gate · velocity & deviation features
                                        │
                                        ▼
                              fraud_model.py
                    Logistic Regression / Random Forest / XGBoost
                          + SHAP explainability on the winner
                                        │
                        ┌───────────────┴───────────────┐
                        ▼                                 ▼
              risk_scoring.py                    alert_simulator.py
     customer/merchant/country rollups      real-time alerts + daily digest
                        │                                 │
                        └───────────────┬─────────────────┘
                                        ▼
                         dashboard/build_dashboard.py
                           (Plotly / Tableau-equivalent)
```

## Repo layout

```
data/generate_data.py          synthetic transaction/customer/merchant generator (fraud driven by real risk factors, not a random label)
src/etl_pipeline.py             PySpark ingestion, quality gate, velocity/deviation feature engineering
src/fraud_model.py               LR/RF/XGBoost comparison + SHAP explainability
src/risk_scoring.py              customer/merchant/country risk rollups + loss-prevented calc
src/alert_simulator.py           real-time alert + daily monitoring digest simulation
dashboard/build_dashboard.py    builds the standalone HTML executive dashboard
run_pipeline.py                  orchestrates all of the above end to end
tests/test_pipeline.py           unit tests
outputs/                         generated reports + metrics.json
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python data/generate_data.py --n-customers 4000 --n-merchants 600 --n-txns 120000 --seed 11
python run_pipeline.py          # ~80s - trains 3 models + SHAP on 120K transactions
python dashboard/build_dashboard.py
open dashboard/dashboard.html

pytest tests/ -q
```

Requires a JDK on PATH for PySpark (see Project 1's README for the same note).

## Results (from this repo's own synthetic dataset — see honesty note below)

Numbers below are what `run_pipeline.py` actually produced on the 120,000-
transaction / 4,000-customer / 600-merchant synthetic dataset (`--seed 11`),
taken from `outputs/metrics.json`:

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.122 | 0.615 | 0.204 | 0.692 |
| Random Forest | 0.124 | 0.643 | 0.208 | 0.696 |
| **XGBoost (winner)** | 0.124 | 0.630 | 0.207 | **0.697** |

| Metric | Value |
|---|---|
| Dataset fraud rate | 7.35% (elevated vs. real-world &lt;1% — see honesty note) |
| Alert-queue operating point | Top 10% of transactions by score |
| Precision / recall at that operating point | 0.215 / 0.293 (≈2.9× lift over base rate) |
| Total confirmed fraud loss (90 days) | $504,165 |
| Fraud loss caught by alerts | $148,695 (29.5%) |
| Top SHAP drivers | merchant/country historical risk rate, customer risk tier, hour of day, cross-border flag |
| Real-time alerts generated | 11,960 over 90 days (~133/day) |

## Skills demonstrated

| Area | Tools / techniques |
|---|---|
| Data engineering | PySpark, windowed velocity features, data-quality gating, SQL warehouse load |
| Analytics / ML | Logistic Regression, Random Forest, XGBoost, class-imbalance handling, ROC-AUC/precision/recall |
| Explainable AI | SHAP (TreeExplainer / LinearExplainer) feature attribution |
| Risk | Customer/merchant/country risk-score rollups, loss-prevented calculation |
| BI / automation | Interactive dashboard (Plotly), simulated real-time alerting + daily digest |

## Scope &amp; honesty notes

- **Data is synthetic**, and fraud is deliberately elevated to ~7% (real
  card-fraud rates are usually well under 1%) so the models have enough
  positive examples to learn from without needing SMOTE/resampling — a
  standard tradeoff for a demo dataset of this size. `data/generate_data.py`
  drives fraud probability from actual risk factors (merchant category,
  country, customer risk tier, odd hours, oversized amounts, cross-border),
  not an arbitrary label, so the models have real (if noisy) signal to find.
- **ROC-AUC of ~0.70 is reported honestly, not tuned to look higher.**
  Production fraud systems with richer features (device fingerprinting, IP/
  network graph features, long transaction history) typically reach
  0.85–0.95; this demo's feature set is intentionally simpler, and a
  correlation check (in the code history) confirmed the individual features
  carry real but modest signal — consistent with the model's ceiling.
- **Precision/recall are reported at a capacity-based operating threshold**
  (top 10% of transactions by score) rather than a naive 0.5 cutoff, which
  is how a real fraud-ops queue is actually sized.
- **Tableau is a licensed desktop/server product** and can't be authored
  headlessly here; `dashboard/build_dashboard.py` produces an equivalent
  standalone Plotly/HTML dashboard from the same output CSVs.
- **The alerting layer is simulated** (logged, not sent) — no real email/SMS
  provider is wired up, which is the normal way to build and test an
  alerting pipeline before connecting it to production infrastructure.

## License

MIT — see [LICENSE](LICENSE).
