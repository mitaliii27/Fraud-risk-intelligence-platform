"""
run_pipeline.py
-----------------
End-to-end orchestration:
  1. PySpark ETL + feature engineering (velocity, deviation, merchant/country risk)
  2. Fraud model comparison (Logistic Regression / Random Forest / XGBoost) + SHAP
  3. Customer/merchant/country risk-score rollups
  4. Real-time alert + daily monitoring digest simulation

Writes outputs/metrics.json, consumed by dashboard/build_dashboard.py.
"""
import json
import os
import time

os.makedirs("outputs", exist_ok=True)


def main():
    t0 = time.time()
    metrics = {}

    print("== [1/4] PySpark ETL + feature engineering ==")
    from src import etl_pipeline
    metrics["etl"] = etl_pipeline.run_etl(
        "data/transactions.csv", "data/customers.csv", "data/merchants.csv", "data/warehouse.db"
    )

    print("== [2/4] Fraud model comparison + SHAP ==")
    from src import fraud_model
    metrics["fraud_model"] = fraud_model.run("data/warehouse.db")

    print("== [3/4] Customer/merchant/country risk scoring ==")
    from src import risk_scoring
    metrics["risk_scoring"] = risk_scoring.run("outputs/scored_transactions.csv")

    print("== [4/4] Real-time alerts + daily digest ==")
    from src import alert_simulator
    metrics["alerts"] = alert_simulator.run("outputs/scored_transactions.csv")

    metrics["_meta"] = {"pipeline_runtime_seconds": round(time.time() - t0, 1)}

    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("\n=== PIPELINE COMPLETE ===")
    print(json.dumps(metrics, indent=2, default=str))


if __name__ == "__main__":
    main()
