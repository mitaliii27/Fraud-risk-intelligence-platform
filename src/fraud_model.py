"""
fraud_model.py
-----------------
Trains and compares three fraud-detection models on the enriched transaction
table - Logistic Regression (interpretable baseline), Random Forest, and
XGBoost - then explains the winning model with SHAP so a flagged transaction
can be handed to an investigator with a reason, not just a score.
"""
import sqlite3

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

NUMERIC_FEATURES = [
    "amount_usd", "hour_of_day", "cross_border", "txn_count_trailing_24h",
    "amount_dev_from_customer_avg", "account_age_days", "base_fraud_rate",
]
RISK_TIER_MAP = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def load_and_engineer(sqlite_path: str) -> pd.DataFrame:
    conn = sqlite3.connect(sqlite_path)
    df = pd.read_sql("SELECT * FROM transactions_enriched", conn)
    conn.close()
    df["risk_tier_ord"] = df["risk_tier"].map(RISK_TIER_MAP)
    df["amount_dev_from_customer_avg"] = df["amount_dev_from_customer_avg"].replace([np.inf, -np.inf], np.nan).fillna(0)
    df = df.dropna(subset=NUMERIC_FEATURES + ["risk_tier_ord", "is_fraud"])

    cat_dummies = pd.get_dummies(df["category"], prefix="cat")
    df = pd.concat([df, cat_dummies], axis=1)
    feature_cols = NUMERIC_FEATURES + ["risk_tier_ord"] + list(cat_dummies.columns)
    return df, feature_cols


def evaluate(y_true, y_pred, y_proba) -> dict:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, y_proba)
    return {"precision": round(float(precision), 4), "recall": round(float(recall), 4),
            "f1": round(float(f1), 4), "roc_auc": round(float(auc), 4)}


def run(sqlite_path: str, seed: int = 42) -> dict:
    df, feature_cols = load_and_engineer(sqlite_path)
    X = df[feature_cols].astype(float)
    y = df["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.25, random_state=seed, stratify=y
    )

    results = {}

    # --- Logistic Regression baseline (scaled) ---------------------------
    scaler = StandardScaler().fit(X_train)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    lr.fit(scaler.transform(X_train), y_train)
    lr_proba = lr.predict_proba(scaler.transform(X_test))[:, 1]
    results["logistic_regression"] = evaluate(y_test, (lr_proba >= 0.5).astype(int), lr_proba)

    # --- Random Forest -----------------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    results["random_forest"] = evaluate(y_test, (rf_proba >= 0.5).astype(int), rf_proba)

    # --- XGBoost -------------------------------------------------------------
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight, eval_metric="logloss", random_state=seed,
    )
    xgb.fit(X_train, y_train)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]
    results["xgboost"] = evaluate(y_test, (xgb_proba >= 0.5).astype(int), xgb_proba)

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model, best_proba = {"logistic_regression": lr, "random_forest": rf, "xgboost": xgb}[best_name], \
        {"logistic_regression": lr_proba, "random_forest": rf_proba, "xgboost": xgb_proba}[best_name]

    # --- SHAP explainability on the winning model (subsampled test set for speed) ---
    explain_sample = X_test.sample(min(1500, len(X_test)), random_state=seed)
    if best_name == "xgboost":
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(explain_sample)
    elif best_name == "random_forest":
        explainer = shap.TreeExplainer(best_model)
        shap_values = explainer.shap_values(explain_sample)[1]
    else:
        explainer = shap.LinearExplainer(best_model, scaler.transform(X_train))
        shap_values = explainer.shap_values(scaler.transform(explain_sample))

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_importance = (
        pd.DataFrame({"feature": feature_cols, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
    )
    shap_importance.to_csv("outputs/shap_feature_importance.csv", index=False)

    # score the full dataset with the winning model for downstream risk scoring / dashboard
    if best_name == "logistic_regression":
        full_proba = best_model.predict_proba(scaler.transform(X))[:, 1]
    else:
        full_proba = best_model.predict_proba(X)[:, 1]

    scored = df.copy()
    scored["fraud_score"] = full_proba
    operating_threshold = float(np.percentile(full_proba, 90))  # alert-queue capacity: review the riskiest 10%
    scored["flagged"] = scored["fraud_score"] >= operating_threshold
    scored[[
        "txn_id", "timestamp", "customer_id", "merchant_id", "category", "country",
        "amount_usd", "is_fraud", "fraud_score", "flagged",
    ]].to_csv("outputs/scored_transactions.csv", index=False)

    flagged_precision = float((scored["flagged"] & (scored["is_fraud"] == 1)).sum() / max(scored["flagged"].sum(), 1))
    flagged_recall = float((scored["flagged"] & (scored["is_fraud"] == 1)).sum() / max((scored["is_fraud"] == 1).sum(), 1))

    return {
        "model_comparison": results,
        "best_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_rate_dataset": round(float(y.mean()), 4),
        "operating_threshold_top_10pct_alert_capacity": round(operating_threshold, 4),
        "flagged_transactions_full_dataset": int(scored["flagged"].sum()),
        "flagged_precision_at_operating_threshold": round(flagged_precision, 4),
        "flagged_recall_at_operating_threshold": round(flagged_recall, 4),
        "top_shap_features": shap_importance.head(5)["feature"].tolist(),
    }


if __name__ == "__main__":
    print(run("data/warehouse.db"))
