"""
risk_scoring.py
------------------
Rolls the transaction-level fraud scores up into customer-, merchant-, and
country-level risk views - the aggregation level fraud ops actually act on
(you don't ban a transaction, you review a customer or suspend a merchant).
"""
import pandas as pd


def run(scored_csv: str) -> dict:
    df = pd.read_csv(scored_csv)

    customer_risk = (
        df.groupby("customer_id")
        .agg(avg_fraud_score=("fraud_score", "mean"), txn_count=("txn_id", "count"),
             flagged_count=("flagged", "sum"), confirmed_fraud_count=("is_fraud", "sum"))
        .sort_values("avg_fraud_score", ascending=False)
        .reset_index()
    )
    merchant_risk = (
        df.groupby(["merchant_id", "category", "country"])
        .agg(avg_fraud_score=("fraud_score", "mean"), txn_count=("txn_id", "count"),
             flagged_count=("flagged", "sum"), confirmed_fraud_count=("is_fraud", "sum"))
        .sort_values("avg_fraud_score", ascending=False)
        .reset_index()
    )
    country_risk = (
        df.groupby("country")
        .agg(avg_fraud_score=("fraud_score", "mean"), txn_count=("txn_id", "count"),
             flagged_count=("flagged", "sum"), confirmed_fraud_count=("is_fraud", "sum"),
             loss_usd=("amount_usd", lambda s: s[df.loc[s.index, "is_fraud"] == 1].sum()))
        .sort_values("avg_fraud_score", ascending=False)
        .reset_index()
    )

    customer_risk.to_csv("outputs/customer_risk_scores.csv", index=False)
    merchant_risk.to_csv("outputs/merchant_risk_scores.csv", index=False)
    country_risk.to_csv("outputs/country_risk_scores.csv", index=False)

    total_loss = df.loc[df["is_fraud"] == 1, "amount_usd"].sum()
    prevented_loss = df.loc[(df["is_fraud"] == 1) & (df["flagged"] == True), "amount_usd"].sum()  # noqa: E712

    return {
        "customers_scored": int(len(customer_risk)),
        "merchants_scored": int(len(merchant_risk)),
        "countries_scored": int(len(country_risk)),
        "highest_risk_country": country_risk.iloc[0]["country"],
        "total_confirmed_fraud_loss_usd": round(float(total_loss), 2),
        "loss_caught_by_alerts_usd": round(float(prevented_loss), 2),
        "pct_fraud_loss_caught_by_alerts": round(float(prevented_loss / total_loss), 4) if total_loss else 0,
    }


if __name__ == "__main__":
    print(run("outputs/scored_transactions.csv"))
