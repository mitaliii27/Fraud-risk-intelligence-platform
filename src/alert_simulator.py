"""
alert_simulator.py
---------------------
Simulates the automation layer that would sit on top of the scored
transaction feed in production: a real-time alert for anything over the
operating threshold, routed to an investigator queue, plus a daily
monitoring digest. No real email/SMS is sent - this logs what would be
sent, which is the standard way to build and test an alerting pipeline
before wiring it to a real notification provider.
"""
import random
from datetime import datetime, timezone

import pandas as pd

INVESTIGATORS = ["Fraud Ops - Tier 1", "Fraud Ops - Tier 2", "Fraud Ops - Card Not Present Desk"]


def simulate_alerts(scored_csv: str, seed: int = 21) -> pd.DataFrame:
    random.seed(seed)
    df = pd.read_csv(scored_csv)
    flagged = df[df["flagged"] == True].copy()  # noqa: E712
    flagged["alert_channel"] = "email+SMS" if len(flagged) else None
    flagged["routed_to"] = [random.choice(INVESTIGATORS) for _ in range(len(flagged))]
    flagged["alert_generated_at"] = datetime.now(timezone.utc).isoformat()
    return flagged


def daily_digest(scored_csv: str) -> pd.DataFrame:
    df = pd.read_csv(scored_csv)
    df["date"] = pd.to_datetime(df["timestamp"]).dt.date
    digest = (
        df.groupby("date")
        .agg(transactions=("txn_id", "count"), flagged=("flagged", "sum"), confirmed_fraud=("is_fraud", "sum"),
             fraud_loss_usd=("amount_usd", lambda s: s[df.loc[s.index, "is_fraud"] == 1].sum()))
        .reset_index()
    )
    return digest


def run(scored_csv: str) -> dict:
    alerts = simulate_alerts(scored_csv)
    alerts.to_csv("outputs/realtime_alerts_log.csv", index=False)

    digest = daily_digest(scored_csv)
    digest.to_csv("outputs/daily_monitoring_digest.csv", index=False)

    return {
        "alerts_generated": int(len(alerts)),
        "days_monitored": int(len(digest)),
        "avg_alerts_per_day": round(float(len(alerts) / max(len(digest), 1)), 1),
        "investigator_queue_split": alerts["routed_to"].value_counts().to_dict() if len(alerts) else {},
    }


if __name__ == "__main__":
    print(run("outputs/scored_transactions.csv"))
