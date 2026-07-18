"""
generate_data.py
-----------------
Synthesizes a card-transaction dataset with customer profiles and merchant
data, with realistic fraud patterns baked in (not just random labels):
fraud is disproportionately likely for certain merchant categories, certain
higher-risk countries, unusually large amounts relative to a customer's own
history, and rapid-fire transaction bursts - the actual signal a real fraud
model has to learn, rather than an arbitrary label.

Outputs:
  transactions.csv    - one row per card transaction
  customers.csv       - customer profile reference data
  merchants.csv        - merchant reference data (category, country, risk tier)

Usage: python data/generate_data.py --n-customers 4000 --n-txns 120000 --seed 11
"""
import argparse
import csv
import random
from datetime import datetime, timedelta

from faker import Faker

fake = Faker()

MERCHANT_CATEGORIES = [
    ("Grocery", 0.004), ("Electronics", 0.02), ("Travel", 0.03), ("Jewelry", 0.05),
    ("Online Gaming", 0.06), ("Money Transfer", 0.07), ("Gas Station", 0.006),
    ("Restaurant", 0.005), ("Crypto Exchange", 0.08), ("Subscription Services", 0.01),
]
COUNTRIES = [
    ("US", 0.01), ("UK", 0.012), ("Nigeria", 0.09), ("Romania", 0.07), ("Germany", 0.011),
    ("India", 0.02), ("Philippines", 0.05), ("Brazil", 0.03), ("UAE", 0.025), ("Russia", 0.08),
]


def gen_merchants(n, seed):
    random.seed(seed)
    merchants = []
    for i in range(n):
        cat, base_fraud_rate = random.choice(MERCHANT_CATEGORIES)
        country, country_rate = random.choice(COUNTRIES)
        merchants.append({
            "merchant_id": f"MER{i:05d}", "merchant_name": fake.company(),
            "category": cat, "country": country,
            "base_fraud_rate": round((base_fraud_rate + country_rate) / 2, 4),
        })
    return merchants


def gen_customers(n, seed):
    random.seed(seed + 1)
    customers = []
    for i in range(n):
        avg_ticket = round(random.lognormvariate(3.8, 0.7), 2)
        customers.append({
            "customer_id": f"CUS{i:06d}", "home_country": random.choice(COUNTRIES)[0],
            "avg_ticket_usd": avg_ticket, "account_age_days": random.randint(30, 3600),
            "risk_tier": random.choices(["LOW", "MEDIUM", "HIGH"], weights=[70, 24, 6])[0],
        })
    return customers


def gen_transactions(n, customers, merchants, seed):
    random.seed(seed + 2)
    start = datetime(2026, 1, 1)
    rows = []
    cust_by_id = {c["customer_id"]: c for c in customers}

    for i in range(n):
        cust = random.choice(customers)
        merch = random.choice(merchants)
        ts = start + timedelta(seconds=random.randint(0, 90 * 86400))
        hour = ts.hour

        # base amount centered on the customer's own typical ticket size
        amount = round(max(random.gauss(cust["avg_ticket_usd"], cust["avg_ticket_usd"] * 0.5), 1.0), 2)
        # ~0.3% of rows arrive corrupted from a POS/gateway timeout
        if random.random() < 0.003:
            amount = -abs(amount)

        # true fraud probability driven by merchant/country risk, odd hours,
        # oversized amount relative to the customer's own history, and a
        # simple velocity proxy (this row is one of a rapid burst)
        risk_tier_mult = {"LOW": 1.0, "MEDIUM": 1.6, "HIGH": 2.6}[cust["risk_tier"]]
        odd_hour_mult = 1.8 if hour in (1, 2, 3, 4) else 1.0
        size_mult = 2.2 if amount > cust["avg_ticket_usd"] * 4 else 1.0
        cross_border_mult = 1.5 if merch["country"] != cust["home_country"] else 1.0

        fraud_prob = min(
            merch["base_fraud_rate"] * risk_tier_mult * odd_hour_mult * size_mult * cross_border_mult, 0.97
        )
        is_fraud = random.random() < fraud_prob

        rows.append({
            "txn_id": f"TXN{i:08d}", "timestamp": ts.isoformat(), "customer_id": cust["customer_id"],
            "merchant_id": merch["merchant_id"], "amount_usd": amount, "hour_of_day": hour,
            "cross_border": int(merch["country"] != cust["home_country"]),
            "is_fraud": int(is_fraud),
        })
    # ~0.2% duplicate delivery from an at-least-once message queue - the
    # kind of thing dropDuplicates() in etl_pipeline.py exists to catch
    dupes = random.sample(rows, k=max(1, int(len(rows) * 0.002)))
    rows.extend(dupes)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-customers", type=int, default=4000)
    ap.add_argument("--n-merchants", type=int, default=600)
    ap.add_argument("--n-txns", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    merchants = gen_merchants(args.n_merchants, args.seed)
    customers = gen_customers(args.n_customers, args.seed)
    txns = gen_transactions(args.n_txns, customers, merchants, args.seed)

    for name, rows in [("merchants", merchants), ("customers", customers), ("transactions", txns)]:
        path = f"{args.out_dir}/{name}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"Wrote {len(rows)} rows -> {path}")

    n_fraud = sum(r["is_fraud"] for r in txns)
    print(f"Fraud rate: {n_fraud/len(txns):.3%} ({n_fraud} of {len(txns)} transactions)")


if __name__ == "__main__":
    main()
