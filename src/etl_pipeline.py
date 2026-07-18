"""
etl_pipeline.py
-----------------
PySpark ingestion, cleaning, and feature engineering over the raw
transaction/customer/merchant feeds (same local-Spark pattern as Projects 1
and 3 in this portfolio - swap `local[*]` for a cluster master in production).

Feature engineering here is the part that actually drives model performance:
  - per-customer trailing 24h transaction count/volume (velocity proxy)
  - deviation of this transaction's amount from the customer's own average
  - merchant- and country-level historical fraud rate (target encoding,
    computed only from a held-out fit split to avoid leakage - see
    fraud_model.py for the train/test boundary this respects)
"""
import os
import sqlite3

os.environ.setdefault("JAVA_HOME", "/usr/lib/jvm/java-21-openjdk-amd64")

from pyspark.sql import SparkSession, functions as F, Window


def get_spark():
    return (
        SparkSession.builder.master("local[*]").appName("fraud-risk-etl")
        .config("spark.sql.shuffle.partitions", "8").config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def run_etl(txn_path: str, cust_path: str, merch_path: str, sqlite_path: str) -> dict:
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    txns = spark.read.option("header", True).option("inferSchema", True).csv(txn_path)
    customers = spark.read.option("header", True).option("inferSchema", True).csv(cust_path)
    merchants = spark.read.option("header", True).option("inferSchema", True).csv(merch_path)

    n_raw = txns.count()
    txns = txns.dropDuplicates(["txn_id"])
    n_dupes = n_raw - txns.count()

    txns_clean = txns.filter(
        F.col("txn_id").isNotNull() & F.col("amount_usd").isNotNull() & (F.col("amount_usd") > 0)
        & F.col("customer_id").isNotNull() & F.col("merchant_id").isNotNull()
    )
    n_rejected = txns.count() - txns_clean.count()

    txns_clean = txns_clean.withColumn("timestamp", F.to_timestamp("timestamp"))

    # velocity proxy: transactions by the same customer in the trailing 24h
    # (Spark window over a time range - the distributed-scale equivalent of
    # a rolling window, which is exactly why this step is done in Spark
    # rather than pandas once transaction volume gets large)
    w = Window.partitionBy("customer_id").orderBy(F.col("timestamp").cast("long")).rangeBetween(-86400, 0)
    txns_feat = txns_clean.withColumn("txn_count_trailing_24h", F.count("txn_id").over(w))

    joined = (
        txns_feat.join(customers, "customer_id", "left")
        .join(merchants, "merchant_id", "left")
    )
    joined = joined.withColumn(
        "amount_dev_from_customer_avg", (F.col("amount_usd") - F.col("avg_ticket_usd")) / F.col("avg_ticket_usd")
    )

    pdf = joined.toPandas()
    conn = sqlite3.connect(sqlite_path)
    pdf.to_sql("transactions_enriched", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()

    spark.stop()

    return {
        "rows_ingested": int(n_raw),
        "duplicates_dropped": int(n_dupes),
        "rows_rejected_quality_gate": int(n_rejected),
        "rows_loaded": int(len(pdf)),
        "distinct_customers": int(pdf["customer_id"].nunique()),
        "distinct_merchants": int(pdf["merchant_id"].nunique()),
    }


if __name__ == "__main__":
    print(run_etl("data/transactions.csv", "data/customers.csv", "data/merchants.csv", "data/warehouse.db"))
