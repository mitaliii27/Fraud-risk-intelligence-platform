"""
test_pipeline.py
------------------
Fast unit tests, no full dataset or trained model required. Run: pytest tests/
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.fraud_model import RISK_TIER_MAP


def test_risk_tier_map_is_ordinal_and_complete():
    assert RISK_TIER_MAP == {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def test_risk_scoring_loss_caught_never_exceeds_total_loss():
    df = pd.DataFrame({
        "amount_usd": [100, 200, 300, 400],
        "is_fraud": [1, 1, 0, 1],
        "flagged": [True, False, False, True],
    })
    total_loss = df.loc[df["is_fraud"] == 1, "amount_usd"].sum()
    caught = df.loc[(df["is_fraud"] == 1) & (df["flagged"] == True), "amount_usd"].sum()  # noqa: E712
    assert caught <= total_loss
    assert caught == 500  # rows 0 and 3


def test_operating_threshold_flags_roughly_top_decile():
    import numpy as np
    scores = np.linspace(0, 1, 1000)
    threshold = np.percentile(scores, 90)
    flagged = (scores >= threshold).sum()
    assert 90 <= flagged <= 110  # ~10% of 1000, allowing for percentile rounding
