import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from upi.data import language, mask_pii  # noqa: E402
from upi.taxonomy import CATEGORY_NAMES, rule_labels  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_pii_is_masked():
    text = "sent 500 to ramesh.k@ybl from 9876543210, mail me at abc.def@gmail.com, UTR 412345678901"
    out = mask_pii(text)
    assert "9876543210" not in out and "ybl" not in out and "gmail" not in out and "412345678901" not in out
    assert "<phone>" in out and "<upi_id>" in out and "<email>" in out and "<long_number>" in out


def test_normal_text_and_amounts_survive_masking():
    text = "Rs 2000 debited on 12/11/2026 but not credited, version 4.0.29"
    assert mask_pii(text) == text


def test_language_tags():
    assert language("money debited but not received") == "english"
    assert language("paisa kat gaya lekin mila nahi") == "hinglish"
    assert language("nice app but thoda slow hai") == "hinglish"
    assert language("very good aap") == "english"          # 'aap' here means 'app'
    assert language("बहुत घटिया ऐप है") == "devanagari"
    assert language("👍👍👍") == "emoji_only"


def test_rules_cover_english_and_hinglish():
    assert "payment_failed" in rule_labels("Amount debited but not credited to receiver")
    assert "payment_failed" in rule_labels("mera paisa kat gaya")
    assert "refund" in rule_labels("refund abhi tak nahi aaya")
    assert "cashback_rewards" in rule_labels("cashback nahi mila")
    assert "login_kyc_account" in rule_labels("We are unable to onboard you at this time")
    assert "app_bugs_performance" in rule_labels("app is not opening after update")
    assert rule_labels("worst app ever") == set()


def test_gold_file_is_valid():
    gold = pd.read_csv(ROOT / "data" / "labels" / "gold_300.csv")
    assert len(gold) == 300 and gold["reviewId"].is_unique
    assert (gold["score"] <= 2).all()
    used = set(gold["labels"].dropna().str.split(";").explode())
    assert used <= set(CATEGORY_NAMES)
