"""Complaint categories and the keyword rules used to weakly label them.

The categories were drafted from reading a few hundred 1-2 star reviews, then checked
against the BERTopic clusters (notebook 04) to see nothing big was missing. The rules are
deliberately written to be *precise* rather than complete: they produce training labels,
and the classifier trained on them is supposed to pick up the reviews the rules miss.
A review can belong to several categories.
"""
import re

CATEGORIES = {
    "payment_failed": "Payment failed, pending, or money debited but not received",
    "refund": "Refund or money-back not received",
    "cashback_rewards": "Cashback, rewards, scratch cards, offers, vouchers",
    "login_kyc_account": "Login, OTP, registration/onboarding, KYC, SIM verification, account blocked",
    "app_bugs_performance": "Slow, crashing, freezing, not opening, broken feature after update",
    "customer_support": "Customer care unreachable or useless, AI chatbot",
    "fraud_scam": "Fraud, scam, money stolen, unauthorised transactions",
    "charges_autopay_ads": "Extra fees (recharge/platform fee), unwanted autopay deductions, ads, spam",
}
CATEGORY_NAMES = list(CATEGORIES)

_RULES = {
    "payment_failed": [
        r"payment(s)? (is |was |got |keeps? )?(fail|failed|failing|declin|stuck|pending|not (done|going|complete|successful|success))",
        r"transaction(s)? (is |was |got )?(fail|failed|failing|declin|stuck|pending)",
        r"(fail|failed|pending|stuck|unsuccessful) (payment|transaction|txn)",
        r"(money|amount|paisa|paise|rs\.?|rupees?|₹ ?\d*) (is |was |got |has been |have been )?(debit|deduct|cut|kat|kat gay|kat gya)",
        r"(debited|deducted) (but|and) (not|never)",
        r"not (credited|received) (to|in|by) (the )?(receiver|merchant|beneficiary|account|my account)",
        r"\bpaisa (kat|cut)", r"\bpaise (kat|cut)", r"\bkat (gaya|gya|gye|gaye)\b",
        r"payment (nahi|nhi|nahin) (ho|hua|ja)", r"(server|bank server) (is )?(down|error|issue|busy)",
        r"\bpayment (error|issue|problem)", r"unable to (make|do|send) (a |any )?(payment|transaction)s?",
        r"can'?t (make|do|send) (a |any )?(payments?|transactions?|money)",
        r"(limit|risk) (exceeded|policy)", r"\bupi (is )?not working\b", r"\bpending\b",
        r"(not|unable to|can'?t|cannot) (able to )?(send|receive|transfer|deposit) (any |the )?(money|amount|payment)",
        r"(money|amount|payment) (is |was )?not (received|credited|reflect|transferred|sent)",
        r"receiv(e|ing) money", r"पैसे? ?(काट|कट)",
    ],
    "refund": [
        r"\brefund", r"\brifund", r"\brefand", r"money back", r"(paisa|paise|amount) (wapas|vapas|vapis|back)",
        r"(wapas|vapas) (nahi|nhi|nahin)", r"\breversal\b", r"(not|never) (been )?(reversed|returned)",
        r"रिफंड", r"वापस",
    ],
    "cashback_rewards": [
        r"cash ?back", r"cash ?bak", r"\breward", r"scratch ?card", r"\boffers?\b", r"\bvouchers?\b",
        r"\bcoupons?\b", r"\breferr?al\b", r"\brefer\b", r"\breference (money|bonus|amount)", r"\bpoints\b",
        r"\bmilenge\b", r"कैशबैक",
    ],
    "login_kyc_account": [
        r"\blog ?in\b", r"\blogin", r"\bsign ?in\b", r"\botp\b", r"\bkyc\b", r"\bregist", r"onboard", r"\bunboard",
        r"verif(y|ication|ied)", r"\bsim\b", r"mobile data", r"account (is |got |has been |was )?(block|blocked|freez|frozen|suspend|close|deactivat)",
        r"\b(upi )?pin\b", r"link(ing)? (my |the )?bank", r"bank (account )?(not )?link", r"\bdevice binding\b",
        r"aadhaa?r", r"\bpan card\b", r"\bmin(i|imum)? ?kyc\b", r"sign ?up", r"read (the )?sms", r"\bsms\b",
        r"\bwi-?fi\b", r"can'?t (on)?board", r"no account found", r"लॉगिन", r"ओटीपी", r"केवाईसी",
    ],
    "app_bugs_performance": [
        r"\bslow", r"\bcrash", r"\bhang", r"\bfreez", r"\blag(s|gy|ging)?\b", r"\bbugs?\b", r"\bbuggy\b", r"\bglitch",
        r"not (opening|open|loading|load|responding|working properly)", r"(doesn'?t|does not|won'?t|didn'?t) open",
        r"(open|khul) (hi )?(nahi|nhi|nahin)", r"\bkhulta", r"\bloading\b", r"after (the )?(latest |new |recent )?update",
        r"(latest|new|recent) update", r"\bscreenshot", r"(share|sharing) (receipt|screenshot|transaction|payment)",
        r"\bstuck\b", r"\berror\b", r"\bblank screen\b", r"\bkeeps? (closing|crashing|logging)",
        r"(qr|scanner|scan)\b.{0,20}(not|isn'?t|doesn'?t) work",
        r"\bnot work(ing|s)?\b", r"(isn'?t|doesn'?t|is not|does not) work", r"automatically clos", r"\bbuffering",
        r"network (issue|problem|error)", r"not compatible", r"\bleg (issue|problem)", r"(band|back) ho (jata|raha|rha|jati)",
        r"\bon (nahi|nhi) ho", r"harmful app", r"security (check|alert|alart|issue|warning)", r"\bupdate\b",
    ],
    "customer_support": [
        r"customer (care|support|service)", r"\bcustomer ?care\b", r"\bhelp ?line\b", r"\bsupport (team|is|was|does)",
        r"no (one|body) (is )?(respond|reply|help)", r"no response", r"\bchat ?bot\b", r"\bai (support|chat|bot|assistant)",
        r"(raised|raise) (a )?(complaint|ticket|query)", r"\bticket", r"(call|contact) (center|centre|support)",
        r"talk to (a )?(human|person|executive|agent)", r"\bexecutive\b",
    ],
    "fraud_scam": [
        r"\bfraud", r"\bfroud", r"\bfrod\b", r"\bscam", r"\bcheat", r"\bchor\b", r"\bthie(f|ves)\b", r"\bstole",
        r"\bhack", r"unauthori[sz]ed", r"without my (permission|consent|knowledge)", r"\bdhokha", r"\bloot",
    ],
    "charges_autopay_ads": [
        r"auto ?pay", r"auto ?debit", r"mandate", r"ऑटो ?पे",
        r"\bcharg(e|es|ed|ing)\b", r"\bfees?\b", r"platform fee", r"convenience fee", r"processing fee", r"extra (money|amount|rs)",
        r"\bads?\b", r"advertis", r"\bspam", r"too many notifications?", r"\bnotifications?\b",
        r"recharge .{0,25}(more|extra|costly|expensive|jyada|zyada|jada)",
    ],
}
_COMPILED = {c: re.compile("|".join(f"(?:{p})" for p in pats), re.IGNORECASE) for c, pats in _RULES.items()}


def rule_labels(text):
    """Set of categories whose keywords appear in the text."""
    if not isinstance(text, str):
        return set()
    return {c for c, rx in _COMPILED.items() if rx.search(text)}


def label_matrix(texts):
    import numpy as np
    return np.array([[c in rule_labels(t) for c in CATEGORY_NAMES] for t in texts], dtype=int)
