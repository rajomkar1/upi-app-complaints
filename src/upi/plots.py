"""Shared plot style so every figure looks the same."""
from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"

# one fixed colour per app, used in every chart
APP_COLORS = {"PhonePe": "#257de0", "Google Pay": "#f47230", "Paytm": "#00b894", "BHIM": "#6a4ce2"}
CATEGORY_LABELS = {
    "payment_failed": "Payment failed / stuck",
    "refund": "Refund",
    "cashback_rewards": "Cashback & rewards",
    "login_kyc_account": "Login, KYC, account",
    "app_bugs_performance": "Bugs & performance",
    "customer_support": "Customer support",
    "fraud_scam": "Fraud / scam",
    "charges_autopay_ads": "Charges, autopay, ads",
}


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b0b0b0",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
        "lines.linewidth": 2, "legend.frameon": False, "font.size": 10,
    })


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
