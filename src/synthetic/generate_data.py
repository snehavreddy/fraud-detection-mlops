"""Generate clearly labelled, realistic-shaped IEEE-CIS-like synthetic data."""
from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_data(
    rows: int = 30000,
    seed: int = 42,
    output: str = "data/synthetic",
) -> Path:
    """Create synthetic transaction and identity CSVs; values are not Kaggle observations."""
    rng = np.random.default_rng(seed)
    amount = np.clip(rng.lognormal(3.8, 1.1, rows), 1, 5000)
    hour = rng.integers(0, 24, rows)
    card = rng.integers(1, 7, rows)
    device = rng.choice(["desktop", "mobile", "tablet", None], rows, p=[.42, .43, .08, .07])
    email = rng.choice(["gmail.com", "yahoo.com", "outlook.com", None], rows)
    risk = -5.1 + .0008 * amount + .75 * (hour < 5) + .45 * (card == 6) + .65 * pd.isna(device)
    probability = 1 / (1 + np.exp(-risk))
    fraud = rng.binomial(1, probability)
    transaction = pd.DataFrame({
        "TransactionID": np.arange(1, rows + 1), "TransactionDT": np.arange(rows) * 86400 // 100,
        "TransactionAmt": amount, "ProductCD": rng.choice(list("WCRHS"), rows),
        "card4": rng.choice(["visa", "mastercard", "discover", None], rows),
        "card6": rng.choice(["debit", "credit", None], rows), "card1": card,
        "addr1": rng.choice([100, 200, 300, None], rows), "dist1": rng.exponential(50, rows),
        "P_emaildomain": email, "DeviceType": device, "isFraud": fraud,
    })
    identity = pd.DataFrame({"TransactionID": transaction.TransactionID,
                             "id_01": rng.normal(0, 1, rows),
                             "id_02": rng.normal(1000, 300, rows),
                             "DeviceInfo": device})
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    transaction.to_csv(destination / "synthetic_transaction.csv", index=False)
    identity.to_csv(destination / "synthetic_identity.csv", index=False)
    (destination / "SYNTHETIC_DATA_ONLY.txt").write_text(
        (
            "Synthetic generated data. Not IEEE-CIS/Kaggle observations. "
            "Never mix with real results.\n"
        ),
        encoding="utf-8",
    )
    return destination / "synthetic_transaction.csv"

if __name__ == "__main__":
    generate_synthetic_data()
