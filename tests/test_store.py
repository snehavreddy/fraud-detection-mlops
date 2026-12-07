"""SQLite persistence tests."""
from src.database.prediction_store import PredictionStore


def test_store_roundtrip(tmp_path):
    """Stored prediction appears in history and summary."""
    store = PredictionStore(str(tmp_path / "p.db"))
    store.add({"fraud_probability": .8, "predicted_class": 1}, {"TransactionAmt": 3}, 4.2)
    assert store.summary()["total_transactions"] == 1
    assert store.recent()[0]["predicted_class"] == 1
