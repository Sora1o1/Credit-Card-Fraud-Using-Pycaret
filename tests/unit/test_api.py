"""
Unit tests for FastAPI service schemas, auth, predictor, and endpoints.
"""

import asyncio
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException
from pydantic import ValidationError
from starlette.requests import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from api.auth import verify_api_key
from api.config import Settings
from api.main import explain_prediction, health_check, metrics, predict_fraud, predict_fraud_batch, root
from api.models import BatchTransactionRequest, ExplanationMethod, ExplanationRequest, TransactionRequest
from api.predictor import FraudPredictor
from src.training import generate_synthetic_fraud_data, train_and_save


def _make_dummy_request() -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/predict",
        "headers": [],
        "client": ("127.0.0.1", 12345),
    }
    return Request(scope)


def _sample_tx_dict(amount: float = 149.62) -> dict:
    payload = {"time": 100.0, "amount": amount}
    for i in range(1, 29):
        payload[f"v{i}"] = 0.05 * i
    return payload


class TestFraudAPI(unittest.TestCase):
    """Test suite for API components."""

    def test_settings_defaults(self):
        cfg = Settings()
        self.assertEqual(cfg.app_name, "fraud-detection-api")
        self.assertEqual(cfg.max_batch_size, 1000)

    def test_transaction_request_rejects_negative_amount(self):
        payload = _sample_tx_dict(amount=-5.0)
        with self.assertRaises(ValidationError):
            TransactionRequest(**payload)

    def test_verify_api_key_valid_missing_and_invalid(self):
        self.assertEqual(asyncio.run(verify_api_key("dev-key-12345")), "dev-key-12345")

        with self.assertRaises(HTTPException) as ctx_missing:
            asyncio.run(verify_api_key(None))
        self.assertEqual(ctx_missing.exception.status_code, 401)

        with self.assertRaises(HTTPException) as ctx_bad:
            asyncio.run(verify_api_key("wrong-key"))
        self.assertEqual(ctx_bad.exception.status_code, 403)

    def test_predictor_single_batch_and_deterministic_explain(self):
        predictor = FraudPredictor(model_path="./nonexistent_model.pkl")
        predictor.load_model()
        self.assertTrue(predictor.is_model_loaded())
        self.assertTrue(predictor.is_mock)

        tx = _sample_tx_dict(amount=250.0)
        single = predictor.predict_single(tx)
        self.assertIn(single["risk_level"], {"LOW", "MEDIUM", "HIGH", "CRITICAL"})
        self.assertIn(single["decision"], {"APPROVE", "REVIEW", "DECLINE"})
        self.assertGreaterEqual(single["fraud_probability"], 0.0)
        self.assertLessEqual(single["fraud_probability"], 1.0)

        batch = predictor.predict_batch([tx, _sample_tx_dict(amount=1800.0)])
        self.assertEqual(len(batch), 2)
        self.assertGreater(batch[1]["fraud_probability"], batch[0]["fraud_probability"])

        exp1 = predictor.explain_prediction(tx, method="shap", num_features=5)
        exp2 = predictor.explain_prediction(tx, method="shap", num_features=5)
        self.assertEqual(exp1, exp2)
        self.assertEqual(len(exp1["top_features"]), 5)

    def test_predictor_loads_trained_sklearn_artifact(self):
        df = generate_synthetic_fraud_data(n_samples=200, fraud_ratio=0.05, random_state=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "trained.pkl"
            train_and_save(df, output_path=str(model_path), model_type="logistic_regression", n_splits=2)

            predictor = FraudPredictor(model_path=str(model_path))
            predictor.load_model()
            self.assertFalse(predictor.is_mock)

            result = predictor.predict_single(_sample_tx_dict(amount=120.0))
            self.assertIn("fraud_probability", result)
            exp = predictor.explain_prediction(_sample_tx_dict(amount=120.0), num_features=5)
            self.assertEqual(len(exp["top_features"]), 5)

    def test_fastapi_route_handlers(self):
        from api import main as api_main

        api_main.predictor.load_model()
        req = _make_dummy_request()
        tx_model = TransactionRequest(**_sample_tx_dict())

        root_res = asyncio.run(root())
        self.assertEqual(root_res["status"], "running")

        health_res = asyncio.run(health_check())
        self.assertEqual(health_res.status, "healthy")
        self.assertTrue(health_res.model_loaded)

        metrics_res = asyncio.run(metrics())
        self.assertEqual(metrics_res.status_code, 200)

        pred_res = asyncio.run(predict_fraud(req, tx_model, api_key="dev-key-12345"))
        self.assertGreaterEqual(pred_res.risk_score, 0.0)

        batch_req = BatchTransactionRequest(transactions=[tx_model, tx_model])
        batch_res = asyncio.run(predict_fraud_batch(req, batch_req, api_key="dev-key-12345"))
        self.assertEqual(batch_res.total_processed, 2)

        exp_req = ExplanationRequest(transaction=tx_model, method=ExplanationMethod.LIME, num_features=5)
        exp_res = asyncio.run(explain_prediction(req, exp_req, api_key="dev-key-12345"))
        self.assertEqual(len(exp_res.top_features), 5)
        self.assertEqual(exp_res.method, ExplanationMethod.LIME)


if __name__ == "__main__":
    unittest.main()
