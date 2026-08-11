import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def api_client(monkeypatch):
    """Create a test client without requiring trained model files."""

    monkeypatch.setattr(
        "loan_default_prediction.predict.load_model",
        lambda: object(),
    )

    monkeypatch.setattr(
        "loan_default_prediction.predict.load_preprocessor",
        lambda: object(),
    )

    import loan_default_prediction.api as api

    importlib.reload(api)

    return TestClient(api.app), api


def test_home(api_client) -> None:
    """Test the API health/root endpoint."""
    client, _ = api_client

    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Loan Default Prediction API is running."
    }


def test_predict(api_client, monkeypatch) -> None:
    """Test the prediction endpoint."""
    client, api = api_client

    def mock_predict_new_loan(model, preprocessor, loan_data):
        assert "co-applicant_credit_type" in loan_data
        assert "co_applicant_credit_type" not in loan_data

        return 0.1078, 0

    monkeypatch.setattr(
        api,
        "predict_new_loan",
        mock_predict_new_loan,
    )

    payload = {
        "ID": 100001,
        "year": 2020,
        "loan_limit": "cf",
        "Gender": "Male",
        "approv_in_adv": "nopre",
        "loan_type": "type1",
        "loan_purpose": "p1",
        "Credit_Worthiness": "l1",
        "open_credit": "nopc",
        "business_or_commercial": "nob/c",
        "loan_amount": 200000,
        "term": 360,
        "property_value": 250000,
        "income": 60000,
        "Credit_Score": 700,
        "co_applicant_credit_type": "CIB",
        "LTV": 80,
        "dtir1": 35,
        "Neg_ammortization": "not_neg",
        "interest_only": "not_int",
        "lump_sum_payment": "not_lps",
        "occupancy_type": "pr",
        "total_units": "1U",
        "Region": "North",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "default_probability": 0.1078,
        "prediction": "No Default",
    }


def test_predict_validation_error(api_client) -> None:
    """Test validation when a required field is missing."""
    client, _ = api_client

    payload = {
        "ID": 100001,
        "year": 2020,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422