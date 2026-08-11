from fastapi.testclient import TestClient

from loan_default_prediction import api


client = TestClient(api.app)


def test_home() -> None:
    """Test the API health/root endpoint."""
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Loan Default Prediction API is running."
    }


def test_predict(monkeypatch) -> None:
    """Test the prediction endpoint."""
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


def test_predict_validation_error() -> None:
    """Test validation when a required field is missing."""
    payload = {
        "ID": 100001,
        "year": 2020,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422