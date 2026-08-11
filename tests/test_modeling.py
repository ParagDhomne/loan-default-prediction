import numpy as np
import pandas as pd
import pytest

from loan_default_prediction import predict as predict_module
from loan_default_prediction.predict import (
    load_model,
    load_preprocessor,
    predict_loan,
    predict_new_loan,
)

class MockPreprocessor:
    """Mock preprocessor for testing prediction logic."""

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        return data[["income"]].to_numpy()


class MockModel:
    """Mock model for testing prediction logic."""

    def predict_proba(self, data: np.ndarray) -> np.ndarray:
        return np.array([[0.8, 0.2]])

def test_load_model(tmp_path, monkeypatch) -> None:
    """Test that the XGBoost model can be loaded."""
    model_path = tmp_path / "xgboost.joblib"
    model_path.touch()

    mock_model = MockModel()

    monkeypatch.setattr(
        predict_module,
        "MODEL_PATH",
        model_path,
    )

    monkeypatch.setattr(
        predict_module.joblib,
        "load",
        lambda path: mock_model,
    )

    model = load_model()

    assert model is mock_model
    assert hasattr(model, "predict_proba")

def test_load_preprocessor(tmp_path, monkeypatch) -> None:
    """Test that the preprocessor can be loaded."""
    preprocessor_path = tmp_path / "preprocessor.joblib"
    preprocessor_path.touch()

    mock_preprocessor = MockPreprocessor()

    monkeypatch.setattr(
        predict_module,
        "PREPROCESSOR_PATH",
        preprocessor_path,
    )

    monkeypatch.setattr(
        predict_module.joblib,
        "load",
        lambda path: mock_preprocessor,
    )

    preprocessor = load_preprocessor()

    assert preprocessor is mock_preprocessor
    assert hasattr(preprocessor, "transform")
def test_predict_loan() -> None:
    """Test loan prediction with mock model and preprocessor."""
    model = MockModel()
    preprocessor = MockPreprocessor()

    loan_data = pd.DataFrame(
        {
            "income": [60000],
        }
    )

    probability, prediction = predict_loan(
        model,
        preprocessor,
        loan_data,
    )

    assert isinstance(probability, (float, np.floating))
    assert probability == pytest.approx(0.2)
    assert prediction == 0


def test_predict_new_loan() -> None:
    """Test prediction for a new loan dictionary."""
    model = MockModel()
    preprocessor = MockPreprocessor()

    loan_data = {
        "income": 60000,
    }

    probability, prediction = predict_new_loan(
        model,
        preprocessor,
        loan_data,
    )

    assert probability == pytest.approx(0.2)
    assert prediction == 0


def test_predict_loan_default_threshold() -> None:
    """Test that a probability above the threshold predicts default."""

    class HighRiskModel:
        def predict_proba(self, data: np.ndarray) -> np.ndarray:
            return np.array([[0.2, 0.8]])

    model = HighRiskModel()
    preprocessor = MockPreprocessor()

    loan_data = pd.DataFrame(
        {
            "income": [60000],
        }
    )

    probability, prediction = predict_loan(
        model,
        preprocessor,
        loan_data,
    )

    assert probability == pytest.approx(0.8)
    assert prediction == 1