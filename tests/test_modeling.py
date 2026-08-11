import numpy as np
import pandas as pd
import pytest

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


def test_load_model() -> None:
    """Test that the XGBoost model can be loaded."""
    model = load_model()

    assert model is not None
    assert hasattr(model, "predict_proba")


def test_load_preprocessor() -> None:
    """Test that the preprocessor can be loaded."""
    preprocessor = load_preprocessor()

    assert preprocessor is not None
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