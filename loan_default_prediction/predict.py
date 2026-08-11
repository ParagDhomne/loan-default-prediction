from pathlib import Path

import joblib
from loguru import logger
import pandas as pd

from loan_default_prediction.config import XGBOOST_THRESHOLD

MODEL_DIR = Path("models")

MODEL_PATH = MODEL_DIR / "xgboost.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

def load_model():
    logger.info("Loading XGBoost model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    logger.success("XGBoost model loaded successfully.")

    return model

def load_preprocessor():
    logger.info("Loading preprocessor...")

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessor not found: {PREPROCESSOR_PATH}"
        )

    preprocessor = joblib.load(PREPROCESSOR_PATH)

    logger.success(
        "Preprocessor loaded successfully."
    )

    return preprocessor


def predict_loan(
    model,
    preprocessor,
    loan_data,
) -> tuple[float, int]:
    logger.info("Generating loan prediction...")

    try:
        processed_data = preprocessor.transform(
            loan_data
        )

        probability = model.predict_proba(
            processed_data
        )[:, 1][0]

        prediction = int(
            probability >= XGBOOST_THRESHOLD
        )

    except Exception as e:
        logger.exception(
            f"Prediction failed: {e}"
        )
        raise

    logger.success("Loan prediction generated successfully.")

    return probability, prediction

def predict_new_loan(
    model,
    preprocessor,
    loan_data: dict,
) -> tuple[float, int]:
    """Predict default probability for a new loan."""

    loan_df = pd.DataFrame([loan_data])

    return predict_loan(
        model,
        preprocessor,
        loan_df,
    )