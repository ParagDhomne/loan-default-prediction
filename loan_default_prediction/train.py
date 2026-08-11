from pathlib import Path

import joblib
from loguru import logger
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
import typer
from xgboost import XGBClassifier

from loan_default_prediction.config import (
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    XGBOOST_THRESHOLD,
)
from loan_default_prediction.features import (
    create_preprocessor,
    identify_feature_types,
)

# Features identified as leakage / leakage proxies
LEAKAGE_FEATURES = [
    "Interest_rate_spread",
    "Upfront_charges",
    "rate_of_interest",
    "credit_type",
    "construction_type",
    "Secured_by",
    "Security_Type",
    "age",
    "submission_of_application",
]

MODEL_DIR = Path("models")


def load_data(file_path: Path) -> pd.DataFrame:
    """Load processed dataset."""
    logger.info(f"Loading dataset from: {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    logger.success("Dataset loaded successfully.")
    logger.info(f"Dataset shape: {df.shape}")

    return df


def prepare_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Remove leakage features and separate features from target."""

    logger.info("Preparing dataset...")

    missing_features = [
        feature
        for feature in LEAKAGE_FEATURES
        if feature not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Leakage features not found: {missing_features}"
        )

    df = df.drop(columns=LEAKAGE_FEATURES)

    logger.info(
        f"Removed {len(LEAKAGE_FEATURES)} leakage features."
    )

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found."
        )

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target shape: {y.shape}")

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Split data into training and testing sets."""

    logger.info("Splitting data into train and test sets...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info(f"Training features: {X_train.shape}")
    logger.info(f"Testing features: {X_test.shape}")
    logger.info(f"Training target: {y_train.shape}")
    logger.info(f"Testing target: {y_test.shape}")

    logger.success("Train-test split completed.")

    return X_train, X_test, y_train, y_test


def preprocess_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
):
    """Fit preprocessing on training data and transform both datasets."""

    logger.info("Creating preprocessing pipeline...")

    numerical_features, categorical_features = (
        identify_feature_types(X_train)
    )

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    logger.info("Fitting preprocessor on training data...")

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    logger.success("Preprocessing completed.")

    logger.info(
        f"Processed training shape: {X_train_processed.shape}"
    )
    logger.info(
        f"Processed testing shape: {X_test_processed.shape}"
    )

    return X_train_processed, X_test_processed, preprocessor


def train_models(
    X_train_processed,
    y_train: pd.Series,
) -> dict:
    """Train Logistic Regression, Random Forest and XGBoost."""

    logger.info("Training models...")

    models = {
        "Logistic Regression": LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }

    trained_models = {}

    for name, model in models.items():
        logger.info(f"Training {name}...")

        model.fit(
            X_train_processed,
            y_train,
        )

        trained_models[name] = model

        logger.success(
            f"{name} trained successfully."
        )

    return trained_models


def tune_xgboost(
    X_train_processed,
    y_train,
) -> XGBClassifier:
    logger.info("Tuning XGBoost model...")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        n_jobs=-1,
    )

    model.fit(
        X_train_processed,
        y_train,
    )

    logger.success("Tuned XGBoost trained successfully.")

    return model


def evaluate_models(
    models: dict,
    X_test_processed,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Evaluate all trained models."""

    logger.info("Evaluating models...")

    results = []

    for name, model in models.items():
        logger.info(f"Evaluating {name}...")

        y_pred = model.predict(X_test_processed)
        y_probability = model.predict_proba(
            X_test_processed
        )[:, 1]

        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(
                    y_test,
                    y_pred,
                ),
                "precision": precision_score(
                    y_test,
                    y_pred,
                    zero_division=0,
                ),
                "recall": recall_score(
                    y_test,
                    y_pred,
                    zero_division=0,
                ),
                "f1_score": f1_score(
                    y_test,
                    y_pred,
                    zero_division=0,
                ),
                "roc_auc": roc_auc_score(
                    y_test,
                    y_probability,
                ),
            }
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="f1_score",
        ascending=False,
    ).reset_index(drop=True)

    logger.info(
        f"\nModel comparison:\n"
        f"{results_df.to_string(index=False)}"
    )

    logger.success("Model evaluation completed.")

    return results_df


def evaluate_thresholds(
    model,
    X_test_processed,
    y_test,
) -> pd.DataFrame:
    logger.info("Evaluating XGBoost classification thresholds...")

    probabilities = model.predict_proba(
        X_test_processed
    )[:, 1]

    thresholds = [
        0.50,
        0.45,
        0.40,
        0.35,
        0.30,
        0.25,
    ]

    results = []

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append(
            {
                "threshold": threshold,
                "precision": precision_score(
                    y_test,
                    predictions,
                ),
                "recall": recall_score(
                    y_test,
                    predictions,
                ),
                "f1_score": f1_score(
                    y_test,
                    predictions,
                ),
            }
        )

    results_df = pd.DataFrame(results)

    logger.info(
        f"\nThreshold comparison:\n{results_df}"
    )

    return results_df


def evaluate_best_model(
    model,
    X_test_processed,
    y_test: pd.Series,
) -> None:
    """Print detailed evaluation for the best model."""

    probabilities = model.predict_proba(
    X_test_processed
    )[:, 1]

    y_pred = (
    probabilities >= XGBOOST_THRESHOLD
    ).astype(int)
    
    logger.info(
        f"\nConfusion Matrix:\n"
        f"{confusion_matrix(y_test, y_pred)}"
    )

    logger.info(
        f"\nClassification Report:\n"
        f"{classification_report(y_test, y_pred)}"
    )


def save_models(
    models: dict,
    preprocessor,
) -> None:
    """Save trained models and preprocessor."""

    logger.info("Saving models...")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_paths = {
        "Logistic Regression": (
            MODEL_DIR / "logistic_regression.joblib"
        ),
        "Random Forest": (
            MODEL_DIR / "random_forest.joblib"
        ),
        "XGBoost": (
            MODEL_DIR / "xgboost.joblib"
        ),
    }

    for name, model in models.items():
        path = model_paths[name]

        joblib.dump(
            model,
            path,
        )

        logger.success(
            f"{name} saved to: {path}"
        )

    preprocessor_path = (
        MODEL_DIR / "preprocessor.joblib"
    )

    joblib.dump(
        preprocessor,
        preprocessor_path,
    )

    logger.success(
        f"Preprocessor saved to: {preprocessor_path}"
    )


def main():
    """Run the complete model training pipeline."""

    logger.info(
        "Starting model training pipeline..."
    )

    # 1. Load data
    df = load_data(
        PROCESSED_DATA_PATH
    )

    # 2. Remove leakage features
    #    and separate X / y
    X, y = prepare_data(df)

    # 3. Train-test split
    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = split_data(X, y)

    # 4. Preprocessing
    (
        X_train_processed,
        X_test_processed,
        preprocessor,
    ) = preprocess_data(
        X_train,
        X_test,
    )

    # 5. Train all models
    models = train_models(
        X_train_processed,
        y_train,
    )

    tuned_xgb = tune_xgboost(
    X_train_processed,
    y_train,
    )

    # 6. Evaluate all models
    results = evaluate_models(
        models,
        X_test_processed,
        y_test,
    )

    xgb_model = models["XGBoost"]

    threshold_results = evaluate_thresholds(
    xgb_model,
    X_test_processed,
    y_test,
    )

    logger.info(
    f"\nFinal threshold results:\n{threshold_results}"
    )

    tuned_xgb_results = evaluate_models(
        {"Tuned XGBoost": tuned_xgb},
        X_test_processed,
        y_test,
    )

    logger.info(
        f"\nTuned XGBoost results:\n{tuned_xgb_results}"
    )

    # Use tuned XGBoost as the final model
    models["XGBoost"] = tuned_xgb

    best_model = models["XGBoost"]

    evaluate_best_model(
        best_model,
        X_test_processed,
        y_test,
    )

    # 7. Save models
    save_models(
        models,
        preprocessor,
    )

    # 7. Save models
    save_models(
        models,
        preprocessor,
    )

    logger.info(
        f"\nFinal model comparison:\n"
        f"{results.to_string(index=False)}"
    )

    logger.success(
        "Model training pipeline completed."
    )


if __name__ == "__main__":
    typer.run(main)