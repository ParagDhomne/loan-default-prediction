from pathlib import Path

import joblib
from loguru import logger
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import typer

from loan_default_prediction.config import (
    PREPROCESSOR_PATH,
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
)

app = typer.Typer()


def load_processed_data(file_path: Path) -> pd.DataFrame:
    logger.info(f"Loading processed dataset from: {file_path}")

    if not file_path.exists():
        logger.error(f"Processed dataset not found: {file_path}")
        raise FileNotFoundError(f"Processed dataset not found: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        logger.exception(f"Failed to load processed dataset: {e}")
        raise

    logger.success("Processed dataset loaded successfully.")
    logger.info(f"Processed dataset shape: {df.shape}")

    return df


def split_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    logger.info("Splitting features and target...")

    if TARGET_COLUMN not in df.columns:
        logger.error(f"Target column '{TARGET_COLUMN}' not found.")
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found.")

    X = df.drop(columns=[TARGET_COLUMN])

    y = df[TARGET_COLUMN]

    logger.info(f"Features shape: {X.shape}")
    logger.info(f"Target shape: {y.shape}")

    logger.success("Features and target split successfully.")

    return X, y

def identify_feature_types(
    df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    logger.info("Identifying numerical and categorical features...")

    numerical_features = list(
        df.select_dtypes(include="number").columns
    )

    categorical_features = list(
        df.select_dtypes(
            include=["object", "string", "category"]
        ).columns
    )

    if not numerical_features:
        logger.warning("No numerical features found.")

    if not categorical_features:
        logger.warning("No categorical features found.")

    logger.info(
        f"Numerical features ({len(numerical_features)}): "
        f"{numerical_features}"
    )

    logger.info(
        f"Categorical features ({len(categorical_features)}): "
        f"{categorical_features}"
    )

    logger.success(
        "Feature identification completed successfully."
    )

    return numerical_features, categorical_features

def create_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    logger.info("Creating preprocessing pipeline...")

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
        ]
    )

    preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numerical_pipeline,
            numerical_features,
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features,
        ),
    ],
    remainder="drop",
    )

    logger.success("Preprocessing pipeline created successfully.")

    return preprocessor


def preprocess_features(
    X: pd.DataFrame,
    preprocessor: ColumnTransformer,
    fit: bool = True,
) -> np.ndarray:
    logger.info("Preprocessing features...")

    try:
        if fit:
            X_processed = preprocessor.fit_transform(X)
        else:
            X_processed = preprocessor.transform(X)
    except Exception as e:
        logger.exception(f"Failed to preprocess features: {e}")
        raise

    logger.success("Features preprocessed successfully.")
    logger.info(f"Processed features shape: {X_processed.shape}")

    return X_processed


def save_preprocessor(
    preprocessor: ColumnTransformer,
    output_path: Path,
) -> None:
    logger.info(f"Saving preprocessor to: {output_path}")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:
        joblib.dump(
            preprocessor,
            output_path,
        )
    except Exception as e:
        logger.exception(
            f"Failed to save preprocessor: {e}"
        )
        raise

    logger.success("Preprocessor saved successfully.")
    logger.info(f"Saved file: {output_path}")

@app.command()
def main():
    logger.info("Starting feature engineering pipeline...")

    df = load_processed_data(PROCESSED_DATA_PATH)

    X, _ = split_features_target(df)

    numerical_features, categorical_features = (
    identify_feature_types(X)
    )

    preprocessor = create_preprocessor(
    numerical_features,
    categorical_features,
    )

    preprocess_features(
        X,
        preprocessor,
    )
    
    save_preprocessor(
    preprocessor,
    PREPROCESSOR_PATH,
    )

    logger.success(
    "Feature engineering pipeline completed successfully."
    )


if __name__ == "__main__":
    app()