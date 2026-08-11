from pathlib import Path

from loguru import logger
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from loan_default_prediction.config import (
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def load_normal_data(file_path: Path) -> pd.DataFrame:
    logger.info("Loading processed dataset...")

    df = pd.read_csv(file_path)

    mask = (
        (df["credit_type"] == "EQUI")
        | (df["Security_Type"] == "Indriect")
        | (df["age"].isna())
        | (df["submission_of_application"].isna())
    )

    normal_df = df.loc[~mask].copy()

    logger.info(f"Original rows: {len(df)}")
    logger.info(f"Removed suspicious rows: {mask.sum()}")
    logger.info(f"Normal rows: {len(normal_df)}")

    return normal_df


def prepare_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COLUMN, "ID"])
    y = df[TARGET_COLUMN]

    return X, y


def create_preprocessor(
    X: pd.DataFrame,
) -> ColumnTransformer:
    numerical_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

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
                SimpleImputer(
                    strategy="most_frequent",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ]
    )


def evaluate_model(
    name: str,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
) -> dict[str, float]:
    logger.info(f"Training {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_probability = model.predict_proba(X_test)[:, 1]
    else:
        y_probability = None

    results = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }

    if y_probability is not None:
        results["roc_auc"] = roc_auc_score(
            y_test,
            y_probability,
        )

    logger.success(f"{name} completed.")

    return results


def main():
    logger.info(
        "Starting leakage diagnostic experiment..."
    )

    df = load_normal_data(
        PROCESSED_DATA_PATH
    )

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    logger.info(
        f"Training rows: {len(X_train)}"
    )
    logger.info(
        f"Testing rows: {len(X_test)}"
    )

    preprocessor = create_preprocessor(X)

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
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    results = []

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        result = evaluate_model(
            name,
            pipeline,
            X_train,
            X_test,
            y_train,
            y_test,
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    logger.info(
        f"\nNormal-population model comparison:\n"
        f"{results_df.to_string(index=False)}"
    )

    logger.success(
        "Leakage diagnostic experiment completed."
    )


if __name__ == "__main__":
    main()