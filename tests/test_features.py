from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from loan_default_prediction.features import (
    create_preprocessor,
    identify_feature_types,
    load_processed_data,
    preprocess_features,
    save_preprocessor,
    split_features_target,
)


def test_load_processed_data(tmp_path: Path) -> None:
    """Test loading a valid processed dataset."""
    file_path = tmp_path / "processed.csv"

    expected_df = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "income": [50000, 60000, 70000],
            "Status": [0, 1, 0],
        }
    )

    expected_df.to_csv(file_path, index=False)

    actual_df = load_processed_data(file_path)

    pd.testing.assert_frame_equal(actual_df, expected_df)


def test_load_processed_data_file_not_found(tmp_path: Path) -> None:
    """Test loading a missing processed dataset."""
    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Processed dataset not found"):
        load_processed_data(file_path)


def test_split_features_target() -> None:
    """Test splitting features and target."""
    df = pd.DataFrame(
        {
            "income": [50000, 60000, 70000],
            "Credit_Score": [650, 700, 750],
            "Status": [0, 1, 0],
        }
    )

    X, y = split_features_target(df)

    assert "Status" not in X.columns
    assert list(X.columns) == ["income", "Credit_Score"]
    assert y.name == "Status"
    assert y.tolist() == [0, 1, 0]


def test_split_features_target_missing_target() -> None:
    """Test that a missing target column raises ValueError."""
    df = pd.DataFrame(
        {
            "income": [50000, 60000],
            "Credit_Score": [650, 700],
        }
    )

    with pytest.raises(ValueError, match="Target column"):
        split_features_target(df)


def test_identify_feature_types() -> None:
    """Test identification of numerical and categorical features."""
    df = pd.DataFrame(
        {
            "income": [50000, 60000, 70000],
            "Credit_Score": [650, 700, 750],
            "Gender": ["Male", "Female", "Male"],
            "loan_type": ["type1", "type2", "type1"],
        }
    )

    numerical_features, categorical_features = identify_feature_types(df)

    assert numerical_features == ["income", "Credit_Score"]
    assert categorical_features == ["Gender", "loan_type"]


def test_create_preprocessor() -> None:
    """Test creation of the preprocessing pipeline."""
    numerical_features = ["income", "Credit_Score"]
    categorical_features = ["Gender", "loan_type"]

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    assert preprocessor is not None
    assert len(preprocessor.transformers) == 2
    assert preprocessor.transformers[0][0] == "num"
    assert preprocessor.transformers[1][0] == "cat"


def test_preprocess_features_fit() -> None:
    """Test fitting and transforming features."""
    X = pd.DataFrame(
        {
            "income": [50000, 60000, np.nan],
            "Credit_Score": [650, 700, 750],
            "Gender": ["Male", "Female", "Male"],
        }
    )

    numerical_features, categorical_features = identify_feature_types(X)

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    X_processed = preprocess_features(
        X,
        preprocessor,
        fit=True,
    )

    assert isinstance(X_processed, np.ndarray)
    assert X_processed.shape[0] == 3
    assert not np.isnan(X_processed).any()


def test_preprocess_features_transform() -> None:
    """Test transforming new data using a fitted preprocessor."""
    X_train = pd.DataFrame(
        {
            "income": [50000, 60000, 70000],
            "Credit_Score": [650, 700, 750],
            "Gender": ["Male", "Female", "Male"],
        }
    )

    numerical_features, categorical_features = identify_feature_types(X_train)

    preprocessor = create_preprocessor(
        numerical_features,
        categorical_features,
    )

    preprocess_features(
        X_train,
        preprocessor,
        fit=True,
    )

    X_new = pd.DataFrame(
        {
            "income": [80000],
            "Credit_Score": [720],
            "Gender": ["Unknown"],
        }
    )

    X_processed = preprocess_features(
        X_new,
        preprocessor,
        fit=False,
    )

    assert isinstance(X_processed, np.ndarray)
    assert X_processed.shape[0] == 1


def test_save_preprocessor(tmp_path: Path) -> None:
    """Test saving the fitted preprocessor."""
    output_path = tmp_path / "models" / "preprocessor.joblib"

    preprocessor = create_preprocessor(
        ["income"],
        ["Gender"],
    )

    save_preprocessor(
        preprocessor,
        output_path,
    )

    assert output_path.exists()

    loaded_preprocessor = joblib.load(output_path)

    assert loaded_preprocessor is not None