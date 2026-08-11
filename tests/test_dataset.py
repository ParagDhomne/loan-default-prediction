from pathlib import Path

import pandas as pd
import pytest

from loan_default_prediction.dataset import (
    dataset_summary,
    load_data,
    save_processed_data,
    validate_dataset,
)


def test_load_data(tmp_path: Path) -> None:
    """Test loading a valid CSV dataset."""
    file_path = tmp_path / "test.csv"

    expected_df = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "income": [50000, 60000, 70000],
        }
    )

    expected_df.to_csv(file_path, index=False)

    actual_df = load_data(file_path)

    pd.testing.assert_frame_equal(actual_df, expected_df)


def test_load_data_file_not_found(tmp_path: Path) -> None:
    """Test that loading a missing file raises FileNotFoundError."""
    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_data(file_path)


def test_validate_dataset_valid() -> None:
    """Test validation of a valid dataset."""
    df = pd.DataFrame(
        {
            "ID": [1, 2],
            "income": [50000, 60000],
        }
    )

    validate_dataset(df)


def test_validate_dataset_empty() -> None:
    """Test that an empty dataset raises ValueError."""
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="Dataset is empty"):
        validate_dataset(df)


def test_validate_dataset_duplicate_columns() -> None:
    """Test that duplicate column names raise ValueError."""
    df = pd.DataFrame(
        [[1, 50000]],
        columns=["ID", "ID"],
    )

    with pytest.raises(ValueError, match="Duplicate column names"):
        validate_dataset(df)


def test_dataset_summary() -> None:
    """Test that dataset_summary runs successfully."""
    df = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "income": [50000, 60000, 70000],
        }
    )

    dataset_summary(df)


def test_save_processed_data(tmp_path: Path) -> None:
    """Test saving a processed dataset."""
    output_path = tmp_path / "processed" / "data.csv"

    df = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "income": [50000, 60000, 70000],
        }
    )

    save_processed_data(df, output_path)

    assert output_path.exists()

    loaded_df = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(loaded_df, df)