from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from loan_default_prediction.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_PATH,
)

app = typer.Typer()



def load_data(file_path: Path) -> pd.DataFrame:
    """Load the dataset from a CSV file."""
    logger.info(f"Loading dataset from: {file_path}")

    if not file_path.exists():
        logger.error(f"Dataset file not found: {file_path}")
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        logger.exception(f"Failed to load dataset: {e}")
        raise

    logger.success("Dataset loaded successfully.")
    logger.info(f"Dataset shape: {df.shape}")

    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate the loaded dataset."""
    logger.info("Validating dataset...")

    if df.empty:
        logger.error("Dataset is empty.")
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        logger.error("Dataset contains duplicate column names.")
        raise ValueError("Duplicate column names found.")

    logger.success("Dataset validation completed successfully.")


def dataset_summary(df: pd.DataFrame) -> None:
    """Generate a summary of the dataset."""
    logger.info("Generating dataset summary...")

    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Columns: {list(df.columns)}")
    logger.info(f"Data types:\n{df.dtypes}")

    missing_values = df.isnull().sum()
    missing_values = missing_values[missing_values > 0]

    if missing_values.empty:
        logger.info("Missing values: None")
    else:
        logger.info(f"Missing values:\n{missing_values}")

    duplicate_rows = df.duplicated().sum()

    if duplicate_rows == 0:
        logger.info("Duplicate rows: None")
    else:
        logger.warning(f"Duplicate rows found: {duplicate_rows}")

    memory_usage = df.memory_usage(deep=True).sum() / (1024 ** 2)
    logger.info(f"Memory usage: {memory_usage:.2f} MB")

    logger.success("Dataset summary generated successfully.")


def save_processed_data(
    df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save the processed dataset to disk."""
    logger.info(f"Saving processed dataset to: {output_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_csv(output_path, index=False)
    except Exception as e:
        logger.exception(f"Failed to save processed dataset: {e}")
        raise

    logger.success("Processed dataset saved successfully.")
    logger.info(f"Saved file: {output_path}")

@app.command()
def main(
    input_path: Path = RAW_DATA_PATH ,
    output_path: Path = PROCESSED_DATA_DIR / "loan_default_processed.csv",
):
    df = load_data(input_path)

    validate_dataset(df)

    dataset_summary(df)

    save_processed_data(df, output_path)

    logger.success("Dataset processing pipeline completed successfully.")


if __name__ == "__main__":
    app()
