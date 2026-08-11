import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# Load environment variables from .env file if it exists
load_dotenv()

PROJECT_NAME = os.getenv("PROJECT_NAME", "Loan Default Prediction")
TARGET_COLUMN = os.getenv("TARGET_COLUMN", "Status")

RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

XGBOOST_THRESHOLD = 0.40


# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJ_ROOT / os.getenv("DATA_DIR", "data")

RAW_DATA_PATH = PROJ_ROOT / os.getenv("RAW_DATA", "data/raw/Loan_Default.csv")

INTERIM_DATA_DIR = PROJ_ROOT / os.getenv("INTERIM_DATA", "data/interim")

PROCESSED_DATA_PATH = PROJ_ROOT / os.getenv(
    "PROCESSED_DATA_FILE",
    "data/processed/loan_default_processed.csv",
)

PROCESSED_DATA_DIR = PROCESSED_DATA_PATH.parent

EXTERNAL_DATA_DIR = PROJ_ROOT / os.getenv(
    "EXTERNAL_DATA",
    "data/external",
)

PREPROCESSOR_PATH = PROJ_ROOT / os.getenv(
    "PREPROCESSOR_FILE",
    "models/preprocessor.joblib",
)

MODELS_DIR = PROJ_ROOT / os.getenv("MODEL_DIR", "models")

REPORTS_DIR = PROJ_ROOT / os.getenv("REPORT_DIR", "reports")

FIGURES_DIR = REPORTS_DIR / "figures"

# Create project directories if they don't exist

for directory in [
    DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_PATH.parent,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# If tqdm is installed, configure loguru with tqdm.write
# https://github.com/Delgan/loguru/issues/135
try:
    from tqdm import tqdm

    logger.remove()

    logger.add(
        lambda msg: tqdm.write(msg, end=""),
        colorize=True,
        level=LOG_LEVEL,
    )

except ModuleNotFoundError:

    logger.remove()

    logger.add(
        lambda msg: print(msg, end=""),
        colorize=True,
        level=LOG_LEVEL,
    )

logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")

# ==========================
# Configuration Validation
# ==========================

if not 0 < TEST_SIZE < 1:
    raise ValueError("TEST_SIZE must be between 0 and 1.")

VALID_LOG_LEVELS = {
    "TRACE",
    "DEBUG",
    "INFO",
    "SUCCESS",
    "WARNING",
    "ERROR",
    "CRITICAL",
}

if LOG_LEVEL.upper() not in VALID_LOG_LEVELS:
    raise ValueError(
        f"Invalid LOG_LEVEL '{LOG_LEVEL}'. "
        f"Choose one of: {', '.join(sorted(VALID_LOG_LEVELS))}"
    )

if RAW_DATA_PATH.suffix.lower() != ".csv":
    raise ValueError("RAW_DATA must point to a CSV file.")

if PROCESSED_DATA_PATH.suffix.lower() != ".csv":
    raise ValueError(
        "PROCESSED_DATA_FILE must point to a CSV file."
    )

if PREPROCESSOR_PATH.suffix.lower() != ".joblib":
    raise ValueError(
        "PREPROCESSOR_FILE must point to a .joblib file."
    )


MODEL_PATH = PROJ_ROOT / os.getenv(
    "MODEL_FILE",
    "models/logistic_regression_model.joblib",
)

if MODEL_PATH.suffix.lower() != ".joblib":
    raise ValueError(
        "MODEL_FILE must point to a .joblib file."
    )
