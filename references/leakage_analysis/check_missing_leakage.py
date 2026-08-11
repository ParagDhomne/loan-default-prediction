import pandas as pd
from sklearn.metrics import roc_auc_score

from loan_default_prediction.config import (
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
)

df = pd.read_csv(PROCESSED_DATA_PATH)

y = df[TARGET_COLUMN]

print("Missing-value analysis")
print("=" * 70)

for column in df.columns:
    if column == TARGET_COLUMN:
        continue

    missing = df[column].isna().astype(int)

    if missing.nunique() < 2:
        continue

    auc = roc_auc_score(y, missing)

    missing_count = missing.sum()

    print(
        f"{column:35} "
        f"Missing: {missing_count:6} "
        f"AUC: {auc:.6f}"
    )