import pandas as pd
from sklearn.metrics import roc_auc_score

from loan_default_prediction.config import (
    PROCESSED_DATA_PATH,
    TARGET_COLUMN,
)

df = pd.read_csv(PROCESSED_DATA_PATH)

y = df[TARGET_COLUMN]

print("Numeric feature AUC:")
print("-" * 50)

numeric_features = df.select_dtypes(include="number").columns.drop(
    TARGET_COLUMN
)

for column in numeric_features:
    values = df[column].fillna(df[column].median())
    auc = roc_auc_score(y, values)

    print(f"{column:30} {auc:.6f}")


print("\nCategorical feature AUC:")
print("-" * 50)

categorical_features = df.select_dtypes(
    include=["object", "string", "category"]
).columns

for column in categorical_features:
    target_mean = df.groupby(
        column,
        dropna=False
    )[TARGET_COLUMN].transform("mean")

    auc = roc_auc_score(y, target_mean)

    print(f"{column:30} {auc:.6f}")