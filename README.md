# Loan Default Prediction

An end-to-end machine learning project for predicting the probability of loan default. The project covers data preprocessing, leakage detection, model training and comparison, threshold optimization, automated testing, REST API deployment with FastAPI, and containerization with Docker.

## Project Overview

Loan default prediction is a binary classification problem where the objective is to identify borrowers who are likely to default on their loans.

This project was developed as a production-oriented machine learning pipeline rather than only a notebook-based experiment.

### Key Objectives

* Build a reproducible machine learning pipeline
* Perform data preprocessing and feature preparation
* Identify and remove target leakage
* Compare multiple classification algorithms
* Select and evaluate the best-performing model
* Optimize the classification threshold
* Expose predictions through a REST API
* Containerize the application using Docker
* Add automated tests using Pytest

---

## Machine Learning Workflow

Raw Data
   |
   v
Data Loading & Validation
   |
   v
Data Preprocessing
   |
   v
Leakage Investigation
   |
   v
Feature Selection
   |
   v
Train / Test Split
   |
   v
Preprocessing Pipeline
   |
   +-- Numerical Features
   |      +-- Median Imputation
   |      +-- Standard Scaling
   |
   +-- Categorical Features
          +-- Most-Frequent Imputation
          +-- One-Hot Encoding
   |
   v
Model Training
   |
   +-- Logistic Regression
   +-- Random Forest
   +-- XGBoost
   |
   v
Model Evaluation
   |
   v
Threshold Optimization
   |
   v
Final XGBoost Model
   |
   v
FastAPI
   |
   v
Docker---

## Dataset

The processed dataset contains **148,670 records**.

The target variable is:

```text
Status
0 → No Default
1 → Default
```

Target distribution:

| Status | Records |
| ------ | ------: |
| 0      | 112,031 |
| 1      |  36,639 |

The dataset contains numerical and categorical borrower/loan characteristics such as loan amount, income, credit score, LTV, DTI ratio, loan type, loan purpose, occupancy type, and other loan attributes.

---

## Data Leakage Investigation

A major part of this project was identifying features that could leak information about the target.

Initial experiments produced unrealistically high performance, including models achieving approximately **100% accuracy and ROC-AUC**.

Further investigation revealed that some features were extremely strongly associated with the target through missing-value patterns or direct relationships.

For example:

* `Interest_rate_spread` was missing for essentially all default cases.
* `rate_of_interest` had a very strong target-associated missingness pattern.
* `Upfront_charges` also showed a strong missingness relationship.
* `credit_type` showed a high individual AUC.
* Several other categorical features contained suspicious patterns.

The leakage investigation was documented under:

```text
references/
└── leakage_analysis/
    ├── check_clean_model.py
    ├── check_feature_auc.py
    └── check_missing_leakage.py
```

After removing leakage and leakage-proxy features, model performance dropped to a much more realistic level.

---

## Models Evaluated

Three classification algorithms were evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

### Model Comparison

| Model               |   Accuracy |  Precision |     Recall |   F1 Score |    ROC-AUC |
| ------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| **XGBoost**         | **89.77%** | **92.96%** | **63.26%** | **75.29%** | **88.95%** |
| Random Forest       |     89.21% |     92.60% |     61.09% |     73.62% |     88.28% |
| Logistic Regression |     78.63% |     67.98% |     25.12% |     36.69% |     73.69% |

XGBoost achieved the best overall F1 score and ROC-AUC among the evaluated models and was selected as the final model.

---

## Classification Threshold Optimization

The default classification threshold of `0.50` was evaluated against several lower thresholds.

| Threshold |  Precision |     Recall |   F1 Score |
| --------: | ---------: | ---------: | ---------: |
|      0.50 |     92.96% |     63.26% |     75.29% |
|      0.45 |     91.43% |     64.52% |     75.65% |
|  **0.40** | **88.96%** | **66.44%** | **76.07%** |
|      0.35 |     85.91% |     68.12% |     75.99% |
|      0.30 |     81.26% |     69.92% |     75.17% |
|      0.25 |     75.59% |     72.48% |     74.00% |

A threshold of **0.40** was selected because it provided the highest F1 score among the evaluated thresholds while maintaining strong precision and improving recall.

The threshold is configured in:

```text
loan_default_prediction/config.py
```

```python
XGBOOST_THRESHOLD = 0.40
```

---

## Final Model

The final production model is:

```text
XGBoost Classifier
```

The trained model and preprocessing pipeline are stored locally as:

```text
models/
├── xgboost.joblib
└── preprocessor.joblib
```

Model binaries are intentionally excluded from Git using `.gitignore`.

---

## API

The project provides a REST API using FastAPI.

### Start the API

```powershell
uvicorn loan_default_prediction.api:app --host 0.0.0.0 --port 8000
```

The interactive API documentation is available at:

```text
http://localhost:8000/docs
```

### Prediction Endpoint

```text
POST /predict
```

Example request:

```json
{
  "ID": 100001,
  "year": 2020,
  "loan_limit": "cf",
  "Gender": "Male",
  "approv_in_adv": "nopre",
  "loan_type": "type1",
  "loan_purpose": "p1",
  "Credit_Worthiness": "l1",
  "open_credit": "nopc",
  "business_or_commercial": "nob/c",
  "loan_amount": 200000,
  "term": 360,
  "property_value": 250000,
  "income": 60000,
  "Credit_Score": 700,
  "co_applicant_credit_type": "CIB",
  "LTV": 80,
  "dtir1": 35,
  "Neg_ammortization": "not_neg",
  "interest_only": "not_int",
  "lump_sum_payment": "not_lps",
  "occupancy_type": "pr",
  "total_units": "1U",
  "Region": "North"
}
```

Example response:

```json
{
  "default_probability": 0.1035,
  "prediction": "No Default"
}
```

---

## Docker

The application is containerized using Docker.

### Build the image

```powershell
docker build -t loan-default-prediction .
```

### Run the container

```powershell
docker run --name loan-default-api -p 8000:8000 loan-default-prediction
```

The API can then be accessed at:

```text
http://localhost:8000/docs
```

### Stop and remove the container

```powershell
docker rm -f loan-default-api
```

---

## Testing

The project includes automated tests using Pytest.

Run:

```powershell
pytest -v
```

Current test status:

```text
24 passed
```

The test suite covers:

* API endpoints
* API validation
* Dataset loading
* Dataset validation
* Feature preparation
* Preprocessing
* Model loading
* Prediction
* Classification threshold behavior

---

## Project Structure

```text
loan-default-prediction/
│
├── .github/
│   └── workflows/
│
├── data/
│   ├── external/
│   ├── interim/
│   ├── processed/
│   └── raw/
│
├── models/
│   ├── preprocessor.joblib
│   └── xgboost.joblib
│
├── references/
│   └── leakage_analysis/
│       ├── check_clean_model.py
│       ├── check_feature_auc.py
│       └── check_missing_leakage.py
│
├── tests/
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_dataset.py
│   ├── test_features.py
│   └── test_modeling.py
│
├── loan_default_prediction/
│   ├── __init__.py
│   ├── api.py
│   ├── config.py
│   ├── dataset.py
│   ├── features.py
│   ├── leakage_test.py
│   ├── predict.py
│   ├── test_prediction.py
│   └── train.py
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── LICENSE
├── Makefile
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* FastAPI
* Pydantic
* Uvicorn
* Joblib
* Pytest
* Docker
* Git

---

## Key Takeaways

This project demonstrates an end-to-end machine learning workflow beyond simply training a model.

The most important lessons from the project were:

* High model performance should always be investigated for possible leakage.
* Missing-value patterns can themselves contain target leakage.
* Model selection should consider more than accuracy.
* Classification thresholds can be adjusted depending on the business objective.
* A production ML project requires testing, reproducibility, API design, and deployment considerations in addition to model training.

---

## Future Improvements

Potential future improvements include:

* Hyperparameter optimization using cross-validation
* Model explainability using SHAP
* Feature importance visualization
* Experiment tracking
* CI/CD pipeline improvements
* Model monitoring
* Prediction logging
* Cloud deployment
* Automated model retraining
* API authentication and production security

---

## Project Status

**Status: Completed core ML pipeline and deployment**

The current implementation includes the complete machine learning pipeline, leakage investigation, final model, REST API, automated tests, Docker deployment, and Git-based project structure.

The next stage is further documentation, visualization, and portfolio/GitHub polishing.
