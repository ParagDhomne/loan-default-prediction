# Loan Default Prediction

An end-to-end machine learning project for predicting the probability of loan default. The project covers data preprocessing, target leakage investigation, feature preparation, model comparison, threshold optimization, automated testing, REST API development with FastAPI, Docker containerization, and Git-based version control.

---

## Project Overview

Loan default prediction is a binary classification problem where the objective is to identify borrowers who are likely to default on their loans.

This project was developed as a **production-oriented machine learning application**, going beyond model training to include data validation, leakage analysis, reproducible preprocessing, model evaluation, API development, automated testing, and containerization.

### Key Objectives

* Build a reproducible machine learning pipeline
* Perform data preprocessing and feature preparation
* Investigate and remove target leakage
* Compare multiple classification algorithms
* Select the best-performing model
* Optimize the classification threshold
* Expose predictions through a REST API
* Containerize the application using Docker
* Add automated tests using Pytest
* Maintain the project using Git and GitHub

---

## Machine Learning Workflow

```text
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
Selected XGBoost Model
   |
   v
FastAPI REST API
   |
   v
Docker Container
```

---

## Dataset

The processed dataset contains **148,670 records**.

The target variable is:

```text
Status
0 → No Default
1 → Default
```

### Target Distribution

| Status | Records |
| -----: | ------: |
|      0 | 112,031 |
|      1 |  36,639 |

The dataset contains both numerical and categorical loan and borrower characteristics, including:

* Loan amount
* Income
* Credit score
* Property value
* Loan-to-value ratio (LTV)
* Debt-to-income ratio (DTI)
* Loan type
* Loan purpose
* Occupancy type
* Credit-related attributes
* Other loan characteristics

---

## Data Leakage Investigation

One of the most important parts of this project was investigating unexpectedly high model performance.

Initial experiments produced **unrealistically high results**, with Random Forest and XGBoost reaching approximately **100% accuracy and ROC-AUC**.

Instead of accepting these results, a leakage investigation was performed.

### Findings

Several features showed suspicious relationships with the target through missing-value patterns or direct associations.

For example:

* `Interest_rate_spread` was missing for essentially all default cases.
* `rate_of_interest` showed a very strong target-associated missingness pattern.
* `Upfront_charges` also showed a strong missingness relationship.
* `credit_type` showed a high individual AUC.
* Several other features contained suspicious target-related patterns.

The investigation scripts are stored under:

```text
references/
└── leakage_analysis/
    ├── check_clean_model.py
    ├── check_feature_auc.py
    └── check_missing_leakage.py
```

After removing leakage and leakage-proxy features, model performance dropped to a much more realistic level.

This was an important lesson from the project:

> Extremely high model performance should always be investigated for possible data leakage before considering the model production-ready.

---

## Feature Selection

The final training pipeline removes features identified as leakage or leakage proxies.

The removed features include:

```text
Interest_rate_spread
Upfront_charges
rate_of_interest
credit_type
construction_type
Secured_by
Security_Type
age
submission_of_application
```

The final training dataset contains **24 input features** after leakage-feature removal.

The preprocessing pipeline handles:

### Numerical Features

* Median imputation
* Standard scaling

### Categorical Features

* Most-frequent imputation
* One-hot encoding
* Unknown-category handling

The fitted preprocessing pipeline is saved separately so that the same transformations can be applied during API prediction.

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

XGBoost achieved the best overall F1 score and ROC-AUC among the evaluated models and was therefore selected as the final model.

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

A threshold of **0.40** was selected because it produced the highest F1 score among the evaluated thresholds while maintaining strong precision and improving recall.

The threshold is configured in:

```text
loan_default_prediction/config.py
```

```python
XGBOOST_THRESHOLD = 0.40
```

---

## Selected Final Model

The selected final model is:

```text
XGBoost Classifier
```

The model achieved the best overall F1 score and ROC-AUC among the evaluated models and is used by the prediction API.

The trained model and preprocessing pipeline are stored locally as:

```text
models/
├── xgboost.joblib
└── preprocessor.joblib
```

Model binaries are intentionally excluded from Git using `.gitignore`.

---

## REST API

The project provides a REST API using **FastAPI**.

### Start the API

```powershell
uvicorn loan_default_prediction.api:app --host 0.0.0.0 --port 8000
```

The interactive Swagger documentation is available at:

```text
http://localhost:8000/docs
```

### Prediction Endpoint

```text
POST /predict
```

### Example Request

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

### Example Response

```json
{
  "default_probability": 0.1035,
  "prediction": "No Default"
}
```

The API returns both:

* Estimated probability of default
* Final classification based on the configured threshold

---

## Docker

The application is containerized using Docker.

### Build the Docker Image

```powershell
docker build -t loan-default-prediction .
```

### Run the Container

```powershell
docker run --name loan-default-api -p 8000:8000 loan-default-prediction
```

The API can then be accessed at:

```text
http://localhost:8000/docs
```

### Stop and Remove the Container

```powershell
docker rm -f loan-default-api
```

The Dockerized application was successfully tested locally using Docker Desktop.

---

## Testing

The project includes an automated test suite using **Pytest**.

Run:

```powershell
pytest -v
```

Current test status:

```text
24 passed
```

### Test Coverage Includes

* API health endpoint
* Prediction endpoint
* API validation
* Dataset loading
* Dataset validation
* Duplicate-column validation
* Dataset summary
* Processed-data saving
* Feature loading
* Feature/target separation
* Feature-type identification
* Preprocessing creation
* Preprocessor fitting and transformation
* Model loading
* Preprocessor loading
* Loan prediction
* New-loan prediction
* Classification threshold behavior

---

## Code Quality

The project also uses **Ruff** for code quality and import checking.

Run:

```powershell
ruff check .
```

Current status:

```text
All checks passed!
```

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

| Technology   | Purpose                              |
| ------------ | ------------------------------------ |
| Python       | Core programming language            |
| Pandas       | Data manipulation                    |
| NumPy        | Numerical computing                  |
| Scikit-learn | Preprocessing and machine learning   |
| XGBoost      | Final classification model           |
| FastAPI      | REST API                             |
| Pydantic     | API data validation                  |
| Uvicorn      | API server                           |
| Joblib       | Model serialization                  |
| Pytest       | Automated testing                    |
| Ruff         | Code quality                         |
| Docker       | Application containerization         |
| Git          | Version control                      |
| GitHub       | Repository and project collaboration |

---

## Key Takeaways

This project demonstrates an end-to-end machine learning workflow beyond simply training a model.

### 1. High Performance Must Be Investigated

The initial models achieved nearly perfect performance. Investigating the cause revealed target leakage and leakage-proxy features.

### 2. Missing Values Can Contain Information

Missing-value patterns can sometimes reveal information about the target and create a form of data leakage.

### 3. Accuracy Is Not Enough

The project evaluates:

* Accuracy
* Precision
* Recall
* F1 score
* ROC-AUC

This provides a more complete view of classification performance.

### 4. Classification Threshold Matters

Changing the classification threshold from `0.50` to `0.40` improved the F1 score and increased recall.

### 5. Production ML Requires More Than a Model

The project includes:

```text
Data
 ↓
Preprocessing
 ↓
Leakage Investigation
 ↓
Model Training
 ↓
Evaluation
 ↓
Threshold Optimization
 ↓
Testing
 ↓
FastAPI
 ↓
Docker
 ↓
GitHub
```

---

## Future Improvements

Potential future improvements include:

* Cloud deployment
* Hyperparameter optimization using cross-validation
* SHAP-based model explainability
* Feature importance visualization
* Experiment tracking
* CI/CD pipeline improvements
* Model monitoring
* Prediction logging
* Automated model retraining
* API authentication
* Production security
* Performance monitoring

---

## Project Status

**Status: Core project completed**

The project currently includes:

* End-to-end machine learning pipeline
* Data preprocessing and feature preparation
* Target leakage investigation and removal
* Logistic Regression, Random Forest, and XGBoost comparison
* XGBoost threshold optimization
* FastAPI REST API
* Automated testing with Pytest
* Docker containerization
* Git version control
* GitHub repository and documentation

### Next Stage

The next development stage will focus on:

* Cloud deployment
* Model explainability
* Visualization and monitoring
* CI/CD improvements
* Production security
