# Loan Default Prediction

An end-to-end machine learning project for predicting the probability of loan default.

The project covers data preprocessing, target leakage investigation, feature preparation, model comparison, threshold optimization, model evaluation, automated testing, REST API development with FastAPI, Docker containerization, GitHub Actions CI, and Git-based version control.

---

## Project Overview

Loan default prediction is a binary classification problem where the objective is to identify borrowers who are likely to default on their loans.

This project was developed as a **production-oriented machine learning application**, going beyond model training to include:

- Data validation
- Data preprocessing
- Target leakage investigation
- Feature selection
- Reproducible preprocessing
- Multiple model comparison
- XGBoost tuning
- Classification threshold evaluation
- Model evaluation and visualization
- REST API development
- Automated testing
- Docker containerization
- Continuous Integration
- Git and GitHub version control

### Key Objectives

- Build a reproducible machine learning pipeline
- Perform data preprocessing and feature preparation
- Investigate and remove target leakage
- Compare multiple classification algorithms
- Tune the XGBoost model
- Evaluate different classification thresholds
- Select an appropriate operating threshold
- Evaluate the final model using multiple metrics
- Expose predictions through a REST API
- Containerize the application using Docker
- Add automated tests using Pytest
- Implement CI using GitHub Actions
- Maintain the project using Git and GitHub

---

# Machine Learning Workflow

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
          +-- Unknown-Category Handling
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
XGBoost Tuning
   |
   v
Threshold Evaluation
   |
   v
Final XGBoost Model
   |
   v
FastAPI REST API
   |
   v
Docker Container
   |
   v
GitHub Actions CI