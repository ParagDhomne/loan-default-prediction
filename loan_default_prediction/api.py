from fastapi import FastAPI
from pydantic import BaseModel

from loan_default_prediction.predict import (
    load_model,
    load_preprocessor,
    predict_new_loan,
)

app = FastAPI(
    title="Loan Default Prediction API",
    description="API for predicting loan default risk using XGBoost.",
    version="1.0.0",
)


model = load_model()
preprocessor = load_preprocessor()


class LoanData(BaseModel):
    ID: int
    year: int
    loan_limit: str
    Gender: str
    approv_in_adv: str
    loan_type: str
    loan_purpose: str
    Credit_Worthiness: str
    open_credit: str
    business_or_commercial: str
    loan_amount: float
    term: float
    property_value: float
    income: float
    Credit_Score: float
    co_applicant_credit_type: str
    LTV: float
    dtir1: float
    Neg_ammortization: str
    interest_only: str
    lump_sum_payment: str
    occupancy_type: str
    total_units: str
    Region: str


@app.get("/")
def home() -> dict[str, str]:
    return {"message": "Loan Default Prediction API is running."}


@app.post("/predict")
def predict(data: LoanData) -> dict[str, object]:
    loan = data.model_dump()

    loan["co-applicant_credit_type"] = loan.pop("co_applicant_credit_type")
    probability, prediction = predict_new_loan(
        model,
        preprocessor,
        loan,
    )

    return {
        "default_probability": float(round(probability, 4)),
        "prediction": "Default" if prediction == 1 else "No Default",
    }