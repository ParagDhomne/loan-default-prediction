from loan_default_prediction.predict import (
    load_model,
    load_preprocessor,
    predict_new_loan,
)


def main() -> None:
    loan = {
        "ID": 200000,
        "year": 2019,
        "loan_limit": "cf",
        "Gender": "Male",
        "approv_in_adv": "pre",
        "loan_type": "type1",
        "loan_purpose": "p1",
        "Credit_Worthiness": "l1",
        "open_credit": "nopc",
        "business_or_commercial": "nob/c",
        "loan_amount": 200000,
        "term": 360,
        "property_value": 250000,
        "income": 6000,
        "Credit_Score": 750,
        "co-applicant_credit_type": "CIB",
        "LTV": 80,
        "dtir1": 30,
        "Neg_ammortization": "not_neg",
        "interest_only": "not_int",
        "lump_sum_payment": "not_lpsm",
        "occupancy_type": "pr",
        "total_units": "1U",
        "Region": "North",
    }

    model = load_model()
    preprocessor = load_preprocessor()

    probability, prediction = predict_new_loan(
        model,
        preprocessor,
        loan,
    )

    print(f"Default probability: {probability:.4f}")
    print(
        "Prediction:",
        "Default" if prediction == 1 else "No Default",
    )


if __name__ == "__main__":
    main()