FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY loan_default_prediction ./loan_default_prediction
COPY models/xgboost.joblib ./models/xgboost.joblib
COPY models/preprocessor.joblib ./models/preprocessor.joblib

EXPOSE 8000

CMD ["uvicorn", "loan_default_prediction.api:app", "--host", "0.0.0.0", "--port", "8000"]