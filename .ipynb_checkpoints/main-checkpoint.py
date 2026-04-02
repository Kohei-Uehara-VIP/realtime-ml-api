import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI()
Instrumentator().instrument(app).expose(app)

model = joblib.load("models/model_xgb.pkl")

# Exact 46 features the model expects
EXPECTED_FEATURES = [
    'age', 'campaign', 'previous', 'emp.var.rate', 'cons.price.idx',
    'cons.conf.idx', 'euribor3m', 'nr.employed', 'was_contacted_before',
    'job_blue-collar', 'job_entrepreneur', 'job_housemaid', 'job_management',
    'job_retired', 'job_self-employed', 'job_services', 'job_student',
    'job_technician', 'job_unemployed', 'marital_married', 'marital_single',
    'education_basic.6y', 'education_basic.9y', 'education_high.school',
    'education_illiterate', 'education_professional.course',
    'education_university.degree', 'default_yes', 'housing_yes', 'loan_yes',
    'contact_telephone', 'month_aug', 'month_dec', 'month_jul', 'month_jun',
    'month_mar', 'month_may', 'month_nov', 'month_oct', 'month_sep',
    'day_of_week_mon', 'day_of_week_thu', 'day_of_week_tue', 'day_of_week_wed',
    'poutcome_nonexistent', 'poutcome_success'
]

class CustomerFeatures(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int
    pdays: int
    previous: int
    poutcome: str
    emp_var_rate: float
    cons_price_idx: float
    cons_conf_idx: float
    euribor3m: float
    nr_employed: float

@app.get("/")
def read_root():
    return {"message": "Bank Marketing Prediction API is running!"}

@app.post("/predict")
def predict(customer: CustomerFeatures):
    data = customer.model_dump()

    # Rename to match original column names with dots
    data["emp.var.rate"]   = data.pop("emp_var_rate")
    data["cons.price.idx"] = data.pop("cons_price_idx")
    data["cons.conf.idx"]  = data.pop("cons_conf_idx")
    data["nr.employed"]    = data.pop("nr_employed")

    df = pd.DataFrame([data])

    # Impute 'unknown' with mode (same as training)
    for col in ["job", "marital", "education", "default", "housing", "loan"]:
        df[col] = df[col].replace("unknown", np.nan)
        df[col] = df[col].fillna(df[col].mode()[0])

    # Convert pdays to was_contacted_before (same as training)
    df["was_contacted_before"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns=["pdays"])

    # One-hot encode with drop_first=True (same as training)
    df_encoded = pd.get_dummies(df, drop_first=True)

    # Reindex to exact 46 features
    df_encoded = df_encoded.reindex(columns=EXPECTED_FEATURES, fill_value=0)

    prediction  = model.predict(df_encoded)[0]
    probability = model.predict_proba(df_encoded)[0][1]

    return {
        "prediction":  int(prediction),
        "label":       "yes" if prediction == 1 else "no",
        "probability": round(float(probability), 4)
    }