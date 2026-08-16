import streamlit as st
import pandas as pd
import numpy as np
import torch
import joblib
import os
from model import CreditRiskANN

st.set_page_config(page_title="Credit Risk Analysis", layout="wide")

MODEL_PATH = os.path.join("..", "models", "best_model.pt")
PREPROCESSOR_PATH = os.path.join("..", "data", "preprocessor.pkl")

@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    with open(os.path.join("..", "data", "input_dim.txt"), "r") as f:
        input_dim = int(f.read().strip())
    model = CreditRiskANN(input_dim)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, preprocessor


def main():
    st.title("Credit Risk Analysis")
    st.markdown("Predict whether a loan applicant will default (binary classification).")

    if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
        st.error("Model or preprocessor not found. Please run training first.")
        st.stop()

    try:
        model, preprocessor = load_artifacts()
    except Exception as e:
        st.error(f"Error loading model or preprocessor: {e}")
        st.stop()

    with st.form("loan_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=70, value=30)
            income = st.number_input("Annual Income", min_value=20000, max_value=150000, value=50000)
            loan_amount = st.number_input("Loan Amount", min_value=1000, max_value=50000, value=10000)
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650)
            employment_length = st.number_input("Employment Length (years)", min_value=0, max_value=40, value=5)

        with col2:
            debt_to_income = st.slider("Debt to Income Ratio", 0.0, 1.0, 0.3, 0.01)
            num_credit_lines = st.number_input("Number of Credit Lines", min_value=0, max_value=20, value=5)
            loan_purpose = st.selectbox("Loan Purpose", ["debt_consolidation", "home_improvement", "business", "education", "medical", "other"])
            home_ownership = st.selectbox("Home Ownership", ["rent", "own", "mortgage"])
            loan_term = st.selectbox("Loan Term", [36, 60])

        with col3:
            interest_rate = st.slider("Interest Rate (%)", 5.0, 25.0, 12.0, 0.1)
            delinq_2yrs = st.number_input("Delinquencies in last 2 years", min_value=0, max_value=5, value=0)
            revol_util = st.slider("Revolving Utilization (%)", 0.0, 100.0, 30.0, 0.1)
            total_acc = st.number_input("Total Accounts", min_value=1, max_value=50, value=10)
            verification_status = st.selectbox("Verification Status", ["verified", "not_verified"])

        col4, col5 = st.columns(2)
        with col4:
            open_acc = st.number_input("Open Accounts", min_value=1, max_value=20, value=5)
            pub_rec = st.number_input("Public Records", min_value=0, max_value=3, value=0)
        with col5:
            annual_inc_joint = st.selectbox("Joint Application", [0, 1])
            revol_bal = st.number_input("Revolving Balance", min_value=0, max_value=50000, value=5000)

        total_rec_prncp = st.number_input("Total Principal Received", min_value=0, max_value=50000, value=0)
        last_pymnt_amnt = st.number_input("Last Payment Amount", min_value=0, max_value=5000, value=1000)

        submitted = st.form_submit_button("Predict Default Risk")

    if submitted:
        input_data = pd.DataFrame({
            "age": [age],
            "income": [income],
            "loan_amount": [loan_amount],
            "credit_score": [credit_score],
            "employment_length": [employment_length],
            "debt_to_income": [debt_to_income],
            "num_credit_lines": [num_credit_lines],
            "loan_purpose": [loan_purpose],
            "home_ownership": [home_ownership],
            "loan_term": [loan_term],
            "interest_rate": [interest_rate],
            "delinq_2yrs": [delinq_2yrs],
            "revol_util": [revol_util],
            "total_acc": [total_acc],
            "annual_inc_joint": [annual_inc_joint],
            "verification_status": [verification_status],
            "open_acc": [open_acc],
            "pub_rec": [pub_rec],
            "revol_bal": [revol_bal],
            "total_rec_prncp": [total_rec_prncp],
            "last_pymnt_amnt": [last_pymnt_amnt],
        })

        processed = preprocessor.transform(input_data)
        processed_tensor = torch.tensor(processed, dtype=torch.float32)

        with torch.no_grad():
            prob = model(processed_tensor).item()

        prediction = 1 if prob >= 0.5 else 0

        st.subheader("Prediction Result")
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Default Probability", f"{prob:.2%}")
        with col_b:
            st.metric("Prediction", "Default" if prediction == 1 else "No Default")

        if prediction == 1:
            st.error("High risk: This applicant is likely to default.")
        else:
            st.success("Low risk: This applicant is likely to repay.")


if __name__ == "__main__":
    main()
