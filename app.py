import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="LoanApproveAI",
    page_icon="🏦",
    layout="wide"
)

# Load Model
model = joblib.load("loan_model.pkl")

gender_encoder = joblib.load("gender_encoder.pkl")
married_encoder = joblib.load("married_encoder.pkl")
education_encoder = joblib.load("education_encoder.pkl")
property_encoder = joblib.load("property_encoder.pkl")

# Header
st.markdown("""
# 🏦 LoanApproveAI

### AI Powered Loan Approval Prediction
""")

st.divider()

# About
st.markdown("""
## About the App

LoanApproveAI predicts whether a loan application is likely to be approved based on applicant financial and demographic information.

This solution demonstrates a real-world financial classification use case.
""")

# How It Works
st.markdown("""
## ⚙️ How It Works

1. Enter applicant information.
2. Click Predict Loan Status.
3. The AI model evaluates the application.
4. Receive approval prediction instantly.
""")

st.divider()

st.markdown("## 👤 Applicant Information")

col1, col2 = st.columns(2)

with col1:

    income = st.number_input(
        "Applicant Income",
        min_value=0,
        value=5000
    )

    co_income = st.number_input(
        "Coapplicant Income",
        min_value=0,
        value=1500
    )

    loan_amount = st.number_input(
        "Loan Amount",
        min_value=1,
        value=150
    )

    loan_term = st.number_input(
        "Loan Amount Term",
        min_value=12,
        value=360
    )

with col2:

    credit_history = st.selectbox(
        "Credit History",
        [1.0, 0.0]
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    married = st.selectbox(
        "Married",
        ["No", "Yes"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

if st.button("Predict Loan Status"):

    gender_value = gender_encoder.transform([gender])[0]
    married_value = married_encoder.transform([married])[0]
    education_value = education_encoder.transform([education])[0]
    property_value = property_encoder.transform([property_area])[0]

    input_data = pd.DataFrame({
        "ApplicantIncome":[income],
        "CoapplicantIncome":[co_income],
        "LoanAmount":[loan_amount],
        "Loan_Amount_Term":[loan_term],
        "Credit_History":[credit_history],
        "Gender":[gender_value],
        "Married":[married_value],
        "Education":[education_value],
        "Property_Area":[property_value]
    })

    prediction = model.predict(input_data)[0]

    st.divider()

    st.markdown("## Prediction Result")

    if prediction == 1:
        st.success("✅ Loan Likely To Be Approved")
    else:
        st.error("❌ Loan Likely To Be Rejected")

st.divider()

st.markdown("""
## 🤖 AI Model Information

- Model: Logistic Regression
- Problem Type: Classification
- Dataset: Loan Prediction Dataset
- Framework: Scikit-Learn
- Deployment: Streamlit
""")

st.divider()

st.markdown("""
<center>

Built with Python • Scikit-Learn • Streamlit

</center>
""", unsafe_allow_html=True)