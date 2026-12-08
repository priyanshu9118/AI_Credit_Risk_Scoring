import os
import gdown
import joblib
import streamlit as st

MODEL_PATH = "credit_risk_model.pkl"
FILE_ID = "1dnHxLQyPFTAcIxuuPdALpm__3LWVvRR7"

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        gdown.download(
            id=FILE_ID,
            output=MODEL_PATH,
            quiet=False
        )

    return joblib.load(MODEL_PATH)

model = load_model()

# Page settings
st.set_page_config(
    page_title="AI Credit Risk Scoring",
    page_icon="💳",
    layout="wide"
)

# Dashboard heading
st.title("💳 AI Credit Risk Scoring System")
st.subheader("Developed by Priyanshu Raj Tiwari, Dhruv Singh, Shivam Dhar Dubey")

st.write(
    "Enter applicant information to estimate loan default risk."
)

st.divider()

# Applicant details
st.header("Applicant Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age", min_value=18, max_value=100, value=25
    )

    income = st.number_input(
        "Annual Income", min_value=1, value=60000
    )

    employment = st.number_input(
        "Employment Length (Years)", min_value=0, value=3
    )

    home = st.selectbox(
        "Home Ownership",
        ["RENT", "OWN", "MORTGAGE", "OTHER"]
    )

    intent = st.selectbox(
        "Loan Intent",
        [
            "EDUCATION", "MEDICAL", "VENTURE",
            "PERSONAL", "DEBTCONSOLIDATION",
            "HOMEIMPROVEMENT"
        ]
    )

with col2:
    grade = st.selectbox(
        "Loan Grade",
        ["A", "B", "C", "D", "E", "F", "G"]
    )

    amount = st.number_input(
        "Loan Amount", min_value=1, value=10000
    )

    interest = st.number_input(
        "Interest Rate (%)", min_value=0.0,
        max_value=100.0, value=11.5
    )

    previous_default = st.selectbox(
        "Previous Default on File",
        ["N", "Y"]
    )

    history = st.number_input(
        "Credit History Length",
        min_value=0, value=4
    )

# Calculate loan-to-income ratio
loan_percent_income = amount / income

st.write(
    "Loan-to-Income Ratio:",
    round(loan_percent_income, 3)
)

# Prediction
if st.button("Predict Credit Risk"):

    applicant = pd.DataFrame([{
        "person_age": age,
        "person_income": income,
        "person_home_ownership": home,
        "person_emp_length": employment,
        "loan_intent": intent,
        "loan_grade": grade,
        "loan_amnt": amount,
        "loan_int_rate": interest,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": previous_default,
        "cb_person_cred_hist_length": history
    }])

    prediction = model.predict(applicant)[0]

    probabilities = model.predict_proba(applicant)[0]

    default_index = list(model.classes_).index(1)

    risk_probability = probabilities[default_index]

    if risk_probability < 0.30:
        risk = "LOW"
    elif risk_probability < 0.65:
        risk = "MEDIUM"
    else:
        risk = "HIGH"

    st.divider()
    st.header("Prediction Results")

    st.metric(
        "Default Probability",
        f"{risk_probability * 100:.2f}%"
    )

    st.subheader(f"Risk Category: {risk}")

    if risk == "LOW":
        st.success("The model estimates a lower default risk.")
    elif risk == "MEDIUM":
        st.warning("The model estimates a medium default risk.")
    else:
        st.error("The model estimates a higher default risk.")

    st.write(
        "Model prediction:",
        "Default" if prediction == 1 else "Non-default"
    )

st.divider()

st.caption(
    "Academic Machine Learning Project | "
    "This prediction is an educational estimate, "
    "not a real loan approval decision."
)
