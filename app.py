
import os
import joblib
import pandas as pd
import streamlit as st

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AI Credit Risk Scoring",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #10111b;
    color: white;
}
.main-title {
    text-align: center;
    color: #a78bfa;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #c4b5fd;
    font-size: 16px;
}
div.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #4f46e5);
    color: white;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# MODEL LOADING
# ==========================================

MODEL_PATH = "credit_risk_scoring.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "credit_risk_model.pkl not found in repository."
        )

    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">💳 AI CREDIT RISK SCORING SYSTEM</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning Based Loan Default Prediction</div>',
    unsafe_allow_html=True
)

st.write("")
st.markdown(
    "<center>Developed by Priyanshu Raj Tiwari, "
    "Dhruv Singh and Shivam Dhar Dubey</center>",
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("💳 Credit Risk AI")
st.sidebar.write("Machine Learning Project")
st.sidebar.divider()

st.sidebar.info(
    "Enter applicant details to estimate loan default probability."
)

st.sidebar.caption("Developed by Priyanshu Raj Tiwari and Team")

# ==========================================
# APPLICANT INFORMATION
# ==========================================

st.header("👤 Applicant Information")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=25
    )

    income = st.number_input(
        "Annual Income (₹)",
        min_value=1,
        value=60000
    )

    employment = st.number_input(
        "Employment Length (Years)",
        min_value=0,
        value=3
    )

    home = st.selectbox(
        "Home Ownership",
        ["RENT", "OWN", "MORTGAGE", "OTHER"]
    )

    intent = st.selectbox(
        "Loan Intent",
        [
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "PERSONAL",
            "DEBTCONSOLIDATION",
            "HOMEIMPROVEMENT"
        ]
    )

with col2:

    grade = st.selectbox(
        "Loan Grade",
        ["A", "B", "C", "D", "E", "F", "G"]
    )

    amount = st.number_input(
        "Loan Amount (₹)",
        min_value=1,
        value=10000
    )

    interest = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        max_value=100.0,
        value=11.5,
        step=0.1
    )

    previous_default = st.selectbox(
        "Previous Default on File",
        ["N", "Y"]
    )

    history = st.number_input(
        "Credit History Length (Years)",
        min_value=0,
        value=4
    )

# ==========================================
# FINANCIAL CALCULATION
# ==========================================

loan_percent_income = amount / income

st.divider()

st.subheader("📈 Financial Overview")

metric1, metric2, metric3 = st.columns(3)

metric1.metric("Annual Income", f"₹{income:,.0f}")
metric2.metric("Loan Amount", f"₹{amount:,.0f}")
metric3.metric(
    "Loan-to-Income Ratio",
    f"{loan_percent_income:.3f}"
)

# ==========================================
# PREDICTION
# ==========================================

if st.button("🔍 PREDICT CREDIT RISK"):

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

    try:

        prediction = model.predict(applicant)[0]

        probabilities = model.predict_proba(applicant)[0]

        classes = list(model.classes_)

        positive_labels = [1, "1", True, "Y", "YES", "DEFAULT"]

        default_index = next(
            (
                i for i, label in enumerate(classes)
                if label in positive_labels
            ),
            None
        )

        if default_index is None:
            st.error(
                "Default class not found. Check model.classes_."
            )
            st.stop()

        risk_probability = float(
            probabilities[default_index]
        )

        if risk_probability < 0.30:
            risk = "LOW"

        elif risk_probability < 0.65:
            risk = "MEDIUM"

        else:
            risk = "HIGH"

        st.divider()

        st.header("📊 Credit Risk Prediction Results")

        result1, result2 = st.columns(2)

        result1.metric(
            "Default Probability",
            f"{risk_probability * 100:.2f}%"
        )

        result2.metric(
            "Risk Classification",
            risk
        )

        st.progress(risk_probability)

        if risk == "LOW":
            st.success(
                "LOW RISK: The model estimates a lower probability of loan default."
            )

        elif risk == "MEDIUM":
            st.warning(
                "MEDIUM RISK: The model estimates a moderate probability of loan default."
            )

        else:
            st.error(
                "HIGH RISK: The model estimates a higher probability of loan default."
            )

        predicted_default = prediction == classes[default_index]

        st.subheader("Model Decision")

        if predicted_default:
            st.write("Prediction: **Default**")
        else:
            st.write("Prediction: **Non-Default**")

        with st.expander("View Applicant Details"):
            st.dataframe(
                applicant,
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <center>
    <p>💳 AI Credit Risk Scoring System</p>
    <p>Machine Learning Academic Project</p>
    <p>Developed by Priyanshu Raj Tiwari, Dhruv Singh and Shivam Dhar Dubey</p>
    <p>Educational estimate only. Not an actual loan approval decision.</p>
    </center>
    """,
    unsafe_allow_html=True
)
