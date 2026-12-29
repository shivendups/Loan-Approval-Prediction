import streamlit as st
import pandas as pd
import joblib

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# ------------------------------
# LOAD MODEL
# ------------------------------
@st.cache_resource
def load_model():
    return joblib.load("loan_model.pkl")

model = load_model()

# ------------------------------
# PREMIUM CSS
# ------------------------------

st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(135deg, #0F172A, #1E1B4B);
    color: #F8FAFC;
}

/* Main text visibility */
.stApp p,
.stApp label,
.stApp span,
.stApp div,
.stMarkdown,
.stMarkdown p {
    color: #E2E8F0;
}

/* Headings */
h1, h2, h3, h4 {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #F8FAFC !important;
}

/* Input fields */
.stSelectbox div[data-baseweb="select"],
.stNumberInput input,
.stTextInput input,
.stTextArea textarea {
    background-color: #F8FAFC !important;
    color: #111827 !important;
    border: 1px solid #A78BFA !important;
    border-radius: 8px !important;
}

/* Dropdown text */
.stSelectbox div[data-baseweb="select"] * {
    color: #111827 !important;
}

/* Input labels */
.stNumberInput label,
.stSelectbox label,
.stTextInput label,
.stTextArea label {
    color: #F8FAFC !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton > button {
    background: #7C3AED !important;
    color: #FFFFFF !important;
    border: 1px solid #A78BFA !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

.stButton > button:hover {
    background: #6D28D9 !important;
    border-color: #C4B5FD !important;
}

/* Cards and containers */
div[data-testid="stMetric"],
div[data-testid="stForm"] {
    background: #1E293B;
    border: 1px solid #475569;
    border-radius: 12px;
    padding: 12px;
}

/* Placeholder text */
input::placeholder,
textarea::placeholder {
    color: #64748B !important;
}

/* Footer text */
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ------------------------------
# SIDEBAR
# ------------------------------
st.sidebar.image(
"https://img.icons8.com/color/96/bank-building.png",
width=80
)

st.sidebar.title("Loan Prediction")

st.sidebar.success("Machine Learning Project")

st.sidebar.markdown("""
### Technologies

✔ Python

✔ Streamlit

✔ Scikit-Learn

✔ Random Forest

---

Developed by

**Shivendu Pratap Singh **

""")

# ------------------------------
# HEADER
# ------------------------------
st.markdown(
'<p class="main-title">🏦 Loan Approval Prediction</p>',
unsafe_allow_html=True
)

st.markdown(
'<p class="sub-title">AI Powered Banking Decision Support System</p>',
unsafe_allow_html=True
)

st.markdown("---")
# ------------------------------
# INPUT SECTION
# ------------------------------

left, right = st.columns(2)

with left:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("👤 Applicant Details")

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    married = st.selectbox(
        "Married",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["0", "1", "2", "3+"]
    )

    education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    self_employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    property_area = st.selectbox(
        "Property Area",
        ["Urban", "Semiurban", "Rural"]
    )

    st.markdown("</div>", unsafe_allow_html=True)

with right:

    st.markdown('<div class="card">', unsafe_allow_html=True)

    st.subheader("💰 Financial Details")

    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0,
        value=5000,
        step=500
    )

    coapplicant_income = st.number_input(
        "Coapplicant Income",
        min_value=0,
        value=0,
        step=500
    )

    loan_amount = st.number_input(
        "Loan Amount (in thousands)",
        min_value=0,
        value=150,
        step=5
    )

    loan_term = st.selectbox(
        "Loan Amount Term",
        [12, 36, 60, 84, 120, 180, 240, 300, 360]
    )

    credit_history = st.selectbox(
        "Credit History",
        [1.0, 0.0],
        format_func=lambda x: "Good (1)" if x == 1.0 else "Bad (0)"
    )

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

predict = st.button(
    "🚀 Predict Loan Status",
    use_container_width=True
)

st.markdown("---")
# ------------------------------
# PREDICTION
# ------------------------------

if predict:

    input_df = pd.DataFrame({
        "Gender": [gender],
        "Married": [married],
        "Dependents": [dependents],
        "Education": [education],
        "Self_Employed": [self_employed],
        "ApplicantIncome": [applicant_income],
        "CoapplicantIncome": [coapplicant_income],
        "LoanAmount": [loan_amount],
        "Loan_Amount_Term": [loan_term],
        "Credit_History": [credit_history],
        "Property_Area": [property_area]
    })

    prediction = model.predict(input_df)

    st.markdown("## 📊 Prediction Result")

    if prediction[0] == "Y":

        st.balloons()

        st.markdown("""
        <div class="result-success">
        ✅ LOAN APPROVED
        </div>
        """, unsafe_allow_html=True)

        st.success("Congratulations! Based on the provided information, the applicant is likely to get the loan approved.")

        c1, c2, c3 = st.columns(3)

        c1.metric("Credit History", "Excellent ✅")
        c2.metric("Application", "Eligible")
        c3.metric("Status", "Approved")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="tip">
        <b>Why Approved?</b><br><br>

        ✔ Good Credit History<br>
        ✔ Suitable Income<br>
        ✔ Acceptable Loan Amount<br>
        ✔ Eligible Applicant Profile

        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-fail">
        ❌ LOAN REJECTED
        </div>
        """, unsafe_allow_html=True)

        st.error("Based on the provided information, the applicant is less likely to receive loan approval.")

        c1, c2, c3 = st.columns(3)

        c1.metric("Credit History", "Needs Improvement")
        c2.metric("Application", "Review Needed")
        c3.metric("Status", "Rejected")

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="tip">
        <b>Suggestions to Improve Approval Chances</b><br><br>

        ✔ Improve Credit History<br>
        ✔ Increase Applicant Income<br>
        ✔ Reduce Loan Amount<br>
        ✔ Add Eligible Co-applicant

        </div>
        """, unsafe_allow_html=True)
        # ------------------------------
# FOOTER
# ------------------------------

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("🤖 Machine Learning")

with col2:
    st.info("🏦 Banking AI")

with col3:
    st.info("⚡ Streamlit Web App")

st.markdown("<br>", unsafe_allow_html=True)

st.markdown("""
<div style="
text-align:center;
padding:20px;
background:Teal;
border-radius:12px;
box-shadow:0px 0px 10px rgba(0,0,0,.1);
">

<h3>🏦 Loan Approval Prediction System</h3>

<p>
A Machine Learning based web application that predicts whether a loan
application is likely to be approved based on applicant details.
</p>

<hr>

<p>
<b>Technologies Used</b><br>
Python • Streamlit • Scikit-Learn • Pandas • Joblib
</p>

<p style="color:gray;">
Developed by <b>Shivendu Pratap Singh</b><br>
B.Tech in CS(AI)
</p>

</div>
""", unsafe_allow_html=True)