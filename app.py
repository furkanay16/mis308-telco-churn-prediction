import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

* { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0f14;
    color: #e8eaf0;
}

.stApp {
    background: linear-gradient(135deg, #0d0f14 0%, #111520 50%, #0d1018 100%);
    min-height: 100vh;
}

/* Header */
.hero {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem 1rem;
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(90deg, #4fc3f7, #00e5ff, #18ffff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    letter-spacing: -1px;
}
.hero p {
    color: #6b7280;
    font-size: 1rem;
    margin-top: 0.5rem;
    font-weight: 300;
}
.badge {
    display: inline-block;
    background: rgba(79,195,247,0.1);
    border: 1px solid rgba(79,195,247,0.25);
    color: #4fc3f7;
    border-radius: 999px;
    padding: 3px 14px;
    font-size: 0.75rem;
    font-family: 'DM Sans', monospace;
    margin-bottom: 1rem;
    letter-spacing: 0.05em;
}

/* Cards */
.card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.85rem;
    font-weight: 700;
    color: #4fc3f7;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 1rem;
}

/* Result boxes */
.result-high {
    background: linear-gradient(135deg, rgba(239,68,68,0.15), rgba(239,68,68,0.05));
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-low {
    background: linear-gradient(135deg, rgba(34,197,94,0.15), rgba(34,197,94,0.05));
    border: 1px solid rgba(34,197,94,0.4);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
}
.result-num {
    font-family: 'Syne', sans-serif;
    font-size: 4rem;
    font-weight: 800;
    line-height: 1;
}
.result-label {
    font-size: 1rem;
    font-weight: 500;
    margin-top: 0.5rem;
    opacity: 0.85;
}
.result-sub {
    font-size: 0.8rem;
    opacity: 0.55;
    margin-top: 0.4rem;
}

/* Gauge bar */
.gauge-wrap { margin-top: 1.2rem; }
.gauge-track {
    background: rgba(255,255,255,0.07);
    border-radius: 999px;
    height: 10px;
    overflow: hidden;
}
.gauge-fill-red  { background: linear-gradient(90deg, #f97316, #ef4444); border-radius: 999px; height: 100%; transition: width 0.8s ease; }
.gauge-fill-green{ background: linear-gradient(90deg, #22c55e, #4ade80); border-radius: 999px; height: 100%; transition: width 0.8s ease; }

/* Streamlit widget overrides */
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stNumberInput"] > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 8px !important;
    color: #e8eaf0 !important;
}
label { color: #9ca3af !important; font-size: 0.85rem !important; }

div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #0ea5e9, #06b6d4) !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2rem !important;
    width: 100% !important;
    letter-spacing: 0.05em !important;
    transition: all 0.2s !important;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(14,165,233,0.35) !important;
}

/* Divider */
hr { border-color: rgba(255,255,255,0.06) !important; margin: 1.5rem 0 !important; }

.stSlider > div > div > div { background: rgba(79,195,247,0.3) !important; }

/* Risk factors */
.factor-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.5rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    font-size: 0.88rem;
}
.factor-label { color: #9ca3af; }
.factor-val   { font-weight: 500; color: #e8eaf0; }
.factor-bad   { color: #f87171 !important; }
.factor-good  { color: #4ade80 !important; }
</style>
""", unsafe_allow_html=True)

# ── Train model (cached) ─────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    csv_path = "telco_churn.csv"
    if os.path.exists("/kaggle/input"):
        for root, dirs, files in os.walk("/kaggle/input"):
            for file in files:
                if file.endswith(".csv") and "churn" in file.lower():
                    csv_path = os.path.join(root, file)
                    break

    df = pd.read_csv(csv_path)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    df.drop(columns=['customerID'], inplace=True, errors='ignore')
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    le = LabelEncoder()
    for col in ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']:
        df[col] = le.fit_transform(df[col])

    ohe_cols = ['MultipleLines','InternetService','OnlineSecurity','OnlineBackup',
                'DeviceProtection','TechSupport','StreamingTV','StreamingMovies',
                'Contract','PaymentMethod']
    df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)

    X = df.drop('Churn', axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    X_train_sm, y_train_sm = SMOTE(random_state=42).fit_resample(X_train, y_train)

    model = GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=5,
        subsample=0.8, random_state=42)
    model.fit(X_train_sm, y_train_sm)

    return model, list(X.columns)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="badge">MIS 308 — Data Science Project</div>
    <h1>📡 Telco Churn Predictor</h1>
    <p>Gradient Boosting model · F1: 0.576 · AUC: 0.769 &nbsp;|&nbsp; Furkan AY — 230106003</p>
</div>
""", unsafe_allow_html=True)

# ── Load model ───────────────────────────────────────────────────────────────
with st.spinner("Loading model…"):
    model, feature_cols = load_model()

# ── Layout ───────────────────────────────────────────────────────────────────
left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown('<div class="card-title">Customer Information</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        gender       = st.selectbox("Gender", ["Male", "Female"])
        senior       = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner      = st.selectbox("Partner", ["Yes", "No"])
        dependents   = st.selectbox("Dependents", ["No", "Yes"])
        tenure       = st.slider("Tenure (months)", 0, 72, 12)
    with c2:
        phone        = st.selectbox("Phone Service", ["Yes", "No"])
        multi_lines  = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet     = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        contract     = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless    = st.selectbox("Paperless Billing", ["Yes", "No"])

    st.markdown("---")

    c3, c4 = st.columns(2)
    with c3:
        online_sec   = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_bkp   = st.selectbox("Online Backup",   ["No", "Yes", "No internet service"])
        dev_prot     = st.selectbox("Device Protection",["No", "Yes", "No internet service"])
        tech_supp    = st.selectbox("Tech Support",    ["No", "Yes", "No internet service"])
    with c4:
        stream_tv    = st.selectbox("Streaming TV",    ["No", "Yes", "No internet service"])
        stream_mov   = st.selectbox("Streaming Movies",["No", "Yes", "No internet service"])
        payment      = st.selectbox("Payment Method",  [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly      = st.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, 0.5)
        total        = st.number_input("Total Charges ($)", 0.0, 9000.0,
                                        round(monthly * max(tenure,1), 2), 1.0)

    st.markdown("")
    predict_btn = st.button("⚡  PREDICT CHURN RISK")

# ── Prediction ───────────────────────────────────────────────────────────────
with right:
    st.markdown('<div class="card-title">Prediction Result</div>', unsafe_allow_html=True)

    if predict_btn:
        # Build input row
        row = {
            'gender':          1 if gender == "Male" else 0,
            'SeniorCitizen':   1 if senior == "Yes" else 0,
            'Partner':         1 if partner == "Yes" else 0,
            'Dependents':      1 if dependents == "Yes" else 0,
            'tenure':          tenure,
            'PhoneService':    1 if phone == "Yes" else 0,
            'MonthlyCharges':  monthly,
            'TotalCharges':    total,
            'PaperlessBilling':1 if paperless == "Yes" else 0,
        }

        # OHE columns
        # MultipleLines
        row['MultipleLines_No phone service'] = 1 if multi_lines == "No phone service" else 0
        row['MultipleLines_Yes']              = 1 if multi_lines == "Yes" else 0
        # InternetService
        row['InternetService_Fiber optic']    = 1 if internet == "Fiber optic" else 0
        row['InternetService_No']             = 1 if internet == "No" else 0
        # add-ons
        for feat, val in [
            ('OnlineSecurity', online_sec), ('OnlineBackup', online_bkp),
            ('DeviceProtection', dev_prot), ('TechSupport', tech_supp),
            ('StreamingTV', stream_tv),     ('StreamingMovies', stream_mov)]:
            row[f'{feat}_No internet service'] = 1 if val == "No internet service" else 0
            row[f'{feat}_Yes']                 = 1 if val == "Yes" else 0
        # Contract
        row['Contract_One year'] = 1 if contract == "One year" else 0
        row['Contract_Two year'] = 1 if contract == "Two year" else 0
        # Payment
        row['PaymentMethod_Credit card (automatic)']  = 1 if payment == "Credit card (automatic)" else 0
        row['PaymentMethod_Electronic check']         = 1 if payment == "Electronic check" else 0
        row['PaymentMethod_Mailed check']             = 1 if payment == "Mailed check" else 0

        # Align to model feature columns
        X_input = pd.DataFrame([row])
        for col in feature_cols:
            if col not in X_input.columns:
                X_input[col] = 0
        X_input = X_input[feature_cols]

        prob    = model.predict_proba(X_input)[0][1]
        pct     = int(prob * 100)
        is_high = prob >= 0.5

        color_class = "result-high" if is_high else "result-low"
        fill_class  = "gauge-fill-red" if is_high else "gauge-fill-green"
        verdict     = "HIGH RISK" if is_high else "LOW RISK"
        verdict_col = "#f87171" if is_high else "#4ade80"
        subtext     = "This customer is likely to churn." if is_high else "This customer is likely to stay."

        st.markdown(f"""
        <div class="{color_class}">
            <div class="result-num" style="color:{verdict_col}">{pct}%</div>
            <div class="result-label" style="color:{verdict_col}">{verdict}</div>
            <div class="result-sub">{subtext}</div>
            <div class="gauge-wrap">
                <div class="gauge-track">
                    <div class="{fill_class}" style="width:{pct}%"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Risk factor analysis
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="card-title">Risk Factor Analysis</div>', unsafe_allow_html=True)

        factors = []
        if contract == "Month-to-month":
            factors.append(("Contract type", "Month-to-month ↑", "bad"))
        elif contract in ["One year", "Two year"]:
            factors.append(("Contract type", f"{contract} ↓", "good"))
        if tenure < 12:
            factors.append(("Tenure", f"{tenure} months (new customer) ↑", "bad"))
        elif tenure > 36:
            factors.append(("Tenure", f"{tenure} months (loyal) ↓", "good"))
        else:
            factors.append(("Tenure", f"{tenure} months", "neutral"))
        if internet == "Fiber optic":
            factors.append(("Internet service", "Fiber optic ↑", "bad"))
        if payment == "Electronic check":
            factors.append(("Payment method", "Electronic check ↑", "bad"))
        elif "automatic" in payment:
            factors.append(("Payment method", "Automatic payment ↓", "good"))
        if tech_supp == "Yes":
            factors.append(("Tech Support", "Active ↓", "good"))
        elif tech_supp == "No":
            factors.append(("Tech Support", "Not subscribed ↑", "bad"))
        if online_sec == "Yes":
            factors.append(("Online Security", "Active ↓", "good"))
        elif online_sec == "No":
            factors.append(("Online Security", "Not subscribed ↑", "bad"))

        html_factors = ""
        for label, val, kind in factors:
            css = "factor-bad" if kind=="bad" else ("factor-good" if kind=="good" else "factor-val")
            html_factors += f'<div class="factor-row"><span class="factor-label">{label}</span><span class="{css}">{val}</span></div>'

        st.markdown(f'<div class="card">{html_factors}</div>', unsafe_allow_html=True)

        # Recommendation
        st.markdown('<div class="card-title">Recommendation</div>', unsafe_allow_html=True)
        if is_high:
            recs = [
                "🎯 Offer a discounted annual contract upgrade",
                "📞 Schedule a proactive customer service call",
                "🔒 Offer a free 3-month Tech Support trial",
                "💳 Incentivize switch to automatic payment",
            ]
        else:
            recs = [
                "✅ Customer is stable — no urgent action needed",
                "💡 Consider upselling premium add-on services",
                "🎁 Reward loyalty with a retention bonus",
            ]
        for r in recs:
            st.markdown(f"- {r}")

    else:
        st.markdown("""
        <div style="text-align:center; padding:4rem 1rem; color:#4b5563;">
            <div style="font-size:3rem; margin-bottom:1rem;">📊</div>
            <div style="font-family:'Syne',sans-serif; font-size:1.1rem; color:#6b7280;">
                Fill in the customer details<br>and click <b style="color:#4fc3f7">PREDICT</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#374151; font-size:0.78rem; padding:0.5rem 0 1rem 0;">
    MIS 308 Data Science Project &nbsp;·&nbsp; Furkan AY (230106003) &nbsp;·&nbsp;
    Ostim Technical University &nbsp;·&nbsp; Model: Gradient Boosting &nbsp;·&nbsp;
    Dataset: Telco Customer Churn (Kaggle)
</div>
""", unsafe_allow_html=True)
