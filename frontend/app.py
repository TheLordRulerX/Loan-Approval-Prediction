from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import streamlit as st

from api.prediction_service import (
    credit_history_default_rates,
    estimate_application,
    load_or_train_model,
)


st.set_page_config(
    page_title="Loan Default Risk Studio",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root {--ink:#142b3b; --muted:#627786; --teal:#137c78; --mint:#e8f5f1; --line:#e5ecef;}
    html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
    .stApp {background:linear-gradient(180deg,#f7fafb 0%,#ffffff 42%); color:var(--ink);}
    .block-container {max-width:1180px; padding-top:1.7rem; padding-bottom:3rem;}
    .hero {position:relative; overflow:hidden; padding:2rem 2.2rem; border-radius:22px;
      background:linear-gradient(118deg,#102a43 0%,#165a68 58%,#137c78 100%); color:#fff;
      box-shadow:0 18px 42px rgba(16,42,67,.16); margin-bottom:1.1rem;}
    .hero:after {content:''; position:absolute; width:260px; height:260px; border-radius:50%;
      right:-65px; top:-155px; border:1px solid rgba(255,255,255,.2); box-shadow:0 0 0 34px rgba(255,255,255,.04),0 0 0 70px rgba(255,255,255,.03);}
    .hero h1 {font-family:'Manrope',sans-serif; font-size:2.15rem; font-weight:800; color:#fff; margin:0; letter-spacing:-.04em;}
    .hero p {color:#d7e8e9; margin:.45rem 0 0; font-size:1rem;}
    .eyebrow {font-size:.72rem; text-transform:uppercase; letter-spacing:.16em; font-weight:700; color:#9fe0d1; margin-bottom:.65rem;}
    h2,h3 {font-family:'Manrope',sans-serif; color:#142b3b; letter-spacing:-.025em;}
    [data-testid="stMetric"] {background:#fff; border:1px solid var(--line); border-radius:15px; padding:14px 17px; box-shadow:0 4px 14px rgba(20,43,59,.035);}
    [data-testid="stForm"] {background:#fff; border:1px solid var(--line); padding:1.2rem 1.25rem; border-radius:18px; box-shadow:0 8px 28px rgba(20,43,59,.045);}
    div.stButton > button[kind="primary"], button[kind="primaryFormSubmit"] {border:0; border-radius:11px; font-weight:700; background:linear-gradient(110deg,#137c78,#1b9387); min-height:46px;}
    div.stButton > button[kind="primary"]:hover, button[kind="primaryFormSubmit"]:hover {background:#0f6967; border:0;}
    .stTabs [data-baseweb="tab-list"] {gap:8px; border-bottom:1px solid var(--line);}
    .stTabs [data-baseweb="tab"] {height:48px; border-radius:10px 10px 0 0; padding:0 18px; font-weight:600;}
    .note {background:#eef7f5; border-left:4px solid #2c9c89; padding:13px 16px; border-radius:8px; color:#315a59; font-size:.9rem;}
    .section-kicker {font-size:.75rem; color:#137c78; font-weight:700; letter-spacing:.1em; text-transform:uppercase; margin:0 0 .3rem;}
    footer {visibility:hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Decision support demo</div>
      <h1>Loan Default Risk Studio</h1>
      <p>Explore a default-risk estimate and the patterns behind the model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="note">Built with the synthetic Kaggle Playground Series S4E10 dataset. '
    'Class 1 is interpreted as default-like. The synthetic target is not a verified lending outcome. This demo does not make real lending decisions.</div>',
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_model_bundle():
    return load_or_train_model()


try:
    with st.spinner("Preparing the prediction model…"):
        pipeline, model_metadata = get_model_bundle()
except Exception as exc:
    st.error(f"The model could not be prepared. Check that the Kaggle training CSV is in `data/raw/`. Details: {exc}")
    st.stop()

if model_metadata.get("trained_by") == "Streamlit first run":
    st.toast("Model trained automatically from the included dataset.", icon="✅")

estimate_tab, insights_tab = st.tabs(["Application estimate", "Dataset insights"])

with estimate_tab:
    header, model_card = st.columns([1.6, 1], gap="large")
    with header:
        st.markdown('<p class="section-kicker">Applicant profile</p>', unsafe_allow_html=True)
        st.subheader("Build an application profile")
        st.write("Choose the details below. The loan to income ratio is calculated from income and requested amount.")
    with model_card:
        st.markdown('<p class="section-kicker">Active model</p>', unsafe_allow_html=True)
        st.metric("Selected classifier", model_metadata.get("selected_model", "Unavailable"))
        f1_summary = model_metadata.get("validation_metrics", {}).get("F1", {})
        auc_summary = model_metadata.get("validation_metrics", {}).get("ROC AUC", {})
        metric_cols = st.columns(2)
        if isinstance(f1_summary, dict) and "mean" in f1_summary:
            metric_cols[0].metric("Validation F1", f"{f1_summary['mean']:.3f} ± {f1_summary.get('std', 0):.3f}")
        if isinstance(auc_summary, dict) and "mean" in auc_summary:
            metric_cols[1].metric("Validation ROC AUC", f"{auc_summary['mean']:.3f} ± {auc_summary.get('std', 0):.3f}")

    with st.form("application_form", clear_on_submit=False):
        st.markdown('<p class="section-kicker">Personal details</p>', unsafe_allow_html=True)
        personal_cols = st.columns(4)
        age = personal_cols[0].number_input("Age", min_value=18, max_value=100, value=28, step=1)
        income = personal_cols[1].number_input("Annual income", min_value=1, max_value=2_000_000, value=60_000, step=1_000)
        employment = personal_cols[2].number_input("Employment years", min_value=0.0, max_value=60.0, value=4.0, step=1.0)
        home = personal_cols[3].selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"])

        st.markdown('<p class="section-kicker">Loan details</p>', unsafe_allow_html=True)
        loan_cols = st.columns(4)
        intent = loan_cols[0].selectbox(
            "Purpose",
            ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
        )
        grade = loan_cols[1].selectbox("Loan grade", list("ABCDEFG"), index=1)
        amount = loan_cols[2].number_input("Requested amount", min_value=500, max_value=100_000, value=8_000, step=500)
        rate = loan_cols[3].number_input("Interest rate (%)", min_value=0.0, max_value=40.0, value=10.0, step=0.25)

        credit_cols = st.columns(3)
        credit_years = credit_cols[0].number_input("Credit history (years)", min_value=0, max_value=60, value=5, step=1)
        previous_default_label = credit_cols[1].selectbox("Previous default on file", ["No", "Yes"])
        ratio = amount / income
        credit_cols[2].metric("Loan to income", f"{ratio:.1%}")

        submitted = st.form_submit_button("Estimate default risk", type="primary", width="stretch")

    if submitted:
        application = {
            "person_age": age,
            "person_income": income,
            "person_home_ownership": home,
            "person_emp_length": employment,
            "loan_intent": intent,
            "loan_grade": grade,
            "loan_amnt": amount,
            "loan_int_rate": rate,
            "loan_percent_income": ratio,
            "cb_person_default_on_file": "Y" if previous_default_label == "Yes" else "N",
            "cb_person_cred_hist_length": credit_years,
        }
        try:
            predicted_class, class_one_probability = estimate_application(application, pipeline)
            st.divider()
            result_col, probability_col, meter_col = st.columns([1.1, 1, 1.35], gap="medium")
            with result_col:
                if predicted_class == 1:
                    st.warning("Model estimate: Default-like (class 1)")
                else:
                    st.info("Model estimate: Non-default-like (class 0)")
            probability_col.metric("Estimated class 1 probability", f"{class_one_probability:.1%}")
            with meter_col:
                st.caption("Probability scale")
                st.progress(class_one_probability, text=f"{class_one_probability:.0%}")
            st.caption("The probability is a model estimate, not a guarantee or a real lender decision.")
        except Exception as exc:
            st.error(f"An estimate could not be produced: {exc}")

with insights_tab:
    st.markdown('<p class="section-kicker">Training data</p>', unsafe_allow_html=True)
    st.subheader("Default-like patterns by credit history")
    st.write("Observed default-like share across credit history length groups in the labeled training data.")
    rates = credit_history_default_rates()
    chart_col, context_col = st.columns([1.7, 1], gap="large")
    with chart_col:
        fig, ax = plt.subplots(figsize=(9, 4.7))
        bars = ax.bar(rates.index.astype(str), rates.values * 100, color=["#a5d8cf", "#75c2b4", "#43a998", "#248e83", "#176c71"], width=0.68)
        ax.set_ylabel("Default-like applications (%)")
        ax.set_xlabel("Credit history length")
        ax.set_ylim(0, max(100, float(rates.max()) * 115))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with context_col:
        st.metric("Overall default-like rate", f"{model_metadata.get('dataset_positive_rate', 0.142):.1%}")
        st.metric("Labeled applications", f"{model_metadata.get('training_rows', 58_645):,}")
        st.markdown(
            '<div class="note">These are descriptive patterns in synthetic data. '
            'They do not show cause and effect.</div>',
            unsafe_allow_html=True,
        )
    st.caption("Source: Kaggle Playground Series S4E10. The competition records are synthetic.")

st.divider()
st.caption("Loan Default Risk Studio  ·  Kaggle Playground Series S4E10")
