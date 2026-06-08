import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
 
# ── Load model and explainer (cached so they only initialise once) ───────────
@st.cache_resource
def load_model():
    return joblib.load("xgb_model.pkl")
 
@st.cache_resource
def load_explainer(_model):
    return shap.Explainer(_model)
 
model     = load_model()
explainer = load_explainer(model)
 
# ── Page config ──────────────────────────────────────────────────────────────
st.title("Credit Default Risk Predictor")
st.markdown("Adjust the borrower characteristics below to see their predicted default probability and what's driving it.")
 
# ── Sidebar inputs ───────────────────────────────────────────────────────────
st.sidebar.header("Borrower Characteristics")
 
age               = st.sidebar.slider("Age",                         18,  100, 40)
monthly_income    = st.sidebar.slider("Monthly Income ($)",           0, 50000, 5000, step=500)
dependents        = st.sidebar.slider("Number of Dependents",         0,   10,  0)
revolving_util    = st.sidebar.slider("Revolving Utilisation (0–1)", 0.0,  1.0, 0.3, step=0.01)
debt_ratio        = st.sidebar.slider("Debt Ratio",                  0.0, 10.0, 0.3, step=0.01)
open_credit_lines = st.sidebar.slider("Open Credit Lines",            0,   30,  5)
real_estate_loans = st.sidebar.slider("Real Estate Loans",            0,   10,  1)
late_30_59        = st.sidebar.slider("Times 30–59 Days Late",        0,   10,  0)
late_60_89        = st.sidebar.slider("Times 60–89 Days Late",        0,   10,  0)
late_90           = st.sidebar.slider("Times 90+ Days Late",          0,   10,  0)
 
# ── Feature engineering (must match notebook exactly) ────────────────────────
income_per_dependent = monthly_income / (dependents + 1)
total_late           = late_30_59 + late_60_89 + late_90
ever_late            = int(total_late > 0)
severe_delinquency   = int(late_90 > 0)
unsecured_ratio      = open_credit_lines / (real_estate_loans + 1)
 
# Apply log transforms used in training
debt_ratio_log     = np.log1p(debt_ratio)
monthly_income_log = np.log1p(monthly_income)
 
# ── Build input dataframe (column order must match training data) ─────────────
input_df = pd.DataFrame([{
    "revolving_util":       revolving_util,
    "age":                  age,
    "late_30_59":           late_30_59,
    "debt_ratio":           debt_ratio_log,
    "monthly_income":       monthly_income_log,
    "open_credit_lines":    open_credit_lines,
    "late_90":              late_90,
    "real_estate_loans":    real_estate_loans,
    "late_60_89":           late_60_89,
    "dependents":           dependents,
    "income_per_dependent": income_per_dependent,
    "total_late":           total_late,
    "ever_late":            ever_late,
    "severe_delinquency":   severe_delinquency,
    "unsecured_ratio":      unsecured_ratio,
}])
 
# ── Prediction ────────────────────────────────────────────────────────────────
prob = model.predict_proba(input_df)[0][1]
 
if prob < 0.10:
    risk_label, colour = "Low Risk", "green"
elif prob < 0.25:
    risk_label, colour = "Moderate Risk", "orange"
else:
    risk_label, colour = "High Risk", "red"
 
st.markdown(f"## Default Probability: :{colour}[{prob:.1%}] — {risk_label}")
st.progress(float(prob))
 
# ── SHAP waterfall ────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("What's driving this prediction?")
st.caption("Red bars push the risk up, blue bars push it down. The base value is the model's average prediction across all borrowers.")
 
shap_values = explainer(input_df)
 
fig = plt.gcf()
shap.plots.waterfall(shap_values[0], show=False)
st.pyplot(fig, bbox_inches="tight")
plt.close(fig)