import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns


# LOAD MODEL AND PAGE SETUP

st.set_page_config(page_title="Employee Burn Rate Prediction", layout="wide")
st.title(" Employee Burn Rate Prediction App")
st.markdown("This interactive tool allows you to explore insights and predict employee burn rate based on key workplace factors.")

# Load your trained model
model = joblib.load("tuned_gradient_boosting_model.pkl")


# SIDEBAR INPUTS

st.sidebar.header("Enter Employee Details")

# Numeric Inputs
designation = st.sidebar.slider("designation_level (1-5)", 1, 5, 2)
resource_allocation = st.sidebar.slider("resource_allocation (1-10)", 1, 10, 5)
mental_fatigue_score = st.sidebar.slider("mental_fatigue_score (0-10)", 0.0, 10.0, 5.0)

# Categorical Inputs
gender = st.sidebar.selectbox("gender", ["Male", "Female"])
company_type = st.sidebar.selectbox("company_type", ["Service", "Product"])
wfh_setup_available = st.sidebar.selectbox("wfh_setup_available", ["Yes", "No"])


# PREDICTION SECTION

st.subheader(" Predict Burn Rate")

# Create input DataFrame
input_data = pd.DataFrame({
    'designation': [designation],
    'resource_allocation': [resource_allocation],
    'mental_fatigue_score': [mental_fatigue_score],
    'gender': [gender],
    'company_type': [company_type],
    'wfh_setup_available': [wfh_setup_available]
})

if st.button("Predict Burn Rate"):
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Burn Rate: **{prediction:.3f}**")
    if prediction > 0.6:
        st.warning(" High risk of burnout. Consider reducing workload or providing more resources.")
    elif prediction > 0.4:
        st.info(" Moderate risk of burnout. Monitor work-life balance.")
    else:
        st.success(" Low risk of burnout. Keep up the healthy balance!")


# INSIGHTS SECTION

st.subheader(" Insights")

feature_importance = pd.DataFrame({
    "Feature": ["mental_fatigue_score", "resource_allocation", "designation", "wfh_setup_available (Yes)", "gender (Male)"],
    "Importance": [0.943, 0.046, 0.006, 0.003, 0.001]
})

fig, ax = plt.subplots(figsize=(6,4))
sns.barplot(data=feature_importance, x="Importance", y="Feature", ax=ax, palette="Blues_d")
ax.set_title("Feature Importance (Top 5)")
st.pyplot(fig)

st.markdown("""
**Interpretation:**
- Mental fatigue score is the most critical factor influencing burnout.  
- Employees with higher fatigue levels tend to have higher burn rates.  
- Resource allocation and designation also play moderate roles.
""")
