import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# Set page configuration
st.set_page_config(page_title="Open Finance Credit Risk Engine", layout="wide")

st.title("🏦 Open Finance Credit Risk & Underwriting Dashboard")
st.markdown("This portal allows underwriting teams to evaluate loan applications using real-time open-banking transaction behaviors instead of static credit scores.")

# 1. Load data and model artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load('credit_risk_model.pkl')
    master_df = pd.read_csv('master_features.csv')
    X_sample = pd.read_csv('X_train_sample.csv')
    return model, master_df, X_sample

try:
    model, master_df, X_sample = load_artifacts()
except FileNotFoundError:
    st.error("❌ Missing required project files! Please ensure you have run 'generate_data.py', 'engineer_features.py', and 'train_model.py' first.")
    st.stop()

# 2. Sidebar Navigation / Applicant Selection
st.sidebar.header("📋 Underwriting Queue")
selected_user_id = st.sidebar.selectbox(
    "Select an Applicant ID to Assess:", 
    options=master_df['user_id'].values
)

# Extract selected user's profile and raw features
user_row = master_df[master_df['user_id'] == selected_user_id].iloc[0]

# 3. Format input exactly how the model expects it (handling One-Hot Encodings)
def prepare_input_for_model(user_data, training_columns):
    # FIX: Changed 0 to 0.0 so Pandas initializes columns as float64
    input_df = pd.DataFrame(0.0, index=[0], columns=training_columns)
    
    # Map numerical values directly
    for col in user_data.index:
        if col in input_df.columns:
            input_df.at[0, col] = user_data[col]
            
    # Explicitly handle one-hot encoded strings
    emp_col = f"employment_status_{user_data['employment_status']}"
    house_col = f"housing_status_{user_data['housing_status']}"
    
    if emp_col in input_df.columns: input_df.at[0, emp_col] = 1
    if house_col in input_df.columns: input_df.at[0, house_col] = 1
    
    return input_df

model_input = prepare_input_for_model(user_row, X_sample.columns)

# 4. Generate Predictions
probability_of_default = model.predict_proba(model_input)[0][1]
risk_tier = "🔴 HIGH RISK" if probability_of_default > 0.50 else "🟡 MEDIUM RISK" if probability_of_default > 0.20 else "🟢 LOW RISK"

# --- UI LAYOUT ---

# Top Row Metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Applicant ID", value=f"#{selected_user_id}")
with col2:
    st.metric(label="Employment Type", value=user_row['employment_status'])
with col3:
    st.metric(label="Calculated Risk Tier", value=risk_tier)
with col4:
    st.metric(label="Probability of Default (PD)", value=f"{probability_of_default * 100:.1f}%")

st.markdown("---")

# Layout Split: Features vs Machine Learning Breakdown
left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("📊 Transactional Health Indicators")
    
    # Clean up display values
    st.write(f"**Annual Stated Income:** £{user_row['annual_income']:,}")
    st.write(f"**Average Running Bank Balance:** £{user_row['Average_Running_Balance']:,.2f}")
    st.write(f"**Lowest Balance Trajectory:** £{user_row['Minimum_Balance_Reached']:,.2f}")
    st.write(f"**Rent-to-Income Ratio:** {user_row['Rent_to_Income_Ratio'] * 100:.1f}%")
    st.write(f"**Discretionary Spend Ratio:** {user_row['Discretionary_to_Income_Ratio'] * 100:.1f}%")
    
    # Warning flags
    if user_row['Gambling_Count'] > 15:
        st.warning(f"⚠️ High Gambling Activity Detected: {int(user_row['Gambling_Count'])} transactions over 12 months.")

with right_col:
    st.subheader("🔍 Model Explainability (SHAP Value)")
    st.caption("This visualization breaks open the 'Black Box' to reveal exactly *why* the model assigned this specific risk probability.")
    
    # Compute SHAP Values on the fly for this user
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(model_input)
    
    # Generate matplotlib waterfall chart natively
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Slicing syntax: [sample_index, feature_indices, class_index]
    # This specifically targets Class 1 (Probability of Default)
    shap.plots.waterfall(shap_values[0, :, 1], max_display=6, show=False)
    
    plt.tight_layout()
    st.pyplot(fig)