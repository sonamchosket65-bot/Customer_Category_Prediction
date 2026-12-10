
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# 1. Load Model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "customer_knn_model.pkl"

st.title("Customer Spending Category Prediction")

try:
    model = joblib.load(MODEL_PATH)
    st.success("KNN Model Loaded Successfully!")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# 2. Introduction
st.write("Enter customer details to predict their spending category.")

st.divider()

# 3. Input Fields
st.subheader("Customer Details")

income = st.number_input(
    "Annual Income (₹ Lakhs)",
    min_value=1,
    max_value=100,
    value=8
)

spending_score = st.number_input(
    "Spending Score",
    min_value=1,
    max_value=100,
    value=52
)

# 4. Prediction Button
if st.button("Predict Customer Category"):

    customer = pd.DataFrame({
        'Annual Income': [income],
        'Spending Score': [spending_score]
    })

    prediction = model.predict(customer)

    st.subheader("Prediction Result")

    if prediction[0] == "Low":
        st.info("Customer Category: LOW")

    elif prediction[0] == "Medium":
        st.success("Customer Category: MEDIUM")

    else:
        st.warning("Customer Category: HIGH")
