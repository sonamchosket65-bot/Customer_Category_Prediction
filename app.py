
import streamlit as st
import pandas as pd
import joblib

# Load Complete KNN Model
model = joblib.load('customer_knn_model.pkl')

# Application Title
st.title("Customer Spending Category Prediction")

st.write("Enter Customer Details Below")

# Input Features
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

# Prediction Button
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
