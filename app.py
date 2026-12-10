
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Find the folder containing app.py
BASE_DIR = Path(__file__).resolve().parent

# Find the PKL model
MODEL_PATH = BASE_DIR / "customer_knn_model.pkl"

# Check whether model exists
if not MODEL_PATH.exists():
    st.error("Model file not found!")
    st.write("Expected location:", str(MODEL_PATH))
    st.write("Files available:", [f.name for f in BASE_DIR.iterdir()])
    st.stop()

# Load model
model = joblib.load(MODEL_PATH)

st.success("KNN Model Loaded Successfully!")
