
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

model = joblib.load("credit_fraud_model.pkl")
scaler = joblib.load("credit_fraud_scaler.pkl")

with open("feature_names.json", "r") as file:
    feature_names = json.load(file)


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.write(
    "Upload transaction data to identify potentially fraudulent transactions "
    "using an XGBoost machine learning model."
)

st.info("Upload a CSV containing Time, V1–V28 and Amount columns.")


threshold = st.slider(
    "Fraud detection threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.7,
    step=0.05
)


uploaded_file = st.file_uploader(
    "Upload transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    
    if "Class" in data.columns:
        data = data.drop(columns=["Class"])

    
    missing_columns = [
        col for col in feature_names
        if col not in data.columns
    ]

    if missing_columns:
        st.error(f"Missing required columns: {missing_columns}")

    else:
        X = data[feature_names].copy()

        
        X = X.replace([np.inf, -np.inf], np.nan)

        if X.isnull().any().any():
            st.error("Your CSV contains missing or invalid values.")
        else:
            X[["Time", "Amount"]] = scaler.transform(
                X[["Time", "Amount"]]
            )

            
            probabilities = model.predict_proba(X)[:, 1]

            
            predictions = (probabilities >= threshold).astype(int)

            
            results = data.copy()
            results["Fraud Probability"] = probabilities
            results["Prediction"] = np.where(
                predictions == 1,
                "Fraudulent",
                "Legitimate"
            )

            
            st.subheader("Prediction Summary")

            total = len(results)
            fraud_count = int(predictions.sum())
            legitimate_count = total - fraud_count

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Transactions", total)
            col2.metric("Potential Fraud", fraud_count)
            col3.metric("Legitimate", legitimate_count)

            st.subheader("Transaction Predictions")

            st.dataframe(results, use_container_width=True)

            
            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Prediction Results",
                data=csv,
                file_name="fraud_predictions.csv",
                mime="text/csv"
            )
