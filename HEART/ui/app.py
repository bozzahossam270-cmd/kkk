
import streamlit as st
import pandas as pd
import joblib

from rule_based_system.expert_system import HeartRuleSystem

# -------------------------
# Load ML Model
# -------------------------
model = joblib.load("ml_model/heart_model.pkl")

rule_system = HeartRuleSystem()

st.title("❤️ Heart Disease Prediction System")
st.write("ML Model + Rule-Based Expert System")

# -------------------------
# INPUT FIELDS
# -------------------------
age = st.number_input("Age", 1, 100, 50)
chol = st.number_input("Cholesterol", 100, 600, 200)
trestbps = st.number_input("Blood Pressure", 80, 200, 120)
thalach = st.number_input("Max Heart Rate", 60, 220, 150)
cp = st.number_input("Chest Pain Type (0-3)", 0, 3, 1)
exang = st.selectbox("Exercise Induced Angina", [0, 1])

# -------------------------
# Predict Button
# -------------------------
if st.button("Predict Risk"):

    # Create input dataframe
    input_data = pd.DataFrame([{
        "age": age,
        "chol": chol,
        "trestbps": trestbps,
        "thalach": thalach,
        "cp": cp,
        "exang": exang
    }])

    # -------------------------
    # ML Prediction
    # -------------------------
    ml_pred = model.predict(input_data)[0]

    # -------------------------
    # Rule-Based Prediction
    # -------------------------
    risk, reasons = rule_system.predict(input_data.iloc[0])

    # -------------------------
    # OUTPUT
    # -------------------------
    st.subheader("🤖 ML Prediction")
    st.write("1 = Risk, 0 = No Risk")
    st.success(ml_pred)

    st.subheader("🧠 Rule-Based Prediction")
    st.success(risk)

    st.write("Reasons:")
    for r in reasons:
        st.write("- ", r)