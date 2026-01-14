import streamlit as st
import joblib
import numpy as np
import os

st.set_page_config(page_title="Student Performance Prediction")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

model = joblib.load(MODEL_PATH)

st.title("🎓 Student Performance Prediction")
st.write("Predict PASS or FAIL based on study hours and attendance")

study_hours = st.number_input("Study Hours per Day", 0.0, 10.0, 0.5)
attendance = st.number_input("Attendance (%)", 0.0, 100.0, 1.0)

if st.button("Predict"):
    prediction = model.predict([[study_hours, attendance]])
    if prediction[0] == 1:
        st.success("✅ Student will PASS")
    else:
        st.error("❌ Student will FAIL")
