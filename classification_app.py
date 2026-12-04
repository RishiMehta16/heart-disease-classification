
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Heart Disease Classification",
    page_icon="❤️",
    layout="wide"
)

model = joblib.load(
    Path(__file__).parent / "classification_model.joblib"
)

st.title("❤️ Heart Disease Classification")

st.caption("BDA700 - Health Analytics | Milestone 2")

st.write("Developed by Rishi Vimal Mehta and Gautam Rana")

st.divider()

st.subheader("Patient Information")

st.write("Enter the patient information to generate a prediction.")

with st.form("patient_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age (years)", 29, 77, 55
        )

        sex = st.selectbox(
            "Sex", [0, 1],
            format_func=lambda x: {
                0: "Female", 1: "Male"
            }[x]
        )

        cp = st.selectbox(
            "Chest Pain Type", [1, 2, 3, 4],
            format_func=lambda x: {
                1: "Typical Angina",
                2: "Atypical Angina",
                3: "Non-anginal Pain",
                4: "Asymptomatic"
            }[x]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure (mmHg)",
            94, 200, 130
        )

        chol = st.number_input(
            "Cholesterol (mg/dL)",
            126, 564, 240
        )

    with col2:

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        restecg = st.selectbox(
            "Resting ECG Results", [0, 1, 2],
            format_func=lambda x: {
                0: "Normal",
                1: "ST-T Wave Abnormality",
                2: "Left Ventricular Hypertrophy"
            }[x]
        )

        thalach = st.number_input(
            "Maximum Heart Rate (bpm)",
            71, 202, 150
        )

        exang = st.selectbox(
            "Exercise-Induced Angina", [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col3:

        oldpeak = st.number_input(
            "ST Depression (Oldpeak)",
            0.0, 6.2, 1.0, step=0.1
        )

        slope = st.selectbox(
            "ST Segment Slope", [1, 2, 3],
            format_func=lambda x: {
                1: "Upsloping",
                2: "Flat",
                3: "Downsloping"
            }[x]
        )

        ca = st.selectbox(
            "Number of Major Vessels",
            [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thallium Stress Test",
            [3, 6, 7],
            format_func=lambda x: {
                3: "Normal",
                6: "Fixed Defect",
                7: "Reversible Defect"
            }[x]
        )

    submitted = st.form_submit_button(
        "Predict Heart Disease Status",
        type="primary",
        use_container_width=True
    )

if submitted:

    patient_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediction = model.predict(patient_data)[0]

    st.subheader("Classification Result")

    if prediction == 1:
        st.warning("Model Prediction: Heart Disease")
    else:
        st.success("Model Prediction: No Heart Disease")

st.divider()

st.caption("Source: UCI Cleveland Heart Disease Dataset")

st.info(
    "For educational purposes only. "
    "This application is not a medical diagnostic tool."
)
