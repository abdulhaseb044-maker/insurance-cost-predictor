
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Insurance Cost Predictor",
    page_icon="🏥",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("insurance_model.pkl")

model = load_model()

# Application heading
st.title("🏥 Medical Insurance Cost Predictor")

st.write(
    "Enter your details to estimate medical insurance charges."
)

# Model performance
col1, col2 = st.columns(2)

col1.metric("Testing R²", "90.25%")
col2.metric("Cross-validation R²", "84.39%")

st.divider()

# User inputs
age = st.slider("Age", 18, 64, 30)

sex = st.radio(
    "Gender",
    ["male", "female"],
    horizontal=True
)

bmi = st.number_input(
    "Body Mass Index (BMI)",
    min_value=15.96,
    max_value=53.13,
    value=25.0,
    step=0.1
)

children = st.slider(
    "Number of Children", 0, 5, 0
)

smoker = st.radio(
    "Are you a smoker?",
    ["no", "yes"],
    horizontal=True
)

region = st.selectbox(
    "Region",
    ["northeast", "northwest",
     "southeast", "southwest"]
)

# Prediction
if st.button(
    "Predict Insurance Cost",
    type="primary",
    use_container_width=True
):

    input_data = pd.DataFrame({
        "age": [age],
        "sex": [int(sex == "male")],
        "bmi": [bmi],
        "children": [children],
        "smoker": [int(smoker == "yes")],
        "region_northwest": [
            int(region == "northwest")
        ],
        "region_southeast": [
            int(region == "southeast")
        ],
        "region_southwest": [
            int(region == "southwest")
        ]
    })

    input_data = input_data[model.feature_names_in_]

    prediction = model.predict(input_data)[0]

    st.success("Prediction completed successfully!")

    st.metric(
        "Estimated Insurance Charges",
        f"${prediction:,.2f}"
    )

st.divider()

st.caption(
    "Powered by Random Forest Regression | "
    "Educational Machine Learning Project"
)

st.caption(
    "This estimate is not an official insurance quotation."
)
