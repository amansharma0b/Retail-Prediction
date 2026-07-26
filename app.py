import streamlit as st
import pandas as pd
import joblib

# ===============================
# Load Trained Model & Encoders
# ===============================

rf_model = joblib.load("rf_model.pkl")

gender_encoder = joblib.load("gender_encoder.pkl")
category_encoder = joblib.load("category_encoder.pkl")
payment_encoder = joblib.load("payment_encoder.pkl")
region_encoder = joblib.load("region_encoder.pkl")

# ===============================
# Page Configuration
# ===============================

st.set_page_config(
    page_title="Product Sales Prediction",
    page_icon="🛒",
)

st.title("🛒 Product Sales Prediction")

st.write("Predict Product Sales using Machine Learning --> Random Forest Algorithm")

st.divider()

# ===============================
# User Inputs
# ===============================

gender = st.selectbox(
    "Customer Gender",
    gender_encoder.classes_
)

category = st.selectbox(
    "Product Category",
    category_encoder.classes_
)

payment = st.selectbox(
    "Payment Method",
    payment_encoder.classes_
)

region = st.selectbox(
    "Store Region",
    region_encoder.classes_
)

quantity = st.number_input(
    "Quantity",
    min_value=1,
    max_value=100,
    value=1
)

discount = st.number_input(
    "Discount",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.01,
    format="%.2f"
)

unit_price = st.number_input(
    "Unit Price",
    min_value=1.0,
    value=100.0,
    step=1.0
)

st.divider()

# ===============================
# Prediction
# ===============================

if st.button("Predict Sales"):

    input_data = pd.DataFrame({
        "Gender": [gender_encoder.transform([gender])[0]],
        "Category": [category_encoder.transform([category])[0]],
        "Quantity": [quantity],
        "Discount": [discount],
        "PaymentMethod": [payment_encoder.transform([payment])[0]],
        "Region": [region_encoder.transform([region])[0]],
        "UnitPrice": [unit_price]
    })

    prediction = rf_model.predict(input_data)

    st.success(f"Predicted Product Sales: ₹ {prediction[0]:,.2f}")

    st.balloons()