import streamlit as st
import joblib
import numpy as np

# -----------------------------
# Load model and scaler
# -----------------------------
model = joblib.load("house_price_model.pkl")
scaler = joblib.load("price_area_scaler.pkl")

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# -----------------------------
# Header
# -----------------------------
st.title("🏠 House Price Prediction")
st.markdown(
    "### Predict the estimated price of a house using Machine Learning."
)

st.info(
    "Enter the house details below and click **Predict House Price**."
)

# -----------------------------
# House Information
# -----------------------------
st.subheader("🏡 House Information")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "Area (sq ft)",
        min_value=500.0,
        max_value=20000.0,
        value=5000.0,
        step=100.0
    )

    bedrooms = st.number_input(
        "Bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        step=1
    )

    bathrooms = st.number_input(
        "Bathrooms",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )

    stories = st.number_input(
        "Stories",
        min_value=1,
        max_value=5,
        value=2,
        step=1
    )

with col2:
    parking = st.number_input(
        "Parking Spaces",
        min_value=0,
        max_value=5,
        value=1,
        step=1
    )

    mainroad = st.selectbox("Main Road", ["Yes", "No"])
    guestroom = st.selectbox("Guest Room", ["Yes", "No"])
    basement = st.selectbox("Basement", ["Yes", "No"])


# -----------------------------
# Additional Features
# -----------------------------
st.subheader("✨ Additional Features")

col3, col4 = st.columns(2)

with col3:
    hotwaterheating = st.selectbox(
        "Hot Water Heating",
        ["Yes", "No"]
    )

    airconditioning = st.selectbox(
        "Air Conditioning",
        ["Yes", "No"]
    )

with col4:
    prefarea = st.selectbox(
        "Preferred Area",
        ["Yes", "No"]
    )

    furnishingstatus = st.selectbox(
        "Furnishing Status",
        ["Unfurnished", "Semi-furnished", "Furnished"]
    )


# -----------------------------
# Convert categorical values
# -----------------------------
mainroad = 1 if mainroad == "Yes" else 0
guestroom = 1 if guestroom == "Yes" else 0
basement = 1 if basement == "Yes" else 0
hotwaterheating = 1 if hotwaterheating == "Yes" else 0
airconditioning = 1 if airconditioning == "Yes" else 0
prefarea = 1 if prefarea == "Yes" else 0

furnishingstatus = {
    "Unfurnished": 0,
    "Semi-furnished": 1,
    "Furnished": 2
}[furnishingstatus]


# -----------------------------
# Prediction
# -----------------------------
st.divider()

if st.button("🔮 Predict House Price", use_container_width=True):

    # Scale area using the same scaler used during training
    area_scaled = (
        area - scaler.mean_[1]
    ) / scaler.scale_[1]

    # Exact feature order used during model training
    input_data = np.array([[
        area_scaled,
        bedrooms,
        bathrooms,
        stories,
        mainroad,
        guestroom,
        basement,
        hotwaterheating,
        airconditioning,
        parking,
        prefarea,
        furnishingstatus
    ]])

    # Predict scaled price
    predicted_scaled_price = model.predict(input_data)[0]

    # Convert prediction back to original price
    predicted_price = (
        predicted_scaled_price * scaler.scale_[0]
        + scaler.mean_[0]
    )

    st.success(
        f"💰 Estimated House Price: ₹{predicted_price:,.2f}"
    )

    st.caption(
        "Prediction generated using the trained Linear Regression model."
    )


# -----------------------------
# Project Information
# -----------------------------
st.divider()

st.subheader("📊 Model Information")

st.write(
    "Machine Learning Algorithm: **Linear Regression**"
)

st.write(
    "Model R² Score: **64.95%**"
)