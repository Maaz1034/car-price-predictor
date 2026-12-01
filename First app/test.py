import joblib
import pandas as pd
import streamlit as st

st.title("Car Price Predictor")

# Load the saved pipeline
model = joblib.load("car_model.joblib")

# Models available for each brand
cars = {
    "Suzuki": ["Alto", "Cultus"],
    "Toyota": ["Corolla", "Yaris"],
    "Honda": ["Civic", "City"],
}

# Input widgets
brand = st.selectbox("Brand", list(cars))
car_model = st.selectbox("Model", cars[brand])
year = st.number_input("Year", min_value=2010, max_value=2025, value=2020)
mileage = st.number_input("Mileage (km)", min_value=0, value=50000, step=1000)
engine = st.selectbox("Engine (cc)", [660, 1000, 1300, 1800])

# Predict when the button is clicked
if st.button("Predict price"):
    new_car = pd.DataFrame(
        [
            {
                "brand": brand,
                "model": car_model,
                "year": year,
                "mileage_km": mileage,
                "engine_cc": engine,
            }
        ]
    )
    price = model.predict(new_car)[0]
    st.success(f"Estimated price: {price:.2f} lakh")