import streamlit as st
import pandas as pd
import pickle
import os

# --- Load the Saved Model and Columns from the 'models' folder ---
try:
    with open(os.path.join('models', 'classifier.pkl'), 'rb') as f:
        classifier = pickle.load(f)
    with open(os.path.join('models', 'model_columns.pkl'), 'rb') as f:
        model_columns = pickle.load(f)
except FileNotFoundError:
    st.error("Model files not found in the 'models' folder! Please run the 'ClassificationTraining.py' script first.")
    st.stop()

# --- Web App Interface ---
st.title("🌱 Fertilizer Recommendation System")
st.header("Enter Soil and Crop Details")

soil_types = ['Sandy', 'Loamy', 'Black', 'Red', 'Clayey']
crop_types = ['Maize', 'Sugarcane', 'Cotton', 'Tobacco', 'Paddy', 'Barley', 'Wheat', 'Millets', 'Oil seeds', 'Pulses', 'Ground Nuts']

col1, col2 = st.columns(2)

with col1:
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=26.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=52.0)
    moisture = st.number_input("Soil Moisture", min_value=0, max_value=100, value=65)
    soil_type = st.selectbox("Soil Type", soil_types)

with col2:
    crop_type = st.selectbox("Crop Type", crop_types)
    nitrogen = st.number_input("Nitrogen (N)", min_value=0, max_value=150, value=90)
    potassium = st.number_input("Potassium (K)", min_value=0, max_value=210, value=43)
    phosphorus = st.number_input("Phosphorus (P)", min_value=0, max_value=150, value=42)

# --- Prediction Logic ---
if st.button("Get Recommendation"):
    input_data = pd.DataFrame({
        'Temparature': [temperature],
        'Humidity ': [humidity],
        'Moisture': [moisture],
        'Soil Type': [soil_type],
        'Crop Type': [crop_type],
        'Nitrogen': [nitrogen],
        'Potassium': [potassium],
        'Phosphorous': [phosphorus]
    })

    input_encoded = pd.get_dummies(input_data, columns=['Soil Type', 'Crop Type'])
    input_aligned = input_encoded.reindex(columns=model_columns, fill_value=0)

    prediction = classifier.predict(input_aligned)

    st.success(f"The recommended fertilizer is: **{prediction[0]}**")