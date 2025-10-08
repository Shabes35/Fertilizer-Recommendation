import streamlit as st
import pandas as pd
import pickle
import os

# --- Load All Saved Models and Columns ---
try:
    with open(os.path.join('models', 'classifier.pkl'), 'rb') as f:
        classifier = pickle.load(f)
    with open(os.path.join('models', 'regressor.pkl'), 'rb') as f:
        regressor = pickle.load(f)
    with open(os.path.join('models', 'model_columns.pkl'), 'rb') as f:
        model_columns = pickle.load(f)
except FileNotFoundError:
    st.error("Model files not found! Please make sure both training scripts have been run successfully.")
    st.stop()

# --- Function for Application Schedule ---
def get_application_schedule(fertilizer_type, total_dosage):
    """
    Generates a simple application schedule based on fertilizer type.
    These are example rules and can be customized.
    """
    if fertilizer_type == 'Urea':
        basal_dose = int(total_dosage * 0.5)
        top_dressing_1 = int(total_dosage * 0.25)
        top_dressing_2 = total_dosage - basal_dose - top_dressing_1
        return (
            f"- **Basal Dose (at planting):** {basal_dose} kg/acre\n"
            f"- **Top Dressing (25-30 days after):** {top_dressing_1} kg/acre\n"
            f"- **Top Dressing (45-50 days after):** {top_dressing_2} kg/acre"
        )
    elif fertilizer_type == 'DAP':
        return f"- **Basal Dose (at planting):** Apply the full {total_dosage} kg/acre at the time of sowing."
    elif '10-26-26' in fertilizer_type or '14-35-14' in fertilizer_type or '17-17-17' in fertilizer_type or '20-20' in fertilizer_type or '28-28' in fertilizer_type:
        basal_dose = int(total_dosage * 0.75)
        top_dressing = total_dosage - basal_dose
        return (
            f"- **Basal Dose (at planting):** {basal_dose} kg/acre\n"
            f"- **Top Dressing (30-35 days after):** {top_dressing} kg/acre"
        )
    else:
        return f"Apply the full {total_dosage} kg/acre as per general guidelines for this fertilizer."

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

    type_prediction = classifier.predict(input_aligned)[0]
    dosage_prediction = int(regressor.predict(input_aligned)[0])

    # Get the application schedule
    schedule = get_application_schedule(type_prediction, dosage_prediction)

    # Display the results
    st.success(f"Recommended Fertilizer Type: **{type_prediction}**")
    st.success(f"Recommended Total Dosage: **{dosage_prediction} kg/acre**")
    
    st.info("### Application Schedule")
    st.markdown(schedule)