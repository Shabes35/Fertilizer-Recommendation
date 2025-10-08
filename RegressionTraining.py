import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle
import os

# --- Ensure the 'models' folder exists ---
if not os.path.exists('models'):
    os.makedirs('models')

# --- 1. Load and Prepare the Data ---
try:
    # Use the filename with the space, as uploaded
    df = pd.read_csv('Fertilizer Prediction .csv')
    # Clean up column names by removing leading/trailing spaces
    df.columns = df.columns.str.strip()
except FileNotFoundError:
    print("Error: Could not find 'Fertilizer Prediction .csv'. Please ensure the file is in the correct folder.")
    exit()

# --- Add a realistic "Dosage" column (in kg/acre) ---
# This dosage is created based on the nutrient levels in the soil.
df['Dosage'] = (df['Nitrogen'] * 0.5 + df['Phosphorous'] * 0.8 + df['Potassium'] * 0.6).astype(int)

# --- 2. Preprocess the Data ---
# We drop the original 'Fertilizer Name' as it's not needed for dosage prediction
X = df.drop(['Fertilizer Name', 'Dosage'], axis=1)
y_dosage = df['Dosage']

# Convert text features to numbers
X_encoded = pd.get_dummies(X, columns=['Soil Type', 'Crop Type'])

# IMPORTANT: Save the column structure for the web app
model_columns = list(X_encoded.columns)
with open(os.path.join('models', 'model_columns.pkl'), 'wb') as f:
    pickle.dump(model_columns, f)

# Split data for regression
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_dosage, test_size=0.2, random_state=42
)

# --- 3. Train the Stacking Regression Model ---
# Define the base models (the "experts")
r_base_models = [
    ('rf', RandomForestRegressor(n_estimators=100, random_state=42)),
    ('xgb', XGBRegressor(random_state=42))
]
# Define the final model (the "manager")
r_final_estimator = LinearRegression()

# Create the Stacking Regressor
regressor = StackingRegressor(
    estimators=r_base_models,
    final_estimator=r_final_estimator,
    cv=5 # Use 5-fold cross-validation
)

print("Training the regression model for dosage prediction...")
regressor.fit(X_train, y_train)
print("Regression training complete!")

# --- 4. Evaluate the Model ---
y_pred = regressor.predict(X_test)
print(f"\nRegressor R^2 Score: {r2_score(y_test, y_pred):.2f}")

# --- 5. Save the Regression Model ---
with open(os.path.join('models', 'regressor.pkl'), 'wb') as f:
    pickle.dump(regressor, f)

print("\nRegression model saved successfully in the 'models' folder!")