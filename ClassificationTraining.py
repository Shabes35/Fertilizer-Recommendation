import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE
import pickle
import os

# --- Create a 'models' folder if it doesn't exist ---
if not os.path.exists('models'):
    os.makedirs('models')

# --- 1. Load and Prepare the Data ---
try:
    df = pd.read_csv('Fertilizer Prediction .csv')
    df.columns = df.columns.str.strip()
except FileNotFoundError:
    df = pd.read_csv('Fertilizer Prediction.csv')

# --- 2. Preprocess the Data ---
X = df.drop('Fertilizer Name', axis=1)
y = df['Fertilizer Name']

X_encoded = pd.get_dummies(X, columns=['Soil Type', 'Crop Type'])

# Get the column names after encoding
model_columns = list(X_encoded.columns)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

# --- 3. Apply SMOTE to the Training Data ---
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

print("Original training set shape:", y_train.value_counts())
print("Resampled training set shape:", y_train_resampled.value_counts())


# --- 4. Train the Stacking Classification Model ---
base_models = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('xgb', XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42))
]
final_estimator = LogisticRegression()

classifier = StackingClassifier(
    estimators=base_models,
    final_estimator=final_estimator,
    cv=5
)

print("\nTraining the stacking classifier on the balanced data...")
classifier.fit(X_train_resampled, y_train_resampled)
print("Training complete!")


# --- 5. Evaluate the Model ---
y_pred = classifier.predict(X_test)
print(f"\nStacking Classifier Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")


# --- 6. Save the Model and Columns into the 'models' folder ---
with open(os.path.join('models', 'classifier.pkl'), 'wb') as f:
    pickle.dump(classifier, f)

with open(os.path.join('models', 'model_columns.pkl'), 'wb') as f:
    pickle.dump(model_columns, f)

print("\nModel and column data saved successfully in the 'models' folder!")