# scripts/predict.py

import pandas as pd
from joblib import load
import os

# Step 1: Load the preprocessed sample input
data_path = "data/sample_employee_input_preprocessed.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Input file not found: {data_path}")

input_data = pd.read_csv(data_path)
print("✅ Sample input loaded. Shape:", input_data.shape)

# Step 2: Load the scaler
scaler_path = "models/scaler.pkl"
scaler = load(scaler_path)
print("✅ Scaler loaded from:", scaler_path)

# Step 3: Scale the input data
input_scaled = scaler.transform(input_data)
print("✅ Input data scaled.")

# Step 4: Load the trained model (e.g., Random Forest)
model_path = "models/random_forest_model.pkl"
model = load(model_path)
print("✅ Model loaded from:", model_path)

# Step 5: Make predictions
predictions = model.predict(input_scaled)
pred_probs = model.predict_proba(input_scaled)[:, 1]  # Probability of attrition

# Step 6: Output results
for i, (pred, prob) in enumerate(zip(predictions, pred_probs), 1):
    status = "Likely to Leave" if pred == 1 else "Likely to Stay"
    print(f"Employee {i}: {status} (Attrition Probability: {prob:.2f})")
