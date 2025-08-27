# scripts/predict.py

import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# ✅ Step 1: Load raw-style sample input (manually created below)
sample_input = pd.DataFrame([
    {
        'Age': 35,
        'BusinessTravel': 'Travel_Rarely',
        'DailyRate': 1100,
        'Department': 'Sales',
        'DistanceFromHome': 3,
        'Education': 3,
        'EducationField': 'Life Sciences',
        'EmployeeCount': 1,
        'EmployeeNumber': 9999,
        'EnvironmentSatisfaction': 3,
        'Gender': 'Male',
        'HourlyRate': 65,
        'JobInvolvement': 3,
        'JobLevel': 2,
        'JobRole': 'Sales Executive',
        'JobSatisfaction': 4,
        'MaritalStatus': 'Married',
        'MonthlyIncome': 7000,
        'MonthlyRate': 20000,
        'NumCompaniesWorked': 1,
        'OverTime': 'Yes',
        'PercentSalaryHike': 15,
        'PerformanceRating': 3,
        'RelationshipSatisfaction': 3,
        'StandardHours': 80,
        'StockOptionLevel': 1,
        'TotalWorkingYears': 10,
        'TrainingTimesLastYear': 2,
        'WorkLifeBalance': 3,
        'YearsAtCompany': 5,
        'YearsInCurrentRole': 3,
        'YearsSinceLastPromotion': 1,
        'YearsWithCurrManager': 2
    }
])

print(f"✅ Sample input loaded. Shape: {sample_input.shape}")

# ✅ Step 2: Load scaler and model
scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/random_forest_model.pkl")
print("✅ Scaler and Model loaded successfully.")

# ✅ Step 3: Apply same preprocessing (dummy encoding)
categorical_cols = ['BusinessTravel', 'Department', 'EducationField', 'Gender',
                    'JobRole', 'MaritalStatus', 'OverTime']
input_processed = pd.get_dummies(sample_input, columns=categorical_cols, drop_first=True)

# ✅ Step 4: Align columns with scaler's expected features
# Get column names from training data (i.e., from the preprocessed file)
reference_df = pd.read_csv("data/sample_employee_input_preprocessed.csv")
expected_cols = reference_df.columns

# Add any missing columns in the sample with 0s
for col in expected_cols:
    if col not in input_processed.columns:
        input_processed[col] = 0

# Reorder columns to match training order
input_processed = input_processed[expected_cols]

# ✅ Step 5: Scale the data
input_scaled = scaler.transform(input_processed)

# ✅ Step 6: Predict
prediction = model.predict(input_scaled)
prediction_proba = model.predict_proba(input_scaled)

# ✅ Step 7: Output
for i, pred in enumerate(prediction):
    print(f"\n🔍 Employee {i+1} Prediction: {'Yes - Likely to Leave' if pred == 1 else 'No - Likely to Stay'}")
    print(f"   🔢 Probability: {np.round(prediction_proba[i][1]*100, 2)}% chance of attrition")
