# scripts/predict.py

import pandas as pd
import joblib
import numpy as np

# Step 1: Load raw-style sample input
sample_input = pd.DataFrame([{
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
}])

print(f"✅ Sample input loaded. Shape: {sample_input.shape}")

# Step 2: Load scaler and model
scaler = joblib.load("models/scaler.pkl")
model = joblib.load("models/random_forest_model.pkl")
print("✅ Scaler and Model loaded successfully.")

# Step 3: Scale first (like training!)
input_scaled = scaler.transform(sample_input)

# Step 4: Predict
prediction = model.predict(input_scaled)
prediction_proba = model.predict_proba(input_scaled)

# Step 5: Output
for i, pred in enumerate(prediction):
    print(f"\n🔍 Employee {i+1} Prediction: {'Yes - Likely to Leave' if pred == 1 else 'No - Likely to Stay'}")
    print(f"   🔢 Probability: {np.round(prediction_proba[i][1]*100, 2)}% chance of attrition")
