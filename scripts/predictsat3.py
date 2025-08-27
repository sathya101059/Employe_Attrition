import pandas as pd
import joblib
import sys

# Load scaler, model, and expected columns
scaler = joblib.load('models/scaler.pkl')
model = joblib.load('models/random_forest_model.pkl')  # change to your actual model file
expected_columns = joblib.load('models/expected_columns.pkl')

def preprocess_input(input_df):
    """
    Align input DataFrame columns with expected columns by:
    - Adding missing columns with 0
    - Dropping unexpected columns
    - Scaling the data
    """
    # Add missing columns with 0
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Keep only expected columns (in order)
    input_df = input_df[expected_columns]

    # Scale the input features
    input_scaled = scaler.transform(input_df)

    return input_scaled

def predict(input_data):
    """
    input_data: dict or pandas DataFrame containing features
    Returns prediction and probability for attrition.
    """
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        input_df = input_data
    else:
        raise ValueError("Input should be a dict or pandas DataFrame")

    input_processed = preprocess_input(input_df)
    prediction = model.predict(input_processed)
    prediction_proba = model.predict_proba(input_processed)[:, 1]  # probability of class 1

    return prediction[0], prediction_proba[0]

if __name__ == '__main__':
    # Example input - customize with your features
    example_input = {
        'Age': 35,
        'MonthlyIncome': 5000,
        'JobSatisfaction_1': 0,
        'JobSatisfaction_2': 1,
        'JobSatisfaction_3': 0,
        'JobSatisfaction_4': 0,
        # add other features as per your expected_columns
    }

    pred, prob = predict(example_input)
    print(f"Prediction: {'Attrition' if pred == 1 else 'No Attrition'}, Probability: {prob:.2f}")
