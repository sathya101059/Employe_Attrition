import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from joblib import dump
import os

from feature_engineering import add_engineered_features

def preprocess_data(df):
    df = add_engineered_features(df)

    # ✅ SAFELY HANDLE: does Attrition exist?
    if 'Attrition' in df.columns:
        # Clean target
        if df['Attrition'].dtype != 'int64' and df['Attrition'].dtype != 'float64':
            df['Attrition'] = df['Attrition'].astype(str).str.strip().str.lower()
            df = df[df['Attrition'].isin(['yes', 'no'])]
            y = df['Attrition'].map({'yes': 1, 'no': 0})
        else:
            y = df['Attrition']
            df = df[y.isin([0, 1])]

        X = df.drop(columns=['Attrition'])
    else:
        # ✅ For prediction, no Attrition column
        X = df.copy()
        y = None  # Not needed for prediction

    # Detect categorical and numeric columns
    categorical = X.select_dtypes(include='object').columns.tolist()
    numeric = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

    # ColumnTransformer
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical)
    ])

    # ⚡ For training: fit + transform
    if y is not None:
        X_processed = preprocessor.fit_transform(X)
        os.makedirs("models", exist_ok=True)
        dump(preprocessor, "models/preprocessor.pkl")
    else:
        # ⚡ For prediction: load fitted preprocessor & transform
        from joblib import load
        preprocessor = load("models/preprocessor.pkl")
        X_processed = preprocessor.transform(X)

    return X_processed, y, preprocessor
