# preprocessing.py

import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder

# Define file paths
RAW_DATA_PATH = "data/employee_data.csv"
CLEANED_DATA_PATH = "data/cleaned_employee_data.csv"

def load_data(path):
    print("📥 Loading raw dataset...")
    try:
        df = pd.read_csv(path)
        print("✅ Dataset loaded successfully.")
        return df
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return None

def clean_data(df):
    print("🧹 Starting data cleaning...")

    # Remove duplicates
    original_shape = df.shape
    df = df.drop_duplicates()
    print(f"🔁 Removed {original_shape[0] - df.shape[0]} duplicate rows.")

    # Handle missing values
    missing_counts = df.isnull().sum()
    if missing_counts.any():
        print("🔍 Found missing values, applying forward-fill...")
        df.fillna(method='ffill', inplace=True)
        print("✅ Missing values handled.")
    else:
        print("✅ No missing values found.")

    return df

def encode_categoricals(df):
    print("🔡 Encoding categorical features...")

    # Identify object (categorical) columns
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    # Avoid encoding columns that don't need it (like IDs or descriptions)
    exclude_cols = ["EmployeeNumber", "Over18", "EmployeeCount", "StandardHours"]
    cat_cols = [col for col in cat_cols if col not in exclude_cols]

    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])
        print(f"✅ Encoded: {col}")

    return df

def save_cleaned_data(df, path):
    print(f"💾 Saving cleaned data to {path}...")
    df.to_csv(path, index=False)
    print("✅ Data saved successfully.")

def main():
    # Load, clean, encode, and save the dataset
    df = load_data(RAW_DATA_PATH)
    if df is not None:
        df = clean_data(df)
        df = encode_categoricals(df)

        # Optional: sanity check
        print(f"📊 Final cleaned shape: {df.shape}")
        print("🧾 Final columns:", df.columns.tolist())

        # Save cleaned dataset
        save_cleaned_data(df, CLEANED_DATA_PATH)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    main()


