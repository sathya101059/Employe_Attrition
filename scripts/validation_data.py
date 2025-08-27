# scripts/validate_data.py

import pandas as pd

def load_cleaned_data(path):
    print("📂 Loading cleaned dataset...")
    df = pd.read_csv(path)
    print("✅ Data loaded successfully.")
    return df

def validate_dataset(df):
    print("\n🔎 Dataset Overview:")
    print(df.head())
    
    print("\n📏 Data Shape:", df.shape)

    print("\n🧪 Checking for missing values:")
    print(df.isnull().sum())

    print("\n📊 Data types:")
    print(df.dtypes)

    print("\n📌 Unique values in target column (e.g., Attrition):")
    if 'Attrition' in df.columns:
        print(df['Attrition'].value_counts())
    else:
        print("⚠️ 'Attrition' column not found!")

    print("\n📈 Basic Statistics:")
    print(df.describe())

def main():
    cleaned_data_path = "data/cleaned_employee_data.csv"
    df = load_cleaned_data(cleaned_data_path)
    validate_dataset(df)

if __name__ == "__main__":
    main()
