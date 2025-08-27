print("hello")
# scripts/balance_data.py

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
import os

def main():

       print("🚀 Script started: Balancing data with SMOTE...")

    
       print("📂 Loading cleaned dataset...")
       df = pd.read_csv("data/cleaned_employee_data.csv")

       print("🔄 Encoding categorical columns if any...")
       df_encoded = pd.get_dummies(df, drop_first=True)


       X = df_encoded.drop("Attrition", axis=1)
       y = df_encoded["Attrition"]

       print("🔍 Before SMOTE:")
       print(y.value_counts())

       smote = SMOTE(random_state=42)
       X_res, y_res = smote.fit_resample(X, y)

       print("\n✅ After SMOTE:")
       print(y_res.value_counts())

       df_resampled = pd.DataFrame(X_res, columns=X.columns)
       df_resampled["Attrition"] = y_res

       os.makedirs("data", exist_ok=True)
       df_resampled.to_csv("data/balanced_employee_data.csv", index=False)
       print("\n💾 Balanced dataset saved as data/balanced_employee_data.csv")

if __name__ == "__main__":
    main()
