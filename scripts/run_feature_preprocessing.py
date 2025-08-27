import pandas as pd
from feature_preprocessing import preprocess_data

df = pd.read_csv("data/cleaned_employee_data.csv")
print("🧾 Columns in the dataset:", df.columns.tolist())

X, y, preprocessor = preprocess_data(df)

print("✅ Features processed.")
print(f"Shape of X: {X.shape}")
print(f"Value counts of y:\n{y.value_counts()}")
