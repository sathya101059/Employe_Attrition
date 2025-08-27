import pandas as pd
import lightgbm as lgb
import joblib
from feature_engineering import add_engineered_features

# 1️⃣ Load new employee data
new_data = pd.read_csv("data/new_employees.csv")
print("📂 Loaded new employee data:", new_data.shape)

# 2️⃣ Add engineered features
new_data = add_engineered_features(new_data)

# 3️⃣ Drop target if present
if 'Attrition' in new_data.columns:
    X_new = new_data.drop(columns=['Attrition'])
else:
    X_new = new_data

# 4️⃣ Load preprocessor
preprocessor = joblib.load("models/preprocessor.pkl")
print("✅ Loaded preprocessor")

# 5️⃣ Transform new data
X_new_transformed = preprocessor.transform(X_new)

# 6️⃣ Load LightGBM model from .txt
model = lgb.Booster(model_file="models/best_lgbm.txt")
print("✅ Loaded LightGBM model")

# 7️⃣ Predict (for Booster, use .predict())
probas = model.predict(X_new_transformed)
preds = [1 if p >= 0.5 else 0 for p in probas]

# 8️⃣ Add results to DataFrame
new_data['Attrition_Predicted'] = preds
new_data['Attrition_Probability'] = probas

print("\n📊 Predictions:")
print(new_data[['Attrition_Predicted', 'Attrition_Probability']])


# Save to CSV
new_data.to_csv("data/predictions.csv", index=False)
print("✅ Predictions saved to data/predictions.csv")


