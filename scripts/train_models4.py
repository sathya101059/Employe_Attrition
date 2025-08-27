# scripts/train_models_smote.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from joblib import dump

from feature_preprocessing import preprocess_data

# Step 1: used cleaned data for smote
df = pd.read_csv('data/cleaned_employee_data.csv')

# Step 2: Preprocess features
X_processed, y, preprocessor = preprocess_data(df)

# Step 3: Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)


# Step 4: Apply smote
print("⚖️ Applying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print(f"✅ Resampled dataset shape: {X_train_resampled.shape}, {y_train_resampled.value_counts()}")

# Step 5: Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_resampled, y_train_resampled)
print("✅ Model trained successfully.")

# Step 6: Evaluate
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))
print("AUC-ROC:", roc_auc_score(y_test, y_proba))

# Step 7: Save model and features
dump(model, 'models/random_forest_model.pkl')
dump(preprocessor.get_feature_names_out(), 'models/expected_columns.pkl')

print("✅ Model and feature metadata saved.")
