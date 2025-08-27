print("🚀 Starting train_models3.py...")
# scripts/train_models.py

import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load cleaned and balanced data
data_path = 'data/balanced_employee_data.csv'
df = pd.read_csv(data_path)

# 2. Separate features and target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

 #Save expected columns
expected_columns = X.columns.tolist()
joblib.dump(expected_columns, 'models/expected_columns.pkl')
print("✅ Expected feature columns saved to 'models/expected_columns.pkl'")
# Ensure the expected columns are saved for future reference


# 3. Train-test split (done BEFORE scaling to prevent data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Scale features (fit on training, transform both)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Save the scaler for deployment
os.makedirs('models', exist_ok=True)
joblib.dump(scaler, 'models/scaler.pkl')
print("✅ Scaler saved to 'models/scaler.pkl'")

# 6. Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

# 7. Train and evaluate models
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    print(f"\n📊 Model: {name}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save model
    filename = f"models/{name.replace(' ', '_').lower()}_model.pkl"
    joblib.dump(model, filename)
    print(f"💾 Saved: {filename}")

print("\n✅ Model training complete. All models and scaler saved in 'models/' folder.")
