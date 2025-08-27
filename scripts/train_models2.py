# scripts/train_models.py

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load the balanced dataset
df = pd.read_csv('data/balanced_employee_data.csv')

# 2. Split into features and target
X = df.drop('Attrition', axis=1)
y = df['Attrition']

# 3. Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Save the scaler for future use (e.g., during deployment)
joblib.dump(scaler, 'models/scaler.pkl')

# 4. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),  # Increased max_iter to prevent convergence issues
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

# 6. Train, evaluate, and save models
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n📊 Model: {name}")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Save the trained model
    joblib.dump(model, f'models/{name.replace(" ", "_").lower()}_model.pkl')

print("\n✅ Model training complete. Models and scaler saved in 'models/' folder.")
