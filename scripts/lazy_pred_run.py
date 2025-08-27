# scripts/lazypredict_runner.py

import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from lazypredict.Supervised import LazyClassifier
from feature_preprocessing import preprocess_data

# 1. Load and preprocess
df = pd.read_csv('data/cleaned_employee_data.csv')
X, y, _ = preprocess_data(df)

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Apply SMOTE to training data
print("⚖️ Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
print("✅ Resampled shape:", X_train_resampled.shape)

# 4. Run Lazy Predict
clf = LazyClassifier(verbose=1, ignore_warnings=True, predictions=True)
models, predictions = clf.fit(X_train_resampled, X_test, y_train_resampled, y_test)

print("\n📊 Lazy Predict results:")
print(models)
