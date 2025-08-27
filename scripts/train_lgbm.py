# scripts/train_lgbm.py

import pandas as pd
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib

from feature_preprocessing import preprocess_data  # your custom preprocessing!

# 1️⃣ Load data
df = pd.read_csv("data/cleaned_employee_data.csv")
print("📂 Loaded data:", df.shape)

# 2️⃣ Preprocess
X, y, preprocessor = preprocess_data(df)

# 3️⃣ Balance classes
print("⚖️ Applying SMOTE...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)
print("✅ Resampled shape:", X_resampled.shape)

# 4️⃣ Train-test split
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

print("✅ Train:", X_train_full.shape, "| Test:", X_test.shape)

# 5️⃣ Create LightGBM dataset
dtrain = lgb.Dataset(X_train_full, label=y_train_full)

# 6️⃣ Set base params
params = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "verbose": -1,
    "random_state": 42,
}

import lightgbm as lgb
from lightgbm import early_stopping, log_evaluation

# Prepare dataset for LightGBM CV
#lgb_train = lgb.Dataset(X_train, y_train)

print("🔍 Running LightGBM CV with early stopping...")

cv_results = lgb.cv(
    params,
    dtrain,
    num_boost_round=1000,
    nfold=3,
    stratified=True,
    shuffle=True,
    metrics="auc",
    callbacks=[
        early_stopping(stopping_rounds=20),
        log_evaluation(50)
    ]
)

# 7️⃣ Print CV results
print("📌 CV result keys:", cv_results.keys())
print(f"✅ CV AUC-ROC: {max(cv_results['valid auc-mean']):.4f}")


best_num_boost_round = len(cv_results["valid auc-mean"])
best_auc = max(cv_results["valid auc-mean"])

print(f"✅ Best # boosting rounds: {best_num_boost_round}")
print(f"✅ Best CV AUC: {best_auc:.4f}")

# 8️⃣ Train final model with best boosting rounds
final_model = lgb.train(
    params,
    dtrain,
    num_boost_round=best_num_boost_round
)

# 9️⃣ Evaluate on test set
y_proba = final_model.predict(X_test)
y_pred = [1 if p >= 0.5 else 0 for p in y_proba]

print("\n📊 Classification Report on Test Set:")
print(classification_report(y_test, y_pred))

auc_score = roc_auc_score(y_test, y_proba)
print("✅ AUC-ROC on Test Set:", auc_score)

# 🔟 Save final model + preprocessor
final_model.save_model("models/best_lgbm.txt")
joblib.dump(preprocessor, "models/preprocessor.pkl")
print("✅ Final LightGBM model and preprocessor saved!")


