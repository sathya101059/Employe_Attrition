# inspect_model.py
import joblib
#load the trained models
def load_models(model_names):
    models = {}
    for name in model_names:
        try:
            model_path = f'models/{name.replace(" ", "_").lower()}_model.pkl'
            models[name] = joblib.load(model_path)
            print(f"✅ Loaded model: {name}")
        except FileNotFoundError:
            print(f"⚠️ Model file not found for: {name}")
    return models

# Load and inspect models
model_names = ["Random Forest", "Decision Tree", "Logistic Regression","Scaler"]
models = load_models(model_names)

# Inspect each model
for name, model in models.items():
    print("\n---------------------------")
    print(f"🔍 Model: {name}")
    print("📦 Type:", type(model))
    print("🛠️ Parameters:")
    print(model.get_params())