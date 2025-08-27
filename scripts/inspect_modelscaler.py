# scripts/inspect_scaler.py

import joblib
import numpy as np
import os

scaler_path = 'models/scaler.pkl'

if os.path.exists(scaler_path):
    # Load the saved scaler
    scaler = joblib.load(scaler_path)
    print("✅ Scaler loaded successfully from 'models/scaler.pkl'\n")

    # Show type
    print("📦 Scaler Type:", type(scaler))

    # Show mean and scale used during training
    print("\n🔍 Mean of each feature (used to center data):")
    print(np.round(scaler.mean_, 3))

    print("\n🔧 Scale of each feature (used to scale data):")
    print(np.round(scaler.scale_, 3))

else:
    print("❌ Scaler file not found. Please run 'train_models.py' first.")
