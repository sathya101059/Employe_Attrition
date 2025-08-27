import streamlit as st
import pandas as pd
import joblib
import lightgbm as lgb
import plotly.express as px
import os
import sys

# ✅ Set Streamlit page config FIRST
st.set_page_config(page_title="Employee Attrition Prediction", layout="wide")

# ✅ Add local CSS styling (optional)
def local_css(file_name):
    path = os.path.join(os.path.dirname(__file__), file_name)
    if os.path.exists(path):
        with open(path) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning(f"⚠️ style.css not found at {path}")

local_css("style.css")

# ✅ Add project root to sys path for importing
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from scripts.feature_engineering import add_engineered_features

# ✅ Load model and preprocessor
@st.cache_resource
def load_model():
    project_root = os.path.dirname(os.path.dirname(__file__))
    model = lgb.Booster(model_file=os.path.join(project_root, "models", "best_lgbm.txt"))
    preprocessor = joblib.load(os.path.join(project_root, "models", "preprocessor.pkl"))
    return model, preprocessor

model, preprocessor = load_model()

# ✅ Main title
st.title("👥 Employee Attrition Prediction Dashboard")

# ✅ File uploader
uploaded_file = st.file_uploader("📂 Upload new employee data CSV:", type="csv")

if uploaded_file:
    new_data = pd.read_csv(uploaded_file)
    st.subheader("🔍 Uploaded Data Preview")
    st.dataframe(new_data.head())

    # ✅ Feature Engineering
    new_data = add_engineered_features(new_data)

    # ✅ Preprocess and predict
    X_new = preprocessor.transform(new_data)
    y_proba = model.predict(X_new)
    y_pred = [1 if p >= 0.5 else 0 for p in y_proba]

    # ✅ Results DataFrame
    results = new_data.copy()
    results["Attrition_Predicted"] = y_pred
    results["Attrition_Probability"] = y_proba

    st.subheader("✅ Predictions")
    st.dataframe(results)

    # ✅ Plotly bar chart
    counts = pd.Series(y_pred).value_counts().rename({0: "No Attrition", 1: "Likely Attrition"})
    fig = px.bar(
        counts,
        x=counts.index,
        y=counts.values,
        labels={"x": "Prediction", "y": "Count"},
        title="Attrition Prediction Summary",
        color=counts.index,
        color_discrete_map={"No Attrition": "green", "Likely Attrition": "red"}
    )
    st.plotly_chart(fig)

    # ✅ Download CSV
    csv = results.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Predictions CSV", csv, "attrition_predictions.csv", "text/csv")

    # ✅ Project Report Summary
    st.subheader("📄 Project Report Template")
    summary_md = f"""
**Project Overview:**  
LightGBM model trained with engineered features.  
Test AUC-ROC ~ 0.97.

**Prediction Summary:**  
- Total records: {len(results)}  
- Likely Attrition: {counts.get('Likely Attrition', 0)}  
- No Attrition: {counts.get('No Attrition', 0)}

**Next Steps:**  
✔️ Focus HR interventions on high-risk employees.

**Contact:**  
[Sathya Praveen Raj K]
"""
    st.markdown(summary_md)

    # ✅ Download TXT report
    st.download_button(
        "📄 Download Report as TXT",
        summary_md,
        file_name="project_report.txt",
        mime="text/plain"
    )

    # ✅ Summary stats
    st.subheader("📊 Attrition Prediction Summary")
    st.write(counts)
