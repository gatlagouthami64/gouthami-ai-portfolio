from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL = Path(__file__).parent / "models" / "model.joblib"
st.set_page_config(page_title="ML Risk Predictor", page_icon="📊")
st.title("📊 ML Risk Prediction Demo")
st.warning("Demo model trained on synthetic data unless you replace data/dataset.csv with a suitable licensed dataset.")
if not MODEL.exists():
    st.error("Model not found. Run `python train.py` first.")
else:
    model = joblib.load(MODEL)
    st.write("Enter values for the model's input features. The default synthetic dataset uses feature_0 through feature_7.")
    values = {f"feature_{i}": st.number_input(f"feature_{i}", value=0.0) for i in range(8)}
    if st.button("Predict"):
        pred = model.predict(pd.DataFrame([values]))[0]
        st.success(f"Predicted class: {pred}")
        if hasattr(model, "predict_proba"):
            st.write("Class probabilities:", model.predict_proba(pd.DataFrame([values]))[0].tolist())
