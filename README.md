# Employee Attrition Prediction & Workforce Retention Analysis

Domain: Human Resources

Classifies a demo employee record into an attrition target class.

## Features
- Data preparation and missing-value handling
- Logistic Regression, Decision Tree, Random Forest, and SVM comparison
- Random Forest hyperparameter tuning with GridSearchCV and cross-validation
- Accuracy, classification report, and ROC-AUC evaluation
- Saved preprocessing + model pipeline using joblib
- Streamlit UI and FastAPI prediction endpoint

## Run
1. `python -m venv .venv` and activate it.
2. `pip install -r requirements.txt`
3. `python train.py` — creates a synthetic demo dataset if `data/dataset.csv` is absent.
4. `streamlit run app.py`
5. Optional API: `uvicorn api:app --reload`; visit `/docs`.

## Use your own data
Replace `data/dataset.csv` with an authorized dataset containing a binary column named `target`. The demo input form expects eight numeric features. For a real dataset, update the feature form and API schema to match your columns.

## Responsible use
The included dataset is synthetic and the reported metrics are generated at training time. Do not claim the resume's stated accuracy using this synthetic example. For lending or employment use, assess fairness, explainability, privacy, data quality, and applicable laws before deployment.
