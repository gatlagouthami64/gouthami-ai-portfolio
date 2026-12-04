from pathlib import Path
import joblib
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

BASE = Path(__file__).parent
DATA = BASE / "data"
MODELS = BASE / "models"
DATA.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

def load_data():
    path = DATA / "dataset.csv"
    if path.exists():
        return pd.read_csv(path)
    X, y = make_classification(n_samples=1200, n_features=8, n_informative=6,
                               n_redundant=1, weights=[0.72, 0.28],
                               class_sep=0.9, random_state=42)
    cols = [f"feature_{i}" for i in range(X.shape[1])]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    df.to_csv(path, index=False)
    print("Created synthetic demo dataset:", path)
    return df

def train():
    df = load_data()
    target = "target"
    X, y = df.drop(columns=[target]), df[target]
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(random_state=42, class_weight="balanced"),
        "svm": SVC(probability=True, random_state=42, class_weight="balanced"),
    }
    results = {}
    best_name, best_score, best_pipeline = None, -1, None
    for name, model in models.items():
        pipe = Pipeline([("preprocess", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        score = accuracy_score(y_test, pred)
        results[name] = score
        if score > best_score:
            best_name, best_score, best_pipeline = name, score, pipe
    search = GridSearchCV(
        Pipeline([("preprocess", pre), ("model", RandomForestClassifier(random_state=42, class_weight="balanced"))]),
        {"model__n_estimators": [100, 200], "model__max_depth": [None, 8]},
        cv=3, scoring="f1", n_jobs=-1
    )
    search.fit(X_train, y_train)
    best_pipeline = search.best_estimator_
    pred = best_pipeline.predict(X_test)
    proba = best_pipeline.predict_proba(X_test)[:, 1]
    joblib.dump(best_pipeline, MODELS / "model.joblib")
    print("Model comparison:", results)
    print("Selected tuned Random Forest")
    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
    print(classification_report(y_test, pred))
    print("Saved model to models/model.joblib")

if __name__ == "__main__":
    train()
