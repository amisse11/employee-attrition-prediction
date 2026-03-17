import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

# Chemins
PROCESSED_PATH = "../processed"
MODEL_PATH = "../models/best_model.pkl"

# Modèles
MODELS = {"Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)}


def load_data(path: str = PROCESSED_PATH):
    X_train = pd.read_csv(f"{path}/X_train.csv")
    X_test = pd.read_csv(f"{path}/X_test.csv")
    y_train = pd.read_csv(f"{path}/y_train.csv").squeeze()
    y_test = pd.read_csv(f"{path}/y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


def apply_smote(X_train: pd.DataFrame, y_train: pd.Series):
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"Après SMOTE : {y_res.value_counts().to_dict()}")
    return X_res, y_res


def train_models(X_train, y_train, models=None) -> dict:
    if models is None:
        models = MODELS
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        results[name] = {"model": model}
        print(f"{name} entraîné")
    return results


def evaluate(results: dict, X_test, y_test) -> dict:
    for name, res in results.items():
        model = res["model"]
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
        results[name]["y_pred"] = y_pred
        results[name]["y_proba"] = y_proba
        results[name]["auc"] = auc
        print(f"\n--- {name} ---")
        print(classification_report(y_test, y_pred))
        print(f"AUC-ROC : {auc:.4f}")
    return results


def save_best_model(results: dict, path: str = MODEL_PATH):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    best_name = max(results, key=lambda n: results[n]["auc"])
    best_model = results[best_name]["model"]
    joblib.dump(best_model, path)
    print(f"\nMeilleur modèle : {best_name} (AUC = {results[best_name]['auc']:.4f})")
    print(f"Modèle sauvegardé: {path}")
    return best_name, best_model


def run():
    X_train, X_test, y_train, y_test = load_data()
    X_train_res, y_train_res = apply_smote(X_train, y_train)
    results = train_models(X_train_res, y_train_res)
    results = evaluate(results, X_test, y_test)
    save_best_model(results)
    return results


if __name__ == "__main__":
    run()
