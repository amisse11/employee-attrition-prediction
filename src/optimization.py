import os

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

# Chemins
PROCESSED_PATH = "data/processed"
MODEL_PATH = "models/best_model_optimized.pkl"

# Grilles d'hyperparamètres
LR_PARAMS = {"model__C": [0.01, 0.1, 1, 10], "model__solver": ["liblinear", "lbfgs"]}

RF_PARAMS = {"model__n_estimators": [100, 200, 300], "model__max_depth": [None, 5, 10],
             "model__min_samples_split": [2, 5, 10], "model__class_weight": ["balanced", None]}

XGB_PARAMS = {"model__n_estimators": [100, 200], "model__max_depth": [3, 5, 7],
              "model__learning_rate": [0.01, 0.1, 0.2], "model__subsample": [0.8, 1.0]}


def load_data(path: str = PROCESSED_PATH):
    X_train = pd.read_csv(f"{path}/X_train.csv")
    X_test = pd.read_csv(f"{path}/X_test.csv")
    y_train = pd.read_csv(f"{path}/y_train.csv").squeeze()
    y_test = pd.read_csv(f"{path}/y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


def build_pipeline(estimator) -> ImbPipeline:
    return ImbPipeline([("smote", SMOTE(random_state=42)), ("model", estimator)])


def run_gridsearch(pipeline, params, X_train, y_train, cv: int = 5) -> GridSearchCV:
    grid = GridSearchCV(pipeline, params, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    return grid


def evaluate_all(grids: dict, X_test, y_test):
    print(f"\n{'Modèle':<22} {'AUC CV':>10} {'AUC Test':>10}")
    print("-" * 44)
    results = {}
    for name, grid in grids.items():
        y_proba = grid.best_estimator_.predict_proba(X_test)[:, 1]
        y_pred = grid.best_estimator_.predict(X_test)
        auc_cv = grid.best_score_
        auc_test = roc_auc_score(y_test, y_proba)
        print(f"{name:<22} {auc_cv:>10.4f} {auc_test:>10.4f}")
        print(classification_report(y_test, y_pred))
        results[name] = {"pipeline": grid.best_estimator_, "params": grid.best_params_, "auc_cv": auc_cv,
                         "auc_test": auc_test}
    return results


def save_best(results: dict, path: str = MODEL_PATH, baseline_path: str = "models/best_model.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Charger le baseline et l'ajouter à la comparaison
    if os.path.exists(baseline_path):
        baseline_model = joblib.load(baseline_path)
        X_test, y_test = _load_test_data()
        baseline_auc = roc_auc_score(y_test, baseline_model.predict_proba(X_test)[:, 1])
        results["Baseline"] = {"pipeline": baseline_model, "auc_test": baseline_auc}
        print(f"Baseline inclus dans la comparaison (AUC = {baseline_auc:.4f})")

    best_name = max(results, key=lambda n: results[n]["auc_test"])
    best_pipe = results[best_name]["pipeline"]

    joblib.dump(best_pipe, path)
    print(f"\nMeilleur modèle retenu : {best_name} (AUC test = {results[best_name]['auc_test']:.4f})")
    print(f"Sauvegardé: {path}")
    return best_name, best_pipe


def _load_test_data(path: str = PROCESSED_PATH):
    X_test = pd.read_csv(f"{path}/X_test.csv")
    y_test = pd.read_csv(f"{path}/y_test.csv").squeeze()
    return X_test, y_test


def run():
    X_train, X_test, y_train, y_test = load_data()

    estimators = {"Logistic Regression": (LogisticRegression(max_iter=1000, random_state=42), LR_PARAMS),
                  "Random Forest": (RandomForestClassifier(random_state=42), RF_PARAMS),
                  "XGBoost": (XGBClassifier(eval_metric="logloss", random_state=42), XGB_PARAMS)}

    grids = {}
    for name, (estimator, params) in estimators.items():
        print(f"\n-- GridSearchCV : {name} --")
        pipeline = build_pipeline(estimator)
        grids[name] = run_gridsearch(pipeline, params, X_train, y_train)
        print(f"Meilleurs paramètres : {grids[name].best_params_}")
        print(f"Meilleur AUC CV : {grids[name].best_score_:.4f}")

    results = evaluate_all(grids, X_test, y_test)
    save_best(results)
    return results


if __name__ == "__main__":
    run()
