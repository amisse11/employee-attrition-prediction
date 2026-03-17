import os

import pandas as pd

# Chemins
PROCESSED_PATH = "../data/processed"


def load_data(path: str = PROCESSED_PATH):
    X_train = pd.read_csv(f"{path}/X_train.csv")
    X_test = pd.read_csv(f"{path}/X_test.csv")
    y_train = pd.read_csv(f"{path}/y_train.csv").squeeze()
    return X_train, X_test, y_train


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["salaire_par_anciennete"] = df["salaire"] / (df["anciennete"] + 1)
    df["age_par_anciennete"] = df["age"] / (df["anciennete"] + 1)
    df["charge_travail"] = df["heures_sup"] * df["distance_domicile"]
    return df


def select_features(X_train: pd.DataFrame, y_train: pd.Series, threshold: float = 0.02) -> list:
    df_check = X_train.copy()
    df_check["attrition"] = y_train.values
    correlations = df_check.corr()["attrition"].drop("attrition").abs()
    selected = correlations[correlations >= threshold].index.tolist()
    print(f"Features sélectionnées ({len(selected)}) : {selected}")
    return selected


def save_engineered_data(X_train, X_test, path: str = PROCESSED_PATH):
    os.makedirs(path, exist_ok=True)
    X_train.to_csv(f"{path}/X_train_eng.csv", index=False)
    X_test.to_csv(f"{path}/X_test_eng.csv", index=False)
    print(f"Données enrichies sauvegardées : {path}/")
    print(f"X_train_eng : {X_train.shape} | X_test_eng : {X_test.shape}")


def run():
    X_train, X_test, y_train = load_data()

    # Création des features
    X_train = create_features(X_train)
    X_test = create_features(X_test)

    # Sélection des features les plus corrélées
    selected_cols = select_features(X_train, y_train, threshold=0.02)
    X_train = X_train[selected_cols]
    X_test = X_test[selected_cols]

    save_engineered_data(X_train, X_test)
    return X_train, X_test


if __name__ == "__main__":
    run()
