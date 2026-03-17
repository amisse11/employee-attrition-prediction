import os

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import run as run_feature_engineering

# Chemins
RAW_PATH = "../data/raw/employee_attrition.csv"
PROCESSED_PATH = "../data/processed"

# Colonnes
TARGET = "attrition"
NUMERIC_COLS = ["age", "salaire", "satisfaction", "distance_domicile", "anciennete"]
TRANSFORM_COLS = ["heures_sup"]  # sqrt transform
CAP_COLS = ["salaire"]  # capping 99e percentile
IMPUTE_MODE_COL = "promotion_5ans"


def load_data(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Suppression des lignes sans cible
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    return df


def impute(df: pd.DataFrame) -> pd.DataFrame:
    # Médiane pour les variables numériques continues
    for col in NUMERIC_COLS + TRANSFORM_COLS:
        df[col] = df[col].fillna(df[col].median())
    # Mode pour promotion_5ans
    df[IMPUTE_MODE_COL] = df[IMPUTE_MODE_COL].fillna(df[IMPUTE_MODE_COL].mode()[0])
    return df


def treat_outliers(df: pd.DataFrame) -> pd.DataFrame:
    # Capping au 99e percentile
    for col in CAP_COLS:
        cap = df[col].quantile(0.99)
        df[col] = df[col].clip(upper=cap)
    # Transformation sqrt
    for col in TRANSFORM_COLS:
        df[col] = np.sqrt(df[col])
    return df


def split(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def scale(X_train: pd.DataFrame, X_test: pd.DataFrame):
    scaler = StandardScaler()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])
    return X_train, X_test, scaler


def save(X_train, X_test, y_train, y_test, scaler, path: str = PROCESSED_PATH):
    os.makedirs(path, exist_ok=True)
    X_train.to_csv(f"{path}/X_train.csv", index=False)
    X_test.to_csv(f"{path}/X_test.csv", index=False)
    y_train.to_csv(f"{path}/y_train.csv", index=False)
    y_test.to_csv(f"{path}/y_test.csv", index=False)
    joblib.dump(scaler, f"{path}/scaler.pkl")
    print(f"Données sauvegardées dans {path}/")
    print(f"X_train : {X_train.shape} | X_test : {X_test.shape}")


def run():
    df = load_data()
    df = clean(df)
    df = impute(df)
    df = treat_outliers(df)
    X_train, X_test, y_train, y_test = split(df)
    X_train, X_test, scaler = scale(X_train, X_test)
    save(X_train, X_test, y_train, y_test, scaler)
    run_feature_engineering()


if __name__ == "__main__":
    run()
