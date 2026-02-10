import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET_COL = "Churn"
DROP_COLS = ["customerID"]

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "telco.csv")


def load_and_clean(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.drop(columns=DROP_COLS, inplace=True)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df[TARGET_COL] = df[TARGET_COL].map({"Yes": 1, "No": 0})
    return df


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in df.columns if c not in NUMERIC_COLS + [TARGET_COL]]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    return preprocessor


def get_data(path: str = DATA_PATH, test_size: float = 0.2, random_state: int = 42):
    df = load_and_clean(path)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    preprocessor = build_preprocessor(df)

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, preprocessor = get_data()
    print(f"Train size : {len(X_train)}")
    print(f"Test size  : {len(X_test)}")
    print(f"Churn rate (train) : {y_train.mean():.2%}")
    print(f"Churn rate (test)  : {y_test.mean():.2%}")
