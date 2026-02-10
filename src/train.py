import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from preprocess import get_data, build_preprocessor

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def train_baseline(X_train, y_train, preprocessor):
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def train_xgboost(X_train, y_train, preprocessor):
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            min_child_weight=5,
            gamma=0.3,
            eval_metric="logloss",
            random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


def quick_metrics(name, model, X, y):
    preds = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Accuracy : {accuracy_score(y, preds):.4f}")
    print(f"  F1-score : {f1_score(y, preds):.4f}")
    print(f"  ROC-AUC  : {roc_auc_score(y, proba):.4f}")


def main():
    print("Loading data …")
    X_train, X_test, y_train, y_test, preprocessor = get_data()

    print("\nTraining baseline (Logistic Regression) …")
    lr_pipe = train_baseline(X_train, y_train, preprocessor)
    quick_metrics("Logistic Regression — Train", lr_pipe, X_train, y_train)
    quick_metrics("Logistic Regression — Test", lr_pipe, X_test, y_test)

    _, _, _, _, preprocessor2 = get_data()

    print("\nTraining improved model (XGBoost) …")
    xgb_pipe = train_xgboost(X_train, y_train, preprocessor2)
    quick_metrics("XGBoost — Train", xgb_pipe, X_train, y_train)
    quick_metrics("XGBoost — Test", xgb_pipe, X_test, y_test)

    lr_path = os.path.join(MODELS_DIR, "logistic_regression.pkl")
    xgb_path = os.path.join(MODELS_DIR, "xgboost_model.pkl")
    joblib.dump(lr_pipe, lr_path)
    joblib.dump(xgb_pipe, xgb_path)
    print(f"\nModels saved to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
