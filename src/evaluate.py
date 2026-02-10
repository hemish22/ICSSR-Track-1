import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
    classification_report,
)

from preprocess import get_data

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MODELS = {
    "Logistic Regression": "logistic_regression.pkl",
    "XGBoost": "xgboost_model.pkl",
}


def compute_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
        "F1-score": round(f1_score(y_true, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_proba), 4),
    }


def plot_confusion_matrix(y_true, y_pred, name, out_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_roc_curves(results, y_true, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, data in results.items():
        fpr, tpr, _ = roc_curve(y_true, data["proba"])
        auc = data["metrics"]["ROC-AUC"]
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


def plot_feature_importance(model_pipe, X_train, out_path, top_n=15):
    preprocessor = model_pipe.named_steps["preprocessor"]
    classifier = model_pipe.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    feature_names = [f.replace("num__", "").replace("cat__", "") for f in feature_names]

    importances = classifier.feature_importances_
    idx = np.argsort(importances)[-top_n:]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(idx)), importances[idx], color="steelblue")
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx])
    ax.set_xlabel("Feature Importance (Gain)")
    ax.set_title("Top Feature Importances — XGBoost")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {out_path}")


def main():
    print("Loading data …")
    X_train, X_test, y_train, y_test, _ = get_data()

    results = {}
    for name, fname in MODELS.items():
        path = os.path.join(MODELS_DIR, fname)
        print(f"\nEvaluating {name} …")
        model = joblib.load(path)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, y_pred, y_proba)
        results[name] = {"metrics": metrics, "proba": y_proba, "pred": y_pred}

        print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

        cm_path = os.path.join(RESULTS_DIR, f"confusion_matrix_{fname.replace('.pkl', '')}.png")
        plot_confusion_matrix(y_test, y_pred, name, cm_path)

    plot_roc_curves(results, y_test, os.path.join(RESULTS_DIR, "roc_curve_comparison.png"))

    xgb_model = joblib.load(os.path.join(MODELS_DIR, "xgboost_model.pkl"))
    plot_feature_importance(xgb_model, X_train, os.path.join(RESULTS_DIR, "feature_importance.png"))

    metrics_json = {name: data["metrics"] for name, data in results.items()}
    json_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics_json, f, indent=2)
    print(f"\n  Saved {json_path}")

    print("\n" + "=" * 60)
    print("  MODEL COMPARISON")
    print("=" * 60)
    header = f"{'Model':<25} {'Accuracy':>9} {'F1':>9} {'ROC-AUC':>9}"
    print(header)
    print("-" * len(header))
    for name, data in results.items():
        m = data["metrics"]
        print(f"{name:<25} {m['Accuracy']:>9.4f} {m['F1-score']:>9.4f} {m['ROC-AUC']:>9.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
