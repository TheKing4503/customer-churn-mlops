import os
import matplotlib
matplotlib.use("Agg")  # Backend sans fenêtre graphique (évite les blocages sur Windows)
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from preprocess import load_and_preprocess_data

# 1. Configuration MLflow
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

# 2. Chargement des données (strictement le même prétraitement que le binôme)
X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data("telco_churn.csv")

# Dossier local pour stocker temporairement les graphiques (artéfacts)
ARTIFACTS_DIR = "artifacts_logreg"
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def save_artifacts(y_true, y_pred, y_proba, trial_number):
    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = roc_auc_score(y_true, y_proba)
    roc_path = os.path.join(ARTIFACTS_DIR, f"roc_curve_trial_{trial_number}.png")

    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - Logistic Regression (Trial {trial_number})")
    ax.legend(loc="lower right")
    fig.savefig(roc_path, bbox_inches="tight")
    plt.close(fig)

    # Matrice de confusion
    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(ARTIFACTS_DIR, f"confusion_matrix_trial_{trial_number}.png")

    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax)
    ax.set_title(f"Confusion Matrix - Logistic Regression (Trial {trial_number})")
    fig.savefig(cm_path, bbox_inches="tight")
    plt.close(fig)

    return roc_path, cm_path


def objective(trial):
    params = {
        "C": trial.suggest_float("C", 0.001, 100.0, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "penalty": "l2",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        model = LogisticRegression(**params, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1_score": f1_score(y_val, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        roc_path, cm_path = save_artifacts(y_val, y_pred, y_proba, trial.number)
        mlflow.log_artifact(roc_path)
        mlflow.log_artifact(cm_path)

        return metrics["f1_score"]


if __name__ == "__main__":
    with mlflow.start_run(run_name="study_LogisticRegression") as parent_run:
        study = optuna.create_study(direction="maximize", study_name="study_LogisticRegression")
        study.optimize(objective, n_trials=30)

        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_f1_score", study.best_value)

        print("\n=== Optimisation terminée ===")
        print(f"Meilleur Trial : {study.best_trial.number}")
        print(f"Meilleur F1-score (validation) : {study.best_value:.4f}")
        print("Meilleurs hyperparamètres :", study.best_params)