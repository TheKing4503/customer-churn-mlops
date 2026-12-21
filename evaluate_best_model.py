import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from preprocess import load_and_preprocess_data

X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data("telco_churn.csv")

X_train_full = pd.concat([X_train, X_val], axis=0)
y_train_full = pd.concat([y_train, y_val], axis=0)

print(f"Tailles -> Train: {len(X_train)}, Val: {len(X_val)}, Train+Val: {len(X_train_full)}, Test: {len(X_test)}")

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

best_params = {
    "n_estimators": 130,
    "max_depth": 14,
    "min_samples_split": 14,
    "min_samples_leaf": 6,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": 42,
}

MODEL_REGISTRY_NAME = "Telco_Churn_Best_Model"

with mlflow.start_run(run_name="final_best_model_RandomForest") as run:
    model = RandomForestClassifier(**best_params)
    model.fit(X_train_full, y_train_full)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    test_metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_f1_score": f1_score(y_test, y_pred),
        "test_roc_auc": roc_auc_score(y_test, y_proba),
    }

    mlflow.log_params(best_params)
    mlflow.log_param("winner_algorithm", "RandomForest")
    mlflow.log_param("selected_from_trial", "trial_20")
    mlflow.log_metrics(test_metrics)

    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("Courbe ROC (Test) - RandomForest")
    plt.savefig("roc_curve_test.png", bbox_inches="tight")
    plt.close()
    mlflow.log_artifact("roc_curve_test.png")

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    plt.title("Matrice de confusion (Test) - RandomForest")
    plt.savefig("confusion_matrix_test.png", bbox_inches="tight")
    plt.close()
    mlflow.log_artifact("confusion_matrix_test.png")

    model_info = mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

    registered = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL_REGISTRY_NAME,
    )

    print("\n=== RESULTATS FINAUX SUR TEST ===")
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"Run ID : {run.info.run_id}")
    print(f"Modele enregistre : {registered.name} (version {registered.version})")