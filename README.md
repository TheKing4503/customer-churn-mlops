# Customer Churn Prediction — Workflow MLOps (GitHub, Optuna & MLflow)

Ce projet a été réalisé en binôme dans le cadre du **TP MLOps (Ingé3 — Gestion de projet IA, 2026/2027)**.  
L'objectif est de prédire le désabonnement des clients (*Telco Customer Churn*) à l'aide de deux algorithmes de Machine Learning (**Random Forest** et **Logistic Regression**), optimisés avec **Optuna**, suivis avec **MLflow** et versionnés de façon collaborative avec **Git/GitHub**.

---

## Équipe projet
- **Étudiant A (`TheKing4503`)** — Branche `feat/optuna-random-forest` : Initialisation du dépôt, pipeline de prétraitement commun, optimisation **Random Forest** et évaluation finale.
- **Étudiant B (`Raphlamenace`)** — Branche `feat/optuna-logistic-regression` : Optimisation **Logistic Regression** et revue de code croisée.

---

## Structure du dépôt
```text
customer-churn-mlops/
├── .gitignore                 # Exclut mlruns/, caches Python et images temporaires
├── README.md                  # Documentation du projet et procédure de reproduction
├── requirements.txt           # Dépendances Python
├── telco_churn.csv            # Dataset Telco Customer Churn
├── preprocess.py              # Pipeline de prétraitement et découpage fixe (70/15/15)
├── train_rf.py                # Étude Optuna + MLflow pour Random Forest (30 trials)
├── train_logreg_optuna.py     # Étude Optuna + MLflow pour Logistic Regression (30 trials)
└── evaluate_best_model.py     # Réentraînement Train+Val, Test final et MLflow Model Registry
```

---

## Installation de l'environnement

### Avec Conda (recommandé)
```bash
conda create -n mlflow-env python=3.12 -y
conda activate mlflow-env
pip install -r requirements.txt
```

### Avec Python classique (`venv`)
```bash
python -m venv venv
# Windows :
venv\Scripts\activate
# macOS / Linux :
source venv/bin/activate
pip install -r requirements.txt
```

---

## Configuration du serveur MLflow

Ouvrir un terminal dédié et lancer l'interface de suivi MLflow :
```bash
conda activate mlflow-env
mlflow ui
```
- **Tracking URI :** `http://127.0.0.1:5000`
- **Nom de l'expérience :** `Telco_Customer_Churn_Optuna`

---

## Lancer les deux études d'optimisation Optuna

Dans un second terminal (avec le serveur MLflow actif) :

1. **Random Forest (Étudiant A) :**
   ```bash
   python train_rf.py
   ```
   *(Note : MLflow 3.x utilise `skops` pour la sérialisation sécurisée des modèles scikit-learn ; le script inclut `skops_trusted_types=["sklearn.tree._tree.Tree"]` pour autoriser la sauvegarde des arbres de décision.)*

2. **Logistic Regression (Étudiant B) :**
   ```bash
   python train_logreg_optuna.py
   ```

---

## Résultats et reproduction du meilleur modèle

### Comparaison sur l'ensemble de Validation (1 056 clients)
| Métrique | Random Forest (`trial_20`) | Logistic Regression (`trial_18`) |
| :--- | :---: | :---: |
| **F1-score (cible Optuna)** | **0.6535** | 0.6272 |
| **Accuracy** | **0.7680** | 0.7434 |
| **Precision** | **0.5410** | 0.5101 |
| **Recall** | **0.8250** | 0.8143 |
| **ROC-AUC** | 0.8429 | **0.8440** |

### Évaluation finale sur le jeu de Test (1 057 clients) et MLflow Registry
Le modèle **Random Forest (`trial_20`)** a été sélectionné, réentraîné sur **Train + Validation (5 986 clients)** puis évalué sur le jeu de **Test (1 057 clients)** via :
```bash
python evaluate_best_model.py
```

**Hyperparamètres retenus :**
- `n_estimators`: `130`
- `max_depth`: `14`
- `min_samples_split`: `14`
- `min_samples_leaf`: `6`
- `max_features`: `"sqrt"`
- `class_weight`: `"balanced"`
- `random_state`: `42`

**Performances finales sur Test :**
- **Accuracy :** `0.7654`
- **Precision :** `0.5431`
- **Recall :** `0.7402`
- **F1-score :** `0.6265`
- **ROC-AUC :** `0.8422`

**Enregistrement MLflow Model Registry :**
- **Nom du modèle :** `Telco_Churn_Best_Model`
- **Version :** `1`
- **Run ID :** `8d8abc5bbc73447c9cdb24c1eb31850a`
