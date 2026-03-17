# Prédiction de l'attrition des employés

## Contexte du problème

L'attrition des employés représente un coût majeur pour les entreprises :
recrutement, formation, perte de compétences. Ce projet vise à développer
un pipeline de Machine Learning complet pour prédire si un employé est
susceptible de quitter l'entreprise, à partir de ses caractéristiques RH.

---

## Description du dataset

| Variable            | Description                                   |
|---------------------|-----------------------------------------------|
| `age`               | Âge de l'employé                              |
| `salaire`           | Salaire annuel                                |
| `satisfaction`      | Niveau de satisfaction (0 à 1)                |
| `distance_domicile` | Distance domicile-travail (km)                |
| `anciennete`        | Années passées dans l'entreprise              |
| `heures_sup`        | Heures supplémentaires par mois               |
| `promotion_5ans`    | Promotion dans les 5 dernières années (0/1)   |
| `attrition`         | Variable cible - départ de l'entreprise (0/1) |

> **Note** : les corrélations entre les features et la cible sont toutes
> inférieures à 0.07, ce qui indique un faible signal prédictif inhérent
> au dataset. Les métriques obtenues reflètent cette contrainte. Ce pipeline
> est conçu pour être directement applicable à un dataset plus complet
> (IBM HR Analytics).

---

## Objectif

Développer un pipeline ML complet de classification binaire pour prédire
l'attrition (`attrition = 1`) à partir des caractéristiques disponibles,
en démontrant la maîtrise de chaque étape du cycle de vie d'un projet ML.

---

## Résultats

| Modèle              | AUC Baseline | AUC Optimisé |
|---------------------|:------------:|:------------:|
| Random Forest       |  **0.5467**  |    0.5273    |
| Logistic Regression |    0.5287    |    0.5287    |
| XGBoost             |    0.4809    |    0.4816    |

**Modèle final retenu** : Random Forest baseline (AUC = 0.5467)

---

## Structure du projet

```
employee-attrition-prediction/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   │   └── attrition_employes.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       ├── y_test.csv
│       ├── X_train_eng.csv
│       ├── X_test_eng.csv
│       └── scaler.pkl
├── models/
│   ├── best_model.pkl
│   └── best_model_optimized.pkl
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_modelisation.ipynb
│   ├── 04_optimisation.ipynb
│   └── 05_interpretabilite.ipynb
├── reports/
│   └── figures/
│       ├── bivarie_boxplots_vs_attrition.png
│       ├── bivarie_promotion_vs_attrition.png
│       └── confusion_matrices.png
│       └── distributions_boxplots.png
│       └── distributions_countplots.png
│       └── distributions_hist_kde.png
│       └── feature_importance.png
│       └── heatmap_correlation.png
│       └── lr_coefficients.png
│       └── roc_curves.png
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model.py
│   └── optimization.py
├── requirements.txt
└── README.md
```

---

## Roadmap

### Phase 1 - Exploration & Préparation

**01 - EDA** (`notebooks/01_exploration.ipynb`)

- Statistiques descriptives, distributions, boxplots
- Heatmap des corrélations, déséquilibre des classes

**02 - Preprocessing** (`notebooks/02_preprocessing.ipynb` · `src/data_preprocessing.py`)

- Imputation médiane + mode, capping 99e percentile, transformation sqrt
- StandardScaler, split 80/20 stratifié
- Feature engineering : `salaire_par_anciennete`, `age_par_anciennete`

### Phase 2 - Modélisation & Optimisation

**03 - Modélisation** (`notebooks/03_modelisation.ipynb` · `src/model.py`)

- SMOTE pour rééquilibrage des classes
- Entraînement : Régression Logistique, Random Forest, XGBoost
- Évaluation : classification report, matrices de confusion, courbes ROC

**04 - Optimisation** (`notebooks/04_optimisation.ipynb` · `src/optimization.py`)

- GridSearchCV avec SMOTE dans le pipeline (sans data leakage)
- Comparaison baseline vs optimisé
- Feature importance (RF, XGBoost) et coefficients (LR)

**05 - Interprétabilité** (`notebooks/05_interpretabilite.ipynb`) *(à venir)*

- SHAP values, summary plot, valeur métier RH

### Phase 3 - Déploiement

**App Streamlit** (`app/streamlit_app.py`) *(à venir)*

- Dashboard EDA interactif
- Formulaire de prédiction avec probabilité d'attrition
- Visualisation SHAP sur la prédiction

---

## Installation

Dans votre terminal, exécutez les commandes suivantes pour cloner le projet et installer les dépendances :

```bash
git clone https://github.com/amisse11/employee-attrition-prediction.git
cd employee-attrition-prediction
pip install -r requirements.txt
```

### Pipeline complet

```bash
python src/data_preprocessing.py
python src/model.py
python src/optimization.py
```

### Lancer l'application

```bash
streamlit run app/streamlit_app.py
```

---

## Stack technique

`Python` · `Pandas` · `Scikit-learn` · `XGBoost` · `Imbalanced-learn`
· `Matplotlib` · `Seaborn` · `Joblib` · `Streamlit`
