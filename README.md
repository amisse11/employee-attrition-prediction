# Prédiction de l'attrition des employés

## Contexte du problème

L'attrition des employés, ou le taux de départ volontaire, est un défi majeur pour les entreprises. Prédire l'attrition
permet aux entreprises de mettre en place des stratégies de rétention efficaces, d'améliorer la satisfaction des
employés et de réduire les coûts liés au recrutement et à la formation de nouveaux employés.

***

## Description du dataset

Le dataset utilisé pour ce projet contient les colonnes suivantes :

- `Age` : Âge de l'employé
- `Salaire` : Salaire annuel de l'employé
- `Satisfaction` : Niveau de satisfaction de l'employé (satisfait = 1 vs 0)
- `Distance Domicile` : Distance entre le domicile de l'employé et le lieu de travail (en kilomètres)
- `Ancienneté` : Nombre d'années passées dans l'entreprise
- `Heures Supplémentaires` : Nombre d'heures supplémentaires travaillées par mois
- `Promotion 5ans` : Indique si l'employé a été promu au cours des 5 dernières années (1 pour oui, 0 pour non)
- `Attrition` : Indique si l'employé a quitté l'entreprise (1 pour oui, 0 pour non)

***

## Objectif ML

L'objectif de ce projet est de développer un modèle de classification binaire capable de prédire si un employé quittera
l'entreprise (attrition = 1) ou non (attrition = 0) en fonction des caractéristiques mentionnées ci-dessus.

***

## Roadmap

### Phase 1 - Exploration & Préparation des données

**Étape 1 - Analyse exploratoire (EDA)**

- Statistiques descriptives (moyenne, médiane, écart-type par variable)
- Visualisations : distribution de l'attrition, corrélations, boxplots par groupe
- Identification des déséquilibres de classes (attrition = 1 vs 0)
- Livrables : `notebooks/01_eda.ipynb` + figures dans `reports/figures/`

**Étape 2 - Nettoyage & Prétraitement** *(fusion de tes étapes 1 & 2)*

- Traitement des valeurs manquantes, doublons, outliers
- Normalisation (StandardScaler), encodage des variables catégorielles
- Split train/test (stratifié pour respecter le déséquilibre de classes)
- Livrables : `notebooks/02_preprocessing.ipynb` + `src/preprocessing.py`

### Phase 2 - Modélisation & Évaluation

**Étape 3 - Entraînement & Comparaison des modèles**

- Entraîner en parallèle : Régression Logistique, Random Forest, XGBoost
- Comparer via un tableau récapitulatif (Accuracy, F1, AUC-ROC, Recall)
- Sélectionner le modèle champion
- Livrables : `notebooks/03_modelisation.ipynb`

**Étape 4 - Optimisation des hyperparamètres**

- GridSearchCV ou RandomizedSearchCV sur le modèle champion
- Validation croisée (k-fold stratifié)
- Sauvegarder le pipeline final avec `joblib` puis `model/attrition_pipeline.pkl`
- Livrables : `notebooks/04_optimisation.ipynb` + `model/`

**Étape 5 - Interprétabilité du modèle** *(nouvelle étape, très valorisée)*

- SHAP values pour identifier les variables les plus influentes
- Visualisations : feature importance, SHAP summary plot
- Fournit une valeur métier réelle pour les RH
- Livrables : `notebooks/05_interpretabilite.ipynb`


### Phase 3 - Déploiement Streamlit

**Étape 6 - Application Streamlit**

- Page 1 : Dashboard interactif (stats, graphiques EDA dynamiques)
- Page 2 : Formulaire de prédiction puis saisir les caractéristiques d'un employé et obtenir la probabilité d'attrition
- Page 3 : Rapport des SHAP values sur la prédiction
- Livrables : `app/streamlit_app.py`

**Étape 7 - Déploiement en ligne**

- Déployer gratuitement sur **Streamlit Community Cloud**
- Ajouter le lien de l'app dans le README
- Livrables : App en ligne accessible via URL publique


### Phase 4 - Documentation & Présentation

**Étape 8 - Finalisation du README & rapport**

- README complet : contexte, résultats, démo, instructions d'installation
- Rapport synthétique dans `reports/rapport_final.md`
- Nettoyage du code et des notebooks avant publication