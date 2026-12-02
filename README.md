# Plateforme MLOps & IA Agentique

![CI Pipeline](https://github.com/Nawal-tami/mlops-agentic-platform/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-blue)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

**Auteure :** Nawal Ait-Tami  
**Type :** Projet personnel — MLOps & Intelligence Artificielle

---

## Présentation

Lorsqu'un modèle de Machine Learning est déployé en production, les changements dans la distribution des données entrantes peuvent progressivement affecter ses performances.

Ce projet consiste à développer une plateforme MLOps permettant de gérer le cycle de vie des modèles de Machine Learning, depuis l'entraînement jusqu'au déploiement et à la surveillance.

À partir d'un fichier CSV et d'une colonne cible, la plateforme permet de :

- Détecter automatiquement le type de tâche : classification ou régression.
- Entraîner et optimiser plusieurs modèles avec Optuna.
- Évaluer les modèles et détecter les signes de surapprentissage.
- Utiliser un LLM comme évaluateur complémentaire (*LLM-as-a-Judge*).
- Générer une Model Card présentant les caractéristiques et les performances du modèle.
- Comparer les modèles avec une stratégie Champion / Challenger.
- Déployer le modèle retenu via une API REST avec FastAPI.
- Surveiller la dérive des données avec le Population Stability Index (PSI).
- Visualiser les résultats et suivre le système depuis une interface Streamlit.

## Architecture du pipeline

```text
              Fichier CSV + colonne cible
                         |
                         v
              1. Ingestion des données
                 Validation et préparation
                         |
                         v
              2. Entraînement AutoML
                 Optuna + modèles ML
                         |
                         v
              3. Évaluation des modèles
                 Performances et surapprentissage
                         |
                         v
              4. Évaluation par LLM
                 Analyse et génération Model Card
                         |
                         v
              5. Champion / Challenger
                         |
                +--------+--------+
                |                 |
             Accepté             Rejeté
                |                 |
                v                 v
          Promotion du        Conservation du
          nouveau modèle      modèle existant
                |
                v
           API FastAPI
                |
                v
        Suivi des prédictions
                |
                v
          Monitoring PSI
                |
                v
           Alerte de dérive
                |
                v
       Réentraînement déclenché
          par l'utilisateur
```

## Fonctionnalités principales

### 1. Ingestion et préparation des données

La plateforme prend en entrée un fichier CSV et une colonne cible.

Elle prépare les données pour l'entraînement et détecte automatiquement le type de problème à traiter : classification ou régression.

### 2. Entraînement automatique (AutoML)

Le moteur AutoML permet de comparer plusieurs algorithmes et d'optimiser leurs hyperparamètres.

- Utilisation d'Optuna et de son algorithme TPE.
- Entraînement de modèles Random Forest, XGBoost et LightGBM.
- Comparaison des performances selon la métrique adaptée à la tâche.
- Sélection du modèle candidat le plus performant.

### 3. Évaluation par IA agentique

Le workflow est orchestré avec LangGraph.

Un composant basé sur un LLM intervient dans l'évaluation des modèles (*LLM-as-a-Judge*) afin d'apporter une analyse complémentaire des résultats.

Une Model Card est également générée pour documenter le modèle, ses performances et ses caractéristiques.

### 4. Gestion des modèles avec MLflow

MLflow assure le suivi des expériences et la gestion des versions des modèles.

La stratégie Champion / Challenger permet de comparer :

- **Champion :** modèle actuellement utilisé en production.
- **Challenger :** nouveau modèle entraîné et évalué.

Le challenger remplace le champion uniquement si sa métrique de performance est supérieure. Dans le cas contraire, le modèle existant est conservé.

### 5. Déploiement avec FastAPI

Le modèle retenu est exposé à travers une API REST développée avec FastAPI.

Elle permet de réaliser des prédictions à partir de nouvelles données et d'enregistrer les requêtes nécessaires au suivi du modèle.

### 6. Surveillance de la dérive des données

Le *Population Stability Index (PSI)* permet de comparer la distribution des données reçues avec celle des données utilisées pendant l'entraînement.

| Valeur du PSI | Statut | Interprétation |
|---|---|---|
| PSI < 0,10 | Stable | Faible variation |
| 0,10 ≤ PSI < 0,20 | Modéré | Dérive à surveiller |
| PSI ≥ 0,20 | Critique | Alerte de dérive |

Le calcul est effectué après un minimum de 30 prédictions accumulées.

Lorsqu'une dérive importante est détectée, une alerte est générée. Un réentraînement peut ensuite être déclenché par l'utilisateur.

## Résultats

La plateforme a été testée sur trois jeux de données tabulaires couvrant des problèmes de régression et de classification.

| Dataset | Type de tâche | Modèle retenu | Métrique |
|---|---|---|---|
| Insurance | Régression | Random Forest | R² = 0,874 |
| Telco Churn | Classification | LightGBM | F1-score = 0,792 |
| Adult Income | Classification | XGBoost | F1-score = 0,871 |

Ces expérimentations montrent la capacité du pipeline à traiter différents jeux de données sans nécessiter un pipeline d'entraînement spécifique pour chacun d'eux.

## Intégration continue (CI)

Une pipeline d'intégration continue est configurée avec **GitHub Actions**.

À chaque modification envoyée sur le dépôt, le workflow exécute automatiquement les vérifications et les tests définis dans le fichier `ci.yml`.

Cette automatisation permet de détecter les erreurs et de vérifier le bon fonctionnement du code au fil des modifications.

[Consulter les exécutions de la CI](https://github.com/Nawal-tami/mlops-agentic-platform/actions)

## Limites du projet

- **Type de données :** le prototype prend en charge les données tabulaires au format CSV.
- **Trafic de production :** les requêtes d'inférence sont simulées afin de tester le fonctionnement du monitoring.
- **Data Drift et Concept Drift :** le PSI surveille les changements dans la distribution des variables d'entrée P(X). La détection du Concept Drift, lié à l'évolution de P(Y|X), nécessiterait également de disposer des labels réels des prédictions en production.
- **Réentraînement :** le processus repose sur les données historiques disponibles. Dans un environnement réel, il nécessiterait de nouvelles données étiquetées pour réévaluer correctement les modèles.

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/Nawal-tami/mlops-agentic-platform.git
cd mlops-agentic-platform
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
```

Sous Windows :

```powershell
.\.venv\Scripts\activate
```

Sous Linux / macOS :

```bash
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Configurer la clé API

Créer un fichier `.env` à la racine du projet :

```env
GROQ_API_KEY=votre_cle_api
```

## Lancement

Ouvrir deux terminaux depuis la racine du projet.

**Terminal 1 — API FastAPI**

```bash
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Dashboard Streamlit**

```bash
streamlit run frontend/app.py --server.port 8501
```

## Tests

Pour exécuter les tests automatisés :

```bash
python -m pytest tests/ -v
```

## Stack technique

| Domaine | Technologies |
|---|---|
| Langage | Python |
| Orchestration agentique | LangGraph |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Optimisation des hyperparamètres | Optuna |
| Tracking et gestion des modèles | MLflow |
| IA générative | Groq API |
| API REST | FastAPI, Uvicorn |
| Interface utilisateur | Streamlit |
| Tests | Pytest |
| Intégration continue | GitHub Actions |

---

**Développé par Nawal Ait-Tami**