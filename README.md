# Plateforme MLOps Autonome & IA Agentique

![CI Pipeline](https://github.com/Nawal-tami/mlops-agentic-platform/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![MLflow](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-blue)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-green)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)

**Auteure :** Nawal Ait-Tami
**Contexte :** projet réalisé dans le cadre d'un stage à 3D Smart Factory (ENSA Khouribga)

## Présentation

Un modèle de Machine Learning se dégrade en production quand les données changent. Cette plateforme automatise le cycle de vie d'un modèle tabulaire : à partir d'un CSV et d'une colonne cible, elle entraîne le meilleur modèle, le déploie derrière une API, surveille la dérive des données et peut relancer l'entraînement.

Fonctionnalités :
- Détection automatique de la tâche (classification ou régression)
- Optimisation des hyperparamètres avec Optuna (TPE)
- Évaluation du modèle par un LLM (*LLM-as-a-Judge*) et génération d'une Model Card
- Déploiement **champion / challenger** avec MLflow : le nouveau modèle ne passe en production que s'il est meilleur
- API de prédiction (FastAPI) avec suivi de la dérive (PSI)
- Dashboard Streamlit
- Tests automatisés et CI (GitHub Actions)

## Architecture

```text
CSV + colonne cible
        │
        ▼
 1. Ingestion      (validation, nettoyage, détection de la tâche)
        │
        ▼
 2. AutoML         (Optuna : XGBoost / RandomForest / LightGBM)
        │
        ▼
 3. Evaluator      (détection de surapprentissage)
        │
        ▼
 4. Judge (LLM)    (validation + Model Card)
        │
   ┌────┴─────┐
   ▼          ▼
 Validé     Rejeté
   │          │
   ▼          ▼
 5. Deploy   Log
 (champion / challenger, alias MLflow @prod)
   │
   ▼
 API FastAPI ──► journal des requêtes ──► Monitoring PSI
```

## Résultats

Validé sur plusieurs jeux de données, sans code spécifique par dataset (seule la colonne cible est indiquée).

| Dataset | Tâche | Modèle gagnant | Score |
|---|---|---|---|
| Insurance | Régression | RandomForest | R² = 0,874 |
| Telco Churn | Classification | LightGBM | F1 = 0,792 |
| Adult Income | Classification | XGBoost | F1 = 0,871 |

## Monitoring de dérive (PSI)

Le PSI compare, variable par variable, la distribution des données reçues en production à celle de l'entraînement.

| PSI | Interprétation |
|---|---|
| < 0,10 | Stable |
| 0,10 à 0,20 | Dérive modérée |
| ≥ 0,20 | Dérive critique : alerte et réentraînement possible |

Un minimum de 30 prédictions est requis avant le calcul.

## Champion / Challenger

Un modèle nouvellement entraîné (challenger) ne remplace le modèle `@prod` (champion) que si sa métrique de test est supérieure. Ce comportement est couvert par un test automatisé (premier déploiement, challenger meilleur, challenger moins bon).

## Limites

- Le réentraînement automatique réutilise les données historiques : dans un vrai système, il serait alimenté par de nouvelles données étiquetées.
- Le trafic de production est simulé : aucune application cliente n'est connectée.
- Le PSI porte sur les variables d'entrée, pas sur la performance réelle du modèle.
- Données tabulaires uniquement (CSV).

## Installation

```bash
git clone https://github.com/Nawal-tami/mlops-agentic-platform.git
cd mlops-agentic-platform
python -m venv .venv
.venv\Scripts\activate        # Windows (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
```

Crée un fichier `.env` à la racine (il est ignoré par git) :

```text
GROQ_API_KEY=ta_cle_ici
```

## Lancement

```bash
# API (terminal 1)
python -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload

# Dashboard (terminal 2)
streamlit run frontend/app.py --server.port 8501

# Tests
python -m pytest tests/ -v
```

## Stack

Python, LangGraph, Optuna, XGBoost, scikit-learn, LightGBM, MLflow, FastAPI, Streamlit, Pytest, GitHub Actions, Groq API.