# 🤖 Agentic MLOps Platform — Autonomous ML Lifecycle & Governance

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.9+-blue.svg)](https://mlflow.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-orange.svg)](https://www.langchain.com/)
[![Docker](https://img.shields.io/badge/Docker-Enabled-blue.svg)](https://www.docker.com/)

> **Plateforme MLOps autonome et agentique** capable d'ingérer des données tabulaires, d'auto-corriger les erreurs de format (Self-Healing), d'exécuter une recherche d'hyperparamètres (AutoML Optuna), d'évaluer cognitivement les modèles (LLM-as-a-Judge), de déployer des microservices REST (FastAPI) et de surveiller le Data Drift (PSI) avec boucle de réentraînement continu.

---

## 🏗️ Architecture Globale

```text
┌─────────────────────────────────────────────────────────────────┐
│                   STREAMLIT FRONTEND (Port 8501)                │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│               LANGGRAPH AGENT SUPERVISOR (Orchestration)         │
│  ┌────────────┐   ┌────────────┐   ┌────────────┐   ┌─────────┐ │
│  │ Ingest Node│──►│ AutoML Node│──►│ Judge Node │──►│ Deploy  │ │
│  └─────┬──────┘   └────────────┘   └────────────┘   └─────────┘ │
│        │ (Error)                                                │
│        ▼                                                        │
│  ┌────────────┐                                                 │
│  │Self-Healing│ (LLM + Pydantic + Tenacity Retry)                │
│  └────────────┘                                                 │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                  FASTAPI INFERENCE SERVICE (Port 8000)          │
│  - Microservice REST asynchrone avec validation Pydantic        │
│  - Alignement dynamique des features (Anti Training-Serving Skew)│
│  - Traffic Splitting (Canary 5% / Prod 95%)                     │
│  - Logging des requêtes d'inférence en temps réel               │
└────────────────────────────────┬────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│             CONTINUOUS MONITORING & DRIFT (Watcher)             │
│  - Population Stability Index (PSI) calculé sur les logs        │
│  - Alerte critique si PSI >= 0.20 + Auto-retraining             │
└─────────────────────────────────────────────────────────────────┘