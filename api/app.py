"""
API d'Inférence MLOps Agentique (Sujet 13)

Responsabilités :
    1. Charger dynamiquement le modèle @prod depuis MLflow.
    2. Valider les requêtes entrantes (Pydantic).
    3. Aligner les colonnes sur feature_names.json (anti training-serving skew).
    4. Servir les prédictions via POST /predict.
    5. Logger chaque requête pour le monitoring de drift.
    6. Exposer des health checks (/health/live, /health/ready).
    7. Exposer un endpoint de monitoring de drift (/monitoring/status).
    8. Détecter automatiquement le drift et alerter (/monitoring/alerts).
    9. Déclencher le réentraînement automatique (/monitoring/auto-retrain).
   10. Exposer l'historique des réentraînements (/monitoring/retrain-history).

Auteur : Nawal AIT-TAMI
Projet : Plateforme MLOps Agentique
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

REGISTRY_MODEL_NAME = "mlops_champion_model"
PRODUCTION_LOGS_DIR = "monitoring"
PRODUCTION_LOGS_FILE = os.path.join(PRODUCTION_LOGS_DIR, "production_data.csv")
RETRAIN_LOG_FILE = os.path.join(PRODUCTION_LOGS_DIR, "retrain_history.json")
ALERT_LOG_FILE = os.path.join(PRODUCTION_LOGS_DIR, "alert_history.json")
os.makedirs(PRODUCTION_LOGS_DIR, exist_ok=True)

# Cache en mémoire pour éviter de recharger le modèle à chaque requête
_MODEL_CACHE = None
_MODEL_URI_CACHE = None
_FEATURE_NAMES_CACHE: Optional[List[str]] = None

# ---------------------------------------------------------------------------
# APPLICATION FASTAPI
# ---------------------------------------------------------------------------

app = FastAPI(
    title="API d'Inférence MLOps Agentique (Sujet 13)",
    description="Microservice asynchrone pour l'inférence de modèles ML.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# SCHÉMAS PYDANTIC
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    """Corps de la requête POST /predict."""
    inputs: List[Dict[str, Any]] = Field(
        ...,
        description="Liste d'observations (chaque dict = 1 ligne de features)",
        min_length=1,
    )


class PredictResponse(BaseModel):
    """Réponse de POST /predict."""
    predictions: List[Any]
    model_uri: str
    inference_time_ms: float


# ---------------------------------------------------------------------------
# CHARGEMENT DU MODÈLE
# ---------------------------------------------------------------------------


def get_production_model():
    """
    Charge (ou retourne depuis le cache) le modèle @prod + feature_names.

    Returns:
        (model, model_uri) ou (None, error_message)
    """
    global _MODEL_CACHE, _MODEL_URI_CACHE, _FEATURE_NAMES_CACHE

    model_uri = f"models:/{REGISTRY_MODEL_NAME}@prod"

    try:
        if _MODEL_CACHE is None or _MODEL_URI_CACHE != model_uri:
            logger.info("Chargement du modèle depuis MLflow : %s", model_uri)
            _MODEL_CACHE = mlflow.pyfunc.load_model(model_uri)
            _MODEL_URI_CACHE = model_uri

            try:
                client = mlflow.tracking.MlflowClient()
                mv = client.get_model_version_by_alias(
                    REGISTRY_MODEL_NAME, "prod"
                )
                feat_path = client.download_artifacts(
                    mv.run_id, "model_champion/feature_names.json"
                )
                with open(feat_path, "r", encoding="utf-8") as f:
                    _FEATURE_NAMES_CACHE = json.load(f)
                logger.info(
                    "Feature names chargés : %d colonnes",
                    len(_FEATURE_NAMES_CACHE),
                )
            except Exception as fe:
                logger.warning(
                    "Impossible de charger feature_names.json : %s", fe
                )
                _FEATURE_NAMES_CACHE = None

        return _MODEL_CACHE, model_uri

    except Exception as e:
        logger.error("Erreur chargement modèle : %s", e)
        return None, str(e)


def invalidate_model_cache():
    """Force le rechargement du modèle au prochain appel."""
    global _MODEL_CACHE, _MODEL_URI_CACHE, _FEATURE_NAMES_CACHE
    _MODEL_CACHE = None
    _MODEL_URI_CACHE = None
    _FEATURE_NAMES_CACHE = None
    logger.info("Cache modèle invalidé")


# ---------------------------------------------------------------------------
# HELPERS MONITORING
# ---------------------------------------------------------------------------


def _load_json_log(filepath: str) -> list:
    """Charge un fichier JSON log, retourne [] si absent ou corrompu."""
    if not os.path.exists(filepath):
        return []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_json_log(filepath: str, data: list, max_entries: int = 50):
    """Sauvegarde un log JSON en gardant les N dernières entrées."""
    data = data[-max_entries:]
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


# ---------------------------------------------------------------------------
# ENDPOINTS DE BASE
# ---------------------------------------------------------------------------


@app.get("/")
def root():
    return {
        "message": "API MLOps Agentique Opérationnelle",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health/live", status_code=status.HTTP_200_OK)
def liveness():
    """Le process est vivant (Kubernetes liveness probe)."""
    return {"status": "alive"}


@app.get("/health/ready", status_code=status.HTTP_200_OK)
def readiness():
    """Le modèle est chargé et prêt à servir (Kubernetes readiness probe)."""
    model, info = get_production_model()
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Modèle non prêt : {info}",
        )
    return {
        "status": "ready",
        "model_loaded": True,
        "model_uri": _MODEL_URI_CACHE,
        "n_features": len(_FEATURE_NAMES_CACHE) if _FEATURE_NAMES_CACHE else None,
    }


# ---------------------------------------------------------------------------
# ENDPOINT PRÉDICTION
# ---------------------------------------------------------------------------


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Endpoint principal d'inférence.

    Flux :
        1. Charger le modèle @prod
        2. Convertir inputs → DataFrame
        3. Nettoyer (supprimer IDs)
        4. One-Hot Encoding
        5. Aligner sur feature_names.json
        6. Prédire
        7. Logger pour le monitoring
        8. Vérifier le drift automatiquement
        9. Retourner les prédictions + latence
    """
    start = time.time()
    model, info = get_production_model()

    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Aucun modèle disponible : {info}",
        )

    try:
        df_raw = pd.DataFrame(request.inputs)

        # 1. Supprimer les colonnes d'identifiants
        id_cols = [
            c for c in df_raw.columns
            if c.lower() in {
                "customerid", "id", "rownumber", "surname",
                "user_id", "client_id", "name", "firstname", "lastname",
            }
        ]
        df_clean = df_raw.drop(columns=id_cols, errors="ignore")

        # 2. One-Hot Encoding (même logique que l'ingestion)
        df_clean = pd.get_dummies(df_clean, drop_first=True)

        # 3. Alignement strict sur les colonnes d'entraînement
        if _FEATURE_NAMES_CACHE:
            df_clean = df_clean.reindex(
                columns=_FEATURE_NAMES_CACHE, fill_value=0
            )

        # 4. Inférence
        raw_preds = model.predict(df_clean)
        predictions = (
            raw_preds.tolist()
            if hasattr(raw_preds, "tolist")
            else list(raw_preds)
        )

        # 5. Logging pour le monitoring de drift
        try:
            df_log = df_raw.copy()
            df_log["prediction"] = predictions
            df_log["prediction_timestamp"] = time.time()
            file_exists = os.path.exists(PRODUCTION_LOGS_FILE)
            df_log.to_csv(
                PRODUCTION_LOGS_FILE,
                mode="a" if file_exists else "w",
                header=not file_exists,
                index=False,
            )
        except Exception as log_err:
            logger.warning("Échec logging production : %s", log_err)

        # 6. Vérification automatique du drift après chaque batch
        drift_alert = None
        try:
            from monitoring.watcher import DriftWatcher
            watcher = DriftWatcher()
            drift_status = watcher.check_drift()

            if drift_status.get("status") == "critical":
                drift_alert = {
                    "timestamp": datetime.now().isoformat(),
                    "type": "CRITICAL",
                    "features": drift_status.get("drifted_features", []),
                    "psi_scores": drift_status.get("psi_scores", {}),
                    "action": "retrain_recommended",
                    "message": (
                        f"🚨 DRIFT CRITIQUE sur "
                        f"{', '.join(drift_status.get('drifted_features', []))}. "
                        f"Réentraînement recommandé."
                    ),
                }
                alerts = _load_json_log(ALERT_LOG_FILE)
                alerts.append(drift_alert)
                _save_json_log(ALERT_LOG_FILE, alerts)
                logger.warning(drift_alert["message"])

            elif drift_status.get("status") == "warning":
                drift_alert = {
                    "timestamp": datetime.now().isoformat(),
                    "type": "WARNING",
                    "features": drift_status.get("warning_features", []),
                    "psi_scores": drift_status.get("psi_scores", {}),
                    "action": "monitor_closely",
                    "message": "⚠️ Drift modéré détecté. Surveillance renforcée.",
                }

        except Exception as drift_err:
            logger.debug("Vérification drift ignorée : %s", drift_err)

        latency_ms = round((time.time() - start) * 1000, 2)

        response = PredictResponse(
            predictions=predictions,
            model_uri=_MODEL_URI_CACHE or info,
            inference_time_ms=latency_ms,
        )

        result = response.model_dump()
        if drift_alert:
            result["drift_alert"] = drift_alert

        return result

    except Exception as err:
        logger.error("Erreur prédiction : %s", err)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Erreur d'inférence : {str(err)}",
        )


@app.post("/admin/reload")
def reload_model():
    """Force le rechargement du modèle (après un nouveau déploiement)."""
    invalidate_model_cache()
    model, info = get_production_model()
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Rechargement échoué : {info}",
        )
    return {"status": "reloaded", "model_uri": info}


# ---------------------------------------------------------------------------
# ENDPOINTS MONITORING
# ---------------------------------------------------------------------------


@app.get("/monitoring/status")
def monitoring_status():
    """
    Vérifie le drift entre les données d'entraînement et de production.

    Seuils :
        - PSI < 0.10  → OK
        - 0.10-0.20   → Warning
        - PSI >= 0.20 → Critical
    """
    try:
        from monitoring.watcher import DriftWatcher
        watcher = DriftWatcher()
        return watcher.check_drift()
    except Exception as e:
        logger.error("Erreur monitoring : %s", e)
        return {
            "status": "error",
            "psi_scores": {},
            "drifted_features": [],
            "n_reference": 0,
            "n_production": 0,
            "message": f"Erreur technique : {str(e)}",
        }


@app.get("/monitoring/alerts")
def get_alerts():
    """
    Retourne l'historique des alertes de drift.
    """
    alerts = _load_json_log(ALERT_LOG_FILE)
    return {
        "alerts": alerts,
        "total": len(alerts),
        "latest": alerts[-1] if alerts else None,
    }


@app.post("/monitoring/auto-retrain")
def auto_retrain():
    """
    Déclenche la vérification de drift et le réentraînement automatique.

    Flux :
        1. Vérifier le PSI actuel
        2. Si CRITICAL → lancer le pipeline d'entraînement
        3. Le Judge valide le nouveau modèle
        4. Si meilleur → promotion @prod
        5. Enregistrer l'historique
    """
    try:
        from monitoring.watcher import DriftWatcher

        # 1. Vérifier le drift
        watcher = DriftWatcher()
        drift_status = watcher.check_drift()

        if drift_status.get("status") != "critical":
            return {
                "retrained": False,
                "reason": drift_status.get("message", "Pas de drift critique"),
                "status": drift_status.get("status", "ok"),
                "psi_scores": drift_status.get("psi_scores", {}),
            }

        # 2. Drift critique → charger les infos du modèle actif
        meta_path = os.path.join(PRODUCTION_LOGS_DIR, "active_model_meta.json")
        if not os.path.exists(meta_path):
            return {
                "retrained": False,
                "reason": "Aucun modèle actif trouvé",
                "status": "error",
            }

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        dataset_path = meta.get("dataset_path")
        target = meta.get("target")

        if not dataset_path or not target:
            return {
                "retrained": False,
                "reason": "Dataset ou cible manquant dans les métadonnées",
                "status": "error",
            }

        # 3. Lancer le réentraînement via le Supervisor
        logger.info(
            "🔄 Réentraînement automatique : %s (target=%s)",
            dataset_path, target,
        )

        from agents.supervisor import MLOpsSupervisor
        supervisor = MLOpsSupervisor()
        result = supervisor.run(
            csv_path=dataset_path,
            target_column=target,
        )

        # 4. Enregistrer l'historique
        retrain_record = {
            "timestamp": datetime.now().isoformat(),
            "trigger": "drift_critical",
            "dataset": dataset_path,
            "target": target,
            "psi_before": drift_status.get("psi_scores", {}),
            "drifted_features": drift_status.get("drifted_features", []),
            "result": str(result)[:500],
            "status": "success",
        }

        history = _load_json_log(RETRAIN_LOG_FILE)
        history.append(retrain_record)
        _save_json_log(RETRAIN_LOG_FILE, history)

        # 5. Invalider le cache pour charger le nouveau modèle
        invalidate_model_cache()

        return {
            "retrained": True,
            "reason": "Réentraînement automatique terminé avec succès",
            "status": "success",
            "details": retrain_record,
        }

    except Exception as e:
        logger.error("❌ Échec réentraînement automatique : %s", e)

        error_record = {
            "timestamp": datetime.now().isoformat(),
            "trigger": "drift_critical",
            "status": "failed",
            "error": str(e),
        }
        history = _load_json_log(RETRAIN_LOG_FILE)
        history.append(error_record)
        _save_json_log(RETRAIN_LOG_FILE, history)

        return {
            "retrained": False,
            "reason": f"Échec du réentraînement : {str(e)}",
            "status": "error",
        }


@app.get("/monitoring/retrain-history")
def get_retrain_history():
    """
    Retourne l'historique complet des réentraînements automatiques.
    """
    history = _load_json_log(RETRAIN_LOG_FILE)
    return {
        "history": history,
        "total": len(history),
        "successful": sum(1 for h in history if h.get("status") == "success"),
        "failed": sum(1 for h in history if h.get("status") == "failed"),
    }


# ---------------------------------------------------------------------------
# LANCEMENT DIRECT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)