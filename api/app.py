"""
API d'inférence MLOps Agentique (Sujet 13).

Responsabilités :
    1. Charger dynamiquement le modèle @prod depuis MLflow.
    2. Valider les requêtes entrantes (Pydantic).
    3. Aligner les colonnes sur feature_names.json (anti training-serving skew).
    4. Servir les prédictions via POST /predict.
    5. Logger chaque requête pour le monitoring de drift.
    6. Exposer des health checks (/health/live, /health/ready).

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import json
import logging
import os
import time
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
        # Recharger uniquement si le cache est vide ou si l'URI a changé
        if _MODEL_CACHE is None or _MODEL_URI_CACHE != model_uri:
            logger.info("Chargement du modèle depuis MLflow : %s", model_uri)
            _MODEL_CACHE = mlflow.pyfunc.load_model(model_uri)
            _MODEL_URI_CACHE = model_uri

            # Charger feature_names.json (anti training-serving skew)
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
    """Force le rechargement du modèle au prochain appel (après un nouveau deploy)."""
    global _MODEL_CACHE, _MODEL_URI_CACHE, _FEATURE_NAMES_CACHE
    _MODEL_CACHE = None
    _MODEL_URI_CACHE = None
    _FEATURE_NAMES_CACHE = None
    logger.info("Cache modèle invalidé")


# ---------------------------------------------------------------------------
# ENDPOINTS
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
        8. Retourner les prédictions + latence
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

        latency_ms = round((time.time() - start) * 1000, 2)

        return PredictResponse(
            predictions=predictions,
            model_uri=_MODEL_URI_CACHE or info,
            inference_time_ms=latency_ms,
        )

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
# LANCEMENT DIRECT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run("api.app:app", host="0.0.0.0", port=8000, reload=True)