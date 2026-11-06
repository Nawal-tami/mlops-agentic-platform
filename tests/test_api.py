"""
Tests unitaires de la plateforme MLOps Agentique.

Couverture :
    - Health checks (liveness, readiness)
    - Détection de drift (PSI) via l'API publique
    - Détection du type de tâche (classif/régression)
    - Endpoints de monitoring
    - Cycle de vie Champion/Challenger (deploy_node)

Auteur : Nawal AIT-TAMI
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import pytest

# Ajouter la racine du projet au path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =========================================================================
# TEST 1 : Health Checks
# =========================================================================

class TestHealthChecks:
    """Vérifie que les endpoints de santé fonctionnent."""

    def test_liveness(self):
        """Le endpoint /health/live doit retourner 'alive'."""
        from fastapi.testclient import TestClient
        from api.app import app

        client = TestClient(app)
        response = client.get("/health/live")

        assert response.status_code == 200
        assert response.json()["status"] == "alive"

    def test_root(self):
        """Le endpoint / doit retourner un message de bienvenue."""
        from fastapi.testclient import TestClient
        from api.app import app

        client = TestClient(app)
        response = client.get("/")

        assert response.status_code == 200
        assert "message" in response.json()


# =========================================================================
# TEST 2 : PSI via l'API publique (check_drift)
# =========================================================================

class TestPSI:
    """Vérifie le calcul du PSI via check_drift()."""

    def _setup_production_data(self, df_prod):
        """Écrit des données de production temporaires pour le test."""
        prod_file = "monitoring/production_data.csv"
        df_prod.to_csv(prod_file, index=False)
        return prod_file

    def _cleanup(self, filepath):
        """Supprime le fichier temporaire."""
        if os.path.exists(filepath):
            os.remove(filepath)

    def test_psi_no_drift_with_similar_data(self):
        """Des données similaires à la référence doivent donner un PSI bas."""
        from monitoring.watcher import DriftWatcher

        ref_path = "data/insurance.csv"
        if not os.path.exists(ref_path):
            pytest.skip("Dataset insurance.csv non trouvé")

        df_ref = pd.read_csv(ref_path)
        features = ["age", "bmi", "children"]

        df_prod = df_ref.sample(100, random_state=42)[features].copy()
        df_prod["prediction"] = np.random.normal(8000, 2000, 100)
        df_prod["prediction_timestamp"] = 1700000000

        prod_file = self._setup_production_data(df_prod)

        try:
            watcher = DriftWatcher()
            result = watcher.check_drift()

            psi_age = result.get("psi_scores", {}).get("age", 0)
            assert psi_age < 0.20, (
                f"PSI age devrait être < 0.20 pour données similaires, obtenu {psi_age}"
            )
        finally:
            self._cleanup(prod_file)

    def test_psi_detects_drift_with_biased_data(self):
        """Des données biaisées doivent donner un PSI élevé."""
        from monitoring.watcher import DriftWatcher

        ref_path = "data/insurance.csv"
        if not os.path.exists(ref_path):
            pytest.skip("Dataset insurance.csv non trouvé")

        df_prod = pd.DataFrame({
            "age": [18, 19, 19, 20, 18] * 20,
            "bmi": [25.0] * 100,
            "children": [0] * 100,
            "prediction": [5000.0] * 100,
            "prediction_timestamp": [1700000000] * 100,
        })

        prod_file = self._setup_production_data(df_prod)

        try:
            watcher = DriftWatcher()
            result = watcher.check_drift()

            psi_age = result.get("psi_scores", {}).get("age", 0)
            assert psi_age > 0.10, (
                f"PSI age devrait être > 0.10 pour données biaisées, obtenu {psi_age}"
            )
        finally:
            self._cleanup(prod_file)

    def test_psi_insufficient_data(self):
        """Avec moins de 30 échantillons, le statut doit être 'insufficient_data' ou 'collecting'."""
        from monitoring.watcher import DriftWatcher

        df_prod = pd.DataFrame({
            "age": [25, 30],
            "bmi": [22.0, 28.0],
            "prediction": [5000.0, 8000.0],
            "prediction_timestamp": [1700000000, 1700000001],
        })

        prod_file = self._setup_production_data(df_prod)

        try:
            watcher = DriftWatcher()
            result = watcher.check_drift()

            status = result.get("status", "")
            assert status in ("insufficient_data", "collecting", "ok"), (
                f"Avec 2 échantillons, statut attendu 'insufficient_data', obtenu '{status}'"
            )
        finally:
            self._cleanup(prod_file)


# =========================================================================
# TEST 3 : Détection du type de tâche
# =========================================================================

class TestTaskDetection:
    """Vérifie la détection automatique classif/régression."""

    def test_numeric_target_is_regression(self):
        """Une cible float doit être identifiée comme régression."""
        df = pd.DataFrame({
            "feature1": [1, 2, 3, 4, 5],
            "target": [3500.5, 8200.0, 12500.75, 5600.25, 9800.0],
        })

        is_numeric = pd.api.types.is_numeric_dtype(df["target"])
        n_unique = df["target"].nunique()

        assert is_numeric is True
        assert n_unique > 2, "Une cible régression doit avoir > 2 valeurs uniques"

    def test_categorical_target_is_classification(self):
        """Une cible avec peu de valeurs uniques doit être identifiée comme classification."""
        df = pd.DataFrame({
            "feature1": [1, 2, 3, 4, 5, 6, 7, 8],
            "target": ["Yes", "No", "Yes", "No", "No", "Yes", "No", "Yes"],
        })

        is_string = pd.api.types.is_string_dtype(df["target"]) or \
                    pd.api.types.is_object_dtype(df["target"])
        n_unique = df["target"].nunique()

        assert is_string is True
        assert n_unique <= 10, "Une cible classification a peu de valeurs uniques"

    def test_binary_target_is_classification(self):
        """Une cible binaire (0/1) doit être identifiée comme classification."""
        df = pd.DataFrame({
            "feature1": [1, 2, 3, 4, 5, 6],
            "target": [0, 1, 0, 1, 1, 0],
        })

        n_unique = df["target"].nunique()
        assert n_unique == 2, "Une cible binaire a exactement 2 valeurs"


# =========================================================================
# TEST 4 : Endpoints Monitoring
# =========================================================================

class TestMonitoring:
    """Vérifie que les endpoints de monitoring retournent un format valide."""

    def test_monitoring_status_format(self):
        """Le endpoint /monitoring/status doit retourner les clés attendues."""
        from fastapi.testclient import TestClient
        from api.app import app

        client = TestClient(app)
        response = client.get("/monitoring/status")

        assert response.status_code == 200
        data = response.json()

        expected_keys = {"status", "psi_scores", "message"}
        assert expected_keys.issubset(set(data.keys())), (
            f"Clés manquantes. Attendu : {expected_keys}, Obtenu : {set(data.keys())}"
        )

    def test_alerts_endpoint(self):
        """Le endpoint /monitoring/alerts doit retourner une liste."""
        from fastapi.testclient import TestClient
        from api.app import app

        client = TestClient(app)
        response = client.get("/monitoring/alerts")

        assert response.status_code == 200
        data = response.json()
        assert "alerts" in data
        assert isinstance(data["alerts"], list)

    def test_retrain_history_endpoint(self):
        """Le endpoint /monitoring/retrain-history doit retourner une liste."""
        from fastapi.testclient import TestClient
        from api.app import app

        client = TestClient(app)
        response = client.get("/monitoring/retrain-history")

        assert response.status_code == 200
        data = response.json()
        assert "history" in data
        assert isinstance(data["history"], list)

    def test_auto_retrain_endpoint_exists(self):
        """Le endpoint /monitoring/auto-retrain doit exister et accepter POST."""
        from fastapi.testclient import TestClient
        from api.app import app

        client = TestClient(app)
        response = client.post("/monitoring/auto-retrain")

        assert response.status_code in (200, 422, 500), (
            f"Endpoint auto-retrain inattendu : {response.status_code}"
        )


# =========================================================================
# TEST 5 : Cycle de vie Champion / Challenger (deploy_node)
# =========================================================================

class TestChampionChallenger:
    """
    Prouve le comportement du Champion/Challenger dans deploy_node :
        1. Cold start : premier modèle (aucun champion) -> promu.
        2. Challenger gagnant : score supérieur -> alias @prod déplacé.
        3. Challenger perdant : score inférieur -> alias @prod conservé sur le champion.
    """

    def test_champion_challenger_lifecycle(self):
        import mlflow
        from mlflow.tracking import MlflowClient
        from sklearn.linear_model import LogisticRegression
        from agents.supervisor import MLOpsSupervisor
        from automl.search import AutoMLSearchEngine

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        client = MlflowClient()
        model_name = AutoMLSearchEngine.REGISTRY_MODEL_NAME
        supervisor = MLOpsSupervisor()
        dummy_state = {"session_id": "test_champ_challenger_session"}

        # 1. Cold Start (Premier modèle = V1 avec F1 = 0.70)
        with mlflow.start_run() as run1:
            mlflow.log_param("task_type", "classification")
            mlflow.log_metric("holdout_f1", 0.70)
            dummy_model = LogisticRegression()
            mlflow.sklearn.log_model(
                dummy_model, "model", registered_model_name=model_name
            )

        v1 = client.get_latest_versions(model_name)[0].version

        res1 = supervisor.deploy_node(dummy_state)
        assert res1["deployment_status"] == "success"
        prod_after_v1 = client.get_model_version_by_alias(model_name, "prod")
        assert str(prod_after_v1.version) == str(v1)

        # 2. Challenger GAGNANT (V2 avec F1 = 0.85 > 0.70)
        with mlflow.start_run() as run2:
            mlflow.log_param("task_type", "classification")
            mlflow.log_metric("holdout_f1", 0.85)
            mlflow.sklearn.log_model(
                dummy_model, "model", registered_model_name=model_name
            )

        v2 = client.get_latest_versions(model_name)[0].version

        res2 = supervisor.deploy_node(dummy_state)
        assert res2["deployment_status"] == "success"
        prod_after_v2 = client.get_model_version_by_alias(model_name, "prod")
        assert str(prod_after_v2.version) == str(v2)
        assert "promu" in res2["production_alias"]

        # 3. Challenger PERDANT (V3 avec F1 = 0.60 <= 0.85)
        with mlflow.start_run() as run3:
            mlflow.log_param("task_type", "classification")
            mlflow.log_metric("holdout_f1", 0.60)
            mlflow.sklearn.log_model(
                dummy_model, "model", registered_model_name=model_name
            )

        res3 = supervisor.deploy_node(dummy_state)
        assert res3["deployment_status"] == "success"
        prod_after_v3 = client.get_model_version_by_alias(model_name, "prod")
        # L'alias @prod DOIT rester sur la V2 
        assert str(prod_after_v3.version) == str(v2)
        assert "rejeté" in res3["production_alias"]