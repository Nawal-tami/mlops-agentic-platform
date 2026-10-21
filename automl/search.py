"""
Moteur AutoML basé sur Optuna + MLflow.

Responsabilités :
    1. Rechercher le meilleur algorithme + hyperparamètres (Optuna TPE).
    2. Enregistrer chaque essai de manière reproductible (MLflow).
    3. Entraîner le modèle champion sur l'intégralité du train set.
    4. Évaluer sur le test set (holdout).
    5. Sauvegarder les métadonnées (sans promouvoir).
    6. La promotion @prod est désormais faite par deploy_node du supervisor,
       APRÈS le verdict du Judge (correction P0.1).

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import optuna
from optuna.pruners import HyperbandPruner
from optuna.samplers import TPESampler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from xgboost import XGBClassifier, XGBRegressor

from automl.ingestion import GenericDataIngestion

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)


class AutoMLSearchEngine:
    """Moteur AutoML hybride (Optuna + MLflow)."""

    REGISTRY_MODEL_NAME = "mlops_champion_model"

    def __init__(
        self,
        data_path: str,
        target_col: str,
        experiment_name: str = "AutoML_Experiment",
        n_splits: int = 3,
        ingestion_params: Optional[Dict[str, Any]] = None,
    ):
        self.data_path = data_path
        self.target_col = target_col
        self.experiment_name = experiment_name
        self.n_splits = n_splits
        self.ingestion_params = ingestion_params or {}

        # Métadonnées sauvegardées pendant run() pour _save_model_meta()
        self._last_task_type: str = "unknown"
        self._last_label_classes: Optional[List[str]] = None
        self._last_feature_names: List[str] = []

        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment(self.experiment_name)

    # -----------------------------------------------------------------
    # MÉTHODE PUBLIQUE
    # -----------------------------------------------------------------

    def run(
        self,
        n_trials: int = 15,
        preprocessed_data: Optional[
            Tuple[Any, Any, Any, Any, str]
        ] = None,
        label_classes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
       
        # ----------------------------------------------------------
        # ÉTAPE 1 : Ingestion (ou réutilisation de données pré-ingérées)
        # ----------------------------------------------------------
        if preprocessed_data is not None:
            X_train, X_test, y_train, y_test, task_type = preprocessed_data
            self._last_label_classes = label_classes
            logger.info(
                "Données pré-ingérées reçues : %d train, %d test, tâche=%s",
                len(X_train), len(X_test), task_type,
            )
        else:
            ingestion = GenericDataIngestion(
                filepath=self.data_path,
                target_column=self.target_col,
                **self.ingestion_params,
            )
            X_train, X_test, y_train, y_test, task_type = ingestion.process()

            self._last_label_classes = (
                ingestion.label_encoder.classes_.tolist()
                if ingestion.label_encoder is not None
                else None
            )

        self._last_task_type = task_type
        self._last_feature_names = list(X_train.columns)

        if len(X_train) < 30:
            self.n_splits = 2
            logger.warning(
                "Dataset petit (%d lignes). CV réduite à 2 folds.",
                len(X_train),
            )

        logger.info(
            "Lancement AutoML : %d trials, tâche=%s, %d features",
            n_trials,
            task_type.upper(),
            X_train.shape[1],
        )

        # ----------------------------------------------------------
        # ÉTAPE 2 : Recherche Optuna + MLflow
        # ----------------------------------------------------------
        with mlflow.start_run(run_name="Parent_AutoML_Session") as parent_run:
            study = self._create_study()
            study.optimize(
                lambda trial: self._objective(
                    trial, X_train, y_train, task_type
                ),
                n_trials=n_trials,
            )

            best_params = study.best_params
            best_cv_score = study.best_value

            logger.info(
                "AutoML terminé : meilleur score CV = %.4f (%s)",
                best_cv_score,
                best_params.get("classifier"),
            )

            # ----------------------------------------------------------
            # ÉTAPE 3 : Réentraînement du champion sur tout le train
            # ----------------------------------------------------------
            final_model = self._build_model(best_params, task_type)
            final_model.fit(X_train, y_train)

            # ----------------------------------------------------------
            # ÉTAPE 4 : Évaluation holdout
            # ----------------------------------------------------------
            test_metrics = self._evaluate_holdout(
                final_model, X_test, y_test, task_type
            )

            # ----------------------------------------------------------
            # ÉTAPE 5 : Enregistrement MLflow
            # ----------------------------------------------------------
            self._log_to_mlflow(
                best_params,
                best_cv_score,
                test_metrics,
                task_type,
                final_model,
                self._last_feature_names,
            )

            # ----------------------------------------------------------
            # ÉTAPE 6 : Sauvegarde des méta-données (SANS promotion @prod)
            
            # ----------------------------------------------------------
            self._save_model_meta()

            # ----------------------------------------------------------
            # Résultat retourné 
            # ----------------------------------------------------------
            primary_metric = (
                test_metrics.get("f1", test_metrics.get("r2", 0.0))
            )

            return {
                "classifier": str(best_params["classifier"]),
                "task_type": task_type,
                "params": best_params,
                "best_cv_score": float(best_cv_score),
                "holdout_test_score": float(primary_metric),
                "holdout_metrics": test_metrics,
                # Clés legacy (rétrocompatibilité supervisor)
                "holdout_test_accuracy": test_metrics.get(
                    "accuracy", test_metrics.get("r2", 0.0)
                ),
                "holdout_test_f1_score": float(primary_metric),
                "parent_run_id": str(parent_run.info.run_id),
            }

    # -----------------------------------------------------------------
    # OPTUNA STUDY
    # -----------------------------------------------------------------

    def _create_study(self) -> optuna.Study:
        return optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=42),
            pruner=HyperbandPruner(),
        )

    # -----------------------------------------------------------------
    # OBJECTIVE
    # -----------------------------------------------------------------

    def _objective(
        self,
        trial: optuna.Trial,
        X_train: Any,
        y_train: Any,
        task_type: str,
    ) -> float:
        with mlflow.start_run(nested=True, run_name=f"Trial_{trial.number}"):
            classifier_name = trial.suggest_categorical(
                "classifier", ["XGBoost", "RandomForest", "LightGBM"]
            )

            params = self._suggest_params(trial, classifier_name, task_type)

            cv_scores = self._cross_validate(
                trial, params, classifier_name, X_train, y_train, task_type
            )

            mean_score = float(np.mean(cv_scores))

            mlflow.log_params(trial.params)
            metric_name = (
                "mean_cv_f1" if task_type == "classification" else "mean_cv_r2"
            )
            mlflow.log_metric(metric_name, mean_score)

            return mean_score

    # -----------------------------------------------------------------
    # HYPERPARAMÈTRES
    # -----------------------------------------------------------------

    def _suggest_params(
        self,
        trial: optuna.Trial,
        classifier_name: str,
        task_type: str,
    ) -> Dict[str, Any]:
        """Suggère les hyperparamètres selon l'algorithme choisi."""
        params: Dict[str, Any] = {"classifier": classifier_name}

        if classifier_name == "XGBoost":
            params.update(
                {
                    "xgb_max_depth": trial.suggest_int("xgb_max_depth", 2, 8),
                    "xgb_lr": trial.suggest_float(
                        "xgb_lr", 0.01, 0.3, log=True
                    ),
                    "xgb_n_estimators": trial.suggest_int(
                        "xgb_n_estimators", 30, 150
                    ),
                    "random_state": 42,
                }
            )
            if task_type == "classification":
                params["eval_metric"] = "logloss"

        elif classifier_name == "RandomForest":
            params.update(
                {
                    "rf_n_estimators": trial.suggest_int(
                        "rf_n_estimators", 30, 150
                    ),
                    "rf_max_depth": trial.suggest_int("rf_max_depth", 2, 10),
                    "random_state": 42,
                    "n_jobs": -1,
                }
            )

        else:  # LightGBM
            params.update(
                {
                    "lgb_num_leaves": trial.suggest_int(
                        "lgb_num_leaves", 15, 60
                    ),
                    "lgb_lr": trial.suggest_float(
                        "lgb_lr", 0.01, 0.3, log=True
                    ),
                    "random_state": 42,
                    "verbose": -1,
                }
            )

        return params

    # -----------------------------------------------------------------
    # CROSS-VALIDATION
    # -----------------------------------------------------------------

    def _cross_validate(
        self,
        trial: optuna.Trial,
        params: Dict[str, Any],
        classifier_name: str,
        X_train: Any,
        y_train: Any,
        task_type: str,
    ) -> list:
        if task_type == "classification":
            kf = StratifiedKFold(
                n_splits=self.n_splits, shuffle=True, random_state=42
            )
        else:
            kf = KFold(
                n_splits=self.n_splits, shuffle=True, random_state=42
            )

        cv_scores = []

        for fold, (train_idx, val_idx) in enumerate(
            kf.split(X_train, y_train)
        ):
            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]
            y_fold_train = y_train.iloc[train_idx]
            y_fold_val = y_train.iloc[val_idx]

            model = self._build_model(params, task_type)
            model.fit(X_fold_train, y_fold_train)
            preds = model.predict(X_fold_val)

            score = self._compute_score(y_fold_val, preds, task_type)
            cv_scores.append(score)

            trial.report(score, step=fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return cv_scores

    # -----------------------------------------------------------------
    # CONSTRUCTION DU MODÈLE
    # -----------------------------------------------------------------

    @staticmethod
    def _build_model(params: Dict[str, Any], task_type: str) -> Any:
        """
        Construit le modèle en mappant les noms Optuna
        vers les vrais noms d'hyperparamètres de chaque librairie.
        """
        classifier_name = params["classifier"]

        if classifier_name == "XGBoost":
            p = {
                "max_depth": params.get("xgb_max_depth", 4),
                "learning_rate": params.get("xgb_lr", 0.05),
                "n_estimators": params.get("xgb_n_estimators", 100),
                "random_state": 42,
            }
            if task_type == "classification":
                p["eval_metric"] = "logloss"
                return XGBClassifier(**p)
            return XGBRegressor(**p)

        elif classifier_name == "RandomForest":
            p = {
                "n_estimators": params.get("rf_n_estimators", 100),
                "max_depth": params.get("rf_max_depth", 5),
                "random_state": 42,
                "n_jobs": -1,
            }
            if task_type == "classification":
                return RandomForestClassifier(**p)
            return RandomForestRegressor(**p)

        else:  # LightGBM
            p = {
                "num_leaves": params.get("lgb_num_leaves", 31),
                "learning_rate": params.get("lgb_lr", 0.05),
                "random_state": 42,
                "verbose": -1,
            }
            if task_type == "classification":
                return lgb.LGBMClassifier(**p)
            return lgb.LGBMRegressor(**p)

    # -----------------------------------------------------------------
    # SCORING
    # -----------------------------------------------------------------

    @staticmethod
    def _compute_score(y_true: Any, y_pred: Any, task_type: str) -> float:
        if task_type == "classification":
            return float(f1_score(y_true, y_pred, average="weighted"))
        return float(r2_score(y_true, y_pred))

    # -----------------------------------------------------------------
    # ÉVALUATION HOLDOUT
    # -----------------------------------------------------------------

    def _evaluate_holdout(
        self,
        model: Any,
        X_test: Any,
        y_test: Any,
        task_type: str,
    ) -> Dict[str, float]:
        preds = model.predict(X_test)
        metrics: Dict[str, float] = {}

        if task_type == "classification":
            metrics["accuracy"] = float(accuracy_score(y_test, preds))
            metrics["f1"] = float(
                f1_score(y_test, preds, average="weighted")
            )
            logger.info(
                "Holdout : Accuracy=%.4f, F1=%.4f",
                metrics["accuracy"],
                metrics["f1"],
            )
        else:
            metrics["r2"] = float(r2_score(y_test, preds))
            metrics["rmse"] = float(
                np.sqrt(mean_squared_error(y_test, preds))
            )
            metrics["mae"] = float(mean_absolute_error(y_test, preds))
            logger.info(
                "Holdout : R²=%.4f, RMSE=%.4f, MAE=%.4f",
                metrics["r2"],
                metrics["rmse"],
                metrics["mae"],
            )

        return metrics

    # -----------------------------------------------------------------
    # ENREGISTREMENT MLFLOW
    # -----------------------------------------------------------------

    def _log_to_mlflow(
        self,
        best_params: Dict[str, Any],
        best_cv_score: float,
        test_metrics: Dict[str, float],
        task_type: str,
        model: Any,
        feature_names: list,
    ) -> None:
        mlflow.log_params(best_params)
        mlflow.log_param("task_type", task_type)
        mlflow.log_metric("best_cv_score", best_cv_score)

        for key, value in test_metrics.items():
            mlflow.log_metric(f"holdout_{key}", value)

        # feature_names.json (anti training-serving skew)
        feature_file = "feature_names.json"
        with open(feature_file, "w", encoding="utf-8") as f:
            json.dump(feature_names, f)
        mlflow.log_artifact(feature_file, artifact_path="model_champion")
        if os.path.exists(feature_file):
            os.remove(feature_file)

        classifier_name = best_params["classifier"]
        if classifier_name == "XGBoost":
            mlflow.xgboost.log_model(
                model,
                artifact_path="model_champion",
                registered_model_name=self.REGISTRY_MODEL_NAME,
            )
        elif classifier_name == "LightGBM":
            mlflow.lightgbm.log_model(
                model,
                artifact_path="model_champion",
                registered_model_name=self.REGISTRY_MODEL_NAME,
            )
        else:
            mlflow.sklearn.log_model(
                model,
                artifact_path="model_champion",
                registered_model_name=self.REGISTRY_MODEL_NAME,
                 serialization_format="cloudpickle",
            )

        logger.info(
            "Modèle '%s' enregistré dans MLflow Registry", classifier_name
        )

    # -----------------------------------------------------------------
    # SAUVEGARDE DES MÉTA-DONNÉES (SANS PROMOTION @prod)
    # -----------------------------------------------------------------

    def _save_model_meta(self) -> None:
        """
        Sauvegarde active_model_meta.json SANS promouvoir le modèle.

        P0.1 FIX : avant cette correction, cette méthode (ex-_promote_to_prod)
        promouvait aussi le modèle en @prod, ce qui court-circuitait le Judge.
        Maintenant, la promotion effective est faite par deploy_node du
        supervisor, APRÈS le verdict du Judge.
        """
        os.makedirs("monitoring", exist_ok=True)
        meta = {
            "dataset_path": self.data_path,
            "target": self.target_col,
            "version": "pending_judge",
            "task_type": self._last_task_type,
            "label_classes": self._last_label_classes,
        }
        meta_path = os.path.join("monitoring", "active_model_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        logger.info("Meta sauvegardées (en attente Judge) : %s", meta)


# =============================================================================
# TEST RAPIDE
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s | %(message)s"
    )

    dataset = "data/telco_churn.csv"
    target = "Churn"

    if os.path.exists(dataset):
        engine = AutoMLSearchEngine(dataset, target)
        results = engine.run(n_trials=10)

        print("\n" + "=" * 50)
        print(f"Algorithme : {results['classifier']}")
        print(f"Tâche      : {results['task_type']}")
        print(f"CV Score   : {results['best_cv_score']:.4f}")
        print(f"Test Score : {results['holdout_test_score']:.4f}")
        print(f"Métriques  : {results['holdout_metrics']}")
        print(f"Params     : {results['params']}")
        print("=" * 50)
    else:
        print(f"Fichier '{dataset}' introuvable.")