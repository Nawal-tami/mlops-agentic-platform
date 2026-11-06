"""
Agent Superviseur — Orchestrateur du pipeline MLOps.

Graphe LangGraph :

    START → [ingest] → [automl] → [judge] → [deploy] → END
               ↑            |          |
               |         failed    REJECTED
               |            |          |
            [healing]       END        END
            (max 3x)

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import json
import logging
import os
import traceback
import uuid
from typing import Any, Literal, Optional, Tuple

import mlflow
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agents.healing import SelfHealingAgent
from agents.judge import ModelJudge
from agents.state import AgentState
from automl.ingestion import GenericDataIngestion
from automl.search import AutoMLSearchEngine

logger = logging.getLogger(__name__)


class MLOpsSupervisor:
    """Orchestrateur principal du pipeline MLOps agentique."""

    def __init__(self):
        self.judge = ModelJudge()
        self.healer = SelfHealingAgent()
        # P0.2 : cache interne pour les DataFrames (non sérialisables)
        self._preprocessed_cache: Optional[Tuple[Any, Any, Any, Any, str]] = None
        self.graph = self._build_graph()

    # -----------------------------------------------------------------
    # NŒUD 1 : INGESTION (P0.2 FIX)
    # -----------------------------------------------------------------

    def ingest_node(self, state: AgentState) -> AgentState:

        logger.info("🟦 [Ingestion] %s", state["csv_path"])

        try:
            fix = state.get("healing_fix") or {}
            ingestion = GenericDataIngestion(
                filepath=state["csv_path"],
                target_column=state["target_column"],
                sep=fix.get("sep", ","),
                encoding=fix.get("encoding", "utf-8"),
                skiprows=fix.get("skiprows", 0),
                decimal=fix.get("decimal", "."),
            )
            X_train, X_test, y_train, y_test, task_type = ingestion.process()

            # P0.2 : stocker les DataFrames dans le cache interne
            self._preprocessed_cache = (X_train, X_test, y_train, y_test, task_type)

            # Extraire les classes du LabelEncoder
            label_classes = (
                ingestion.label_encoder.classes_.tolist()
                if ingestion.label_encoder is not None
                else None
            )

            return {
                **state,
                "ingestion_status": "success",
                "cleaned_shape": (X_train.shape[0], X_train.shape[1]),
                "task_type": task_type,
                "label_classes": label_classes,
                "error_log": None,
                "error_source": None,
            }

        except Exception as e:
            tb = traceback.format_exc()
            logger.error("❌ [Ingestion] %s", str(e)[:150])
            return {
                **state,
                "ingestion_status": "failed",
                "error_log": tb,
                "error_source": "ingest_node",
            }

    # -----------------------------------------------------------------
    # NŒUD 2 : SELF-HEALING
    # -----------------------------------------------------------------

    def healing_node(self, state: AgentState) -> AgentState:
        """Diagnostique et corrige les erreurs d'ingestion via LLM. Max 3 tentatives."""
        retry = state.get("retry_count", 0) + 1
        logger.info("🟧 [Self-Healing] Tentative %d/3", retry)

        if retry > 3:
            logger.error("💀 Max tentatives atteint. Pipeline arrêté.")
            return {
                **state,
                "retry_count": retry,
                "ingestion_status": "failed",
            }

        try:
            fix = self.healer.diagnose_and_fix(
                filepath=state["csv_path"],
                error_trace=state.get("error_log", ""),
            )
            return {
                **state,
                "healing_fix": fix.model_dump(),
                "retry_count": retry,
            }

        except Exception as e:
            logger.error("⚠️ Self-Healing échoué : %s", str(e)[:100])
            return {
                **state,
                "retry_count": retry,
                "ingestion_status": "failed",
            }

    # -----------------------------------------------------------------
    # NŒUD 3 : AUTOML
    # -----------------------------------------------------------------

    def automl_node(self, state: AgentState) -> AgentState:
        """
        Lance la recherche AutoML (Optuna + MLflow).
        P0.2 FIX : réutilise les DataFrames depuis self._preprocessed_cache.
        """
        logger.info("🟩 [AutoML] Lancement Optuna + MLflow")

        try:
            session_name = "AutoML_" + state["session_id"][:8]
            fix = state.get("healing_fix") or {}

            engine = AutoMLSearchEngine(
                data_path=state["csv_path"],
                target_col=state["target_column"],
                experiment_name=session_name,
                ingestion_params=fix,
            )

            # P0.2 : passer les données depuis le cache interne
            results = engine.run(
                n_trials=10,
                preprocessed_data=self._preprocessed_cache,
                label_classes=state.get("label_classes"),
            )

            return {
                **state,
                "automl_status": "success",
                "best_metrics": {
                    "best_cv_score": results["best_cv_score"],
                    "holdout_test_accuracy": results["holdout_test_accuracy"],
                    "holdout_test_f1_score": results["holdout_test_f1_score"],
                    "task_type": results["task_type"],
                },
                "best_params": results["params"],
                "model_uri": "runs:/" + results["parent_run_id"] + "/model_champion",
            }

        except Exception as e:
            logger.error("❌ [AutoML] %s", str(e)[:150])
            return {
                **state,
                "automl_status": "failed",
                "error_log": traceback.format_exc(),
                "error_source": "automl_node",
            }

    # -----------------------------------------------------------------
    # NŒUD 4 : JUDGE
    # -----------------------------------------------------------------

    def judge_node(self, state: AgentState) -> AgentState:
        """Évalue le modèle champion via LLM-as-a-Judge."""
        logger.info("🟪 [Judge] Évaluation du modèle champion")

        try:
            metrics_bundle = {
                **(state.get("best_metrics") or {}),
                "params": state.get("best_params") or {},
                "classifier": (state.get("best_params") or {}).get(
                    "classifier", "Inconnu"
                ),
            }

            decision = self.judge.evaluate(metrics_bundle)
            card_path = self.judge.generate_model_card(
                metrics=metrics_bundle,
                decision=decision,
            )

            logger.info("⚖️ Décision : %s", decision.decision)
            return {
                **state,
                "judge_decision": decision.decision,
                "judge_reasoning": decision.reasoning,
                "model_card_path": card_path,
            }

        except Exception as e:
            logger.error("❌ [Judge] %s", str(e)[:150])
            return {
                **state,
                "judge_decision": "REJECTED",
                "judge_reasoning": "Erreur technique : " + str(e),
                "error_log": traceback.format_exc(),
                "error_source": "judge_node",
            }

    # -----------------------------------------------------------------
    # NŒUD 5 : DÉPLOIEMENT (CHAMPION / CHALLENGER)
    # -----------------------------------------------------------------

    def deploy_node(self, state: AgentState) -> AgentState:
        """
        Promeut le modèle en production APRÈS approbation du Judge.

        Champion/Challenger : le nouveau modèle (challenger) ne passe
        @prod que s'il bat le modèle actuel (champion) sur la métrique
        principale (F1 pour classification, R² pour régression).
        """
        logger.info("🟨 [Deploy] Champion/Challenger")

        try:
            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            client = mlflow.tracking.MlflowClient()

            versions = client.search_model_versions(
                f"name='{AutoMLSearchEngine.REGISTRY_MODEL_NAME}'"
            )

            if not versions:
                logger.warning("⚠️ Aucune version dans le Registry")
                return {
                    **state,
                    "deployment_status": "failed",
                    "error_log": "Aucune version trouvée dans le Registry",
                }

            # Le challenger est la dernière version entraînée
            versions_sorted = sorted(
                versions, key=lambda v: int(v.version), reverse=True
            )
            challenger = versions_sorted[0]

            # --- Récupérer la métrique du challenger ---
            challenger_run = client.get_run(challenger.run_id)
            task_type = challenger_run.data.params.get(
                "task_type", "classification"
            )

            if task_type == "regression":
                metric_key = "holdout_r2"
            else:
                metric_key = "holdout_f1"

            challenger_score = challenger_run.data.metrics.get(metric_key, 0.0)
            logger.info(
                "🥊 Challenger (v%s) : %s = %.4f",
                challenger.version, metric_key, challenger_score,
            )

            # --- Récupérer la métrique du champion actuel ---
            champion_version_label = "aucun"
            champion_score = 0.0

            try:
                champion = client.get_model_version_by_alias(
                    AutoMLSearchEngine.REGISTRY_MODEL_NAME, "prod"
                )
                champion_run = client.get_run(champion.run_id)
                champion_score = champion_run.data.metrics.get(metric_key, 0.0)
                champion_version_label = f"v{champion.version}"
                logger.info(
                    "🏆 Champion  (%s) : %s = %.4f",
                    champion_version_label, metric_key, champion_score,
                )
            except Exception:
                logger.info(
                    "🏆 Aucun champion actuel → promotion directe"
                )

            # --- Comparaison ---
            if challenger_score > champion_score:
                client.set_registered_model_alias(
                    AutoMLSearchEngine.REGISTRY_MODEL_NAME,
                    "prod",
                    challenger.version,
                )
                logger.info(
                    "✅ NOUVEAU CHAMPION ! v%s (%.4f) bat %s (%.4f)",
                    challenger.version, challenger_score,
                    champion_version_label, champion_score,
                )
                decision_msg = (
                    f"Challenger v{challenger.version} promu "
                    f"({metric_key}={challenger_score:.4f} > "
                    f"{champion_score:.4f})"
                )
            else:
                logger.info(
                    "❌ Challenger v%s (%.4f) ne bat pas %s (%.4f). "
                    "Champion conservé.",
                    challenger.version, challenger_score,
                    champion_version_label, champion_score,
                )
                decision_msg = (
                    f"Challenger v{challenger.version} rejeté "
                    f"({metric_key}={challenger_score:.4f} <= "
                    f"{champion_score:.4f}). Champion conservé."
                )

            # Mettre à jour active_model_meta.json avec la version @prod
            meta_path = os.path.join("monitoring", "active_model_meta.json")
            if os.path.exists(meta_path):
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                try:
                    prod_version = client.get_model_version_by_alias(
                        AutoMLSearchEngine.REGISTRY_MODEL_NAME, "prod"
                    )
                    meta["version"] = str(prod_version.version)
                except Exception:
                    pass
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)

            return {
                **state,
                "deployment_status": "success",
                "production_alias": f"@prod ({decision_msg})",
            }

        except Exception as e:
            logger.error("❌ [Deploy] %s", str(e)[:150])
            return {
                **state,
                "deployment_status": "failed",
                "error_log": traceback.format_exc(),
                "error_source": "deploy_node",
            }

    # -----------------------------------------------------------------
    # ROUTAGE
    # -----------------------------------------------------------------

    def route_after_ingest(
        self, state: AgentState
    ) -> Literal["automl_node", "healing_node", "END"]:
        if state.get("ingestion_status") == "success":
            return "automl_node"
        if state.get("retry_count", 0) >= 3:
            return "END"
        return "healing_node"

    def route_after_automl(
        self, state: AgentState
    ) -> Literal["judge_node", "END"]:
        if state.get("automl_status") == "success":
            return "judge_node"
        return "END"

    def route_after_judge(
        self, state: AgentState
    ) -> Literal["deploy_node", "END"]:
        if state.get("judge_decision") == "APPROVED":
            return "deploy_node"
        return "END"

    # -----------------------------------------------------------------
    # CONSTRUCTION DU GRAPHE
    # -----------------------------------------------------------------

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("ingest_node", self.ingest_node)
        workflow.add_node("healing_node", self.healing_node)
        workflow.add_node("automl_node", self.automl_node)
        workflow.add_node("judge_node", self.judge_node)
        workflow.add_node("deploy_node", self.deploy_node)

        workflow.add_edge(START, "ingest_node")

        workflow.add_conditional_edges(
            "ingest_node",
            self.route_after_ingest,
            {
                "automl_node": "automl_node",
                "healing_node": "healing_node",
                "END": END,
            },
        )
        workflow.add_edge("healing_node", "ingest_node")

        workflow.add_conditional_edges(
            "automl_node",
            self.route_after_automl,
            {"judge_node": "judge_node", "END": END},
        )

        workflow.add_conditional_edges(
            "judge_node",
            self.route_after_judge,
            {"deploy_node": "deploy_node", "END": END},
        )

        workflow.add_edge("deploy_node", END)

        return workflow.compile(checkpointer=MemorySaver())

    # -----------------------------------------------------------------
    # MÉTHODE PUBLIQUE
    # -----------------------------------------------------------------

    def run(self, csv_path: str, target_column: str) -> AgentState:
        session_id = str(uuid.uuid4())

        # P0.2 : vider le cache avant chaque nouveau pipeline
        self._preprocessed_cache = None

        initial_state: AgentState = {
            "csv_path": csv_path,
            "target_column": target_column,
            "session_id": session_id,
            "retry_count": 0,
            "ingestion_status": "pending",
            "automl_status": "pending",
        }
        config = {"configurable": {"thread_id": session_id}}

        logger.info("=" * 60)
        logger.info("🚀 PIPELINE AGENTIQUE (Session: %s)", session_id[:8])
        logger.info("=" * 60)

        final_state = self.graph.invoke(initial_state, config=config)

        logger.info("=" * 60)
        logger.info("🏁 PIPELINE TERMINÉ")
        logger.info("  Ingestion   : %s", final_state.get("ingestion_status"))
        logger.info("  AutoML      : %s", final_state.get("automl_status"))
        logger.info("  Judge       : %s", final_state.get("judge_decision"))
        logger.info("  Déploiement : %s", final_state.get("deployment_status"))
        logger.info("  Model Card  : %s", final_state.get("model_card_path", "N/A"))
        logger.info("=" * 60)

        return final_state