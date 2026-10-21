"""
Agent LLM-as-a-Judge pour la validation des modèles ML.

Responsabilités :
    1. Analyser les métriques du modèle champion.
    2. Prendre une décision APPROVED / REJECTED.
    3. Justifier la décision en langage naturel.
    4. Générer une Model Card (rapport d'audit).


Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()
logger = logging.getLogger(__name__)

GROQ_MODELS_TRY_ORDER: List[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]


class JudgeDecision(BaseModel):
    """Sortie structurée du LLM-as-a-Judge."""

    decision: Literal["APPROVED", "REJECTED"] = Field(
        description="Décision finale de déploiement"
    )
    reasoning: str = Field(
        description="Justification détaillée (3-5 phrases)"
    )
    strengths: List[str] = Field(
        description="Points forts du modèle"
    )
    weaknesses: List[str] = Field(
        description="Points faibles ou risques identifiés"
    )
    deploy_recommended: bool = Field(
        description="Recommandation de déploiement en production"
    )


class ModelJudge:
    """Évalue un modèle ML et décide de son déploiement."""

    def __init__(self, temperature: float = 0.0):
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Clé API Groq introuvable dans .env")
        self.temperature = temperature

    def evaluate(self, metrics: Dict[str, Any]) -> JudgeDecision:
        
        task_type = metrics.get("task_type", "classification").lower()
        classifier = metrics.get("classifier", "Inconnu")
        cv_score = metrics.get("best_cv_score", "N/A")
        params_str = json.dumps(metrics.get("params", {}), indent=2)

        # P1.1 : adapter les métriques selon le type de tâche
        if task_type == "regression":
            test_score_label = "R² Test"
            test_score_value = str(metrics.get("holdout_test_accuracy", "N/A"))
            secondary_label = "R² CV"
            secondary_value = str(cv_score)
            criteria_block = (
                "- RÉGRESSION : R² >= 0.50\n"
                "- Surapprentissage : le score CV ne doit pas dépasser "
                "le score Test de plus de 0.15.\n"
                "  IMPORTANT : si le score Test est SUPÉRIEUR au score CV, "
                "c'est EXCELLENT (bonne généralisation), ne JAMAIS rejeter "
                "pour cette raison.\n"
            )
        else:
            test_score_label = "F1-Score Test"
            test_score_value = str(metrics.get("holdout_test_f1_score", "N/A"))
            secondary_label = "Accuracy Test"
            secondary_value = str(metrics.get("holdout_test_accuracy", "N/A"))
            criteria_block = (
                "- CLASSIFICATION : F1 >= 0.60 ET Accuracy >= 0.65\n"
                "- Surapprentissage : le score CV ne doit pas dépasser "
                "le score Test de plus de 0.10.\n"
                "  IMPORTANT : si le score Test est SUPÉRIEUR au score CV, "
                "c'est EXCELLENT (bonne généralisation), ne JAMAIS rejeter "
                "pour cette raison.\n"
            )

        system_prompt = (
            "Tu es un Ingénieur MLOps Senior.\n"
            "Évalue si ce modèle " + task_type.upper()
            + " est digne d'être déployé en production.\n\n"
            "Critères de validation :\n"
            + criteria_block
            + "- Complexité : pas de surapprentissage évident\n\n"
            "Si REJETÉ, explique pourquoi et propose des actions correctives.\n"
            "Réponds STRICTEMENT selon le schéma JSON demandé."
        )

        user_prompt = (
            "Évalue ce modèle pour la mise en production :\n\n"
            "• Tâche : " + task_type.upper() + "\n"
            "• Algorithme : " + str(classifier) + "\n"
            "• " + test_score_label + " : " + test_score_value + "\n"
            "• " + secondary_label + " : " + secondary_value + "\n"
            "• Score CV moyen : " + str(cv_score) + "\n"
            "• Hyperparamètres : " + params_str
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        last_error = None
        for model_name in GROQ_MODELS_TRY_ORDER:
            try:
                llm = ChatGroq(
                    model=model_name,
                    temperature=self.temperature,
                    api_key=self.api_key,
                )
                structured_llm = llm.with_structured_output(JudgeDecision)
                decision = structured_llm.invoke(messages)
                logger.info("Judge (%s) : %s", model_name, decision.decision)
                return decision
            except Exception as e:
                logger.warning("Modèle %s échoué : %s", model_name, str(e)[:100])
                last_error = e
                continue

        raise RuntimeError("Erreur API Groq Judge : " + str(last_error))

    def generate_model_card(
        self,
        metrics: Dict[str, Any],
        decision: JudgeDecision,
        output_dir: str = "model_cards",
    ) -> str:
        """
        Génère une Model Card en Markdown.

        P1.1 FIX : les métriques affichées sont adaptées au type de tâche.
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = Path(output_dir) / ("model_card_" + timestamp + ".md")

        classifier = str(metrics.get("classifier", "N/A"))
        task_type = str(metrics.get("task_type", "N/A")).upper()
        params_json = json.dumps(metrics.get("params", {}), indent=2)
        cv_score = str(metrics.get("best_cv_score", "N/A"))
        decision_str = str(decision.decision)
        reasoning = str(decision.reasoning)
        strengths_md = "\n".join("- " + str(s) for s in decision.strengths)
        weaknesses_md = "\n".join("- " + str(w) for w in decision.weaknesses)
        deploy_str = "OUI" if decision.deploy_recommended else "NON"
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # P1.1 : adapter les métriques selon le type de tâche
        if task_type == "REGRESSION":
            primary_metric_label = "R² Test"
            primary_metric_value = str(
                metrics.get("holdout_test_accuracy", "N/A")
            )
            secondary_metric_label = "R² CV"
            secondary_metric_value = cv_score
        else:
            primary_metric_label = "F1-Score Test"
            primary_metric_value = str(
                metrics.get("holdout_test_f1_score", "N/A")
            )
            secondary_metric_label = "Accuracy Test"
            secondary_metric_value = str(
                metrics.get("holdout_test_accuracy", "N/A")
            )

        lines = []
        lines.append("# Model Card — " + classifier + " (" + task_type + ")")
        lines.append("")
        lines.append("> **Décision :** `" + decision_str + "`")
        lines.append("> **Date :** " + date_str)
        lines.append("> **Généré par :** Agent LLM-as-a-Judge (Sujet 13)")
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("## 1. Informations Générales")
        lines.append("")
        lines.append("| Champ | Valeur |")
        lines.append("|-------|--------|")
        lines.append("| Algorithme | `" + classifier + "` |")
        lines.append("| Tâche | `" + task_type + "` |")
        lines.append("| Framework | Optuna (TPE + Hyperband) |")
        lines.append("| Tracking | MLflow Parent-Child Runs |")
        lines.append("")
        lines.append("## 2. Hyperparamètres Optimaux")
        lines.append("")
        lines.append("```json")
        lines.append(params_json)
        lines.append("```")
        lines.append("")
        lines.append("## 3. Métriques de Performance")
        lines.append("")
        lines.append("| Métrique | Valeur |")
        lines.append("|----------|--------|")
        lines.append(
            "| " + primary_metric_label + " | `" + primary_metric_value + "` |"
        )
        lines.append(
            "| " + secondary_metric_label
            + " | `" + secondary_metric_value + "` |"
        )
        lines.append("| Score CV Moyen | `" + cv_score + "` |")
        lines.append("")
        lines.append("## 4. Évaluation Cognitive (LLM-as-a-Judge)")
        lines.append("")
        lines.append("**Justification :**")
        lines.append(reasoning)
        lines.append("")
        lines.append("### Points forts")
        lines.append(strengths_md)
        lines.append("")
        lines.append("### Points de vigilance")
        lines.append(weaknesses_md)
        lines.append("")
        lines.append("## 5. Recommandation")
        lines.append("")
        lines.append("- **Déploiement en production :** " + deploy_str)
        lines.append("- **Alias MLflow :** `@prod` (si APPROVED)")
        lines.append("")
        lines.append("## 6. Traçabilité")
        lines.append("")
        lines.append("- **Pipeline :** Agent Supervisor LangGraph")
        lines.append("- **LLM :** Groq API")
        lines.append("- **Conformité :** EU AI Act (documentation auto-générée)")
        lines.append("")

        card_content = "\n".join(lines)
        filepath.write_text(card_content, encoding="utf-8")
        logger.info("Model Card générée : %s", filepath)
        return str(filepath)