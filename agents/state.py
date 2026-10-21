"""
État partagé du graphe LangGraph.

Ce TypedDict transporte TOUTES les informations entre les nœuds
du pipeline MLOps. Chaque nœud lit ce dont il a besoin et écrit
ses résultats dedans.

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

from typing import Any, Dict, List, Literal, Optional, TypedDict


class AgentState(TypedDict, total=False):
    """
    État partagé du pipeline MLOps agentique.

    total=False signifie que tous les champs sont optionnels.
    """

    # --- ENTRÉES UTILISATEUR ---
    csv_path: str
    target_column: str

    # --- RÉSULTATS DE L'INGESTION ---
    ingestion_status: Literal["success", "failed", "pending"]
    cleaned_shape: Optional[tuple]  # (n_lignes, n_features)
    task_type: Optional[str]        # "classification" ou "regression"
    label_classes: Optional[List[str]]  # ex: ["<=50K", ">50K"]

    # --- RÉSULTATS DE L'AUTOML ---
    automl_status: Literal["success", "failed", "pending"]
    best_metrics: Optional[Dict[str, Any]]
    best_params: Optional[Dict[str, Any]]
    model_uri: Optional[str]

    # --- RÉSULTATS DU JUDGE ---
    judge_decision: Optional[Literal["APPROVED", "REJECTED"]]
    judge_reasoning: Optional[str]
    model_card_path: Optional[str]

    # --- RÉSULTATS DU DÉPLOIEMENT ---
    deployment_status: Optional[Literal["success", "failed"]]
    production_alias: Optional[str]

    # --- GESTION DES ERREURS (SELF-HEALING) ---
    error_log: Optional[str]
    error_source: Optional[str]
    retry_count: int
    healing_fix: Optional[Dict[str, Any]]

    # --- MÉTADONNÉES ---
    session_id: str