"""
Module de détection du Data Drift (Population Stability Index).

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import json
import logging
import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataDriftMonitor:
    """Détecteur de Data Drift basé sur le PSI."""

    def __init__(
        self,
        reference_path: Optional[str] = None,
        production_path: str = "monitoring/production_data.csv",
        psi_threshold: float = 0.20,
        warning_threshold: float = 0.10,
        num_buckets: int = 10,
    ):
        # Détection AUTOMATIQUE du fichier de référence depuis active_model_meta.json
        if reference_path is None:
            meta_file = "monitoring/active_model_meta.json"
            if os.path.exists(meta_file):
                try:
                    with open(meta_file, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                        reference_path = meta.get("dataset_path", "data/processed_car_models.csv")
                except Exception:
                    reference_path = "data/processed_car_models.csv"
            else:
                reference_path = "data/processed_car_models.csv"

        self.reference_path = reference_path
        self.production_path = production_path
        self.psi_threshold = psi_threshold
        self.warning_threshold = warning_threshold
        self.num_buckets = num_buckets

    @staticmethod
    def calculate_psi(
        reference: np.ndarray,
        current: np.ndarray,
        num_buckets: int = 10,
    ) -> float:
        """Calcule le Population Stability Index entre deux distributions."""
        try:
            reference = reference[~np.isnan(reference.astype(float))]
            current = current[~np.isnan(current.astype(float))]

            if len(reference) == 0 or len(current) == 0:
                return 0.0

            percentiles = np.linspace(0, 100, num_buckets + 1)
            buckets = np.unique(np.percentile(reference, percentiles))

            if len(buckets) < 2:
                return 0.0

            buckets[0] -= 1e-6
            buckets[-1] += 1e-6

            ref_counts, _ = np.histogram(reference, bins=buckets)
            cur_counts, _ = np.histogram(current, bins=buckets)

            ref_pct = ref_counts / max(len(reference), 1)
            cur_pct = cur_counts / max(len(current), 1)

            ref_pct = np.where(ref_pct == 0, 1e-4, ref_pct)
            cur_pct = np.where(cur_pct == 0, 1e-4, cur_pct)

            psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
            return max(psi, 0.0)
        except Exception:
            return 0.0

    def analyze(self) -> Dict[str, Any]:
        """Compare production vs référence sur toutes les colonnes numériques."""
        if not os.path.exists(self.reference_path):
            return {
                "drift_detected": False,
                "max_psi": 0.0,
                "threshold": self.psi_threshold,
                "drift_details": {},
                "sample_size_prod": 0,
                "reference_file": self.reference_path,
                "error": f"Référence introuvable : {self.reference_path}",
            }

        if not os.path.exists(self.production_path):
            return {
                "drift_detected": False,
                "max_psi": 0.0,
                "threshold": self.psi_threshold,
                "drift_details": {},
                "sample_size_prod": 0,
                "reference_file": self.reference_path,
                "message": "Aucune donnée de production accumulée.",
            }

        try:
            ref_df = pd.read_csv(self.reference_path)
            prod_df = pd.read_csv(self.production_path)
        except Exception as e:
            return {
                "drift_detected": False,
                "max_psi": 0.0,
                "threshold": self.psi_threshold,
                "drift_details": {},
                "sample_size_prod": 0,
                "reference_file": self.reference_path,
                "error": f"Erreur lecture CSV : {e}",
            }

        drop_cols = {
            "customerid", "id", "rownumber", "surname",
            "prediction_timestamp", "prediction", "churn",
            "user_id", "client_id", "prix", "target",
        }
        for df in (ref_df, prod_df):
            cols = [c for c in df.columns if c.lower() in drop_cols]
            df.drop(columns=cols, inplace=True, errors="ignore")

        # FILTRAGE INTELLIGENT : garder uniquement les requêtes de prod qui correspondent aux colonnes du modèle actif
        common_cols = [c for c in ref_df.columns if c in prod_df.columns]
        
        # Filtrer prod_df pour garder uniquement les lignes qui ont ces colonnes renseignées
        if common_cols:
            valid_prod_df = prod_df.dropna(subset=common_cols, how="all")
        else:
            valid_prod_df = pd.DataFrame()

        sample_size = len(valid_prod_df)

        if sample_size == 0:
            return {
                "drift_detected": False,
                "max_psi": 0.0,
                "threshold": self.psi_threshold,
                "drift_details": {},
                "sample_size_prod": 0,
                "reference_file": self.reference_path,
                "message": f"Aucune requête récente en production ne correspond au modèle actif ({os.path.basename(self.reference_path)}).",
            }

        drift_details: Dict[str, Dict[str, Any]] = {}
        max_psi = 0.0

        for col in common_cols:
            ref_series = pd.to_numeric(ref_df[col], errors="coerce").dropna()
            prod_series = pd.to_numeric(valid_prod_df[col], errors="coerce").dropna()

            if len(ref_series) > 0 and len(prod_series) > 0:
                psi = self.calculate_psi(
                    ref_series.values,
                    prod_series.values,
                    num_buckets=self.num_buckets,
                )

                if psi >= self.psi_threshold:
                    status = "CRITICAL"
                elif psi >= self.warning_threshold:
                    status = "WARNING"
                else:
                    status = "STABLE"

                drift_details[col] = {
                    "psi": round(psi, 4),
                    "status": status,
                }
                if psi > max_psi:
                    max_psi = psi

        drift_detected = max_psi >= self.psi_threshold

        result = {
            "drift_detected": drift_detected,
            "max_psi": round(max_psi, 4),
            "threshold": self.psi_threshold,
            "drift_details": drift_details,
            "sample_size_prod": sample_size,
            "reference_file": self.reference_path,
        }

        if drift_detected:
            critical_cols = [
                c for c, d in drift_details.items()
                if d["status"] == "CRITICAL"
            ]
            result["message"] = f"Dérive critique sur : {', '.join(critical_cols)}"
        else:
            result["message"] = "Système stable — aucune dérive critique."

        return result