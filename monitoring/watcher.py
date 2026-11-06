"""
Module de détection de Data Drift.

Méthode : PSI (Population Stability Index).
    Référence : Kodakandla (2024), seuil critique = 0.20.

    Le PSI compare la distribution de chaque feature entre
    les données d'entraînement (référence) et les données
    de production. Il est fiable à partir de 30 échantillons
    de production.

Seuils :
    - PSI < 0.10  → ✅ OK (pas de drift)
    - 0.10-0.20   → ⚠️ Warning (drift modéré)
    - PSI >= 0.20 → 🚨 Critical (réentraînement recommandé)

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PSI_THRESHOLD_WARNING = 0.10
PSI_THRESHOLD_CRITICAL = 0.20
MIN_PRODUCTION_SAMPLES = 30
N_BINS = 10


class DriftWatcher:
    """Détecte le drift entre les données d'entraînement et de production."""

    def __init__(
        self,
        reference_data_path: Optional[str] = None,
        production_data_path: str = "monitoring/production_data.csv",
        meta_path: str = "monitoring/active_model_meta.json",
    ):
        self.production_data_path = production_data_path
        self.meta_path = meta_path

        if reference_data_path is None:
            self.reference_data_path = self._get_reference_path()
        else:
            self.reference_data_path = reference_data_path

    def _get_reference_path(self) -> Optional[str]:
        """Lit le chemin du dataset d'entraînement depuis active_model_meta.json."""
        if not os.path.exists(self.meta_path):
            return None
        try:
            with open(self.meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            return meta.get("dataset_path")
        except Exception:
            return None

    def check_drift(self) -> Dict[str, Any]:
        """
        Vérifie le drift entre référence et production via le PSI.

        Le PSI n'est calculé que si on a au moins 30 prédictions
        de production (seuil de fiabilité statistique).
        """
        # 1. Vérifier les données de production
        if not os.path.exists(self.production_data_path):
            return self._empty_report(
                "Aucune donnée de production. Faites des prédictions d'abord."
            )

        try:
            df_prod = pd.read_csv(
                self.production_data_path,
                on_bad_lines="skip",
            )
        except Exception as e:
            return self._empty_report(f"Erreur lecture production : {e}")

        # 2. Charger les données de référence
        if (
            self.reference_data_path is None
            or not os.path.exists(self.reference_data_path)
        ):
            return self._empty_report("Dataset de référence introuvable.")

        try:
            df_ref = pd.read_csv(
                self.reference_data_path,
                on_bad_lines="skip",
            )
        except Exception as e:
            return self._empty_report(f"Erreur lecture référence : {e}")

        # 3. Vérifier le nombre minimum d'échantillons
        if len(df_prod) < MIN_PRODUCTION_SAMPLES:
            return {
                "status": "collecting",
                "psi_scores": {},
                "drifted_features": [],
                "warning_features": [],
                "n_reference": len(df_ref),
                "n_production": len(df_prod),
                "message": (
                    f"⏳ Collecte en cours : {len(df_prod)}/"
                    f"{MIN_PRODUCTION_SAMPLES} prédictions. "
                    f"Le PSI (Population Stability Index) nécessite "
                    f"au moins {MIN_PRODUCTION_SAMPLES} échantillons "
                    f"pour être statistiquement fiable."
                ),
                "details": [],
            }

        # 4. Colonnes numériques communes
        ref_num = set(df_ref.select_dtypes(include=["number"]).columns)
        prod_num = set(df_prod.select_dtypes(include=["number"]).columns)
        common = sorted(ref_num & prod_num)

        # Retirer target et colonnes techniques
        exclude = {"prediction", "prediction_timestamp"}
        if os.path.exists(self.meta_path):
            try:
                with open(self.meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                target = meta.get("target", "")
                if target:
                    exclude.add(target)
            except Exception:
                pass

        common = [c for c in common if c not in exclude]

        if not common:
            return self._empty_report(
                "Aucune colonne numérique commune pour le calcul du PSI."
            )

        # 5. Calculer le PSI par feature
        psi_scores: Dict[str, float] = {}
        details: List[Dict[str, Any]] = []

        for col in common:
            psi = self._compute_psi(df_ref[col], df_prod[col])
            psi_scores[col] = round(psi, 4)

            if psi >= PSI_THRESHOLD_CRITICAL:
                status = "CRITICAL"
            elif psi >= PSI_THRESHOLD_WARNING:
                status = "WARNING"
            else:
                status = "OK"

            details.append({
                "feature": col,
                "psi": round(psi, 4),
                "status": status,
            })

        # 6. Identifier les features en drift
        drifted = [
            d["feature"] for d in details if d["status"] == "CRITICAL"
        ]
        warning_features = [
            d["feature"] for d in details if d["status"] == "WARNING"
        ]

        # 7. Statut global
        if drifted:
            status = "critical"
            message = (
                f"🚨 DRIFT CRITIQUE détecté sur {len(drifted)} feature(s) : "
                + ", ".join(drifted)
                + ". Réentraînement recommandé."
            )
        elif warning_features:
            status = "warning"
            message = (
                f"⚠️ Drift modéré sur {len(warning_features)} feature(s) : "
                + ", ".join(warning_features)
                + ". Surveillance renforcée."
            )
        else:
            status = "ok"
            message = "✅ Aucune dérive significative détectée."

        return {
            "status": status,
            "psi_scores": psi_scores,
            "drifted_features": drifted,
            "warning_features": warning_features,
            "n_reference": len(df_ref),
            "n_production": len(df_prod),
            "message": message,
            "details": details,
        }

    @staticmethod
    def _compute_psi(reference: pd.Series, production: pd.Series) -> float:
        """
        Calcule le Population Stability Index (PSI) pour une feature.

        PSI = Σ (prop_prod - prop_ref) * ln(prop_prod / prop_ref)

        Un PSI proche de 0 signifie que les distributions sont identiques.
        """
        ref_clean = reference.dropna()
        prod_clean = production.dropna()

        if len(ref_clean) == 0 or len(prod_clean) == 0:
            return 0.0

        try:
            breakpoints = np.quantile(
                ref_clean, np.linspace(0, 1, N_BINS + 1)
            )
            breakpoints = np.unique(breakpoints)
            if len(breakpoints) < 3:
                return 0.0
        except Exception:
            return 0.0

        ref_counts = np.histogram(ref_clean, bins=breakpoints)[0]
        prod_counts = np.histogram(prod_clean, bins=breakpoints)[0]

        ref_props = ref_counts / max(len(ref_clean), 1)
        prod_props = prod_counts / max(len(prod_clean), 1)

        epsilon = 1e-6
        ref_props = np.maximum(ref_props, epsilon)
        prod_props = np.maximum(prod_props, epsilon)

        psi = np.sum(
            (prod_props - ref_props) * np.log(prod_props / ref_props)
        )

        return float(psi)

    @staticmethod
    def _empty_report(message: str) -> Dict[str, Any]:
        """Retourne un rapport vide (pas assez de données ou erreur)."""
        return {
            "status": "insufficient_data",
            "psi_scores": {},
            "drifted_features": [],
            "warning_features": [],
            "n_reference": 0,
            "n_production": 0,
            "message": message,
            "details": [],
        }


# =============================================================================
# TEST RAPIDE
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s | %(message)s"
    )

    watcher = DriftWatcher()
    report = watcher.check_drift()

    print("\n" + "=" * 50)
    print(f"Statut : {report['status'].upper()}")
    print(f"Message : {report['message']}")
    print(f"Référence : {report['n_reference']} lignes")
    print(f"Production : {report['n_production']} lignes")
    if report.get("details"):
        print("\nPSI par feature :")
        for d in sorted(
            report["details"], key=lambda x: -x["psi"]
        ):
            icon = (
                "🚨" if d["status"] == "CRITICAL"
                else "⚠️" if d["status"] == "WARNING"
                else "✅"
            )
            print(f"  {icon} {d['feature']:20s} : PSI={d['psi']:.4f}")
    print("=" * 50)