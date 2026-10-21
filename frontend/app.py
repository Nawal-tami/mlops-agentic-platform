"""
Interface Streamlit — Plateforme MLOps Agentique (Sujet 13).

3 onglets :
    1. Exécution Pipeline + Test d'inférence libre (sans bornes)
    2. Gouvernance & Model Cards
    3. Observabilité & Data Drift (auto via active_model_meta.json)

Auteur : Nawal AIT-TAMI
"""

import sys
from pathlib import Path

# --- Ajout de la racine du projet au PATH Python ---
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import glob
import json
import logging
import os
import pandas as pd
import requests
import streamlit as st

from agents.supervisor import MLOpsSupervisor
from monitoring.drift import DataDriftMonitor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CONFIG PAGE
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Plateforme MLOps Agentique (Sujet 13)",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Plateforme MLOps Autonome & IA Agentique")
st.caption("Sujet 13 — 3D Smart Factory × ENSA Khouribga | Nawal AIT-TAMI")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def get_active_model_meta() -> dict:
    """
    Lit active_model_meta.json et retourne les métadonnées du modèle @prod.
    Retourne un dict vide si le fichier n'existe pas ou est illisible.
    """
    meta_path = Path("monitoring/active_model_meta.json")
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def get_active_reference_path() -> str:
    """
    Détecte AUTOMATIQUEMENT le dataset de référence du modèle @prod
    via monitoring/active_model_meta.json
    """
    meta = get_active_model_meta()
    path = meta.get("dataset_path")
    if path and os.path.exists(path):
        return path

    # fallback
    candidates = glob.glob("data/*.csv")
    if candidates:
        for p in candidates:
            low = p.lower()
            if "car" in low or "model" in low or "churn" in low:
                return p
        return candidates[0]
    return "data/telco_churn.csv"


def format_prediction(pred, meta: dict) -> tuple[str, str]:
    
    task_type = meta.get("task_type", "unknown")
    label_classes = meta.get("label_classes")

    # --- CAS 1 : Régression ---
    if task_type == "regression":
        try:
            return f"📊 Valeur prédite : **{float(pred):.4f}**", "info"
        except (ValueError, TypeError):
            return f"📊 Valeur prédite : **{pred}**", "info"

    # --- CAS 2 : Classification AVEC labels connus ---
    if task_type == "classification" and label_classes:
        try:
            idx = int(float(pred))
            if 0 <= idx < len(label_classes):
                real_label = label_classes[idx]
                # Choix de la couleur : rouge pour la classe "positive"
                # (par convention, la dernière classe est souvent la cible d'intérêt)
                alert_type = "warning" if idx == len(label_classes) - 1 else "success"
                return (
                    f"🎯 Classe prédite : **{real_label}** "
                    f"_(index numérique : {idx})_",
                    alert_type,
                )
        except (ValueError, TypeError):
            pass

    # --- CAS 3 : Fallback générique ---
    return f"🎯 Prédiction : **{pred}**", "info"


# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "🚀 1. Pipeline & Inférence",
    "📜 2. Gouvernance & Model Cards",
    "📊 3. Observabilité & Data Drift",
])

# ===================================================================
# ONGLET 1 : PIPELINE + INFÉRENCE LIBRE
# ===================================================================
with tab1:
    st.header("Lancement du Pipeline Autonome")
    col1, col2 = st.columns([1, 1])

    with col1:
        uploaded_file = st.file_uploader(
            "Importer un jeu de données (CSV)", type=["csv"]
        )

        if uploaded_file is not None:
            os.makedirs("data", exist_ok=True)
            data_path = os.path.join("data", uploaded_file.name)
            with open(data_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"Fichier sauvegardé : `{data_path}`")

            try:
                df_preview = pd.read_csv(data_path)
            except Exception:
                df_preview = pd.read_csv(data_path, sep=";")

            target_col = st.selectbox(
                "Colonne cible (Target)",
                df_preview.columns.tolist(),
                index=len(df_preview.columns) - 1,
            )

            if st.button("🔥 Lancer le Pipeline Agentique", type="primary"):
                progress = st.progress(0, text="Initialisation...")
                status_box = st.empty()

                try:
                    status_box.info("Orchestration LangGraph en cours...")
                    progress.progress(20, text="Ingestion + Validation...")

                    supervisor = MLOpsSupervisor()
                    progress.progress(40, text="AutoML (Optuna + MLflow)...")

                    final_state = supervisor.run(
                        csv_path=data_path,
                        target_column=target_col,
                    )
                    progress.progress(100, text="Terminé")

                    decision = final_state.get("judge_decision")
                    if decision == "APPROVED":
                        st.balloons()
                        st.success(
                            "Modèle VALIDÉ par l'Agent IA et promu en @prod"
                        )
                    elif decision == "REJECTED":
                        st.error("Modèle REJETÉ par l'Agent IA")
                    else:
                        st.warning(
                            "Pipeline terminé sans décision Judge "
                            f"(ingestion={final_state.get('ingestion_status')}, "
                            f"automl={final_state.get('automl_status')})"
                        )

                    metrics = final_state.get("best_metrics") or {}
                    params = final_state.get("best_params") or {}

                    if metrics:
                        m1, m2, m3 = st.columns(3)
                        m1.metric(
                            "Modèle Gagnant",
                            params.get("classifier", "N/A"),
                        )
                        m2.metric(
                            "Score Holdout",
                            f"{metrics.get('holdout_test_accuracy', 0):.4f}",
                        )
                        m3.metric(
                            "Score CV",
                            f"{metrics.get('best_cv_score', 0):.4f}",
                        )

                    reasoning = final_state.get("judge_reasoning")
                    if reasoning:
                        st.markdown("#### Décision du Judge (LLM)")
                        st.info(reasoning)

                    card = final_state.get("model_card_path")
                    if card:
                        st.caption(f"Model Card : `{card}`")

                except Exception as e:
                    progress.progress(100, text="Erreur")
                    st.error(f"Erreur pipeline : {e}")
                    logger.exception("Pipeline failed")

    with col2:
        if uploaded_file is not None:
            st.subheader("Aperçu des données")
            st.dataframe(df_preview.head(10), width=600)
            st.caption(
                f"{df_preview.shape[0]} lignes × {df_preview.shape[1]} colonnes"
            )

    # --- TEST D'INFÉRENCE LIBRE (SANS BORNES) ---
    if uploaded_file is not None:
        st.divider()
        st.header("🧪 Test d'Inférence Libre (Simuler des données extrêmes / Drift)")
        st.caption(f"Endpoint FastAPI : `{API_URL}/predict`")

        # Affiche les infos du modèle actif pour que l'utilisateur sache
        # quel type de prédiction il va recevoir
        active_meta = get_active_model_meta()
        if active_meta:
            info_cols = st.columns(3)
            info_cols[0].caption(
                f"🧠 **Tâche :** `{active_meta.get('task_type', 'unknown')}`"
            )
            info_cols[1].caption(
                f"🎯 **Target :** `{active_meta.get('target', 'N/A')}`"
            )
            labels = active_meta.get("label_classes")
            if labels:
                info_cols[2].caption(
                    f"🏷️ **Classes :** `{labels}`"
                )

        feature_cols = [
            c for c in df_preview.columns
            if c != target_col
            and c.lower() not in {
                "customerid", "id", "rownumber", "surname",
                "user_id", "client_id", "name",
            }
        ]

        st.subheader("Saisissez n'importe quelle valeur (même extrême) pour tester le Drift :")

        input_data = {}
        widgets = st.columns(3)
        for idx, col in enumerate(feature_cols):
            w = widgets[idx % 3]

            if pd.api.types.is_numeric_dtype(df_preview[col]):
                mean_v = float(df_preview[col].mean())
                input_data[col] = w.number_input(
                    col,
                    min_value=0.0,
                    max_value=1_000_000.0,
                    value=mean_v,
                    step=1.0,
                )
            else:
                vals = df_preview[col].dropna().unique().tolist()
                input_data[col] = w.selectbox(col, vals)

        if st.button("🔮 Calculer la Prédiction (FastAPI)", type="primary"):
            try:
                payload = {"inputs": [input_data]}
                res = requests.post(
                    f"{API_URL}/predict", json=payload, timeout=10
                )
                if res.status_code == 200:
                    data = res.json()
                    pred = data["predictions"][0]
                    latency = data["inference_time_ms"]

                    st.markdown("### 🎯 Résultat de la Prédiction :")
                    r1, r2 = st.columns(2)

                    # --- AFFICHAGE GÉNÉRIQUE ---
                    # Utilise les métadonnées du modèle actif pour afficher
                    # le vrai label (ex: "<=50K", "Yes", "123.45")
                    meta_now = get_active_model_meta()
                    text, alert_type = format_prediction(pred, meta_now)

                    if alert_type == "success":
                        r1.success(text)
                    elif alert_type == "warning":
                        r1.warning(text)
                    elif alert_type == "error":
                        r1.error(text)
                    else:
                        r1.info(text)

                    r2.metric("Latence d'Inférence API", f"{latency} ms")
                    st.caption(f"Modèle actif : `{data.get('model_uri', 'N/A')}`")
                else:
                    st.warning(f"Erreur API ({res.status_code}) : {res.text}")
            except requests.ConnectionError:
                st.error(
                    "❌ API FastAPI indisponible. "
                    "Lancez l'API dans un autre terminal : "
                    "`python -m uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload`"
                )
            except Exception as e:
                st.warning(f"Erreur : {e}")

# ===================================================================
# ONGLET 2 : MODEL CARDS
# ===================================================================
with tab2:
    st.header("Rapports d'Audit & Model Cards")
    card_files = sorted(
        glob.glob("model_cards/*.md"),
        key=os.path.getmtime,
        reverse=True,
    )

    if card_files:
        selected = st.selectbox("Sélectionner une Model Card", card_files)
        with open(selected, "r", encoding="utf-8") as f:
            st.markdown(f.read())
    else:
        st.info("Aucune Model Card générée. Lancez un pipeline.")

# ===================================================================
# ONGLET 3 : MONITORING DRIFT (AUTO)
# ===================================================================
with tab3:
    st.header("Surveillance du Data Drift (PSI)")

    # --- Status du Watcher si démarré ---
    try:
        resp = requests.get(f"{API_URL}/monitoring/status", timeout=2)
        if resp.status_code == 200:
            st_json = resp.json()
            if st_json.get("status") != "watcher_not_started":
                st.subheader("📡 État du Watcher Automatique (Continuous Training)")
                w1, w2, w3, w4 = st.columns(4)
                w1.metric("Dernier PSI", f"{st_json.get('last_psi', 0):.4f}")
                w2.metric("Dernière Action", str(st_json.get('last_action', 'N/A')))
                w3.metric("Réentraînements Auto", st_json.get('retrain_count', 0))
                w4.metric("Version Prod", str(st_json.get('current_prod_version', 'N/A')))

                if st_json.get("current_canary_version"):
                    st.warning(
                        f"🟡 Canary en test : v{st_json['current_canary_version']}"
                    )

                with st.expander("Historique du Watcher (10 derniers événements)"):
                    hist = st_json.get("history", [])[-10:]
                    if hist:
                        st.json(hist)
                    else:
                        st.caption("Aucun événement encore enregistré.")
                st.divider()
    except Exception:
        pass

    # --- Nettoyage des vieux logs ---
    col_info, col_clean = st.columns([3, 1])
    with col_clean:
        if st.button("🗑️ Vider les vieux logs prod"):
            prod_file = "monitoring/production_data.csv"
            if os.path.exists(prod_file):
                os.remove(prod_file)
                st.success("Logs de production réinitialisés !")
                st.rerun()
            else:
                st.info("Aucun log à supprimer.")

    # Référence AUTOMATIQUE (plus de choix manuel obligatoire)
    ref_path = get_active_reference_path()
    with col_info:
        st.info(f"📌 Dataset de référence du modèle actif : `{ref_path}`")

    # --- Analyse Drift ---
    monitor = DataDriftMonitor(reference_path=ref_path)
    analysis = monitor.analyze()

    c1, c2, c3 = st.columns(3)
    c1.metric("Seuil Critique PSI", f"{analysis.get('threshold', 0.20):.2f}")
    c2.metric("PSI Max Actuel", f"{analysis.get('max_psi', 0.0):.4f}")
    c3.metric("Échantillons Prod Loggués", analysis.get("sample_size_prod", 0))

    if analysis.get("drift_detected"):
        st.error(
            f"🚨 DÉRIVE CRITIQUE DÉTECTÉE — {analysis.get('message', '')}"
        )
        if st.button("🔄 Déclencher le Réentraînement Manuel", type="primary"):
            tmp = pd.read_csv(ref_path, nrows=1)
            guess_target = tmp.columns[-1]
            with st.spinner("Réentraînement en cours..."):
                sup = MLOpsSupervisor()
                result = sup.run(
                    csv_path=ref_path,
                    target_column=guess_target,
                )
            st.success(
                f"Réentraînement terminé — "
                f"Décision : {result.get('judge_decision', 'N/A')}"
            )
            try:
                requests.post(f"{API_URL}/admin/reload", timeout=5)
            except Exception:
                pass
    else:
        st.success(analysis.get("message", "Système stable"))

    st.subheader("Détail du Drift par Variable")
    details = analysis.get("drift_details", {})
    if details:
        df_drift = pd.DataFrame.from_dict(details, orient="index")
        df_drift = df_drift.sort_values("psi", ascending=False)
        st.dataframe(df_drift, width=800)
    else:
        st.info(
            analysis.get(
                "message",
                "En attente de données de production. "
                "Faites des prédictions via l'onglet 1 pour alimenter le monitoring."
            )
        )