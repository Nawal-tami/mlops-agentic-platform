"""
Agent d'auto-correction de pipelines MLOps.

Implémente le pattern Try-Heal-Retry :
    1. TRY   : Le pipeline tente l'ingestion et échoue.
    2. HEAL  : Le LLM analyse l'erreur + les données brutes.
    3. RETRY : Le pipeline relance avec les paramètres corrigés.

Limites :
    - Max 3 tentatives (pour éviter les boucles infinies).
    - Ne corrige que les erreurs de FORMAT (sep, encoding, skiprows).
    - Ne corrige PAS les erreurs SÉMANTIQUES (colonne absente, données fausses).

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import logging
import os
from typing import List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()
logger = logging.getLogger(__name__)

# Liste de fallback : si le 1er modèle est indisponible, on essaie le 2e
GROQ_MODELS_TRY_ORDER: List[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
]


# SCHÉMA PYDANTIC (contrat strict entre le LLM et le pipeline)


class CsvFix(BaseModel):
    """
    Schéma de sortie du LLM pour la correction d'un CSV.

    Pourquoi Pydantic ?
    - Le LLM peut halluciner n'importe quoi. Pydantic force la sortie
      à respecter un format précis. Si le LLM renvoie un JSON invalide,
      Pydantic lève une erreur AVANT que le correctif n'atteigne le pipeline.

    Pourquoi ces 4 champs ?
    - Ce sont les 4 paramètres de pd.read_csv() qui causent 95% des erreurs.
    """

    sep: str = Field(
        default=",",
        description="Séparateur de colonnes (ex: ',', ';', '|', '\\t')",
    )
    encoding: str = Field(
        default="utf-8",
        description="Encodage du fichier (ex: 'utf-8', 'latin-1', 'cp1252')",
    )
    skiprows: int = Field(
        default=0,
        description="Nombre de lignes à ignorer en début de fichier",
    )
    decimal: str = Field(
        default=".",
        description="Séparateur décimal ('.' ou ',')",
    )
    reasoning: str = Field(
        description="Explication du diagnostic et de la solution proposée",
    )

# AGENT SELF-HEALING


class SelfHealingAgent:
    """
    Agent LLM spécialisé dans le diagnostic d'erreurs d'ingestion CSV.

    Fonctionnement :
        1. Capture le traceback Python de l'erreur.
        2. Lit les 5 premières lignes brutes du fichier (en binaire).
        3. Envoie le tout au LLM avec un prompt structuré.
        4. Le LLM renvoie un CsvFix (JSON validé par Pydantic).
        5. Le pipeline relance l'ingestion avec les nouveaux paramètres.
    """

    def __init__(self, temperature: float = 0.0):
        """
        Args:
            temperature: 0.0 = déterministe (toujours la même réponse).
                         > 0.0 = plus créatif (utile si le 1er essai échoue).
                         On utilise 0.0 car on veut la réponse la plus
                         probable, pas la plus originale.
        """
        self.api_key = os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY manquant dans les variables d'environnement."
            )
        self.temperature = temperature

    def _extract_file_head(self, filepath: str, n_lines: int = 5) -> str:
        """
        Lit les N premières lignes brutes du fichier.

        Pourquoi en binaire (rb) et pas en texte (r) ?
        → Parce que l'erreur peut venir de l'encodage lui-même.
          Si on ouvre en mode texte avec le mauvais encodage,
          Python plante AVANT qu'on puisse lire le contenu.
          En mode binaire, on lit les octets bruts et on essaie
          plusieurs encodages manuellement.

        Pourquoi 5 lignes ?
        → Suffisant pour que le LLM devine le séparateur et l'encodage.
        → Pas trop long pour ne pas dépasser le contexte du LLM.
        """
        if not os.path.exists(filepath):
            return f"<<FICHIER_INTROUVABLE: {filepath}>>"

        try:
            with open(filepath, "rb") as f:
                raw_bytes = f.read(4096) 

            # Essai multi-encodage : on tente le plus probable d'abord
            for enc in ["utf-8", "latin-1", "cp1252", "iso-8859-1"]:
                try:
                    content = raw_bytes.decode(enc, errors="replace")
                    lines = content.splitlines()[:n_lines]
                    return "\n".join(lines)
                except Exception:
                    continue

            return "<<IMPOSSIBLE_DE_DECODER_LE_FICHIER>>"
        except Exception as e:
            return f"<<ERREUR_LECTURE_BRUTE: {str(e)}>>"

    def diagnose_and_fix(self, filepath: str, error_trace: str) -> CsvFix:
        
        head_sample = self._extract_file_head(filepath, n_lines=5)

        # Tronquer le traceback pour ne pas dépasser le contexte du LLM
        # Les 1200 derniers caractères contiennent le message d'erreur principal
        error_excerpt = error_trace[-1200:] if len(error_trace) > 1200 else error_trace

        system_prompt = (
            "Tu es un expert Python Pandas spécialisé en ingénierie de données.\n"
            "Ton rôle : analyser une erreur d'ingestion CSV et proposer les "
            "arguments corrects pour pd.read_csv().\n"
            "Réponds STRICTEMENT selon le schéma JSON demandé."
        )

        user_prompt = (
            f"Un pipeline d'ingestion a échoué.\n\n"
            f"Fichier : {filepath}\n\n"
            f"Erreur Python :\n{error_excerpt}\n\n"
            f"Aperçu brut du fichier (5 premières lignes) :\n{head_sample}\n\n"
            f"Analyse l'erreur et l'aperçu. Détermine le séparateur, "
            f"l'encodage et les options corrects pour pd.read_csv()."
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # Fallback sur plusieurs modèles si le premier est indisponible
        last_error = None
        for model_name in GROQ_MODELS_TRY_ORDER:
            try:
                llm = ChatGroq(
                    model=model_name,
                    temperature=self.temperature,
                    api_key=self.api_key,
                )
                
                # Si le LLM renvoie du JSON invalide, Pydantic lève une erreur
                structured_llm = llm.with_structured_output(CsvFix)
                fix = structured_llm.invoke(messages)

                logger.info(
                    "Self-Healing : diagnostic réussi avec %s", model_name
                )
                logger.info(
                    "Correctif : sep='%s', enc='%s', skip=%d, dec='%s'",
                    fix.sep, fix.encoding, fix.skiprows, fix.decimal,
                )
                logger.info("Raisonnement : %s", fix.reasoning)
                return fix

            except Exception as e:
                logger.warning(
                    "Modèle %s indisponible : %s", model_name, str(e)[:100]
                )
                last_error = e
                continue

        raise RuntimeError(
            f"Tous les modèles Groq ont échoué. Dernière erreur : {last_error}"
        )