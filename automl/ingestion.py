"""
Module d'ingestion et de validation de données tabulaires.

Responsabilités :
    1. Charger un fichier CSV avec détection automatique du format.
    2. Valider la qualité des données (Validation Gate).
    3. Nettoyer les données (doublons, NaN, IDs, colonnes inutiles).
    4. Détecter automatiquement le type de tâche (classification / régression).
    5. Préparer les features (imputation, encodage).
    6. Splitter en train/test de manière reproductible.

Auteur : Nawal AIT-TAMI
Projet : Sujet 13 — Plateforme MLOps Agentique
"""

import os
import logging
from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


# =============================================================================
# CLASSE 1 : VALIDATION GATE
# =============================================================================

class DataValidator:
    """
    Vérifie la qualité d'un DataFrame AVANT le nettoyage.

    Sépare les problèmes en deux catégories :
        - errors   : bloquants, le pipeline doit s'arrêter.
        - warnings : non bloquants, le pipeline continue avec un log.

    Les seuils sont des constantes de classe pour être facilement configurables.
    """

    MIN_ROWS = 50
    MIN_COLUMNS = 2
    MIN_TARGET_NON_NULL = 10
    MAX_NAN_RATIO = 0.50
    MAX_UNIQUE_RATIO_FOR_ID = 0.50
    MIN_UNIQUE_FOR_ID = 50

    def __init__(self, df: pd.DataFrame, target_column: str):
        self.df = df
        self.target_column = target_column
        self.errors: List[str] = []
        self.warnings: List[str] = []

    def run_all_checks(self) -> Tuple[List[str], List[str]]:
        """Lance toutes les vérifications. Retourne (erreurs, warnings)."""
        self._check_row_count()
        self._check_column_count()
        self._check_target_exists()
        self._check_target_non_null()
        self._check_nan_rates()
        self._check_constant_columns()
        self._check_high_cardinality()
        return self.errors, self.warnings

    def _check_row_count(self):
        n = len(self.df)
        if n < self.MIN_ROWS:
            self.errors.append(
                f"Dataset trop petit : {n} lignes "
                f"(minimum {self.MIN_ROWS})."
            )
        elif n < 100:
            self.warnings.append(
                f"Dataset petit ({n} lignes). "
                f"Cross-validation potentiellement instable."
            )

    def _check_column_count(self):
        if len(self.df.columns) < self.MIN_COLUMNS:
            self.errors.append(
                f"Au moins {self.MIN_COLUMNS} colonnes requises "
                f"(1 feature + 1 target). Trouvé : {len(self.df.columns)}."
            )

    def _check_target_exists(self):
        if self.target_column not in self.df.columns:
            self.errors.append(
                f"Colonne cible '{self.target_column}' introuvable. "
                f"Disponibles : {list(self.df.columns)}"
            )

    def _check_target_non_null(self):
        if self.target_column in self.df.columns:
            non_null = self.df[self.target_column].notna().sum()
            if non_null < self.MIN_TARGET_NON_NULL:
                self.errors.append(
                    f"Target '{self.target_column}' : seulement "
                    f"{non_null} valeurs non nulles."
                )

    def _check_nan_rates(self):
        for col in self.df.columns:
            ratio = self.df[col].isnull().sum() / max(len(self.df), 1)
            if ratio > self.MAX_NAN_RATIO:
                self.warnings.append(
                    f"'{col}' : {ratio * 100:.1f}% de NaN "
                    f"(sera supprimée si > {self.MAX_NAN_RATIO * 100}%)."
                )

    def _check_constant_columns(self):
        for col in self.df.columns:
            if col == self.target_column:
                continue
            if self.df[col].nunique() <= 1:
                self.warnings.append(
                    f"'{col}' : variance nulle (constante). Sera supprimée."
                )

    def _check_high_cardinality(self):
        n = max(len(self.df), 1)
        for col in self.df.columns:
            if col == self.target_column:
                continue
            n_unique = self.df[col].nunique()
            if n_unique > self.MIN_UNIQUE_FOR_ID and (n_unique / n) > self.MAX_UNIQUE_RATIO_FOR_ID:
                self.warnings.append(
                    f"'{col}' : {n_unique} valeurs uniques "
                    f"({n_unique / n * 100:.1f}%). Probable identifiant."
                )


# =============================================================================
# CLASSE 2 : INGESTION PRINCIPALE
# =============================================================================

class GenericDataIngestion:
    """
    Pipeline d'ingestion complet pour données tabulaires.

    Flux interne :
        Charger → Valider → Nettoyer → Séparer target →
        Préparer features → Sauvegarder metadata → Splitter

    Retourne :
        X_train, X_test, y_train, y_test, task_type
    """

    KNOWN_ID_COLUMNS = frozenset({
        "customerid", "id", "user_id", "client_id",
        "rownumber", "surname", "name", "firstname", "lastname",
    })

    def __init__(
        self,
        filepath: str,
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42,
        sep: str = ",",
        encoding: str = "utf-8",
        skiprows: int = 0,
        decimal: str = ".",
        **kwargs,
    ):
        self.filepath = filepath
        self.target_column = target_column
        self.test_size = test_size
        self.random_state = random_state
        self.sep = sep
        self.encoding = encoding
        self.skiprows = skiprows
        self.decimal = decimal

        # Métadonnées sauvegardées pour l'inférence et l'API
        self.label_encoder: Optional[LabelEncoder] = None
        self.feature_names: List[str] = []
        self.task_type: str = ""

    # -----------------------------------------------------------------
    # MÉTHODE PUBLIQUE
    # -----------------------------------------------------------------

    def process(
        self,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
        """
        Exécute le pipeline complet d'ingestion.

        Returns:
            (X_train, X_test, y_train, y_test, task_type)
        """
        df = self._load()
        self._validate(df)
        df = self._clean(df)
        X, y, self.task_type = self._separate_target(df)
        X = self._preprocess(X)
        self.feature_names = list(X.columns)
        X_train, X_test, y_train, y_test = self._split(X, y)

        logger.info(
            "Ingestion OK : %d train, %d test, %d features, tâche=%s",
            len(X_train), len(X_test), X_train.shape[1], self.task_type,
        )
        return X_train, X_test, y_train, y_test, self.task_type

    # -----------------------------------------------------------------
    # ÉTAPE 1 : CHARGEMENT
    # -----------------------------------------------------------------

    def _load(self) -> pd.DataFrame:
        """Charge le CSV. Lève des erreurs explicites en cas de problème."""
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"Fichier introuvable : {self.filepath}")

        logger.info(
            "Chargement : %s  (sep='%s', enc='%s')",
            self.filepath, self.sep, self.encoding,
        )

        try:
            df = pd.read_csv(
                self.filepath,
                sep=self.sep,
                encoding=self.encoding,
                skiprows=self.skiprows,
                decimal=self.decimal,
            )
        except pd.errors.ParserError as exc:
            raise ValueError(
                f"Erreur de parsing CSV (séparateur '{self.sep}' ?). "
                f"Détail : {exc}"
            ) from exc
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"Erreur d'encodage ('{self.encoding}'). "
                f"Essayez 'latin-1' ou 'cp1252'. Détail : {exc}"
            ) from exc

        if df.empty:
            raise ValueError(
                f"Le fichier '{self.filepath}' est vide ou mal lu."
            )

        logger.info("Fichier chargé : %d lignes, %d colonnes", *df.shape)
        return df

    # -----------------------------------------------------------------
    # ÉTAPE 2 : VALIDATION
    # -----------------------------------------------------------------

    def _validate(self, df: pd.DataFrame) -> None:
        """Lance la Validation Gate. Stoppe le pipeline si erreurs."""
        validator = DataValidator(df, self.target_column)
        errors, warnings = validator.run_all_checks()

        for w in warnings:
            logger.warning("⚠️  %s", w)

        if errors:
            msg = "Validation Gate — Erreurs bloquantes :\n" + "\n".join(
                f"  ❌ {e}" for e in errors
            )
            raise ValueError(msg)

        logger.info("✅ Validation Gate : OK")

    # -----------------------------------------------------------------
    # ÉTAPE 3 : NETTOYAGE
    # -----------------------------------------------------------------

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Supprime doublons, NaN excessifs, IDs, colonnes inutiles."""
        n_before = len(df)

        # 3a. Déduplication
        df = df.drop_duplicates()
        if len(df) < n_before:
            logger.info(
                "Déduplication : %d → %d lignes", n_before, len(df)
            )

        # 3b. Chaînes vides → NaN
        df = df.replace(r"^\s*$", np.nan, regex=True)

        # 3c. Colonnes inutiles (IDs, constante, haute cardinalité)
        useless = self._find_useless_columns(df)
        if useless:
            logger.info("Colonnes supprimées : %s", useless)
            df = df.drop(columns=useless)

        # 3d. Colonnes avec trop de NaN (> 50 %)
        nan_limit = int(len(df) * DataValidator.MAX_NAN_RATIO)
        nan_cols = [
            c for c in df.columns
            if c != self.target_column and df[c].isnull().sum() > nan_limit
        ]
        if nan_cols:
            logger.info("Colonnes NaN excessif supprimées : %s", nan_cols)
            df = df.drop(columns=nan_cols)

        return df

    def _find_useless_columns(self, df: pd.DataFrame) -> List[str]:
        """Identifie les colonnes à jeter."""
        to_drop: List[str] = []
        n = max(len(df), 1)

        for col in df.columns:
            if col == self.target_column:
                continue

            low = col.lower().strip()

            # Règle 1 : nom d'ID connu
            if low in self.KNOWN_ID_COLUMNS:
                to_drop.append(col)
                continue

            # Règle 2 : variance nulle
            if df[col].nunique() <= 1:
                to_drop.append(col)
                continue

            # Règle 3 : haute cardinalité textuelle
            if df[col].dtype in ("object", "category"):
                n_uniq = df[col].nunique()
                if (
                    n_uniq > DataValidator.MIN_UNIQUE_FOR_ID
                    and (n_uniq / n) > DataValidator.MAX_UNIQUE_RATIO_FOR_ID
                ):
                    to_drop.append(col)

        return to_drop

    # -----------------------------------------------------------------
    # ÉTAPE 4 : SÉPARATION TARGET
    # -----------------------------------------------------------------

    def _separate_target(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, str]:
        """Isole la target, détecte le type de tâche, encode si besoin."""
        if self.target_column not in df.columns:
            raise KeyError(
                f"Target '{self.target_column}' absente après nettoyage."
            )

        y = df[self.target_column].copy()
        X = df.drop(columns=[self.target_column])

        # Supprimer les lignes où la target est NaN
        mask = y.notna()
        dropped = (~mask).sum()
        if dropped > 0:
            logger.warning("%d lignes supprimées (target NaN)", dropped)
            X = X[mask]
            y = y[mask]

        # Détection du type de tâche
        task_type = self._detect_task_type(y)

        # Encodage de la target si classification textuelle
        if task_type == "classification" and (
            y.dtype == "object"
            or y.dtype.name == "category"
            or isinstance(y.iloc[0], str)
        ):
            self.label_encoder = LabelEncoder()
            y = pd.Series(
                self.label_encoder.fit_transform(y.astype(str)),
                index=y.index,
            )
            logger.info(
                "Target encodée : %s → %s",
                list(self.label_encoder.classes_),
                list(range(len(self.label_encoder.classes_))),
            )

        return X, y, task_type

    @staticmethod
    def _detect_task_type(y: pd.Series) -> str:
        """
        Classification si :
            - target non numérique
            - target numérique avec ≤ 15 valeurs uniques
        Régression sinon.
        """
        if not pd.api.types.is_numeric_dtype(y):
            return "classification"
        if y.dtype == float or y.nunique() > 15:
            return "regression"
        return "classification"

    # -----------------------------------------------------------------
    # ÉTAPE 5 : PREPROCESSING DES FEATURES
    # -----------------------------------------------------------------

    def _preprocess(self, X: pd.DataFrame) -> pd.DataFrame:
        """Imputation + One-Hot Encoding."""
        num_cols = X.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # Tenter de convertir les catégorielles numériques masquées
        for col in list(cat_cols):
            try:
                X[col] = pd.to_numeric(X[col])
                num_cols.append(col)
                cat_cols.remove(col)
            except (ValueError, TypeError):
                pass

        # Imputation numériques → médiane (robuste aux outliers)
        for col in num_cols:
            if X[col].isnull().any():
                med = X[col].median()
                X[col] = X[col].fillna(med)
                logger.debug("Imputation '%s' : médiane=%.4f", col, med)

        # Imputation catégorielles → "Inconnu"
        for col in cat_cols:
            if X[col].isnull().any():
                X[col] = X[col].fillna("Inconnu")

        # One-Hot Encoding
        if cat_cols:
            X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
            bool_cols = X.select_dtypes(include=["bool"]).columns
            if len(bool_cols) > 0:
                X[bool_cols] = X[bool_cols].astype(int)

        return X

    # -----------------------------------------------------------------
    # ÉTAPE 6 : SPLIT TRAIN / TEST
    # -----------------------------------------------------------------

    def _split(
        self, X: pd.DataFrame, y: pd.Series
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split 80/20 reproductible avec stratification si possible."""
        stratify = None
        if self.task_type == "classification":
            min_count = y.value_counts().min()
            if min_count >= 2:
                stratify = y
            else:
                logger.warning(
                    "Stratification désactivée (classe minoritaire : %d)",
                    min_count,
                )

        return train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify,
        )


# =============================================================================
# TEST RAPIDE (exécuté uniquement si ce fichier est lancé directement)
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    test_file = "data/telco_churn.csv"
    test_target = "Churn"

    if os.path.exists(test_file):
        ingestion = GenericDataIngestion(
            filepath=test_file,
            target_column=test_target,
        )
        X_train, X_test, y_train, y_test, task = ingestion.process()

        print("\n" + "=" * 50)
        print(f"✅ Tâche        : {task}")
        print(f"✅ Train         : {X_train.shape}")
        print(f"✅ Test          : {X_test.shape}")
        print(f"✅ Features      : {len(ingestion.feature_names)}")
        print(f"✅ Label Encoder : {ingestion.label_encoder}")
        print("=" * 50)
    else:
        print(f"⚠️  Fichier '{test_file}' introuvable. Placez un CSV dans data/")