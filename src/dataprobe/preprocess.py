"""Lecture, validation et préparation des données."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .errors import DataProbeError

MAX_ROWS = int(os.getenv("DATAPROBE_MAX_ROWS", "20000"))
MIN_ROWS = 30
MAX_CLASSES = 50
MIN_CLASS_COUNT = 3


def load_csv(source) -> pd.DataFrame:
    """Lit un CSV depuis un chemin ou un objet fichier (séparateur et encodage détectés)."""
    try:
        if hasattr(source, "read"):
            raw = source.read()
        else:
            raw = Path(source).read_bytes()
    except OSError as exc:
        raise DataProbeError(f"Impossible d'ouvrir le fichier : {exc}") from exc
    if not raw or not raw.strip():
        raise DataProbeError("Le fichier est vide.")
    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            first_line = text.lstrip().splitlines()[0]
            if not any(sep in first_line for sep in (",", ";", "\t", "|")):
                df = pd.read_csv(io.StringIO(text))  # une seule colonne : pas de séparateur à deviner
            else:
                df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            break
        except Exception as exc:  # noqa: BLE001 - on tente l'encodage suivant
            last_exc = exc
    else:
        raise DataProbeError(f"Impossible de lire ce fichier comme un CSV : {last_exc}")
    if df.shape[1] < 2:
        raise DataProbeError(
            "Le fichier ne contient qu'une colonne : il faut au moins une colonne "
            "cible et une colonne de caractéristiques (vérifie le séparateur)."
        )
    df.columns = [str(c).strip() for c in df.columns]
    return df


def validate_dataset(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, list[str]]:
    """Vérifie que le jeu est exploitable. Renvoie (jeu valide, notes d'information)."""
    notes: list[str] = []
    if target not in df.columns:
        raise DataProbeError(f"La colonne cible « {target} » n'existe pas dans le fichier.")
    if df.columns.duplicated().any():
        dup = sorted(set(df.columns[df.columns.duplicated()]))
        raise DataProbeError(f"Noms de colonnes en double : {', '.join(map(str, dup))}.")
    if df.shape[1] < 2:
        raise DataProbeError("Il faut au moins une colonne de caractéristiques en plus de la cible.")
    missing_target = df[target].isna()
    if missing_target.any():
        notes.append(
            f"{int(missing_target.sum())} ligne(s) sans valeur cible ont été ignorées."
        )
        df = df.loc[~missing_target]
    if len(df) < MIN_ROWS:
        raise DataProbeError(
            f"Le jeu contient seulement {len(df)} lignes exploitables ; il en faut au moins {MIN_ROWS}."
        )
    if len(df) > MAX_ROWS:
        raise DataProbeError(
            f"Le jeu contient {len(df)} lignes ; la version 1 est limitée à {MAX_ROWS} lignes "
            "(variable DATAPROBE_MAX_ROWS). Échantillonne le fichier ou augmente la limite."
        )
    counts = df[target].astype(str).value_counts()
    if len(counts) < 2:
        raise DataProbeError("La colonne cible ne contient qu'une seule classe : rien à classifier.")
    if len(counts) > MAX_CLASSES:
        raise DataProbeError(
            f"La colonne cible a {len(counts)} valeurs distinctes : elle ressemble à une valeur "
            "continue (régression). DataProbe v1 ne traite que la classification."
        )
    rare = counts[counts < MIN_CLASS_COUNT]
    if len(rare):
        raise DataProbeError(
            "Ces classes ont moins de "
            f"{MIN_CLASS_COUNT} exemples, ce qui empêche toute validation croisée : "
            + ", ".join(f"« {k} » ({v})" for k, v in rare.items())
            + ". Supprime-les ou regroupe-les avant l'audit."
        )
    return df, notes


def split_xy(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Sépare caractéristiques et cible (cible convertie en texte)."""
    X = df.drop(columns=[target])
    y = df[target].astype(str)
    return clean_types(X), y


def clean_types(X: pd.DataFrame) -> pd.DataFrame:
    """Unifie les types : colonnes numériques ou texte (objet), NaN conservés."""
    X = X.copy()
    for col in X.columns:
        s = X[col]
        if pd.api.types.is_bool_dtype(s):
            X[col] = s.astype(object).map(lambda v: v if pd.isna(v) else str(v))
        elif pd.api.types.is_numeric_dtype(s):
            X[col] = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            X[col] = s.astype(object).map(lambda v: v if pd.isna(v) else str(v))
    return X


def numeric_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Imputation + mise à l'échelle des numériques, imputation + one-hot des catégories."""
    num = numeric_columns(X)
    cat = [c for c in X.columns if c not in num]
    transformers = []
    if num:
        transformers.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num,
            )
        )
    if cat:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "oh",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                max_categories=20,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat,
            )
        )
    return ColumnTransformer(transformers, remainder="drop")
