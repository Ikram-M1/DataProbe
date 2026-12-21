"""Profil rapide d'un jeu de données de classification."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .preprocess import numeric_columns


@dataclass
class Profile:
    n_rows: int
    n_features: int
    n_numeric: int
    n_categorical: int
    missing_cells: int
    missing_pct: float
    columns: pd.DataFrame  # colonne, type, manquants, % manquants, valeurs distinctes
    class_counts: pd.Series


def profile_dataset(df: pd.DataFrame, target: str) -> Profile:
    X = df.drop(columns=[target])
    num = numeric_columns(X)
    rows = []
    for col in df.columns:
        s = df[col]
        kind = "cible" if col == target else ("numérique" if col in num else "catégorielle")
        rows.append(
            {
                "colonne": col,
                "type": kind,
                "manquants": int(s.isna().sum()),
                "% manquants": round(100 * s.isna().mean(), 1),
                "valeurs distinctes": int(s.nunique(dropna=True)),
            }
        )
    missing = int(X.isna().sum().sum())
    total = X.shape[0] * max(X.shape[1], 1)
    return Profile(
        n_rows=len(df),
        n_features=X.shape[1],
        n_numeric=len(num),
        n_categorical=X.shape[1] - len(num),
        missing_cells=missing,
        missing_pct=round(100 * missing / total, 2),
        columns=pd.DataFrame(rows),
        class_counts=df[target].astype(str).value_counts(),
    )
