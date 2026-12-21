"""Injection d'erreurs connues dans un jeu propre, pour mesurer les détecteurs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocess import numeric_columns


def inject_problems(
    df: pd.DataFrame,
    target: str,
    *,
    label_noise: float = 0.10,
    outlier_rate: float = 0.02,
    duplicate_rate: float = 0.03,
    add_leak: bool = False,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Renvoie (jeu abîmé, vérité). La vérité liste les index de lignes et la colonne en fuite.

    - ``label_noise`` : part des lignes dont l'étiquette est remplacée par une autre classe ;
    - ``outlier_rate`` : part des lignes dont une valeur numérique est décalée de 12 à 18
      écarts-types ;
    - ``duplicate_rate`` : part de lignes copiées (moitié copies exactes, moitié copies
      bruitées à 1 % d'écart-type), ajoutées en fin de jeu ;
    - ``add_leak`` : ajoute une colonne ``fuite_cible`` qui encode la cible.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    out.index = pd.RangeIndex(len(out))
    n = len(out)
    classes = out[target].unique()
    num = [c for c in numeric_columns(out.drop(columns=[target]))]
    truth = {
        "label_rows": [],
        "outlier_rows": [],
        "duplicate_rows": [],
        "leak_column": None,
    }
    available = list(out.index)
    rng.shuffle(available)

    n_label = int(round(label_noise * n))
    label_rows = available[:n_label]
    available = available[n_label:]
    for i in label_rows:
        others = [c for c in classes if c != out.at[i, target]]
        out.at[i, target] = others[rng.integers(len(others))]
    truth["label_rows"] = sorted(label_rows)

    n_out = int(round(outlier_rate * n)) if num else 0
    out_rows = available[:n_out]
    available = available[n_out:]
    std = out[num].std(ddof=0).replace(0, 1.0) if num else None
    for i in out_rows:
        col = num[rng.integers(len(num))]
        sign = rng.choice([-1, 1])
        out[col] = out[col].astype(float)
        out.at[i, col] = out[col].median() + sign * rng.uniform(12, 18) * std[col]
    truth["outlier_rows"] = sorted(out_rows)

    if add_leak:
        codes = pd.Categorical(out[target].astype(str)).codes
        out["fuite_cible"] = codes + rng.normal(0, 0.01, n)
        truth["leak_column"] = "fuite_cible"

    n_dup = int(round(duplicate_rate * n))
    sources = available[:n_dup]
    copies = out.loc[sources].copy()
    half = len(copies) // 2
    for col in num:
        noise = rng.normal(0, 0.01 * std[col], len(copies))
        noise[:half] = 0.0  # première moitié : copies exactes
        copies[col] = copies[col].astype(float) + noise
    copies.index = pd.RangeIndex(n, n + len(copies))
    out = pd.concat([out, copies])
    truth["duplicate_rows"] = list(copies.index)
    return out, truth
