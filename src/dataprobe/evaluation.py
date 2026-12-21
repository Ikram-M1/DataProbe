"""Mesure du gain avant/après nettoyage et qualité de la détection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from . import detectors as D
from .errors import DataProbeError
from .preprocess import make_preprocessor, split_xy


def _fit_score(train: pd.DataFrame, test: pd.DataFrame, target: str, seed: int) -> tuple[float, float]:
    Xtr, ytr = split_xy(train, target)
    cols = list(Xtr.columns)
    # Une colonne absente du jeu de test est supposée indisponible en production (NaN).
    Xte, yte = split_xy(test.reindex(columns=cols + [target]), target)
    model = make_pipeline(
        make_preprocessor(Xtr),
        RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
    )
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return accuracy_score(yte, pred), f1_score(yte, pred, average="macro", zero_division=0)


def evaluate_cleaning(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    target: str,
    test_df: pd.DataFrame | None = None,
    *,
    test_size: float = 0.25,
    n_repeats: int = 3,
    dropped_columns: tuple | list = (),
) -> dict:
    """Compare un même modèle entraîné avant puis après nettoyage.

    Le jeu de test n'est jamais nettoyé :
    - si ``test_df`` est fourni (mode démo : jeu propre mis de côté), il sert de test ;
    - sinon, une part ``test_size`` des lignes d'origine est réservée (stratifiée) ; les deux
      modèles sont entraînés sur le reste (brut vs nettoyé) et testés sur ces mêmes lignes.
    Les résultats sont moyennés sur ``n_repeats`` répétitions (découpages ou graines).

    Si ``dropped_columns`` n'est pas vide (colonnes en fuite supprimées), une troisième mesure
    « avant_sans_colonnes » entraîne le modèle sur les lignes brutes privées de ces colonnes :
    elle isole l'effet du seul nettoyage des lignes. Sans elle, le score « avant » est gonflé
    quand la colonne en fuite est aussi présente dans le jeu de test.
    """
    dropped = [c for c in dropped_columns if c in df_before.columns]
    keys = ["avant", "après"] + (["avant_sans_colonnes"] if dropped else [])
    acc = {k: [] for k in keys}
    f1 = {k: [] for k in keys}
    for r in range(n_repeats):
        if test_df is None:
            try:
                tr_idx, te_idx = train_test_split(
                    df_before.index,
                    test_size=test_size,
                    random_state=r,
                    stratify=df_before[target].astype(str),
                )
            except ValueError as exc:  # classe trop petite pour stratifier
                raise DataProbeError(
                    "Impossible de réserver un jeu de test : une classe a trop peu d'exemples."
                ) from exc
            train_b = df_before.loc[tr_idx]
            train_a = df_after.loc[df_after.index.isin(tr_idx)]
            test = df_before.loc[te_idx]
        else:
            train_b, train_a, test = df_before, df_after, test_df
        if train_a[target].nunique() < 2:
            raise DataProbeError(
                "Après nettoyage, une seule classe reste dans les données d'entraînement : "
                "refuse certaines suppressions."
            )
        a, f = _fit_score(train_b, test, target, r)
        acc["avant"].append(a), f1["avant"].append(f)
        a, f = _fit_score(train_a, test, target, r)
        acc["après"].append(a), f1["après"].append(f)
        if dropped:
            a, f = _fit_score(train_b.drop(columns=dropped), test, target, r)
            acc["avant_sans_colonnes"].append(a), f1["avant_sans_colonnes"].append(f)
    out = {
        "n_repeats": n_repeats,
        "test_rows": int(len(test_df) if test_df is not None else round(len(df_before) * test_size)),
        "protocol": (
            "jeu de test propre fourni (mode démonstration)"
            if test_df is not None
            else f"{int(test_size * 100)} % des lignes d'origine réservées, non nettoyées"
        ),
    }
    for name, store in (("accuracy", acc), ("f1_macro", f1)):
        out[name] = {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in store.items()
        }
        out[name]["delta"] = out[name]["après"]["mean"] - out[name]["avant"]["mean"]
        if dropped:
            out[name]["delta_lignes"] = (
                out[name]["après"]["mean"] - out[name]["avant_sans_colonnes"]["mean"]
            )
    out["dropped_columns"] = dropped
    return out


def detection_report(issues: pd.DataFrame, truth: dict) -> pd.DataFrame:
    """Précision et rappel des détecteurs contre des erreurs injectées (vérité connue).

    La précision est pessimiste : une anomalie réelle du jeu d'origine, non injectée,
    compte comme fausse alerte.
    """
    rows = []
    kinds = [
        ("Étiquettes fausses", {D.LABEL, D.CONFLICT}, truth["label_rows"]),
        ("Valeurs aberrantes", {D.OUTLIER}, truth["outlier_rows"]),
        ("Doublons", {D.DUPLICATE, D.NEAR_DUPLICATE}, truth["duplicate_rows"]),
    ]
    for name, types, true_rows in kinds:
        found = set(issues.loc[issues["type"].isin(types), "row"].dropna())
        true_rows = set(true_rows)
        tp = len(found & true_rows)
        rows.append(
            {
                "Problème": name,
                "Injectés": len(true_rows),
                "Signalés": len(found),
                "Retrouvés": tp,
                "Rappel": round(tp / len(true_rows), 3) if true_rows else None,
                "Précision": round(tp / len(found), 3) if found else None,
            }
        )
    if truth.get("leak_column"):
        leaks = set(issues.loc[issues["type"] == D.LEAKAGE, "column"].dropna())
        rows.append(
            {
                "Problème": "Colonne en fuite",
                "Injectés": 1,
                "Signalés": len(leaks),
                "Retrouvés": int(truth["leak_column"] in leaks),
                "Rappel": float(truth["leak_column"] in leaks),
                "Précision": round(int(truth["leak_column"] in leaks) / len(leaks), 3)
                if leaks
                else None,
            }
        )
    return pd.DataFrame(rows)
