"""Orchestration de l'audit : profil, détecteurs, priorisation, score de qualité."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from . import detectors as D
from .errors import DataProbeError
from .preprocess import numeric_columns, split_xy, validate_dataset
from .profiling import Profile, profile_dataset

# Poids d'impact utilisés pour classer les problèmes (heuristique documentée).
IMPACT_WEIGHT = {
    D.LEAKAGE: 1.0,
    D.LABEL: 0.9,
    D.CONFLICT: 0.8,
    D.OUTLIER: 0.5,
    D.NEAR_DUPLICATE: 0.4,
    D.DUPLICATE: 0.4,
}
ISSUE_COLUMNS = ["issue_id", "type", "row", "column", "score", "priority", "reason", "action"]


@dataclass
class AuditParams:
    contamination: float = 0.02
    outlier_min_z: float = 5.0
    outlier_extreme_z: float = 12.0
    label_margin: float = 0.30
    near_tolerance: float = 0.10
    leakage_threshold: float = 0.98
    random_state: int = 0


@dataclass
class AuditResult:
    target: str
    profile: Profile
    issues: pd.DataFrame
    imbalance: dict
    quality_score: float
    n_flagged_rows: int
    params: AuditParams
    notes: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        return self.issues["type"].value_counts().to_dict() if len(self.issues) else {}


def quality_score(n_rows: int, n_flagged_rows: int, n_leaks: int, imbalance_level: str) -> float:
    """Score heuristique de 0 à 100.

    100 × (1 − part de lignes signalées), moins 10 points par colonne en fuite
    et 5 points si le déséquilibre est sévère. Indicateur de lecture, pas une mesure normalisée.
    """
    score = 100 * (1 - n_flagged_rows / max(n_rows, 1))
    score -= 10 * n_leaks
    if imbalance_level == "sévère":
        score -= 5
    return round(max(0.0, min(100.0, score)), 1)


def run_audit(
    df: pd.DataFrame,
    target: str,
    params: AuditParams | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> AuditResult:
    """Lance les cinq détecteurs et assemble une liste de problèmes priorisée."""
    params = params or AuditParams()
    df, notes = validate_dataset(df, target)
    step = progress or (lambda msg, frac: None)

    step("Profil des données", 0.05)
    profile = profile_dataset(df, target)
    X, y = split_xy(df, target)

    rows: list[dict] = []
    # La fuite est cherchée en premier : une colonne qui recopie la cible masquerait
    # les étiquettes fausses, donc elle est écartée des autres détecteurs.
    step("Fuite de données", 0.05)
    leaks = D.detect_leakage(
        X, y, threshold=params.leakage_threshold, random_state=params.random_state
    )
    rows += leaks
    leak_cols = [r["column"] for r in leaks]
    Xs = X.drop(columns=leak_cols)
    if leak_cols:
        notes.append(
            "Colonne(s) en fuite écartée(s) des autres détecteurs : " + ", ".join(leak_cols) + "."
        )
    if Xs.shape[1] == 0:
        raise DataProbeError("Toutes les colonnes semblent être des fuites de la cible.")

    step("Étiquettes suspectes (validation croisée)", 0.20)
    rows += D.detect_label_issues(
        Xs, y, min_margin=params.label_margin, random_state=params.random_state
    )
    step("Valeurs aberrantes (Isolation Forest)", 0.60)
    rows += D.detect_outliers(
        Xs,
        contamination=params.contamination,
        min_robust_z=params.outlier_min_z,
        extreme_z=params.outlier_extreme_z,
        random_state=params.random_state,
    )
    if not numeric_columns(Xs):
        notes.append("Aucune colonne numérique : le détecteur de valeurs aberrantes est ignoré.")
    step("Doublons et quasi-doublons", 0.80)
    rows += D.detect_duplicates(Xs, y, near_tolerance=params.near_tolerance)
    step("Déséquilibre de classes", 0.97)
    imbalance = D.detect_imbalance(y)

    issues = pd.DataFrame(rows, columns=["type", "row", "column", "score", "reason", "action"])
    if len(issues):
        issues["priority"] = issues.apply(
            lambda r: round(IMPACT_WEIGHT[r["type"]] * r["score"], 4), axis=1
        )
        issues = issues.sort_values("priority", ascending=False, kind="stable").reset_index(drop=True)
    else:
        issues["priority"] = pd.Series(dtype=float)
    issues.insert(0, "issue_id", range(len(issues)))
    issues = issues[ISSUE_COLUMNS]

    flagged_rows = issues["row"].dropna().unique()
    n_leaks = int((issues["type"] == D.LEAKAGE).sum())
    result = AuditResult(
        target=target,
        profile=profile,
        issues=issues,
        imbalance=imbalance,
        quality_score=quality_score(len(df), len(flagged_rows), n_leaks, imbalance["level"]),
        n_flagged_rows=len(flagged_rows),
        params=params,
        notes=notes,
    )
    step("Terminé", 1.0)
    return result
