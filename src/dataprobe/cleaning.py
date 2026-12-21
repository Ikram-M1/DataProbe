"""Application des corrections acceptées par l'utilisateur."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .audit import AuditResult
from .detectors import COL_ACTION, ROW_ACTION


@dataclass
class CleaningResult:
    df_clean: pd.DataFrame
    removed_rows: list
    dropped_columns: list[str]
    n_before: int
    n_after: int

    def summary(self) -> str:
        return (
            f"{len(self.removed_rows)} ligne(s) supprimée(s), "
            f"{len(self.dropped_columns)} colonne(s) supprimée(s) "
            f"({self.n_before} → {self.n_after} lignes)."
        )


def apply_cleaning(df: pd.DataFrame, audit: AuditResult, accepted_ids) -> CleaningResult:
    """Supprime les lignes et colonnes des problèmes acceptés (jamais la colonne cible)."""
    accepted = set(int(i) for i in accepted_ids)
    chosen = audit.issues[audit.issues["issue_id"].isin(accepted)]
    rows = [r for r in chosen.loc[chosen["action"] == ROW_ACTION, "row"].tolist() if r in df.index]
    cols = [
        c
        for c in chosen.loc[chosen["action"] == COL_ACTION, "column"].tolist()
        if c in df.columns and c != audit.target
    ]
    rows = list(dict.fromkeys(rows))
    cols = list(dict.fromkeys(cols))
    clean = df.drop(index=rows).drop(columns=cols)
    return CleaningResult(
        df_clean=clean,
        removed_rows=rows,
        dropped_columns=cols,
        n_before=len(df),
        n_after=len(clean),
    )
