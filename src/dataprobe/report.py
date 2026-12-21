"""Rapport Markdown exportable."""
from __future__ import annotations

from datetime import date

import pandas as pd

from .audit import AuditResult
from .cleaning import CleaningResult


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Aucun._\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in r.tolist()) + " |")
    return "\n".join(lines) + "\n"


def build_report(
    audit: AuditResult,
    cleaning: CleaningResult | None = None,
    evaluation: dict | None = None,
    source_name: str = "jeu de données",
    detection: pd.DataFrame | None = None,
) -> str:
    p = audit.profile
    out = [
        f"# Rapport DataProbe : {source_name}",
        f"_Généré le {date.today().isoformat()}_",
        "",
        "## Profil",
        f"- Lignes : {p.n_rows} · variables : {p.n_features} "
        f"({p.n_numeric} numériques, {p.n_categorical} catégorielles)",
        f"- Valeurs manquantes : {p.missing_cells} cellules ({p.missing_pct} %)",
        f"- Colonne cible : `{audit.target}` · classes : "
        + ", ".join(f"{k} ({v})" for k, v in p.class_counts.items()),
        f"- Score de qualité (heuristique) : **{audit.quality_score}/100**",
        "",
        "## Problèmes détectés",
    ]
    counts = audit.counts()
    out.append(
        ", ".join(f"{k} : {v}" for k, v in counts.items()) if counts else "Aucun problème détecté."
    )
    out += ["", f"**Déséquilibre de classes ({audit.imbalance['level']}).** {audit.imbalance['message']}", ""]
    if len(audit.issues):
        top = audit.issues.head(30).copy()
        top["ligne CSV"] = top["row"].map(lambda r: "" if pd.isna(r) else int(r) + 2)
        top["score"] = top["score"].round(2)
        out += [
            "### 30 problèmes les plus prioritaires",
            _md_table(top[["type", "ligne CSV", "column", "score", "reason"]]),
        ]
    if cleaning is not None:
        out += ["## Corrections appliquées", cleaning.summary(), ""]
        if cleaning.dropped_columns:
            out.append("Colonnes supprimées : " + ", ".join(f"`{c}`" for c in cleaning.dropped_columns))
            out.append("")
    if evaluation is not None:
        rows = []
        for metric, label in (("accuracy", "Exactitude"), ("f1_macro", "F1 macro")):
            m = evaluation[metric]
            rows.append(
                {
                    "Métrique": label,
                    "Avant": f"{m['avant']['mean']:.3f} ± {m['avant']['std']:.3f}",
                    "Après": f"{m['après']['mean']:.3f} ± {m['après']['std']:.3f}",
                    "Écart": f"{m['delta']:+.3f}",
                }
            )
        if evaluation.get("dropped_columns"):
            for metric, label in (("accuracy", "Exactitude"), ("f1_macro", "F1 macro")):
                m = evaluation[metric]
                rows_extra = {
                    "Métrique": f"{label}, avant sans colonne supprimée",
                    "Avant": f"{m['avant_sans_colonnes']['mean']:.3f} ± {m['avant_sans_colonnes']['std']:.3f}",
                    "Après": f"{m['après']['mean']:.3f} ± {m['après']['std']:.3f}",
                    "Écart": f"{m['delta_lignes']:+.3f}",
                }
                rows.append(rows_extra)
        out += [
            "## Comparaison avant/après",
            f"Protocole : {evaluation['protocol']}. Moyenne de {evaluation['n_repeats']} "
            "répétitions (random forest, 200 arbres).",
            "",
            _md_table(pd.DataFrame(rows)),
        ]
        if evaluation.get("dropped_columns"):
            out += [
                "Une colonne en fuite a été supprimée : le score « avant » est gonflé tant qu'elle "
                "est présente dans le jeu de test. Les lignes « sans colonne supprimée » isolent "
                "l'effet du seul nettoyage des lignes.",
                "",
            ]
    if detection is not None:
        out += [
            "## Qualité de la détection (erreurs injectées connues)",
            _md_table(detection),
            "La précision est pessimiste : une anomalie naturelle du jeu d'origine compte comme fausse alerte.",
            "",
        ]
    out += [
        "## Limites",
        "- Classification tabulaire uniquement ; les seuils sont des réglages par défaut.",
        "- Les détecteurs signalent des suspects, pas des certitudes : la validation humaine est nécessaire.",
        "- Un écart avant/après peut être faible ou négatif ; il dépend du jeu et du découpage.",
    ]
    return "\n".join(out) + "\n"
