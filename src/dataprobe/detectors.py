"""Les cinq détecteurs de DataProbe.

Chaque détecteur de lignes renvoie une liste de dictionnaires :
    {type, row, column, score, reason, action}
``row`` est l'index de la ligne dans le jeu d'origine, ``score`` est compris entre 0 et 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocess import make_preprocessor, numeric_columns

LABEL = "étiquette suspecte"
OUTLIER = "valeur aberrante"
DUPLICATE = "doublon exact"
NEAR_DUPLICATE = "quasi-doublon"
CONFLICT = "conflit d'étiquettes"
LEAKAGE = "fuite de données"

ROW_ACTION = "supprimer la ligne"
COL_ACTION = "supprimer la colonne"


def _pct(x: float) -> str:
    return f"{100 * x:.0f} %"


# --------------------------------------------------------------------------------------
# 1. Étiquettes probablement fausses (apprentissage « confiant » simplifié)
# --------------------------------------------------------------------------------------
def detect_label_issues(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    min_margin: float = 0.30,
    n_splits: int = 5,
    random_state: int = 0,
) -> list[dict]:
    """Repère les lignes dont l'étiquette contredit fortement un modèle validé en croisé.

    Chaque ligne est prédite par un modèle qui ne l'a jamais vue (validation croisée).
    Pour chaque classe k, on calcule le seuil t_k = confiance moyenne du modèle sur les
    lignes réellement étiquetées k. Une ligne est suspecte si le modèle dépasse le seuil
    d'une autre classe que son étiquette, avec un écart d'au moins ``min_margin``
    entre cette classe et la probabilité de l'étiquette annoncée.
    """
    classes = np.array(sorted(y.unique()))
    k = len(classes)
    y_idx = np.searchsorted(classes, y.to_numpy())
    splits = max(2, min(n_splits, int(np.bincount(y_idx).min())))
    model = make_pipeline(
        make_preprocessor(X),
        RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1),
    )
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=random_state)
    proba = cross_val_predict(model, X, y_idx, cv=cv, method="predict_proba")
    # cross_val_predict garantit k colonnes car chaque classe a >= splits exemples

    thresholds = np.array([proba[y_idx == j, j].mean() for j in range(k)])
    issues: list[dict] = []
    for pos, (label_i, p) in enumerate(zip(y_idx, proba)):
        eligible = np.where(p >= thresholds)[0]
        if eligible.size == 0:
            continue
        guess = eligible[np.argmax(p[eligible])]
        if guess == label_i:
            continue
        margin = float(p[guess] - p[label_i])
        if margin < min_margin:
            continue
        issues.append(
            {
                "type": LABEL,
                "row": X.index[pos],
                "column": None,
                "score": round(margin, 4),
                "reason": (
                    f"Étiquette « {classes[label_i]} », mais le modèle (validation croisée) "
                    f"prédit « {classes[guess]} » avec {_pct(p[guess])} de confiance ; "
                    f"probabilité de « {classes[label_i]} » : {_pct(p[label_i])}."
                ),
                "action": ROW_ACTION,
            }
        )
    return issues


# --------------------------------------------------------------------------------------
# 2. Valeurs aberrantes (Isolation Forest)
# --------------------------------------------------------------------------------------
def detect_outliers(
    X: pd.DataFrame,
    *,
    contamination: float = 0.02,
    min_robust_z: float = 5.0,
    extreme_z: float = 12.0,
    random_state: int = 0,
) -> list[dict]:
    """Isolation Forest sur les colonnes numériques, complété par un garde-fou.

    Une ligne est candidate si l'Isolation Forest la juge isolée (les ``contamination`` plus
    anormales) OU si une de ses valeurs dépasse ``extreme_z`` écarts robustes (une valeur
    extrême dans une seule colonne se dilue dans une forêt multi-colonnes). Elle n'est
    signalée que si au moins une valeur s'écarte d'au moins ``min_robust_z`` écarts-types
    robustes (médiane/MAD), ce qui permet de l'expliquer à l'utilisateur.
    """
    num = numeric_columns(X)
    if not num or len(X) < 20:
        return []
    data = X[num]
    med = data.median()
    filled = data.fillna(med)
    mad = (filled - med).abs().median() * 1.4826
    scale = mad.where(mad > 0, filled.std(ddof=0)).replace(0, 1.0).fillna(1.0)
    z = (filled - med) / scale  # écarts robustes

    forest = IsolationForest(
        n_estimators=200, contamination=contamination, random_state=random_state, n_jobs=-1
    )
    flagged = (forest.fit_predict(z) == -1) | (z.abs().max(axis=1).to_numpy() >= extreme_z)
    raw = -forest.score_samples(z)  # plus grand = plus anormal
    span = raw.max() - raw.min()
    norm = (raw - raw.min()) / span if span > 0 else np.zeros_like(raw)

    issues: list[dict] = []
    abs_z = z.abs().to_numpy()
    for pos in np.where(flagged)[0]:
        j = int(np.argmax(abs_z[pos]))
        zmax = float(abs_z[pos, j])
        if zmax < min_robust_z:
            continue
        col = num[j]
        value = filled.iloc[pos, j]
        issues.append(
            {
                "type": OUTLIER,
                "row": X.index[pos],
                "column": col,
                "score": round(float(norm[pos]), 4),
                "reason": (
                    f"Ligne atypique (Isolation Forest et/ou valeur extrême). Valeur la plus atypique : "
                    f"« {col} » = {value:.4g}, à {zmax:.1f} écarts robustes de la médiane "
                    f"({med[col]:.4g})."
                ),
                "action": ROW_ACTION,
            }
        )
    return issues


# --------------------------------------------------------------------------------------
# 3. Doublons, quasi-doublons et conflits d'étiquettes
# --------------------------------------------------------------------------------------
def detect_duplicates(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    near_tolerance: float = 0.10,
) -> list[dict]:
    """Doublons exacts, quasi-doublons (distance faible) et conflits d'étiquettes.

    - doublon exact : mêmes caractéristiques et même cible qu'une ligne précédente ;
    - conflit : mêmes caractéristiques mais cibles différentes ;
    - quasi-doublon : même cible, caractéristiques très proches (distance inférieure à
      ``near_tolerance`` fois la distance médiane au plus proche voisin).
    """
    issues: list[dict] = []
    # Empreintes de lignes : rapides et sans boucle sur les groupes
    h_feat = pd.Series(pd.util.hash_pandas_object(X, index=False).to_numpy(), index=X.index)
    h_full = pd.Series(
        pd.util.hash_pandas_object(
            X.assign(__y__=y.to_numpy()), index=False
        ).to_numpy(),
        index=X.index,
    )
    first_index = h_full[~h_full.duplicated(keep="first")]
    first_index = pd.Series(first_index.index, index=first_index.to_numpy())
    flagged: set = set()

    # Doublons exacts : on garde la première occurrence
    for idx in h_full.index[h_full.duplicated(keep="first").to_numpy()]:
        flagged.add(idx)
        issues.append(
            {
                "type": DUPLICATE,
                "row": idx,
                "column": None,
                "score": 1.0,
                "reason": (
                    f"Copie exacte de la ligne d'index {first_index[h_full[idx]]} "
                    "(mêmes valeurs, même étiquette)."
                ),
                "action": ROW_ACTION,
            }
        )

    # Conflits : mêmes caractéristiques, étiquettes différentes
    tmp = pd.DataFrame({"h": h_feat.to_numpy(), "y": y.to_numpy()}, index=X.index)
    n_labels = tmp.groupby("h")["y"].transform("nunique")
    group_size = tmp.groupby("h")["y"].transform("size")
    for idx in tmp.index[(n_labels > 1).to_numpy()]:
        if idx in flagged:
            continue
        flagged.add(idx)
        labels = sorted(tmp.loc[tmp["h"] == tmp.at[idx, "h"], "y"].unique())
        issues.append(
            {
                "type": CONFLICT,
                "row": idx,
                "column": None,
                "score": 1.0,
                "reason": (
                    f"Mêmes caractéristiques que {int(group_size[idx]) - 1} autre(s) ligne(s) "
                    f"mais étiquettes différentes ({', '.join('« ' + str(v) + ' »' for v in labels)}) : "
                    "au moins une est forcément fausse."
                ),
                "action": ROW_ACTION,
            }
        )

    # Quasi-doublons : voisin le plus proche dans l'espace encodé
    keep_idx = [i for i in X.index if i not in flagged]
    if len(keep_idx) >= 10:
        Xk, yk = X.loc[keep_idx], y.loc[keep_idx]
        Z = make_preprocessor(Xk).fit_transform(Xk)
        k = min(3, len(keep_idx))
        dist, nbr = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(Z)
        not_self = nbr != np.arange(len(keep_idx))[:, None]
        first = np.argmax(not_self, axis=1)
        rows = np.arange(len(keep_idx))
        d_near, j_near = dist[rows, first], nbr[rows, first]
        positive = d_near[d_near > 0]
        if positive.size:
            eps = near_tolerance * float(np.median(positive))
            for i in rows:
                j = j_near[i]
                if not (0 < d_near[i] < eps) or yk.iloc[i] != yk.iloc[j]:
                    continue
                if i < j:  # on garde la ligne la plus ancienne, on signale la suivante
                    continue
                idx = keep_idx[i]
                issues.append(
                    {
                        "type": NEAR_DUPLICATE,
                        "row": idx,
                        "column": None,
                        "score": round(float(1 - d_near[i] / eps), 4),
                        "reason": (
                            f"Presque identique à la ligne d'index {keep_idx[j]} "
                            f"(distance {d_near[i]:.3f}, seuil {eps:.3f}) avec la même étiquette."
                        ),
                        "action": ROW_ACTION,
                    }
                )
    return issues


# --------------------------------------------------------------------------------------
# 4. Fuite de données
# --------------------------------------------------------------------------------------
def detect_leakage(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    threshold: float = 0.98,
    random_state: int = 0,
) -> list[dict]:
    """Colonnes qui prédisent la cible presque à elles seules.

    Pour chaque colonne, un petit arbre de décision est évalué en validation croisée
    (exactitude équilibrée). Au-delà de ``threshold``, la colonne est suspecte.
    """
    classes = y.unique()
    chance = 1 / len(classes)
    splits = max(2, min(3, int(y.value_counts().min())))
    cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=random_state)
    issues: list[dict] = []
    for col in X.columns:
        single = X[[col]]
        if single[col].nunique(dropna=True) < 2:
            continue
        model = make_pipeline(
            make_preprocessor(single),
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=3, random_state=random_state),
        )
        try:
            score = float(
                cross_val_score(model, single, y, cv=cv, scoring="balanced_accuracy").mean()
            )
        except ValueError:
            continue
        if score >= threshold:
            issues.append(
                {
                    "type": LEAKAGE,
                    "row": None,
                    "column": col,
                    "score": round(score, 4),
                    "reason": (
                        f"« {col} » prédit à elle seule la cible avec {_pct(score)} "
                        f"d'exactitude équilibrée en validation croisée (hasard : {_pct(chance)}). "
                        "Elle contient probablement une information indisponible en situation réelle."
                    ),
                    "action": COL_ACTION,
                }
            )
    return issues


# --------------------------------------------------------------------------------------
# 5. Déséquilibre de classes
# --------------------------------------------------------------------------------------
def detect_imbalance(y: pd.Series) -> dict:
    """Décrit le déséquilibre ; ce n'est pas une correction automatique (information)."""
    counts = y.value_counts()
    majority, minority = counts.iloc[0], counts.iloc[-1]
    ratio = float(majority / minority)
    share = float(minority / counts.sum())
    if ratio >= 5 or share < 0.10:
        level = "sévère"
    elif ratio >= 2:
        level = "modéré"
    else:
        level = "faible"
    advice = {
        "sévère": (
            f"La classe « {counts.index[-1]} » ne représente que {_pct(share)} des lignes. "
            "Évalue le modèle avec le F1 macro plutôt que l'exactitude, et envisage une "
            "pondération des classes ou un rééchantillonnage lors de l'entraînement."
        ),
        "modéré": (
            f"Rapport {ratio:.1f}:1 entre la classe majoritaire et la minoritaire. "
            "Surveille le F1 macro en plus de l'exactitude."
        ),
        "faible": "Les classes sont à peu près équilibrées.",
    }[level]
    return {
        "counts": {str(k): int(v) for k, v in counts.items()},
        "ratio": round(ratio, 2),
        "minority_share": round(share, 4),
        "level": level,
        "message": advice,
    }
