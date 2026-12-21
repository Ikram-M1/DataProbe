"""Audite chaque CSV de sample_data/ avec le vrai moteur et affiche les résultats observés.

Usage : python scripts/verify_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import make_sample_data as gen  # noqa: E402
from dataprobe import load_csv, run_audit  # noqa: E402
from dataprobe import detectors as D  # noqa: E402

TRUTH_TYPES = {
    "etiquettes_fausses": {D.LABEL, D.CONFLICT},
    "doublons": {D.DUPLICATE},
    "doublons_exacts": {D.DUPLICATE},
    "quasi_doublons": {D.NEAR_DUPLICATE},
    "conflits": {D.CONFLICT},
    "valeurs_extremes": {D.OUTLIER},
}

for name, (fn, _sep, _enc) in gen.FILES.items():
    df = load_csv(ROOT / "sample_data" / name)
    target = df.columns[-1]
    audit = run_audit(df, target)
    p = audit.profile
    print(f"\n=== {name}  ({p.n_rows} lignes, {p.n_features} variables, cible = {target})")
    print("classes :", dict(p.class_counts))
    print(f"manquants : {p.missing_pct} % ; numériques {p.n_numeric}, catégorielles {p.n_categorical}")
    print("problèmes :", audit.counts() or "aucun", "| score", audit.quality_score,
          "| déséquilibre :", audit.imbalance["level"], f"(ratio {audit.imbalance['ratio']})")
    leaks = audit.issues[audit.issues["type"] == D.LEAKAGE]["column"].tolist()
    if leaks:
        print("colonnes en fuite :", leaks)
    _, truth = fn()
    for tag, groups in truth.items():
        flagged = set(audit.issues.loc[audit.issues["type"].isin(TRUTH_TYPES[tag]), "row"].dropna())
        hit = sum(1 for g in groups if flagged & set(g))  # un groupe est retrouvé si une de ses lignes l'est
        print(f"  vérité {tag}: {hit}/{len(groups)} retrouvés ({len(flagged)} lignes signalées de ce type)")
    if name.startswith("03_"):  # les valeurs aberrantes sont-elles les fraudes ?
        out_rows = audit.issues.loc[audit.issues["type"] == D.OUTLIER, "row"].astype(int)
        frauds = int((df.loc[out_rows, target] == "oui").sum())
        print(f"  parmi les {len(out_rows)} valeurs aberrantes, {frauds} sont des fraudes (classe rare)")
