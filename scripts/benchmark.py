"""Benchmark reproductible : DataProbe sur des jeux propres abîmés artificiellement.

Pour chaque jeu, bruit et graine : on met 30 % des lignes de côté (test propre), on injecte
des erreurs dans le reste, on audite, on accepte TOUTES les corrections puis on mesure :
  - rappel/précision de la détection (erreurs injectées connues) ;
  - gain sur le test propre : modèle entraîné sur les lignes brutes (sans colonnes supprimées)
    vs lignes nettoyées.
Usage : python scripts/benchmark.py [--seeds 5] [--out docs/RESULTATS.md]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import train_test_split  # noqa: E402

from dataprobe import (  # noqa: E402
    apply_cleaning, detection_report, evaluate_cleaning, inject_problems, run_audit,
)
from dataprobe.datasets import DEMOS, TARGET, load_demo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--out", default=str(ROOT / "docs" / "RESULTATS.md"))
args = ap.parse_args()

records = []
for label, key in DEMOS.items():
    clean = load_demo(key)
    for noise in (0.10, 0.20):
        for seed in range(args.seeds):
            train, test = train_test_split(clean, test_size=0.3, random_state=seed, stratify=clean[TARGET])
            noisy, truth = inject_problems(
                train.reset_index(drop=True), TARGET, label_noise=noise,
                outlier_rate=0.02, duplicate_rate=0.03, add_leak=False, seed=seed,
            )
            audit = run_audit(noisy, TARGET)
            det = detection_report(audit.issues, truth).set_index("Problème")
            cleaned = apply_cleaning(noisy, audit, audit.issues["issue_id"])
            ev = evaluate_cleaning(noisy, cleaned.df_clean, TARGET, test_df=test.reset_index(drop=True), n_repeats=3)
            records.append({
                "jeu": label.split(" (")[0], "bruit": noise, "graine": seed,
                "rappel_étiquettes": det.loc["Étiquettes fausses", "Rappel"],
                "précision_étiquettes": det.loc["Étiquettes fausses", "Précision"],
                "rappel_aberrations": det.loc["Valeurs aberrantes", "Rappel"],
                "précision_aberrations": det.loc["Valeurs aberrantes", "Précision"],
                "rappel_doublons": det.loc["Doublons", "Rappel"],
                "lignes_supprimées": len(cleaned.removed_rows),
                "f1_avant": ev["f1_macro"]["avant"]["mean"],
                "f1_après": ev["f1_macro"]["après"]["mean"],
                "acc_avant": ev["accuracy"]["avant"]["mean"],
                "acc_après": ev["accuracy"]["après"]["mean"],
            })
            print(records[-1]["jeu"], noise, seed, round(ev["f1_macro"]["delta"], 3), flush=True)

df = pd.DataFrame(records)
g = df.groupby(["jeu", "bruit"])
agg = g.agg(
    rappel_étiquettes=("rappel_étiquettes", "mean"),
    précision_étiquettes=("précision_étiquettes", "mean"),
    rappel_aberrations=("rappel_aberrations", "mean"),
    rappel_doublons=("rappel_doublons", "mean"),
    f1_avant=("f1_avant", "mean"),
    f1_après=("f1_après", "mean"),
    acc_avant=("acc_avant", "mean"),
    acc_après=("acc_après", "mean"),
).round(3)
agg["gain_f1"] = (agg["f1_après"] - agg["f1_avant"]).round(3)
agg["gain_f1_écart_type"] = g.apply(lambda d: (d["f1_après"] - d["f1_avant"]).std(ddof=0)).round(3)
agg = agg.reset_index()
agg["bruit"] = (agg["bruit"] * 100).astype(int).astype(str) + " %"
cols = list(agg.columns)
table = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
for _, r in agg.iterrows():
    table += "| " + " | ".join(str(v) for v in r.tolist()) + " |\n"
Path(args.out).write_text(
    "# Résultats du benchmark\n\n"
    f"Moyennes sur {args.seeds} graines. Injection : étiquettes fausses (10 % ou 20 %), 2 % "
    "d'aberrations, 3 % de doublons. Test propre = 30 % des lignes d'origine. Toutes les corrections "
    "proposées sont acceptées. Modèle d'évaluation : random forest, 200 arbres.\n\n"
    + table
    + "\nLa précision est pessimiste (une anomalie naturelle compte comme fausse alerte).\n"
    "Généré par `python scripts/benchmark.py`.\n",
    encoding="utf-8",
)
print(table)
