import io

import pandas as pd
import pytest

from dataprobe import (
    DataProbeError,
    apply_cleaning,
    build_report,
    detection_report,
    evaluate_cleaning,
    load_csv,
    run_audit,
)
from dataprobe.datasets import TARGET


@pytest.fixture(scope="module")
def audited(scenario):
    noisy, test, truth = scenario
    return noisy, test, truth, run_audit(noisy, TARGET)


def test_audit_finds_each_problem_family(audited):
    noisy, _, truth, audit = audited
    counts = audit.counts()
    for kind in ("étiquette suspecte", "valeur aberrante", "doublon exact", "fuite de données"):
        assert counts.get(kind, 0) > 0, kind
    report = detection_report(audit.issues, truth).set_index("Problème")
    assert report.loc["Étiquettes fausses", "Rappel"] >= 0.6
    assert report.loc["Doublons", "Rappel"] == 1.0
    assert report.loc["Colonne en fuite", "Rappel"] == 1.0
    assert 0 <= audit.quality_score <= 100


def test_issues_are_sorted_and_explained(audited):
    issues = audited[3].issues
    assert issues["priority"].is_monotonic_decreasing
    assert issues["reason"].str.len().min() > 20


def test_cleaning_removes_only_accepted(audited):
    noisy, _, _, audit = audited
    none = apply_cleaning(noisy, audit, [])
    assert len(none.df_clean) == len(noisy) and not none.dropped_columns
    leak_id = int(audit.issues.query("type == 'fuite de données'")["issue_id"].iloc[0])
    only_leak = apply_cleaning(noisy, audit, [leak_id])
    assert only_leak.dropped_columns == ["fuite_cible"]
    assert len(only_leak.df_clean) == len(noisy)
    everything = apply_cleaning(noisy, audit, audit.issues["issue_id"])
    assert len(everything.df_clean) < len(noisy)
    assert TARGET in everything.df_clean.columns


def test_cleaning_improves_clean_test_score(audited):
    noisy, test, _, audit = audited
    cleaning = apply_cleaning(noisy, audit, audit.issues["issue_id"])
    ev = evaluate_cleaning(
        noisy, cleaning.df_clean, TARGET, test_df=test, n_repeats=2,
        dropped_columns=cleaning.dropped_columns,
    )
    assert ev["f1_macro"]["delta"] > 0.05
    # Le nettoyage des lignes seul ne doit pas dégrader sensiblement le score. Le gain réel
    # est parfois faible : une random forest tolère déjà bien 10 % d'étiquettes fausses
    # (voir docs/RESULTATS.md).
    assert ev["f1_macro"]["delta_lignes"] > -0.05
    assert ev["accuracy"]["après"]["mean"] > 0.9


def test_evaluation_without_external_test_set_holds_out_rows(audited):
    noisy, _, _, audit = audited
    cleaning = apply_cleaning(noisy, audit, audit.issues["issue_id"])
    ev = evaluate_cleaning(
        noisy, cleaning.df_clean, TARGET, n_repeats=2, dropped_columns=cleaning.dropped_columns
    )
    assert "réservées" in ev["protocol"]
    assert 0 <= ev["accuracy"]["avant"]["mean"] <= 1
    # la colonne en fuite gonfle « avant » (test bruité inclus), la mesure sans colonne le montre
    assert ev["accuracy"]["avant"]["mean"] > ev["accuracy"]["avant_sans_colonnes"]["mean"]


def test_report_contains_key_sections(audited):
    noisy, test, truth, audit = audited
    cleaning = apply_cleaning(noisy, audit, audit.issues["issue_id"])
    ev = evaluate_cleaning(
        noisy, cleaning.df_clean, TARGET, test_df=test, n_repeats=1,
        dropped_columns=cleaning.dropped_columns,
    )
    md = build_report(audit, cleaning, ev, "test", detection_report(audit.issues, truth))
    for title in ("## Profil", "## Problèmes détectés", "## Comparaison avant/après", "## Limites"):
        assert title in md


def test_csv_round_trip_then_audit(tmp_path, scenario):
    noisy, _, _ = scenario
    path = tmp_path / "jeu.csv"
    noisy.to_csv(path, index=False)
    audit = run_audit(load_csv(path), TARGET)
    assert audit.counts().get("fuite de données") == 1


def test_audit_rejects_bad_input():
    with pytest.raises(DataProbeError):
        run_audit(pd.DataFrame({"a": [1, 2], "y": [0, 1]}), "y")
    with pytest.raises(DataProbeError):
        load_csv(io.BytesIO(b""))


def test_clean_dataset_gives_high_score_and_categorical_columns_work():
    import numpy as np

    rng = np.random.default_rng(3)
    n = 300
    color = rng.choice(["rouge", "vert", "bleu"], n)
    size = rng.normal(size=n)
    y = np.where((color == "rouge") ^ (size > 0.3), "oui", "non")
    df = pd.DataFrame({"couleur": color, "taille": size, "ville": rng.choice(list("abcdefghij"), n), "y": y})
    df.loc[::17, "taille"] = np.nan  # valeurs manquantes
    audit = run_audit(df, "y")
    assert audit.profile.n_categorical == 2 and audit.profile.missing_cells > 0
    assert audit.quality_score >= 80
