"""Vérifie que chaque CSV de sample_data/ est lisible et correspond à son scénario annoncé."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_sample_data as gen  # noqa: E402
from dataprobe import detectors as D  # noqa: E402
from dataprobe import load_csv, run_audit, validate_dataset  # noqa: E402

SAMPLES = ROOT / "sample_data"
ALL_FILES = ["cancer_abime.csv", *gen.FILES]
EXPECTED_TARGET = {"cancer_abime.csv": "cible"} | {
    "01_credit_binaire_equilibre.csv": "credit_accorde",
    "02_orientation_multiclasse.csv": "filiere",
    "03_fraude_desequilibre.csv": "fraude",
    "04_sante_valeurs_manquantes.csv": "diagnostic",
    "05_immobilier_colonnes_inutiles.csv": "categorie_prix",
    "06_rh_mixte_point_virgule.csv": "depart",
    "07_cas_difficile.csv": "etat_machine",
}


@pytest.fixture(scope="module")
def audits():
    out = {}
    for name in ALL_FILES:
        df = load_csv(SAMPLES / name)
        out[name] = (df, run_audit(df, EXPECTED_TARGET[name]))
    return out


@pytest.mark.parametrize("name", ALL_FILES)
def test_file_is_readable_and_target_exists(name):
    df = load_csv(SAMPLES / name)
    target = EXPECTED_TARGET[name]
    assert target in df.columns
    valid, _ = validate_dataset(df, target)
    assert len(valid) == len(df)


@pytest.mark.parametrize("name", [n for n in gen.FILES])
def test_target_is_last_column(name):
    assert load_csv(SAMPLES / name).columns[-1] == EXPECTED_TARGET[name]


def found(audit, kinds):
    return set(audit.issues.loc[audit.issues["type"].isin(kinds), "row"].dropna())


def test_01_binary_balanced_and_mostly_clean(audits):
    df, audit = audits["01_credit_binaire_equilibre.csv"]
    assert df["credit_accorde"].value_counts().to_dict() == {"oui": 300, "non": 300}
    assert audit.imbalance["level"] == "faible"
    assert audit.quality_score >= 95


def test_02_multiclass_finds_most_injected_label_errors(audits):
    df, audit = audits["02_orientation_multiclasse.csv"]
    assert df["filiere"].nunique() == 4
    _, truth = gen.orientation_multiclasse()
    wrong = {g[0] for g in truth["etiquettes_fausses"]}
    assert len(found(audit, {D.LABEL, D.CONFLICT}) & wrong) >= 12  # observé : 17 sur 29


def test_03_imbalance_is_severe(audits):
    df, audit = audits["03_fraude_desequilibre.csv"]
    assert (df["fraude"] == "oui").mean() < 0.05
    assert audit.imbalance["level"] == "sévère"


def test_04_missing_values_are_profiled_and_audit_runs(audits):
    df, audit = audits["04_sante_valeurs_manquantes.csv"]
    assert audit.profile.missing_pct > 5
    assert df.isna().any().sum() >= 5  # plusieurs colonnes concernées
    assert df["diagnostic"].notna().all()


def test_05_leak_found_but_useless_columns_are_not_reported(audits):
    _, audit = audits["05_immobilier_colonnes_inutiles.csv"]
    leaks = set(audit.issues.loc[audit.issues["type"] == D.LEAKAGE, "column"])
    assert leaks == {"prix_final_negocie_eur"}
    # Limite connue et documentée : aucun détecteur de colonnes inutiles ou redondantes.
    # Ces colonnes peuvent seulement être citées dans l'explication d'une valeur aberrante.
    assert {"id_annonce", "pays"}.isdisjoint(set(audit.issues["column"].dropna()))


def test_06_semicolon_latin1_file_is_loaded_with_accents(audits):
    raw = (SAMPLES / "06_rh_mixte_point_virgule.csv").read_bytes()
    with pytest.raises(UnicodeDecodeError):
        raw.decode("utf-8")
    df, audit = audits["06_rh_mixte_point_virgule.csv"]
    assert "département" in df.columns and "ancienneté_ans" in df.columns
    _, truth = gen.rh_mixte_point_virgule()
    assert sum(1 for g in truth["doublons"] if found(audit, {D.DUPLICATE}) & set(g)) == 6


def test_07_difficult_case_triggers_many_alert_types(audits):
    df, audit = audits["07_cas_difficile.csv"]
    counts = audit.counts()
    assert len(df) < 200 and df["etat_machine"].value_counts()["panne"] == 5
    for kind in (D.CONFLICT, D.DUPLICATE, D.NEAR_DUPLICATE, D.OUTLIER):
        assert counts.get(kind, 0) >= 2, kind
    assert audit.imbalance["level"] == "sévère"
    assert audit.quality_score < 85


def test_cancer_sample_still_has_its_leak_column(audits):
    _, audit = audits["cancer_abime.csv"]
    assert audit.counts().get(D.LEAKAGE) == 1
