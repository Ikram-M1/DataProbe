import numpy as np
import pandas as pd

from dataprobe import detectors as D
from dataprobe.datasets import TARGET
from dataprobe.preprocess import split_xy


def rows(issues, kind):
    return {i["row"] for i in issues if i["type"] == kind}


def test_label_detector_finds_most_flipped_labels(scenario):
    noisy, _, truth = scenario
    X, y = split_xy(noisy.drop(columns=["fuite_cible"]), TARGET)
    found = rows(D.detect_label_issues(X, y), D.LABEL)
    true = set(truth["label_rows"])
    assert len(found & true) / len(true) >= 0.6  # rappel
    assert len(found & true) / len(found) >= 0.85  # précision


def test_label_detector_quiet_on_clean_data(clean_cancer):
    X, y = split_xy(clean_cancer, TARGET)
    assert len(D.detect_label_issues(X, y)) <= 0.03 * len(X)


def test_outliers_found(scenario):
    noisy, _, truth = scenario
    X, _ = split_xy(noisy.drop(columns=["fuite_cible"]), TARGET)
    found = rows(D.detect_outliers(X), D.OUTLIER)
    assert set(truth["outlier_rows"]) <= found
    assert all(i["column"] for i in D.detect_outliers(X))  # chaque alerte est expliquée


def test_outliers_skipped_without_numeric_columns():
    X = pd.DataFrame({"c": ["a", "b"] * 20})
    assert D.detect_outliers(X) == []


def test_exact_and_near_duplicates(scenario):
    noisy, _, truth = scenario
    X, y = split_xy(noisy.drop(columns=["fuite_cible"]), TARGET)
    issues = D.detect_duplicates(X, y)
    found = rows(issues, D.DUPLICATE) | rows(issues, D.NEAR_DUPLICATE)
    assert set(truth["duplicate_rows"]) <= found
    exact = rows(issues, D.DUPLICATE)
    assert len(exact) >= len(truth["duplicate_rows"]) // 2


def test_conflict_detected():
    X = pd.DataFrame({"a": [1.0, 1.0, 2.0, 3.0] * 10, "b": ["u", "u", "v", "w"] * 10})
    X.iloc[4:] = X.iloc[4:]  # structure répétée
    y = pd.Series(["p", "q", "p", "q"] * 10)
    issues = D.detect_duplicates(X, y)
    assert D.CONFLICT in {i["type"] for i in issues}


def test_leakage_flags_target_copy_not_honest_columns():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.choice(["a", "b", "c"], 300))
    X = pd.DataFrame(
        {
            "bruit": rng.normal(size=300),
            "fuite": pd.Series(y).map({"a": 0, "b": 1, "c": 2}) + rng.normal(0, 0.01, 300),
        }
    )
    cols = {i["column"] for i in D.detect_leakage(X, y)}
    assert cols == {"fuite"}


def test_leakage_on_clean_dataset_is_empty(clean_cancer):
    X, y = split_xy(clean_cancer, TARGET)
    assert D.detect_leakage(X, y) == []


def test_imbalance_levels():
    assert D.detect_imbalance(pd.Series(["a"] * 50 + ["b"] * 50))["level"] == "faible"
    assert D.detect_imbalance(pd.Series(["a"] * 70 + ["b"] * 30))["level"] == "modéré"
    sev = D.detect_imbalance(pd.Series(["a"] * 95 + ["b"] * 5))
    assert sev["level"] == "sévère" and sev["ratio"] == 19.0
