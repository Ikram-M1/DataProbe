import io

import pandas as pd
import pytest

from dataprobe.errors import DataProbeError
from dataprobe.preprocess import load_csv, validate_dataset


def make(n=60, classes=2):
    return pd.DataFrame({"a": range(n), "b": [i % 7 for i in range(n)], "y": [i % classes for i in range(n)]})


def test_load_csv_detects_semicolon_and_latin1():
    raw = "a;b;cible\n1;é;x\n2;è;y\n".encode("latin-1")
    df = load_csv(io.BytesIO(raw))
    assert list(df.columns) == ["a", "b", "cible"]
    assert df.loc[0, "b"] == "é"


def test_load_csv_empty_and_single_column():
    with pytest.raises(DataProbeError, match="vide"):
        load_csv(io.BytesIO(b"   "))
    with pytest.raises(DataProbeError, match="une colonne"):
        load_csv(io.BytesIO(b"a\n1\n2\n"))


def test_validate_missing_target_column():
    with pytest.raises(DataProbeError, match="n'existe pas"):
        validate_dataset(make(), "zzz")


def test_validate_drops_rows_without_target():
    df = make()
    df.loc[0, "y"] = None
    out, notes = validate_dataset(df, "y")
    assert len(out) == 59 and notes


def test_validate_too_small_single_class_regression_rare_class():
    with pytest.raises(DataProbeError, match="au moins"):
        validate_dataset(make(10), "y")
    one = make()
    one["y"] = 1
    with pytest.raises(DataProbeError, match="une seule classe"):
        validate_dataset(one, "y")
    reg = make(200)
    reg["y"] = [i * 0.37 for i in range(200)]
    with pytest.raises(DataProbeError, match="continue"):
        validate_dataset(reg, "y")
    rare = make()
    rare.loc[:1, "y"] = 9
    with pytest.raises(DataProbeError, match="moins de"):
        validate_dataset(rare, "y")
