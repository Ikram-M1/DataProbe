"""Jeux de démonstration (fournis avec scikit-learn : aucun téléchargement)."""
from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_classification

DEMOS = {
    "Cancer du sein (569 lignes, 30 variables)": "cancer",
    "Vin (178 lignes, 13 variables, 3 classes)": "wine",
    "Synthétique (2 000 lignes, 15 variables)": "synthetic",
    "Iris (150 lignes, 4 variables, 3 classes)": "iris",
}
TARGET = "cible"


def load_demo(key: str) -> pd.DataFrame:
    if key == "cancer":
        bunch = load_breast_cancer(as_frame=True)
    elif key == "wine":
        bunch = load_wine(as_frame=True)
    elif key == "iris":
        bunch = load_iris(as_frame=True)
    elif key == "synthetic":
        X, y = make_classification(
            n_samples=2000,
            n_features=15,
            n_informative=8,
            n_redundant=2,
            class_sep=1.2,
            flip_y=0.0,
            random_state=0,
        )
        df = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(X.shape[1])])
        df[TARGET] = y
        return df
    else:
        raise KeyError(key)
    df = bunch.frame.copy()
    df = df.rename(columns={"target": TARGET})
    return df
