import sys
from pathlib import Path

import pytest
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataprobe.datasets import TARGET, load_demo  # noqa: E402
from dataprobe.injection import inject_problems  # noqa: E402


@pytest.fixture(scope="session")
def clean_cancer():
    return load_demo("cancer")


@pytest.fixture(scope="session")
def scenario(clean_cancer):
    train, test = train_test_split(
        clean_cancer, test_size=0.3, random_state=0, stratify=clean_cancer[TARGET]
    )
    noisy, truth = inject_problems(
        train.reset_index(drop=True), TARGET, label_noise=0.10, add_leak=True, seed=1
    )
    return noisy, test.reset_index(drop=True), truth
