"""Génère sample_data/cancer_abime.csv : jeu du cancer du sein abîmé (erreurs injectées).

Usage : python scripts/make_demo_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import train_test_split  # noqa: E402

from dataprobe.datasets import TARGET, load_demo  # noqa: E402
from dataprobe.injection import inject_problems  # noqa: E402

clean = load_demo("cancer")
train, _ = train_test_split(clean, test_size=0.3, random_state=0, stratify=clean[TARGET])
noisy, truth = inject_problems(
    train.reset_index(drop=True), TARGET, label_noise=0.10, outlier_rate=0.02,
    duplicate_rate=0.03, add_leak=True, seed=1,
)
out = ROOT / "sample_data" / "cancer_abime.csv"
noisy.to_csv(out, index=False)
print(f"{out} écrit : {len(noisy)} lignes, cible = '{TARGET}'")
print({k: (len(v) if isinstance(v, list) else v) for k, v in truth.items()})
