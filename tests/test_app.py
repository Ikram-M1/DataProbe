"""Test d'intégration de l'interface avec le moteur de test officiel de Streamlit."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def click(at, key):
    next(b for b in at.button if b.key == key).click()
    return at.run(timeout=180)


def test_demo_flow_end_to_end():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    at = click(at, "btn_demo")
    assert not at.exception
    assert any("Jeu chargé" in s.value for s in at.subheader)
    at = click(at, "btn_audit")
    assert not at.exception
    assert at.session_state["audit"] is not None
    assert at.session_state["audit"].counts()
    at = click(at, "btn_apply")
    assert not at.exception
    ev = at.session_state["evaluation"]
    assert ev is not None and ev["f1_macro"]["delta"] > 0
    assert at.session_state["cleaning"].n_after < at.session_state["cleaning"].n_before
