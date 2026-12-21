"""Test de bout en bout dans un vrai navigateur (Playwright) + captures d'écran.

Prérequis : pip install playwright && playwright install chromium
Lancer l'application d'abord : streamlit run app.py --server.port 8765
Usage : python scripts/e2e_browser.py [url]
"""
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8765"
ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.goto(URL)
    page.get_by_role("button", name="Générer le jeu de démonstration").click()
    expect(page.get_by_text("Jeu chargé")).to_be_visible(timeout=60000)
    page.screenshot(path=str(IMG / "1_donnees.png"))

    page.get_by_role("tab", name="2 · Audit").click()
    page.get_by_role("button", name="Lancer l'audit").click()
    expect(page.get_by_text("Score de qualité")).to_be_visible(timeout=120000)
    page.screenshot(path=str(IMG / "2_audit.png"), full_page=True)

    page.get_by_role("tab", name="3 · Corrections").click()
    expect(page.get_by_text("Coche ce que tu veux corriger")).to_be_visible()
    page.screenshot(path=str(IMG / "3_corrections.png"), full_page=True)
    page.get_by_role("button", name="Appliquer les corrections et mesurer le gain").click()
    expect(page.get_by_text("Corrections appliquées")).to_be_visible(timeout=180000)

    page.get_by_role("tab", name="4 · Résultats").click()
    expect(page.get_by_text("Comparaison avant / après")).to_be_visible()
    page.screenshot(path=str(IMG / "4_resultats.png"), full_page=True)
    with page.expect_download() as dl:
        page.get_by_role("button", name="Télécharger le CSV nettoyé").click()
    print("CSV nettoyé téléchargé :", dl.value.suggested_filename)
    with page.expect_download() as dl:
        page.get_by_role("button", name="Télécharger le rapport (Markdown)").click()
    print("Rapport téléchargé :", dl.value.suggested_filename)

    # Parcours 2 : import d'un vrai fichier CSV
    page.reload()
    page.get_by_text("Mon fichier CSV").click()
    page.locator('input[type="file"]').set_input_files(str(ROOT / "sample_data" / "cancer_abime.csv"))
    page.get_by_role("button", name="Charger le fichier").click()
    expect(page.get_by_text("Jeu chargé : cancer_abime.csv")).to_be_visible(timeout=60000)
    page.get_by_role("tab", name="2 · Audit").click()
    page.get_by_role("button", name="Lancer l'audit").click()
    expect(page.get_by_text("Score de qualité")).to_be_visible(timeout=120000)
    page.get_by_role("tab", name="3 · Corrections").click()
    page.get_by_role("button", name="Appliquer les corrections et mesurer le gain").click()
    expect(page.get_by_text("Corrections appliquées")).to_be_visible(timeout=180000)
    page.get_by_role("tab", name="4 · Résultats").click()
    expect(page.get_by_text("réservées, non nettoyées")).to_be_visible()
    page.screenshot(path=str(IMG / "5_resultats_csv.png"), full_page=True)
    print("Parcours import CSV : OK")
    browser.close()
print("E2E OK : captures dans", IMG)
