# DataProbe

**Auditeur intelligent de jeux de données de classification.** Tu charges un CSV, tu choisis la colonne cible : DataProbe repère ce qui fait perdre de la précision à un modèle (étiquettes probablement fausses, valeurs aberrantes, doublons, colonnes qui « trichent », déséquilibre), explique chaque problème, te laisse accepter ou refuser chaque correction, puis compare les performances d'un même modèle avant et après nettoyage.

Projet universitaire en intelligence artificielle. Python, scikit-learn, Streamlit. **Aucune clé d'API, aucun service externe, aucun LLM.**

![Résultats](docs/img/4_resultats.png)

## Pourquoi de l'IA et pas des règles ?

Une règle ne peut pas dire qu'une étiquette est fausse ni qu'un point est étrange par rapport au reste. Les détecteurs reposent donc sur des modèles entraînés sur tes données :

| Détecteur | Méthode | Résultat |
|---|---|---|
| Étiquettes suspectes | Random forest en validation croisée, seuils par classe (principe de l'apprentissage « confiant ») | Lignes dont l'étiquette contredit fortement le modèle |
| Valeurs aberrantes | Isolation Forest + écart robuste (médiane/MAD) | Lignes atypiques, avec la valeur la plus extrême expliquée |
| Doublons | Empreintes de lignes (exacts, conflits d'étiquettes) + plus proche voisin (quasi-doublons) | Copies, quasi-copies, contradictions |
| Fuite de données | Arbre de décision par colonne en validation croisée | Colonnes qui prédisent presque seules la cible |
| Déséquilibre | Comptage des classes | Niveau et conseil (information, pas de correction automatique) |

## Installation

Prérequis : **Python 3.13** (version testée) et Git.

**1. Récupérer le projet** et se placer dans son dossier :

```
git clone <url-du-depot> dataprobe
cd dataprobe
```

**2. Créer un environnement virtuel et installer les dépendances.**

*Windows (PowerShell)*

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

- La première commande crée l'environnement `.venv` avec Python 3.13, même si plusieurs versions de Python sont installées.
- La seconde y installe Streamlit, pandas, NumPy et scikit-learn.
- On appelle directement le Python de l'environnement : il n'est pas nécessaire de l'« activer ».

*Linux et macOS*

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Lancement

*Windows (PowerShell)*

```powershell
$env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION = "python"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

La première ligne demande à une bibliothèque interne de Streamlit (protobuf) d'utiliser son implémentation Python ; elle n'a pas d'effet visible. Elle ne vaut que pour la fenêtre PowerShell en cours : à refaire dans chaque nouvelle fenêtre.

*Linux et macOS*

```bash
streamlit run app.py
```

Ouvre ensuite **http://localhost:8501** dans ton navigateur (il ne s'ouvre pas tout seul). `Ctrl+C` dans le terminal arrête l'application.

## Configuration

Aucun secret n'est nécessaire. Une seule variable facultative, décrite dans `.env.example` :

| Variable | Rôle | Défaut |
|---|---|---|
| `DATAPROBE_MAX_ROWS` | Nombre maximal de lignes accepté par l'audit | 20000 |

Exemple (Linux et macOS) : `DATAPROBE_MAX_ROWS=50000 streamlit run app.py`.
Exemple (Windows) : `$env:DATAPROBE_MAX_ROWS = "50000"` avant la commande de lancement.

## Utilisation

1. **Données.** Dans la barre latérale, choisis *Démonstration* (jeu propre abîmé par des erreurs injectées, avec jeu de test propre) ou *Mon fichier CSV* (choisis la colonne cible).
2. **Audit.** Clique sur *Lancer l'audit* : score de qualité, nombre de problèmes par type, déséquilibre. En démonstration, la qualité de la détection est mesurée contre les erreurs injectées.
3. **Corrections.** Chaque type de problème a son tableau : coche ou décoche chaque ligne. Rien n'est modifié avant le clic sur *Appliquer*.
4. **Résultats.** Comparaison avant/après (exactitude et F1 macro), export du CSV nettoyé et du rapport Markdown.

Un jeu d'exemple prêt à importer : `sample_data/cancer_abime.csv` (colonne cible : `cible`). Le guide détaillé et le scénario de démonstration sont dans [`docs/GUIDE_ET_DEMO.md`](docs/GUIDE_ET_DEMO.md).

## Résultats mesurés

Sur la démonstration par défaut (cancer du sein, 410 lignes d'entraînement, 10 % d'étiquettes fausses, 2 % d'aberrations, 3 % de doublons, une colonne en fuite) :

| Problème | Injectés | Retrouvés | Rappel | Précision |
|---|---|---|---|---|
| Étiquettes fausses | 40 | 28 | 0,70 | 1,00 |
| Valeurs aberrantes | 8 | 8 | 1,00 | 0,40 |
| Doublons | 12 | 12 | 1,00 | 1,00 |
| Colonne en fuite | 1 | 1 | 1,00 | 1,00 |

Le F1 macro sur un jeu de test propre passe de 0,385 à 0,950, **mais tout ce gain vient de la suppression de la colonne en fuite** : sans elle, le nettoyage des lignes seul ne change pas le score sur ce cas. C'est cohérent avec le benchmark sur 4 jeux et 5 graines ([`docs/RESULTATS.md`](docs/RESULTATS.md)) : la détection est solide (rappel des étiquettes fausses de 0,67 à 0,81, précision de 0,82 à 0,98), mais le gain du seul nettoyage des lignes est faible (de −0,004 à +0,053 de F1 macro selon le jeu), car une random forest tolère déjà bien le bruit d'étiquettes. Le gain le plus net s'observe sur le petit jeu Iris à 20 % de bruit.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q                 # tests : détecteurs, pipeline, interface Streamlit
python scripts/benchmark.py         # régénère docs/RESULTATS.md (environ 5 minutes)
```

Test de bout en bout dans un vrai navigateur (régénère les captures de `docs/img/`) :

```bash
pip install playwright && playwright install chromium
streamlit run app.py --server.port 8765 &
python scripts/e2e_browser.py
```

## Structure du dépôt

```
app.py                     Interface Streamlit
src/dataprobe/
  preprocess.py            Lecture CSV, validation, encodage
  profiling.py             Profil du jeu
  detectors.py             Les cinq détecteurs
  audit.py                 Orchestration, priorisation, score de qualité
  cleaning.py              Application des corrections acceptées
  evaluation.py            Comparaison avant/après, qualité de détection
  injection.py             Injection d'erreurs connues (démonstration, benchmark)
  datasets.py              Jeux de démonstration (fournis avec scikit-learn)
  report.py                Rapport Markdown
tests/                     Tests pytest
scripts/                   Benchmark, génération du CSV d'exemple, test navigateur
sample_data/               CSV d'exemple
docs/                      Documentation technique, guide, résultats, captures
```

## Limites

- Classification tabulaire uniquement (colonnes numériques et catégorielles), 20 000 lignes maximum par défaut.
- Les détecteurs signalent des **suspects**, pas des certitudes : la validation humaine est le principe du produit. Une anomalie naturelle peut être signalée à tort.
- Le gain avant/après dépend du jeu et du modèle : il peut être faible ou négatif. Le rapport l'affiche tel quel.
- Les seuils (réglages avancés) sont des valeurs par défaut raisonnables, pas des valeurs optimales pour tous les jeux.
- Le score de qualité est une heuristique de lecture, pas une mesure normalisée.
- Le dépôt n'a pas été publié sur GitHub par l'auteur de ce code : voir « Publication » ci-dessous.

## Publication sur GitHub

```bash
git init && git add . && git commit -m "DataProbe v1.0"
git branch -M main
git remote add origin https://github.com/<ton-compte>/dataprobe.git
git push -u origin main
```

Vérifie avant le push qu'aucun fichier `.env` n'est suivi (`git status`). Le `.gitignore` l'exclut déjà.
