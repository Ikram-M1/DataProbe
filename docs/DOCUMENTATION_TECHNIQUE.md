# Documentation technique

## Architecture

```
Streamlit (app.py)
   │  appelle
   ▼
dataprobe.audit.run_audit ──► détecteurs (detectors.py) ──► liste de problèmes priorisée
   │                                                          │
   │                                          acceptation par l'utilisateur
   ▼                                                          ▼
dataprobe.cleaning.apply_cleaning  ──►  dataprobe.evaluation.evaluate_cleaning  ──►  report.py
```

L'interface ne contient aucune logique d'analyse : tout le calcul est dans le paquet `dataprobe`, testable sans Streamlit. L'état de la session (jeu chargé, audit, nettoyage, évaluation) est conservé dans `st.session_state`. Il n'y a pas de serveur séparé ni de base de données : un backend HTTP n'aurait ajouté que de la complexité.

## Flux de données

1. `load_csv` détecte l'encodage (UTF-8 puis Latin-1) et le séparateur. `validate_dataset` refuse les cas inexploitables avec un message clair : cible absente, moins de 30 lignes, plus de 20 000 lignes, une seule classe, plus de 50 classes (cible continue), classe de moins de 3 exemples. Les lignes sans cible sont ignorées et signalées.
2. `split_xy` sépare variables et cible (cible convertie en texte) et unifie les types.
3. `make_preprocessor` : médiane + standardisation pour les numériques, valeur la plus fréquente + one-hot (20 modalités maximum) pour les catégorielles.
4. `run_audit` exécute les détecteurs et construit un tableau de problèmes : `issue_id, type, row, column, score, priority, reason, action`.

## Détecteurs

- **Fuite (exécutée en premier).** Pour chaque colonne, un arbre de décision de profondeur 6 est évalué en validation croisée (3 plis, exactitude équilibrée). Seuil par défaut : 0,98. Les colonnes en fuite sont ensuite **écartées des autres détecteurs**, car une colonne qui recopie la cible masque les étiquettes fausses.
- **Étiquettes suspectes.** Une random forest (150 arbres) produit des probabilités hors échantillon par validation croisée stratifiée (5 plis au plus). Seuil par classe : confiance moyenne du modèle sur les lignes de cette classe. Une ligne est suspecte si une autre classe dépasse son seuil et dépasse la probabilité de l'étiquette d'au moins 0,30 (réglable). Le score est cet écart.
- **Valeurs aberrantes.** Les colonnes numériques sont centrées sur la médiane et mises à l'échelle par la MAD. Une ligne est candidate si l'Isolation Forest la classe parmi les 2 % plus anormales, ou si une valeur dépasse 12 écarts robustes ; elle n'est signalée que si une valeur dépasse 5 écarts robustes, ce qui permet d'expliquer l'alerte (colonne, valeur, écart). Le garde-fou « valeur extrême » existe parce qu'une seule colonne extrême se dilue dans une forêt de 30 colonnes (constaté lors des essais).
- **Doublons.** Empreintes de lignes (`hash_pandas_object`) : copies exactes (on garde la première), conflits (mêmes variables, étiquettes différentes). Quasi-doublons : plus proche voisin dans l'espace encodé ; signalé si la distance est inférieure à 10 % de la distance médiane au plus proche voisin et si l'étiquette est la même.
- **Déséquilibre.** Rapport majoritaire/minoritaire : sévère si ≥ 5:1 ou minorité < 10 %, modéré si ≥ 2:1. Information seulement.

**Priorité** = poids du type × score (fuite 1,0 ; étiquette 0,9 ; conflit 0,8 ; aberration 0,5 ; doublons 0,4). Ces poids sont une heuristique de tri, pas une mesure d'impact.

**Score de qualité** = 100 × (1 − part de lignes signalées) − 10 par colonne en fuite − 5 si déséquilibre sévère, borné entre 0 et 100.

## Évaluation avant/après

Un même modèle (random forest, 200 arbres) est entraîné sur les données brutes puis nettoyées, et testé sur des lignes **jamais nettoyées** :

- **Mode démonstration** : 30 % des lignes d'origine, propres, sont mises de côté avant l'injection d'erreurs. La colonne en fuite n'existe pas dans ce jeu de test (indisponible en production), ce qui montre le vrai coût d'une fuite.
- **Mode import CSV** : 25 % des lignes d'origine sont réservées (stratifiées), les deux modèles sont entraînés sur le reste et testés sur ces lignes, avec 3 découpages. Les étiquettes du test peuvent rester bruitées.

Quand une colonne en fuite est supprimée, une troisième mesure « avant, sans la colonne supprimée » isole l'effet du seul nettoyage des lignes, car le score « avant » est gonflé par la colonne en fuite si elle est aussi dans le jeu de test.

Les détecteurs sont évalués contre des erreurs injectées connues (`injection.py`, `detection_report`). La précision est pessimiste : une anomalie naturelle du jeu d'origine compte comme fausse alerte.

## Gestion des erreurs

Toute erreur attendue lève `DataProbeError` avec un message en français affiché tel quel dans l'interface (`st.error`). Cas couverts : fichier vide, une seule colonne, cible inconnue, trop peu de lignes, classes trop rares, cible continue, toutes les colonnes en fuite, plus aucune classe après nettoyage, jeu de test impossible à stratifier.

## Tests

47 tests `pytest` :

- `test_preprocess.py` : lecture CSV (Latin-1, point-virgule, fichiers vides) et validations ;
- `test_detectors.py` : chaque détecteur contre des erreurs injectées, absence de fausses alertes sur un jeu propre, colonnes honnêtes non signalées ;
- `test_pipeline.py` : audit complet, tri, nettoyage sélectif, évaluation avec et sans jeu de test externe, rapport, aller-retour CSV, colonnes catégorielles et valeurs manquantes ;
- `test_app.py` : parcours complet de l'interface avec `streamlit.testing` ;
- `test_sample_data.py` : lecture de chaque CSV de `sample_data/`, colonne cible, et correspondance avec le scénario annoncé (voir le README, section 7).

`scripts/e2e_browser.py` rejoue les deux parcours (démonstration et import CSV) dans Chromium et télécharge le CSV nettoyé et le rapport.

## Évolutions possibles (hors périmètre de la v1)

Régression, texte et images ; autres modèles d'évaluation au choix ; relabellisation proposée au lieu de la suppression ; reformulation des explications par un LLM (facultative).
