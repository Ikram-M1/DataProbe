# Guide d'utilisation et scénario de démonstration

## Guide d'utilisation

**Format attendu du CSV.** Une ligne d'en-tête, une ligne par exemple, une colonne cible (la classe à prédire) et au moins une colonne de caractéristiques. Séparateur virgule, point-virgule, tabulation ou barre verticale ; encodage UTF-8 ou Latin-1. Entre 30 et 20 000 lignes, 2 à 50 classes, au moins 3 exemples par classe.

**Étapes.**

1. *Mon fichier CSV* : dépose le fichier, vérifie la colonne cible proposée (un nom usuel comme `cible`, `target`, `label`, sinon la dernière colonne), puis *Charger le fichier*.
2. Onglet **2 · Audit** : *Lancer l'audit*. Lis le score de qualité et le tableau des problèmes.
3. Onglet **3 · Corrections** : chaque type de problème est un tableau. La colonne *Ligne CSV* donne le numéro de ligne dans ton fichier (en-tête = ligne 1). Décoche ce que tu veux garder. Les explications disent pourquoi une ligne est suspecte.
4. *Appliquer les corrections et mesurer le gain*.
5. Onglet **4 · Résultats** : lis la comparaison, puis télécharge le CSV nettoyé et le rapport.

**Réglages avancés** (barre latérale) : part maximale d'aberrations, écart minimal pour une étiquette suspecte, tolérance des quasi-doublons, seuil de fuite. Augmenter un seuil rend le détecteur plus prudent.

**Lire le résultat avec prudence.** Une amélioration faible, voire nulle, est un résultat normal : un modèle robuste au bruit n'a pas toujours besoin de données plus propres. Une colonne en fuite supprimée fait baisser le score « avant/après » brut dans le mode import, car le jeu de test contient aussi la fuite ; c'est la comparaison « avant, sans la colonne supprimée » qui isole l'effet du nettoyage.

## Scénario de démonstration (5 à 7 minutes)

Préparation : `streamlit run app.py`.

1. **Le problème (30 s).** « Un modèle ne vaut que ce que valent ses données, et personne ne relit des milliers de lignes. »
2. **Génération (30 s).** Barre latérale, *Démonstration*, cancer du sein, 10 % d'étiquettes fausses, colonne en fuite cochée, graine 1, *Générer*. Montre l'onglet Données : 410 lignes, 30 variables, jeu de test propre mis de côté. « J'ai abîmé un jeu connu, donc je connais toutes les erreurs. »
3. **Audit (1 min).** Onglet Audit, *Lancer l'audit*. Résultat attendu avec ces réglages : 1 colonne en fuite, 28 étiquettes suspectes, 20 valeurs aberrantes, 6 doublons exacts, 6 quasi-doublons. Le tableau de détection donne : 28 étiquettes fausses retrouvées sur 40 (précision 1,00), 8 aberrations sur 8, 12 doublons sur 12, la colonne en fuite retrouvée.
4. **Rôle de l'IA (1 min).** Explique qu'un modèle prédit chaque ligne sans l'avoir vue, que l'étiquette est suspecte quand le modèle la contredit avec confiance, et qu'une Isolation Forest isole les lignes atypiques. Ouvre une ligne d'explication.
5. **Validation humaine (1 min).** Onglet Corrections : décoche deux lignes pour montrer que tu gardes la main.
6. **Résultat (1 min).** *Appliquer*, onglet Résultats : F1 macro de 0,385 à 0,950. **Dis honnêtement** que ce gain vient de la colonne en fuite, indisponible en production ; l'avertissement de la page le dit aussi. Le nettoyage des lignes seul est neutre sur ce jeu (benchmark : gain faible, à peu près +0,05 au mieux).
7. **Import réel (1 min).** Recharge la page, *Mon fichier CSV*, `sample_data/cancer_abime.csv`, relance le parcours, télécharge le rapport.
8. **Limites (30 s).** Classification tabulaire seulement, suspects et non certitudes, gain dépendant du modèle.

Question probable du professeur : « Pourquoi le nettoyage n'améliore-t-il pas plus ? » Réponse : une random forest tolère 10 % de bruit ; le benchmark (`docs/RESULTATS.md`) montre un gain plus net sur Iris à 20 % de bruit (+0,053 de F1 macro), et la valeur de l'outil est aussi dans la détection mesurée et la détection de fuite.

## Utilisation en Python

```python
from dataprobe import load_csv, run_audit, apply_cleaning, evaluate_cleaning

df = load_csv("sample_data/cancer_abime.csv")
audit = run_audit(df, "cible")
print(audit.counts(), audit.quality_score)
cleaning = apply_cleaning(df, audit, audit.issues["issue_id"])
print(evaluate_cleaning(df, cleaning.df_clean, "cible", dropped_columns=cleaning.dropped_columns)["f1_macro"])
```
