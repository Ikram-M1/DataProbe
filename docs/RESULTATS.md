# Résultats du benchmark

Moyennes sur 5 graines. Injection : étiquettes fausses (10 % ou 20 %), 2 % d'aberrations, 3 % de doublons. Test propre = 30 % des lignes d'origine. Toutes les corrections proposées sont acceptées. Modèle d'évaluation : random forest, 200 arbres.

| jeu | bruit | rappel_étiquettes | précision_étiquettes | rappel_aberrations | rappel_doublons | f1_avant | f1_après | acc_avant | acc_après | gain_f1 | gain_f1_écart_type |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cancer du sein | 10 % | 0.81 | 0.945 | 1.0 | 1.0 | 0.95 | 0.951 | 0.954 | 0.954 | 0.001 | 0.004 |
| Cancer du sein | 20 % | 0.735 | 0.948 | 1.0 | 1.0 | 0.926 | 0.934 | 0.931 | 0.938 | 0.008 | 0.008 |
| Iris | 10 % | 0.7 | 0.822 | 1.0 | 1.0 | 0.938 | 0.943 | 0.938 | 0.944 | 0.005 | 0.018 |
| Iris | 20 % | 0.705 | 0.838 | 1.0 | 1.0 | 0.881 | 0.934 | 0.881 | 0.935 | 0.053 | 0.041 |
| Synthétique | 10 % | 0.73 | 0.92 | 0.943 | 1.0 | 0.949 | 0.945 | 0.949 | 0.945 | -0.004 | 0.004 |
| Synthétique | 20 % | 0.713 | 0.925 | 0.957 | 1.0 | 0.938 | 0.943 | 0.938 | 0.943 | 0.005 | 0.004 |
| Vin | 10 % | 0.667 | 0.982 | 0.9 | 1.0 | 0.988 | 0.993 | 0.988 | 0.993 | 0.005 | 0.005 |
| Vin | 20 % | 0.712 | 0.951 | 1.0 | 1.0 | 0.972 | 0.973 | 0.972 | 0.973 | 0.001 | 0.014 |

La précision est pessimiste (une anomalie naturelle compte comme fausse alerte).
Généré par `python scripts/benchmark.py`.
