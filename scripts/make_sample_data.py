"""Génère les fichiers CSV de démonstration de sample_data/ (données synthétiques).

Chaque fichier a sa propre graine fixe : relancer le script avec les mêmes versions de
NumPy et pandas reproduit les mêmes fichiers. `cancer_abime.csv` est produit par un autre
script (`make_demo_data.py`) et n'est jamais touché ici.

Usage : python scripts/make_sample_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sample_data"


def pick(rng, values, p=None, n=1):
    return rng.choice(values, size=n, p=p)


def finalize(df: pd.DataFrame, rng, tags: pd.Series | None = None):
    """Mélange les lignes ; renvoie (df mélangé, vérité).

    La vérité associe chaque type de problème à une liste de groupes de positions de lignes
    (un groupe = les lignes liées : une copie et son original, par exemple). Les étiquettes
    ont la forme "type" (ligne seule) ou "type|numéro" (ligne appartenant à un groupe).
    """
    order = rng.permutation(len(df))
    out = df.iloc[order].reset_index(drop=True)
    if tags is None:
        return out, {}
    tagged = tags.iloc[order].reset_index(drop=True)
    groups: dict[str, dict[str, list[int]]] = {}
    for pos, tag in tagged.items():
        if tag:
            kind, _, gid = str(tag).partition("|")
            groups.setdefault(kind, {}).setdefault(gid or str(pos), []).append(int(pos))
    return out, {k: list(v.values()) for k, v in groups.items()}


# ---------------------------------------------------------------- 01 : crédit, binaire équilibré
def credit_binaire_equilibre():
    rng = np.random.default_rng(101)
    n = 600
    age = rng.integers(21, 71, n)
    revenu = np.round(rng.lognormal(7.85, 0.35, n), -1)
    anciennete = np.clip(np.round(rng.gamma(2.2, 3.0, n), 1), 0, age - 18)
    montant = np.round(rng.uniform(1500, 30000, n), -2)
    duree = pick(rng, [12, 24, 36, 48, 60, 84], n=n)
    endettement = np.round(np.clip(rng.beta(2.2, 6, n), 0.02, 0.65), 2)
    incidents = rng.poisson(0.6, n)
    situation = pick(rng, ["celibataire", "marie", "divorce"], [0.4, 0.5, 0.1], n)
    logement = pick(rng, ["locataire", "proprietaire", "heberge"], [0.5, 0.4, 0.1], n)
    contrat = pick(rng, ["CDI", "CDD", "independant", "fonctionnaire"], [0.55, 0.15, 0.15, 0.15], n)
    score = (
        1.1 * (np.log(revenu) - 7.85) / 0.35
        + 0.5 * (anciennete - 6) / 5
        - 1.0 * (endettement - 0.27) / 0.15
        - 0.9 * (incidents - 0.6)
        - 0.8 * (montant / (revenu * duree) - 0.6) / 0.5
        + 0.5 * (contrat == "CDI") + 0.6 * (contrat == "fonctionnaire") - 0.5 * (contrat == "CDD")
        + 0.3 * (logement == "proprietaire")
        + rng.normal(0, 0.35, n)
    )
    accord = np.where(score > np.median(score), "oui", "non")
    df = pd.DataFrame({
        "age": age, "revenu_mensuel_eur": revenu, "anciennete_emploi_ans": anciennete,
        "montant_credit_eur": montant, "duree_mois": duree, "taux_endettement": endettement,
        "nb_incidents_paiement": incidents, "situation_familiale": situation,
        "logement": logement, "type_contrat": contrat, "credit_accorde": accord,
    })
    return finalize(df, rng)[0], {}


# ---------------------------------------------------------------- 02 : orientation, multiclasse
def orientation_multiclasse():
    rng = np.random.default_rng(102)
    per = 120
    classes = ["Sciences", "Lettres", "Economie", "Arts"]
    means = {  # maths, physique, francais, histoire, anglais, arts, eco
        "Sciences": [15.5, 15.0, 11.0, 10.5, 12.0, 9.0, 11.0],
        "Lettres": [10.0, 9.5, 15.0, 15.0, 14.0, 12.0, 11.0],
        "Economie": [14.0, 11.0, 12.0, 12.0, 13.5, 9.5, 16.0],
        "Arts": [9.5, 9.0, 12.5, 12.0, 12.0, 16.5, 9.0],
    }
    names = ["note_maths", "note_physique", "note_francais", "note_histoire", "note_anglais",
             "note_arts_plastiques", "note_eco_sociales"]
    activites = ["sport", "musique", "theatre", "informatique", "aucune"]
    act_p = {
        "Sciences": [0.2, 0.1, 0.05, 0.45, 0.2], "Lettres": [0.15, 0.2, 0.3, 0.05, 0.3],
        "Economie": [0.3, 0.1, 0.1, 0.2, 0.3], "Arts": [0.1, 0.35, 0.3, 0.05, 0.2],
    }
    rows = []
    for c in classes:
        g = np.clip(rng.normal(means[c], 1.8, size=(per, 7)), 0, 20).round(1)
        d = pd.DataFrame(g, columns=names)
        d["heures_travail_semaine"] = np.clip(rng.normal(12 + 2 * (c == "Sciences"), 4, per), 1, 35).round(1)
        d["activite_extrascolaire"] = pick(rng, activites, act_p[c], per)
        d["etablissement"] = pick(rng, ["public", "prive"], [0.75, 0.25], per)
        d["filiere"] = c
        rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df, _ = finalize(df, rng)
    # Erreurs d'étiquettes volontaires : 6 % des lignes reçoivent une autre filière
    flipped = rng.choice(len(df), size=round(0.06 * len(df)), replace=False)
    for i in flipped:
        df.at[i, "filiere"] = rng.choice([c for c in classes if c != df.at[i, "filiere"]])
    return df, {"etiquettes_fausses": [[int(i)] for i in sorted(flipped)]}


# ---------------------------------------------------------------- 03 : fraude, déséquilibré
def fraude_desequilibre():
    rng = np.random.default_rng(103)
    n, n_fraud = 2000, 80
    y = np.array([1] * n_fraud + [0] * (n - n_fraud))
    f = y == 1
    montant = np.where(f, rng.lognormal(5.4, 0.9, n), rng.lognormal(3.9, 0.9, n)).round(2)
    heure = np.where(
        f & (rng.random(n) < 0.55), rng.integers(0, 6, n),
        np.clip(rng.normal(14, 4.5, n), 0, 23).astype(int),
    )
    canal = np.where(f, pick(rng, ["en_ligne", "magasin", "distributeur"], [0.7, 0.15, 0.15], n),
                     pick(rng, ["en_ligne", "magasin", "distributeur"], [0.3, 0.55, 0.15], n))
    pays = np.where(f, pick(rng, ["FR", "ES", "DE", "IT", "autre"], [0.3, 0.1, 0.1, 0.1, 0.4], n),
                    pick(rng, ["FR", "ES", "DE", "IT", "autre"], [0.82, 0.05, 0.05, 0.04, 0.04], n))
    carte = pick(rng, ["debit", "credit", "prepayee"], [0.6, 0.3, 0.1], n)
    dist = np.where(f, rng.gamma(2.0, 120, n), rng.gamma(1.6, 12, n)).round(1)
    nb24 = np.where(f, rng.poisson(3.5, n) + 1, rng.poisson(0.8, n) + 1)
    anc = rng.integers(10, 4000, n)
    df = pd.DataFrame({
        "montant_eur": montant, "heure": heure, "canal": canal, "pays_transaction": pays,
        "type_carte": carte, "distance_domicile_km": dist, "nb_transactions_24h": nb24,
        "anciennete_compte_jours": anc, "fraude": np.where(f, "oui", "non"),
    })
    return finalize(df, rng)[0], {}


# ---------------------------------------------------------------- 04 : santé, valeurs manquantes
def sante_valeurs_manquantes():
    rng = np.random.default_rng(104)
    n = 500
    age = rng.integers(20, 85, n)
    sexe = pick(rng, ["F", "M"], n=n)
    imc = np.round(np.clip(rng.normal(26 + 0.03 * (age - 50), 4.5, n), 16, 48), 1)
    tension = np.round(np.clip(rng.normal(115 + 0.4 * (age - 50) + 0.6 * (imc - 26), 13, n), 85, 200))
    glycemie = np.round(np.clip(rng.normal(0.9 + 0.004 * (age - 50) + 0.01 * (imc - 26), 0.15, n), 0.6, 2.5), 2)
    chol = np.round(np.clip(rng.normal(1.9 + 0.004 * (age - 50), 0.35, n), 1.0, 3.5), 2)
    fc = np.round(np.clip(rng.normal(72, 9, n), 45, 120))
    fumeur = pick(rng, ["oui", "non"], [0.25, 0.75], n)
    activite = pick(rng, ["faible", "moyenne", "elevee"], [0.4, 0.4, 0.2], n)
    antecedents = pick(rng, ["oui", "non"], [0.3, 0.7], n)
    risk = (
        0.045 * (age - 50) + 0.08 * (imc - 26) + 0.03 * (tension - 120)
        + 3.0 * (glycemie - 0.95) + 1.0 * (chol - 1.9)
        + 0.6 * (fumeur == "oui") + 0.7 * (antecedents == "oui") - 0.5 * (activite == "elevee")
        + rng.normal(0, 0.9, n)
    )
    diag = np.where(risk > np.quantile(risk, 0.62), "malade", "sain")
    df = pd.DataFrame({
        "age": age, "sexe": sexe, "imc": imc, "tension_systolique": tension,
        "glycemie_g_l": glycemie, "cholesterol_g_l": chol, "frequence_cardiaque": fc,
        "fumeur": fumeur, "activite_physique": activite, "antecedents_familiaux": antecedents,
        "diagnostic": diag,
    })
    # Valeurs manquantes : taux différents selon les colonnes
    p_gly = 0.10 + 0.14 * (age < 40)  # davantage chez les jeunes : on dose moins la glycémie
    miss = {
        "glycemie_g_l": rng.random(n) < p_gly,
        "cholesterol_g_l": rng.random(n) < 0.12,
        "tension_systolique": rng.random(n) < 0.08,
        "imc": rng.random(n) < 0.05,
        "fumeur": rng.random(n) < 0.10,
        "activite_physique": rng.random(n) < 0.15,
    }
    for col, mask in miss.items():
        df.loc[mask, col] = np.nan
    return finalize(df, rng)[0], {}


# ---------------------------------------------------------------- 05 : immobilier, colonnes inutiles
def immobilier_colonnes_inutiles():
    rng = np.random.default_rng(105)
    n = 700
    quartiers = {"Centre": 4200, "Gare": 3300, "Universite": 3000, "Port": 3600,
                 "Residentiel": 3900, "Peripherie": 2400}
    quartier = pick(rng, list(quartiers), [0.2, 0.15, 0.15, 0.1, 0.2, 0.2], n)
    surface = np.round(np.clip(rng.gamma(6, 12, n), 18, 220), 1)
    pieces = np.clip(np.round(surface / 22 + rng.normal(0, 0.6, n)), 1, 8).astype(int)
    etage = rng.integers(0, 9, n)
    annee = rng.integers(1925, 2024, n)
    distance = np.round(np.clip(rng.gamma(2.0, 2.0, n), 0.1, 20), 1)
    etat = pick(rng, ["a_renover", "bon", "neuf"], [0.2, 0.55, 0.25], n)
    base = np.array([quartiers[q] for q in quartier])
    facteur_etat = np.select([etat == "a_renover", etat == "neuf"], [0.8, 1.15], 1.0)
    prix = surface * base * facteur_etat * (1 - 0.01 * np.clip(distance - 3, 0, 10)) * rng.lognormal(0, 0.07, n)
    t1, t2 = np.quantile(prix, [1 / 3, 2 / 3])
    cat = np.where(prix < t1, "abordable", np.where(prix < t2, "moyen", "eleve"))
    df = pd.DataFrame({
        "id_annonce": rng.permutation(np.arange(50000, 50000 + n)),
        "pays": "France",
        "surface_m2": surface,
        "surface_pieds2": np.round(surface * 10.7639, 1),
        "nb_pieces": pieces, "etage": etage, "annee_construction": annee,
        "distance_centre_km": distance, "quartier": quartier, "etat": etat,
        "prix_final_negocie_eur": np.round(prix, -3).astype(int),
        "categorie_prix": cat,
    })
    return finalize(df, rng)[0], {}


# ---------------------------------------------------------------- 06 : RH, mixte, ; et Latin-1
def rh_mixte_point_virgule():
    rng = np.random.default_rng(106)
    n = 900
    dep = pick(rng, ["Informatique", "Comptabilité", "Marketing", "Production", "Logistique",
                     "Ressources humaines"], [0.22, 0.12, 0.13, 0.25, 0.18, 0.10], n)
    niveau = pick(rng, ["junior", "confirmé", "senior", "manager"], [0.35, 0.35, 0.2, 0.1], n)
    etudes = pick(rng, ["Bac", "Licence", "Master", "Doctorat"], [0.2, 0.35, 0.38, 0.07], n)
    age = np.clip(rng.normal(37, 9, n), 22, 62).astype(int)
    anc = np.round(np.clip(rng.gamma(2.0, 3.0, n), 0, age - 20), 1)
    base_sal = np.select([niveau == "junior", niveau == "confirmé", niveau == "senior"], [28000, 36000, 46000], 60000)
    salaire = np.round(base_sal * rng.lognormal(0, 0.1, n) * (1 + 0.1 * (dep == "Informatique")), -2)
    evaluation = np.clip(np.round(rng.normal(3.3, 0.9, n)), 1, 5).astype(int)
    formations = rng.poisson(1.5, n)
    distance = np.round(np.clip(rng.gamma(2.0, 9, n), 0.5, 90), 1)
    teletravail = np.where(dep == "Production", 0, np.where(dep == "Logistique", rng.integers(0, 2, n), rng.integers(0, 5, n)))
    heures_sup = np.clip(np.round(rng.gamma(2.0, 4.0, n)), 0, 40).astype(int)
    transport = pick(rng, ["voiture", "transports en commun", "vélo", "à pied"], [0.5, 0.3, 0.1, 0.1], n)
    score = (
        -0.35 * anc - 0.0001 * (salaire - base_sal) * 3 - 0.55 * (evaluation - 3.3)
        + 0.06 * heures_sup + 0.03 * distance - 0.25 * teletravail + 0.2 * (niveau == "junior")
        + rng.normal(0, 1.0, n)
    )
    depart = np.where(score > np.quantile(score, 0.75), "oui", "non")
    df = pd.DataFrame({
        "département": dep, "niveau_poste": niveau, "niveau_études": etudes, "âge": age,
        "ancienneté_ans": anc, "salaire_annuel_eur": salaire, "évaluation_annuelle": evaluation,
        "nb_formations": formations, "distance_domicile_km": distance,
        "télétravail_jours": teletravail, "heures_sup_mois": heures_sup,
        "mode_transport": transport, "depart": depart,
    })
    tags = pd.Series([""] * n)
    # Quelques doublons d'export (même ligne exportée deux fois)
    src = rng.choice(n, size=6, replace=False)
    df = pd.concat([df, df.iloc[src]], ignore_index=True)
    tags = pd.concat([tags, pd.Series([""] * 6)], ignore_index=True).astype(object)
    for k, i in enumerate(src):  # l'original et sa copie forment un groupe
        tags.iloc[i] = tags.iloc[n + k] = f"doublons|{k}"
    out, truth = finalize(df, rng, tags)
    return out, truth


# ---------------------------------------------------------------- 07 : cas difficile
def cas_difficile():
    rng = np.random.default_rng(107)
    spec = {  # état : (effectif, température, vibration, pression)
        "normal": (85, (68, 6), (2.2, 0.6), (5.0, 0.4)),
        "degrade": (25, (74, 7), (3.0, 0.8), (4.8, 0.5)),
        "panne": (5, (80, 8), (3.8, 1.0), (4.5, 0.6)),
    }
    parts = []
    for etat, (k, t, v, p) in spec.items():
        parts.append(pd.DataFrame({
            "temperature_c": rng.normal(*t, k).round(1),
            "vibration_mm_s": np.clip(rng.normal(*v, k), 0.2, None).round(2),
            "pression_bar": rng.normal(*p, k).round(2),
            "heures_fonctionnement": rng.integers(200, 9000, k),
            "type_machine": pick(rng, ["A", "B", "C"], n=k),
            "operateur": pick(rng, ["Martin", "Benali", "Dubois", "Nguyen"], n=k),
            "niveau_huile": pick(rng, ["normal", "bas"], [0.8, 0.2], k),
            "etat_machine": etat,
        }))
    df = pd.concat(parts, ignore_index=True)
    tags = pd.Series([""] * len(df), dtype=object)
    # Valeurs manquantes
    for col, k in (("temperature_c", 6), ("vibration_mm_s", 8), ("niveau_huile", 10), ("operateur", 4)):
        df.loc[rng.choice(len(df), k, replace=False), col] = np.nan
    complete = df.index[df.notna().all(axis=1)].to_numpy()
    normal = [i for i in complete if df.at[i, "etat_machine"] == "normal"]
    # Deux erreurs de capteur
    for i, (col, val) in zip(rng.choice(normal, 2, replace=False), (("temperature_c", 850.0), ("vibration_mm_s", 95.0))):
        df.at[i, col] = val
        tags.at[i] = "valeurs_extremes"
    complete = [i for i in complete if not tags.at[i]]
    pool = list(rng.choice(complete, 7, replace=False))
    extra, extra_tags = [], []
    for k, i in enumerate(pool[:3]):  # doublons exacts
        extra.append(df.loc[i].copy()); extra_tags.append(f"doublons_exacts|{k}"); tags.at[i] = f"doublons_exacts|{k}"
    for k, i in enumerate(pool[3:5]):  # quasi-doublons : température décalée de 0,1
        r = df.loc[i].copy(); r["temperature_c"] = round(r["temperature_c"] + 0.1, 1)
        extra.append(r); extra_tags.append(f"quasi_doublons|{k}"); tags.at[i] = f"quasi_doublons|{k}"
    for k, i in enumerate(pool[5:7]):  # conflits : mêmes mesures, autre état
        r = df.loc[i].copy()
        r["etat_machine"] = "degrade" if r["etat_machine"] == "normal" else "normal"
        extra.append(r); extra_tags.append(f"conflits|{k}"); tags.at[i] = f"conflits|{k}"
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
    tags = pd.concat([tags, pd.Series(extra_tags, dtype=object)], ignore_index=True)
    return finalize(df, rng, tags)


FILES = {  # nom : (fonction, séparateur, encodage)
    "01_credit_binaire_equilibre.csv": (credit_binaire_equilibre, ",", "utf-8"),
    "02_orientation_multiclasse.csv": (orientation_multiclasse, ",", "utf-8"),
    "03_fraude_desequilibre.csv": (fraude_desequilibre, ",", "utf-8"),
    "04_sante_valeurs_manquantes.csv": (sante_valeurs_manquantes, ",", "utf-8"),
    "05_immobilier_colonnes_inutiles.csv": (immobilier_colonnes_inutiles, ",", "utf-8"),
    "06_rh_mixte_point_virgule.csv": (rh_mixte_point_virgule, ";", "latin-1"),
    "07_cas_difficile.csv": (cas_difficile, ",", "utf-8"),
}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, (fn, sep, enc) in FILES.items():
        df, truth = fn()
        df.to_csv(OUT / name, index=False, sep=sep, encoding=enc)
        print(f"{name}: {len(df)} lignes, {df.shape[1]} colonnes, cible = {df.columns[-1]!r}"
              + (f", vérité : { {k: len(v) for k, v in truth.items()} }" if truth else ""))


if __name__ == "__main__":
    sys.exit(main())
