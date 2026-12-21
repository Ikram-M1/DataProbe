"""DataProbe : interface Streamlit. Lancer avec `streamlit run app.py`."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent / "src"))

from dataprobe import (  # noqa: E402
    AuditParams,
    DataProbeError,
    apply_cleaning,
    build_report,
    detection_report,
    evaluate_cleaning,
    inject_problems,
    load_csv,
    run_audit,
    validate_dataset,
)
from dataprobe import detectors as D  # noqa: E402
from dataprobe.datasets import DEMOS, TARGET, load_demo  # noqa: E402

st.set_page_config(page_title="DataProbe", page_icon="🔎", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    div[data-testid="stMetric"] {background:#f6f8fb; border:1px solid #e3e8ef;
        border-radius:10px; padding:12px 16px;}
    .dp-sub {color:#5b6675; margin-top:-0.6rem; margin-bottom:1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

ISSUE_ORDER = [D.LEAKAGE, D.LABEL, D.CONFLICT, D.OUTLIER, D.DUPLICATE, D.NEAR_DUPLICATE]
ISSUE_HELP = {
    D.LEAKAGE: "Colonnes qui prédisent la cible presque à elles seules ; action : supprimer la colonne.",
    D.LABEL: "Lignes dont l'étiquette contredit fortement un modèle validé en croisé.",
    D.CONFLICT: "Lignes identiques en caractéristiques mais étiquetées différemment.",
    D.OUTLIER: "Lignes atypiques (Isolation Forest et valeurs extrêmes).",
    D.DUPLICATE: "Copies exactes d'une ligne précédente ; la première occurrence est conservée.",
    D.NEAR_DUPLICATE: "Lignes quasi identiques à une ligne précédente, avec la même étiquette.",
}

DEFAULTS = {
    "df": None,
    "target": None,
    "source_name": None,
    "test_df": None,
    "truth": None,
    "load_notes": [],
    "audit": None,
    "audit_version": 0,
    "cleaning": None,
    "evaluation": None,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def guess_target_index(columns: list[str]) -> int:
    """Colonne cible proposée par défaut : un nom usuel s'il existe, sinon la dernière."""
    usual = ("cible", "target", "class", "classe", "label", "etiquette", "étiquette", "y")
    for i, name in enumerate(columns):
        if name.strip().lower() in usual:
            return i
    return len(columns) - 1


def reset_downstream() -> None:
    for key in ("audit", "cleaning", "evaluation"):
        st.session_state[key] = None
    st.session_state["audit_version"] += 1


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.title("🔎 DataProbe")
    st.caption("Audit intelligent de jeux de données de classification")
    source = st.radio(
        "Source des données",
        ["Démonstration (erreurs injectées)", "Mon fichier CSV"],
        key="source_mode",
    )

    if source.startswith("Démo"):
        demo_label = st.selectbox("Jeu de données", list(DEMOS), key="demo_dataset")
        label_noise = st.slider("Étiquettes fausses (%)", 0, 30, 10, key="demo_noise") / 100
        outliers = st.slider("Valeurs aberrantes (%)", 0, 10, 2, key="demo_outliers") / 100
        duplicates = st.slider("Lignes dupliquées (%)", 0, 10, 3, key="demo_dups") / 100
        leak = st.checkbox("Ajouter une colonne qui fuit la cible", value=True, key="demo_leak")
        seed = st.number_input("Graine aléatoire", 0, 9999, 1, key="demo_seed")
        if st.button("Générer le jeu de démonstration", type="primary", key="btn_demo"):
            clean = load_demo(DEMOS[demo_label])
            train, test = train_test_split(
                clean, test_size=0.3, random_state=int(seed), stratify=clean[TARGET]
            )
            noisy, truth = inject_problems(
                train.reset_index(drop=True),
                TARGET,
                label_noise=label_noise,
                outlier_rate=outliers,
                duplicate_rate=duplicates,
                add_leak=leak,
                seed=int(seed),
            )
            valid, notes = validate_dataset(noisy, TARGET)
            st.session_state.update(
                df=valid,
                target=TARGET,
                source_name=f"démonstration : {demo_label}",
                test_df=test.reset_index(drop=True),
                truth=truth,
                load_notes=notes,
            )
            reset_downstream()
    else:
        uploaded = st.file_uploader("Fichier CSV", type=["csv", "txt"], key="upload")
        target_choice = None
        raw = None
        if uploaded is not None:
            try:
                raw = load_csv(uploaded)
                target_choice = st.selectbox(
                    "Colonne cible (classes à prédire)",
                    list(raw.columns),
                    index=guess_target_index(list(raw.columns)),
                    key="upload_target",
                )
            except DataProbeError as exc:
                st.error(str(exc))
        if st.button("Charger le fichier", type="primary", disabled=raw is None, key="btn_load"):
            try:
                valid, notes = validate_dataset(raw, target_choice)
            except DataProbeError as exc:
                st.error(str(exc))
            else:
                st.session_state.update(
                    df=valid,
                    target=target_choice,
                    source_name=uploaded.name,
                    test_df=None,
                    truth=None,
                    load_notes=notes,
                )
                reset_downstream()

    with st.expander("Réglages avancés"):
        contamination = st.slider("Part max. d'aberrations (Isolation Forest)", 0.005, 0.10, 0.02, 0.005, key="adv_cont")
        label_margin = st.slider("Écart minimal pour une étiquette suspecte", 0.1, 0.9, 0.30, 0.05, key="adv_margin")
        near_tol = st.slider("Tolérance des quasi-doublons", 0.02, 0.5, 0.10, 0.01, key="adv_near")
        leak_thr = st.slider("Seuil de fuite (exactitude équilibrée)", 0.90, 1.0, 0.98, 0.01, key="adv_leak")

df: pd.DataFrame | None = st.session_state["df"]
target: str | None = st.session_state["target"]
audit = st.session_state["audit"]

st.title("DataProbe")
st.markdown(
    '<p class="dp-sub">Charge un jeu de classification, repère ce qui dégrade le modèle, '
    "valide les corrections et mesure le gain.</p>",
    unsafe_allow_html=True,
)

tab_data, tab_audit, tab_fix, tab_result = st.tabs(
    ["1 · Données", "2 · Audit", "3 · Corrections", "4 · Résultats"]
)

# ------------------------------------------------------------------ 1. Données
with tab_data:
    if df is None:
        st.info("Choisis une source dans la barre latérale : génère une démonstration ou charge un CSV.")
    else:
        for note in st.session_state["load_notes"]:
            st.warning(note)
        st.subheader(f"Jeu chargé : {st.session_state['source_name']}")
        from dataprobe.profiling import profile_dataset

        prof = profile_dataset(df, target)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lignes", prof.n_rows)
        c2.metric("Variables", prof.n_features)
        c3.metric("Numériques / catégorielles", f"{prof.n_numeric} / {prof.n_categorical}")
        c4.metric("Valeurs manquantes", f"{prof.missing_pct} %")
        left, right = st.columns([1, 2])
        with left:
            st.markdown(f"**Répartition des classes** (cible : `{target}`)")
            st.bar_chart(prof.class_counts)
        with right:
            st.markdown("**Colonnes**")
            st.dataframe(prof.columns, hide_index=True, use_container_width=True)
        st.markdown("**Aperçu**")
        st.dataframe(df.head(20), use_container_width=True)
        if st.session_state["truth"] is not None:
            st.download_button(
                "Télécharger ce jeu de démonstration (CSV)",
                df.to_csv(index=False).encode("utf-8"),
                file_name="demo_jeu_abime.csv",
                mime="text/csv",
                key="dl_demo",
            )
            st.caption(
                "Un jeu de test propre est mis de côté (30 % des lignes d'origine) pour mesurer "
                "honnêtement le gain."
            )

# ------------------------------------------------------------------ 2. Audit
with tab_audit:
    if df is None:
        st.info("Charge d'abord des données (onglet 1).")
    else:
        if st.button("Lancer l'audit", type="primary", key="btn_audit"):
            params = AuditParams(
                contamination=contamination,
                label_margin=label_margin,
                near_tolerance=near_tol,
                leakage_threshold=leak_thr,
            )
            bar = st.progress(0.0, text="Démarrage")
            try:
                result = run_audit(
                    df, target, params, progress=lambda msg, f: bar.progress(f, text=msg)
                )
            except DataProbeError as exc:
                bar.empty()
                st.error(str(exc))
            else:
                bar.empty()
                st.session_state["audit"] = result
                st.session_state["cleaning"] = None
                st.session_state["evaluation"] = None
                st.session_state["audit_version"] += 1
                st.rerun()
        audit = st.session_state["audit"]
        if audit is None:
            st.info("Clique sur « Lancer l'audit » pour exécuter les détecteurs.")
        else:
            st.subheader("Score de qualité")
            m = st.columns(4)
            m[0].metric("Score global", f"{audit.quality_score} / 100")
            m[1].metric("Lignes signalées", audit.n_flagged_rows)
            m[2].metric("Problèmes listés", len(audit.issues))
            m[3].metric("Déséquilibre", audit.imbalance["level"])
            st.caption(
                "Score heuristique : 100 × (1 − part de lignes signalées), moins 10 points par "
                "colonne en fuite et 5 si le déséquilibre est sévère."
            )
            for note in audit.notes:
                st.info(note)
            counts = audit.counts()
            if counts:
                st.dataframe(
                    pd.DataFrame(
                        [{"Type": t, "Nombre": counts.get(t, 0), "Description": ISSUE_HELP[t]} for t in ISSUE_ORDER if counts.get(t, 0)]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.success("Aucun problème détecté avec les réglages actuels.")
            level = audit.imbalance["level"]
            (st.warning if level != "faible" else st.success)(
                f"**Déséquilibre {level}.** {audit.imbalance['message']}"
            )
            if st.session_state["truth"] is not None:
                st.subheader("Qualité de la détection (erreurs injectées connues)")
                st.dataframe(
                    detection_report(audit.issues, st.session_state["truth"]),
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption(
                    "La précision est pessimiste : une anomalie naturelle du jeu d'origine "
                    "compte comme fausse alerte."
                )

# ------------------------------------------------------------------ 3. Corrections
accepted: list[int] = []
with tab_fix:
    audit = st.session_state["audit"]
    if audit is None:
        st.info("Lance d'abord l'audit (onglet 2).")
    elif audit.issues.empty:
        st.success("Rien à corriger.")
    else:
        st.markdown(
            "Coche ce que tu veux corriger. **Rien n'est modifié tant que tu n'as pas cliqué sur "
            "« Appliquer ».** Les problèmes sont triés par priorité (impact × score)."
        )
        version = st.session_state["audit_version"]
        for kind in ISSUE_ORDER:
            sub = audit.issues[audit.issues["type"] == kind]
            if sub.empty:
                continue
            with st.expander(f"{kind} · {len(sub)}", expanded=kind in (D.LEAKAGE, D.LABEL)):
                st.caption(ISSUE_HELP[kind])
                view = pd.DataFrame(
                    {
                        "Appliquer": True,
                        "Ligne CSV": sub["row"].map(lambda r: None if pd.isna(r) else int(r) + 2),
                        "Colonne": sub["column"],
                        "Score": sub["score"],
                        "Explication": sub["reason"],
                    },
                    index=sub["issue_id"],
                )
                if kind == D.LEAKAGE:
                    view = view.drop(columns=["Ligne CSV"])
                else:
                    view = view.drop(columns=["Colonne"]) if kind != D.OUTLIER else view
                edited = st.data_editor(
                    view,
                    hide_index=True,
                    use_container_width=True,
                    disabled=[c for c in view.columns if c != "Appliquer"],
                    column_config={
                        "Score": st.column_config.NumberColumn(format="%.2f"),
                        "Explication": st.column_config.TextColumn(width="large"),
                    },
                    key=f"editor_{kind}_{version}",
                )
                accepted += [int(i) for i in edited.index[edited["Appliquer"]]]
        st.divider()
        st.write(f"**{len(accepted)}** correction(s) sélectionnée(s) sur {len(audit.issues)}.")
        if st.button("Appliquer les corrections et mesurer le gain", type="primary", key="btn_apply"):
            if not accepted:
                st.warning("Aucune correction sélectionnée.")
            else:
                try:
                    with st.spinner("Nettoyage puis entraînement des modèles avant/après…"):
                        cleaning = apply_cleaning(st.session_state["df"], audit, accepted)
                        evaluation = evaluate_cleaning(
                            st.session_state["df"],
                            cleaning.df_clean,
                            audit.target,
                            test_df=st.session_state["test_df"],
                            dropped_columns=cleaning.dropped_columns,
                        )
                except DataProbeError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["cleaning"] = cleaning
                    st.session_state["evaluation"] = evaluation
                    st.success("Corrections appliquées : consulte l'onglet 4 · Résultats.")

# ------------------------------------------------------------------ 4. Résultats
with tab_result:
    cleaning = st.session_state["cleaning"]
    evaluation = st.session_state["evaluation"]
    audit = st.session_state["audit"]
    if cleaning is None or evaluation is None:
        st.info("Applique des corrections (onglet 3) pour voir le résultat.")
    else:
        st.subheader("Comparaison avant / après")
        acc, f1 = evaluation["accuracy"], evaluation["f1_macro"]
        c1, c2 = st.columns(2)
        if evaluation["dropped_columns"]:
            ref_acc, ref_f1 = acc["avant_sans_colonnes"]["mean"], f1["avant_sans_colonnes"]["mean"]
            ref_name = "avant, sans la colonne supprimée"
        else:
            ref_acc, ref_f1, ref_name = acc["avant"]["mean"], f1["avant"]["mean"], "avant"
        c1.metric(
            "Exactitude (après)",
            f"{acc['après']['mean']:.3f}",
            f"{acc['après']['mean'] - ref_acc:+.3f} ({ref_name} : {ref_acc:.3f})",
        )
        c2.metric(
            "F1 macro (après)",
            f"{f1['après']['mean']:.3f}",
            f"{f1['après']['mean'] - ref_f1:+.3f} ({ref_name} : {ref_f1:.3f})",
        )
        chart = {
            "Avant": [acc["avant"]["mean"], f1["avant"]["mean"]],
            "Après": [acc["après"]["mean"], f1["après"]["mean"]],
        }
        if evaluation["dropped_columns"]:
            chart = {
                "Avant": chart["Avant"],
                "Avant, sans la colonne supprimée": [
                    acc["avant_sans_colonnes"]["mean"],
                    f1["avant_sans_colonnes"]["mean"],
                ],
                "Après": chart["Après"],
            }
            st.warning(
                "Une colonne en fuite a été supprimée : le score « Avant » est gonflé tant que "
                "cette colonne est présente dans le jeu de test, alors qu'elle serait absente en "
                "situation réelle. Compare plutôt « Après » à « Avant, sans la colonne supprimée » "
                f"(effet du seul nettoyage des lignes : {acc['delta_lignes']:+.3f} d'exactitude, "
                f"{f1['delta_lignes']:+.3f} de F1 macro)."
            )
        st.bar_chart(pd.DataFrame(chart, index=["Exactitude", "F1 macro"]), stack=False)
        st.caption(
            f"Protocole : {evaluation['protocol']}. Moyenne de {evaluation['n_repeats']} "
            "répétitions, random forest (200 arbres). Le jeu de test n'est jamais nettoyé ; "
            "ses étiquettes peuvent donc rester bruitées si tu importes ton propre fichier."
        )
        st.info(cleaning.summary())
        if cleaning.dropped_columns:
            st.write("Colonnes supprimées : " + ", ".join(f"`{c}`" for c in cleaning.dropped_columns))
        detection = None
        if st.session_state["truth"] is not None:
            detection = detection_report(audit.issues, st.session_state["truth"])
        st.subheader("Exports")
        d1, d2 = st.columns(2)
        d1.download_button(
            "Télécharger le CSV nettoyé",
            cleaning.df_clean.to_csv(index=False).encode("utf-8"),
            file_name="jeu_nettoye.csv",
            mime="text/csv",
            key="dl_csv",
        )
        d2.download_button(
            "Télécharger le rapport (Markdown)",
            build_report(
                audit,
                cleaning,
                evaluation,
                source_name=st.session_state["source_name"],
                detection=detection,
            ).encode("utf-8"),
            file_name="rapport_dataprobe.md",
            mime="text/markdown",
            key="dl_report",
        )
