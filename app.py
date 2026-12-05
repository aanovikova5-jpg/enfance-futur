# Application Streamlit : "Dis-moi ton enfance et je te dirai ton futur"
# Lancer dans le terminal :  streamlit run app.py
# Elle relit le réseau sauvegardé par le notebook (dossier modele_app/).
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from torch import nn

DOSSIER = Path(__file__).resolve().parent / "modele_app"

st.set_page_config(page_title="Enfance → Futur", page_icon="🔮", layout="centered")

LIBELLES = {
    "y_riche": "Niveau de vie élevé (top 25 % des revenus)",
    "y_heureux": "Bien-être élevé (top 25 %, faible détresse)",
    "y_delinquance": "Démêlés judiciaires déclarés",
    "y_sante": "Excellente santé perçue (top 25 %)",
}

# nom de la colonne -> (question posée, type, réglages)
QUESTIONS = {
    "homme": ("Sexe à la naissance", "choix", {"Femme": 0, "Homme": 1}),
    "age": ("Âge à l'époque (ans)", "curseur", (11, 19, 15, 1)),
    "etudes_mere": ("Niveau d'études de la mère (1 = primaire ... 9 = études supérieures longues)", "curseur", (1, 9, 5, 1)),
    "etudes_pere": ("Niveau d'études du père (1 à 9)", "curseur", (1, 9, 5, 1)),
    "revenu_parents_k": ("Revenu annuel du foyer (milliers de $)", "curseur", (0, 250, 50, 5)),
    "notes": ("Moyenne scolaire (1 = très faible ... 4 = A)", "curseur", (1.0, 4.0, 2.8, 0.1)),
    "appartenance_ecole": ("Sentiment d'appartenance à l'école (1 à 5)", "curseur", (1.0, 5.0, 3.5, 0.1)),
    "proximite_parents": ("Proximité avec ses parents (1 à 5)", "curseur", (1.0, 5.0, 4.0, 0.1)),
    "detresse": ("Coups de blues (0 = jamais ... 3 = presque tout le temps)", "curseur", (0.0, 3.0, 0.5, 0.1)),
    "actes_delinquants": ("Types d'actes délinquants commis dans l'année (sur 7)", "curseur", (0, 7, 0, 1)),
    "a_fume": ("A déjà essayé de fumer", "choix", {"Non": 0, "Oui": 1}),
    "jours_fume_30j": ("Jours où il / elle a fumé sur les 30 derniers jours", "curseur", (0, 30, 0, 1)),
    "a_bu_alcool": ("A déjà bu de l'alcool (plus qu'une gorgée)", "choix", {"Non": 0, "Oui": 1}),
    "sante": ("Santé perçue (1 = mauvaise ... 5 = excellente)", "curseur", (1, 5, 4, 1)),
    "parents_au_foyer": ("Figures parentales vivant au foyer", "choix", {"Deux": 2, "Une seule": 1, "Aucune": 0}),
    "urbain": ("Lieu d'habitation", "choix", {"Urbain": 1, "Non urbain": 0}),
}


@st.cache_resource(show_spinner=False)
def charger():
    infos = json.loads((DOSSIER / "infos.json").read_text(encoding="utf-8"))
    n_cachees = infos["neurones_caches"]
    model = nn.Sequential(nn.Linear(infos["n_entrees"], n_cachees), nn.ReLU(),
                          nn.Linear(n_cachees, len(infos["sorties"])))
    model.load_state_dict(torch.load(DOSSIER / "reseau.pt", map_location="cpu", weights_only=True))
    model.eval()
    return infos, model


st.title("🔮 Dis-moi ton enfance et je te dirai ton futur")
st.warning("**Ceci n'est pas une prédiction de destin.** Ce sont des probabilités statistiques "
           "calculées par un petit réseau de neurones à partir de corrélations observées dans l'étude "
           "Add Health. Elles décrivent des tendances de groupe, pas ton avenir, et ne doivent servir "
           "à aucune décision.", icon="⚠️")

if not (DOSSIER / "reseau.pt").exists():
    st.error("Réseau introuvable. Exécute d'abord le notebook jusqu'à la dernière section, "
             "puis relance l'application.")
    st.stop()

infos, model = charger()

st.subheader("Ton enfance / ton adolescence")
with st.form("formulaire"):
    valeurs = {}
    for nom in infos["colonnes"]:
        question, genre, reglages = QUESTIONS[nom]
        if genre == "curseur":
            mini, maxi, defaut, pas = reglages
            valeurs[nom] = st.slider(question, min_value=mini, max_value=maxi, value=defaut, step=pas)
        else:
            choix = st.radio(question, list(reglages), horizontal=True)
            valeurs[nom] = reglages[choix]
    envoye = st.form_submit_button("Calculer mes probabilités à ~30 ans", type="primary")

if envoye:
    ligne = np.array([valeurs[c] for c in infos["colonnes"]], dtype=float)
    moyenne = np.array([infos["moyenne"][c] for c in infos["colonnes"]])
    ecart = np.array([infos["ecart"][c] for c in infos["colonnes"]])
    entree = torch.tensor((ligne - moyenne) / ecart, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        probas = torch.sigmoid(model(entree)).squeeze().numpy()    # logit -> probabilité

    st.subheader("Probabilités estimées à ~30 ans")
    colonnes = st.columns(2)
    for i, sortie in enumerate(infos["sorties"]):
        p, base = float(probas[i]), infos["moyenne_sorties"][sortie]
        with colonnes[i % 2]:
            with st.container(border=True):
                st.markdown(f"**{LIBELLES.get(sortie, sortie)}**")
                st.metric("Probabilité", f"{p * 100:.1f} %",
                          delta=f"{(p - base) * 100:+.1f} pts vs moyenne ({base * 100:.0f} %)",
                          delta_color="off")
                st.progress(min(max(p, 0.0), 1.0))
                st.caption(f"Pouvoir prédictif du réseau (AUC test) : {infos['auc_reseau'][sortie]:.2f}")

    with st.expander("Comment lire ces résultats ?"):
        st.markdown(
            "- Une AUC proche de **0,5** = hasard ; entre **0,6 et 0,7** = tendance modeste.\n"
            "- L'écart à la moyenne est plus parlant que le pourcentage brut.\n"
            "- Corrélation ≠ causalité : la chance, l'environnement et les événements de vie "
            "ne sont pas dans le modèle.\n"
            "- Les données viennent d'un échantillon américain des années 1990 : à ne pas "
            "transposer tel quel à aujourd'hui.")
else:
    st.caption("Remplis le formulaire puis clique sur le bouton pour voir les probabilités.")
