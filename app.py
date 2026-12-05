# Application Streamlit : « Dis-moi ton enfance et je te dirai ton futur »
# Lancer dans le terminal :  streamlit run app.py
# Elle relit le réseau sauvegardé par le notebook (dossier modele_app/).
#
# Les questions reprennent celles de la vague 1 d'Add Health, avec les mêmes codes
# et les mêmes calculs que le notebook (moyennes, inversions d'échelle, comptages) :
# le réseau reçoit exactement les mêmes 16 valeurs qu'à l'entraînement.
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from torch import nn

DOSSIER = Path(__file__).resolve().parent / "modele_app"

st.set_page_config(page_title="Enfance Futur", layout="centered")

SORTIES = {
    "y_riche": ("Niveau de vie élevé", "un revenu du foyer d'au moins 75 000 $ par an (le quart le plus aisé de l'étude, environ)"),
    "y_heureux": ("Bien-être élevé", "faire partie du groupe qui déclare le moins de détresse (environ le tiers le plus serein)"),
    "y_delinquance": ("Démêlés avec la justice", "avoir déjà été arrêté, condamné, mis à l'épreuve ou incarcéré"),
    "y_sante": ("Bonne santé perçue", "juger sa santé excellente ou très bonne"),
}

# ---------- Échelles Add Health (vague 1) : libellé -> code d'origine ----------
ETUDES = {  # H1RM1 / H1RF1 : 1 à 9
    "Collège ou moins": 1,
    "Lycée commencé, sans diplôme": 2,
    "Formation professionnelle à la place du lycée": 3,
    "Diplôme de fin de lycée (équivalent bac)": 4,
    "Équivalence du diplôme, obtenue plus tard": 5,
    "Formation professionnelle après le lycée": 6,
    "Études supérieures commencées, sans diplôme": 7,
    "Diplôme universitaire (licence)": 8,
    "Études longues après la licence (master, doctorat…)": 9,
}
REVENU = {  # PA55 : milliers de $ par an ; valeur centrale de chaque tranche
    "Moins de 20 k$": 10, "20 à 40 k$": 30, "40 à 60 k$": 50, "60 à 80 k$": 70,
    "80 à 120 k$": 100, "120 à 200 k$": 160, "Plus de 200 k$": 250,
}
NOTE = {"A (très bien)": 1, "B (bien)": 2, "C (moyen)": 3, "D ou moins (insuffisant)": 4}  # H1ED11-14
ACCORD = {"Tout à fait d'accord": 1, "D'accord": 2, "Ni d'accord ni pas d'accord": 3,
          "Pas d'accord": 4, "Pas du tout d'accord": 5}  # H1ED19, 20, 22
PROCHE = {"Pas du tout": 1, "Très peu": 2, "Moyennement": 3, "Assez": 4, "Beaucoup": 5}  # H1WP9, 13
FREQ = {"Jamais ou rarement": 0, "Parfois": 1, "Souvent": 2, "La plupart du temps": 3}  # H1FS1, 6, 16
SANTE = {"Excellente": 5, "Très bonne": 4, "Bonne": 3, "Moyenne": 2, "Mauvaise": 1}  # 6 - H1GH1
ACTES = [  # H1DS2, 9, 10, 11, 12, 13, 14 : au cours des 12 derniers mois
    "Abîmer volontairement un bien qui ne vous appartenait pas",
    "Voler quelque chose valant plus de 50 $",
    "Entrer dans un bâtiment pour y voler",
    "Menacer quelqu'un avec une arme, ou s'en servir",
    "Vendre de la drogue",
    "Voler quelque chose valant moins de 50 $",
    "Participer à une bagarre de groupe",
]


def construire_entree(r):
    """Transforme les réponses en 16 valeurs, avec les calculs exacts du notebook."""
    proches = [v for v in (r["proche_mere"], r["proche_pere"]) if v is not None]
    return {
        "homme": r["homme"],
        "age": r["age"],
        "etudes_mere": r["etudes_mere"],
        "etudes_pere": r["etudes_pere"],
        "revenu_parents_k": r["revenu"],
        "notes": 5 - np.mean(r["notes"]),                      # 1 = A ... 4 = D, inversé : 4 = A
        "appartenance_ecole": 6 - np.mean(r["ecole"]),         # accord 1 à 5, inversé
        "proximite_parents": np.mean(proches) if proches else None,
        "detresse": np.mean(r["detresse"]),                     # 0 à 3
        "actes_delinquants": int(sum(r["actes"])),              # nombre de types d'actes, sur 7
        "a_fume": r["a_fume"],
        "jours_fume_30j": r["jours_fume"] if r["a_fume"] else 0,
        "a_bu_alcool": r["alcool"],
        "sante": r["sante"],
        "parents_au_foyer": r["parents"],
        "urbain": r["urbain"],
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


def predire(infos, model, valeurs):
    cols = infos["colonnes"]
    # une valeur absente (ex. : aucun parent à qui répondre) reçoit la moyenne de l'échantillon
    ligne = np.array([infos["moyenne"][c] if valeurs[c] is None else valeurs[c] for c in cols], dtype=float)
    moyenne = np.array([infos["moyenne"][c] for c in cols])
    ecart = np.array([infos["ecart"][c] for c in cols])
    entree = torch.tensor((ligne - moyenne) / ecart, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        return torch.sigmoid(model(entree)).squeeze().numpy()


def choix(label, options, defaut, aide=None, horizontal=False):
    cles = list(options)
    rep = st.radio(label, cles, index=cles.index(defaut), horizontal=horizontal, help=aide)
    return options[rep]


def echelle(label, options, defaut, aide=None):
    rep = st.select_slider(label, options=list(options), value=defaut, help=aide)
    return options[rep]


# =====================================================================
st.title("Dis-moi ton enfance et je te dirai ton futur")
st.markdown(
    "Un petit réseau de neurones, entraîné sur l'étude américaine **Add Health** "
    "(4 749 jeunes suivis de l'adolescence jusqu'à ~30 ans), estime quatre tendances de vie."
)
st.warning(
    "**Ceci n'est pas une prédiction de destin.** Ce sont des probabilités statistiques, tirées "
    "de corrélations observées sur un groupe. Elles ne disent rien de certain sur une personne "
    "et ne doivent servir à aucune décision."
)
st.info(
    "**Répondez comme vous étiez au lycée, vers 15-16 ans.** Le modèle n'a appris qu'à partir "
    "d'adolescents de 11 à 19 ans. L'application n'enregistre aucune réponse."
)

if not (DOSSIER / "reseau.pt").exists():
    st.error("Réseau introuvable. Exécutez d'abord le notebook jusqu'à la dernière section.")
    st.stop()
infos, model = charger()

r = {}

st.header("1. Vous et votre famille")
r["homme"] = choix("Vous êtes", {"Une fille": 0, "Un garçon": 1}, "Une fille", horizontal=True)
r["age"] = st.select_slider("Votre âge à ce moment-là", options=list(range(11, 20)), value=15)
r["parents"] = choix(
    "Avec qui viviez-vous ?",
    {"Mes deux parents (ou beaux-parents)": 2, "Un seul parent": 1, "Aucun parent": 0},
    "Mes deux parents (ou beaux-parents)",
    aide="Compte les figures parentales du foyer : mère ou belle-mère, père ou beau-père.")
r["urbain"] = choix("Où habitiez-vous ?", {"En ville": 1, "Hors des grandes villes": 0}, "En ville",
                    horizontal=True)
c1, c2 = st.columns(2)
with c1:
    r["etudes_mere"] = ETUDES[st.selectbox("Études de votre mère", list(ETUDES), index=3)]
with c2:
    r["etudes_pere"] = ETUDES[st.selectbox("Études de votre père", list(ETUDES), index=3)]
r["revenu"] = REVENU[st.select_slider(
    "Revenu annuel du foyer",
    options=list(REVENU), value="40 à 60 k$",
    help="En milliers de dollars des années 1990. Repère : la moyenne de l'échantillon "
         "était d'environ 48 k$.")]

st.header("2. Le lycée")
st.markdown("**Vos dernières notes** (équivalence indicative : A ≈ 16-20, B ≈ 13-15, C ≈ 10-12, D < 10)")
n1, n2, n3, n4 = st.columns(4)
r["notes"] = [NOTE[col.selectbox(m, list(NOTE), index=1)]
              for col, m in zip((n1, n2, n3, n4), ("Français", "Maths", "Histoire-géo", "Sciences"))]
st.markdown("**Votre lycée et vous**")
r["ecole"] = [echelle(q, ACCORD, "D'accord") for q in (
    "Je me sentais proche des gens de mon lycée",
    "Je me sentais faire partie de mon lycée",
    "J'étais heureux ou heureuse dans mon lycée")]
st.markdown("**Vous vous sentiez proche de…**")
p1, p2 = st.columns(2)
with p1:
    m = st.select_slider("votre mère", options=list(PROCHE) + ["Pas concerné(e)"], value="Assez")
with p2:
    p = st.select_slider("votre père", options=list(PROCHE) + ["Pas concerné(e)"], value="Assez")
r["proche_mere"] = PROCHE.get(m)
r["proche_pere"] = PROCHE.get(p)

st.header("3. Santé et moral")
r["sante"] = echelle("Comment jugiez-vous votre santé ?", SANTE, "Très bonne")
st.markdown("**Au cours d'une semaine habituelle, à quelle fréquence…**")
r["detresse"] = [echelle(q, FREQ, "Jamais ou rarement") for q in (
    "des choses qui d'habitude ne vous gênent pas vous contrariaient",
    "vous vous sentiez déprimé(e)",
    "vous vous sentiez triste")]

st.header("4. Habitudes")
r["a_fume"] = choix("Aviez-vous déjà essayé de fumer une cigarette, même une ou deux bouffées ?",
                    {"Non": 0, "Oui": 1}, "Non", horizontal=True)
r["jours_fume"] = 0
if r["a_fume"]:
    r["jours_fume"] = st.slider("Sur les 30 derniers jours, combien de jours aviez-vous fumé ?", 0, 30, 0)
r["alcool"] = choix("Aviez-vous déjà bu de l'alcool plus de 2 ou 3 fois dans votre vie (pas juste une gorgée) ?",
                    {"Non": 0, "Oui": 1}, "Non", horizontal=True)
st.markdown("**Au cours des 12 derniers mois, vous était-il arrivé de…** (cochez ce qui s'applique)")
r["actes"] = [st.checkbox(a) for a in ACTES]

# =====================================================================
valeurs = construire_entree(r)
probas = predire(infos, model, valeurs)

st.header("Vos tendances vers 30 ans")
st.caption("Comparées à la moyenne des 4 749 personnes de l'étude. L'écart compte plus que le chiffre brut.")
for i, sortie in enumerate(infos["sorties"]):
    titre, definition = SORTIES[sortie]
    p, base = float(probas[i]), float(infos["moyenne_sorties"][sortie])
    ecart = (p - base) * 100
    if abs(ecart) < 2:
        sens = "proche de la moyenne"
    elif ecart > 0:
        sens = f"{ecart:.0f} points **au-dessus** de la moyenne"
    else:
        sens = f"{-ecart:.0f} points **en dessous** de la moyenne"
    with st.container(border=True):
        a, b = st.columns([3, 1])
        with a:
            st.markdown(f"**{titre}**  \n{definition}")
        with b:
            st.markdown(f"### {p * 100:.0f} %")
        st.progress(min(max(p, 0.0), 1.0))
        st.markdown(f"Moyenne de l'étude : {base * 100:.0f} %. Ce profil est {sens}.")
        st.caption(f"Fiabilité du modèle pour cette tendance (AUC sur des profils jamais vus) : "
                   f"{infos['auc_reseau'][sortie]:.2f}".replace(".", ",") + ", où 0,50 = hasard et 1,00 = parfait.")

with st.expander("Comment lire ces résultats ?"):
    st.markdown(
        "- Ce sont des tendances observées sur un groupe d'Américains nés vers 1976-1982, "
        "pas une prévision pour vous.\n"
        "- Une AUC entre 0,6 et 0,7 signifie un signal faible : le modèle classe un peu mieux "
        "que le hasard, sans plus.\n"
        "- Corrélation n'est pas causalité : si un chiffre bouge quand vous changez une réponse, "
        "cela ne veut pas dire que cette réponse en est la cause.")
