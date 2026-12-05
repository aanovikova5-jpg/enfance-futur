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
# fin de la phrase « Sur 100 personnes ..., environ X avaient ... vers 30 ans »
PHRASES = {
    "y_riche": "un foyer qui gagnait au moins 75 000 $ par an",
    "y_heureux": "un très bon moral (peu de signes de détresse)",
    "y_delinquance": "déjà eu affaire à la justice (arrestation, condamnation, mise à l'épreuve ou prison)",
    "y_sante": "une santé qu'elles jugeaient excellente ou très bonne",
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
NOTE = {"A (très bien)": 1, "B (bien)": 2, "C (moyen)": 3, "D ou moins (insuffisant)": 4,
        "Je n'avais pas ce cours": None}  # code 5 = manquant dans le notebook  # H1ED11-14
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
    notes = [v for v in r["notes"] if v is not None]   # comme le notebook : moyenne des matières suivies
    return {
        "homme": r["homme"],
        "age": r["age"],
        "etudes_mere": r["etudes_mere"],
        "etudes_pere": r["etudes_pere"],
        "revenu_parents_k": r["revenu"],
        "notes": 5 - np.mean(notes) if notes else None,                      # 1 = A ... 4 = D, inversé : 4 = A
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


MANQUANTES = []   # questions sans réponse, recalculée à chaque affichage (propre à chaque visiteur)
VIDE = object()


def choix(label, options, aide=None, horizontal=True):
    """Question à choix, vide au départ. Renvoie le code Add Health, ou VIDE si pas encore répondu."""
    rep = st.radio(label, list(options), index=None, horizontal=horizontal, help=aide)
    if rep is None:
        MANQUANTES.append(label)
        return VIDE
    return options[rep]


def liste(label, options, aide=None, conteneur=st):
    """Liste déroulante, vide au départ (« Choisir… »)."""
    rep = conteneur.selectbox(label, list(options), index=None, placeholder="Choisir…", help=aide)
    if rep is None:
        MANQUANTES.append(label)
        return VIDE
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
    "**Répondez comme si vous étiez en terminale.** Toutes les questions portent sur cette année-là. "
    "Pourquoi ? Le modèle a appris sur des adolescents (11 à 19 ans) : il ne sait pas lire des réponses "
    "d'adultes de 20 ans et plus. L'application n'enregistre aucune réponse."
)

if not (DOSSIER / "reseau.pt").exists():
    st.error("Réseau introuvable. Exécutez d'abord le notebook jusqu'à la dernière section.")
    st.stop()
infos, model = charger()

r = {}

st.header("1. Vous et votre famille")
r["homme"] = choix("Vous êtes", {"Une fille": 0, "Un garçon": 1})
r["age"] = choix("Votre âge en terminale", {"16 ans": 16, "17 ans": 17, "18 ans": 18, "19 ans": 19},
                 aide="En général 17 ou 18 ans.")
r["parents"] = choix(
    "En terminale, avec qui viviez-vous ?",
    {"Mes deux parents (ou beaux-parents)": 2, "Un seul parent": 1, "Aucun parent": 0},
    aide="Compte les figures parentales du foyer : mère ou belle-mère, père ou beau-père.",
    horizontal=False)
r["urbain"] = choix("En terminale, où habitiez-vous ?", {"En ville": 1, "Hors des grandes villes": 0})
c1, c2 = st.columns(2)
r["etudes_mere"] = liste("Études de votre mère", ETUDES, conteneur=c1)
r["etudes_pere"] = liste("Études de votre père", ETUDES, conteneur=c2)
r["revenu"] = liste("Revenu annuel du foyer", REVENU,
                    aide="En milliers de dollars des années 1990. Repère : la moyenne de l'échantillon "
                         "était d'environ 48 k$. Si vous ne savez pas, donnez un ordre d'idée.")

st.header("2. Votre année de terminale")
st.markdown("**Vos notes en terminale** (équivalence indicative : A ≈ 16-20, B ≈ 13-15, C ≈ 10-12, D < 10). "
            "Si vous n'aviez pas une matière, choisissez « Je n'avais pas ce cours ».")
cols = st.columns(4)
r["notes"] = [liste(m, NOTE, conteneur=col)
              for col, m in zip(cols, ("Français", "Maths", "Histoire-géo", "Sciences"))]
st.markdown("**Vous et votre lycée, en terminale**")
r["ecole"] = [choix(q, ACCORD) for q in (
    "Je me sentais proche des gens de mon lycée",
    "Je me sentais faire partie de mon lycée",
    "J'étais heureux ou heureuse dans mon lycée")]
st.markdown("**En terminale, vous vous sentiez proche de…**")
PROCHE_OU_NON = {**PROCHE, "Pas concerné(e)": None}
r["proche_mere"] = choix("votre mère", PROCHE_OU_NON)
r["proche_pere"] = choix("votre père", PROCHE_OU_NON)

st.header("3. Santé et moral")
r["sante"] = choix("En terminale, comment jugiez-vous votre santé ?", SANTE)
st.markdown("**En terminale, pendant une semaine normale, à quelle fréquence…**")
r["detresse"] = [choix(q, FREQ) for q in (
    "de petites choses vous agaçaient plus que d'habitude",
    "vous vous sentiez déprimé(e)",
    "vous vous sentiez triste")]

st.header("4. Habitudes")
r["a_fume"] = choix("En terminale, aviez-vous déjà essayé de fumer une cigarette, même une ou deux bouffées ?",
                    {"Non": 0, "Oui": 1})
r["jours_fume"] = 0
if r["a_fume"] == 1:
    jours = st.number_input("À cette époque, sur un mois, combien de jours fumiez-vous ? (0 à 30)",
                            min_value=0, max_value=30, value=None, step=1, placeholder="Nombre de jours")
    if jours is None:
        MANQUANTES.append("jours de cigarette")
    r["jours_fume"] = VIDE if jours is None else int(jours)
r["alcool"] = choix("En terminale, aviez-vous déjà bu de l'alcool plus de 2 ou 3 fois dans votre vie "
                    "(pas juste une gorgée) ?", {"Non": 0, "Oui": 1})
st.markdown("**Pendant l'année de terminale, vous était-il arrivé de…** (cochez ce qui s'applique, sinon laissez vide)")
r["actes"] = [st.checkbox(a) for a in ACTES]

# =====================================================================
st.header("Vos tendances vers 30 ans")
if MANQUANTES:
    n = len(MANQUANTES)
    st.info(f"**Il reste {n} question{'s' if n > 1 else ''} à remplir** avant d'afficher vos résultats. "
            "Les questions sans réponse n'ont pas de choix coché.")
    st.stop()

valeurs = construire_entree(r)
probas = predire(infos, model, valeurs)

st.markdown(
    "**Comment lire un pourcentage.** Le modèle regarde ce que sont devenues, vers 30 ans, les personnes "
    "de l'étude qui répondaient comme vous en terminale. 40 % veut dire : *sur 100 personnes avec ce profil, "
    "environ 40 sont dans ce cas*. Ce n'est pas votre avenir, et la comparaison avec la moyenne compte "
    "plus que le chiffre lui-même.")
for i, sortie in enumerate(infos["sorties"]):
    titre, definition = SORTIES[sortie]
    p, base = float(probas[i]), float(infos["moyenne_sorties"][sortie])
    ecart = (p - base) * 100
    if abs(ecart) < 2:
        verdict = "C'est **dans la moyenne** : vos réponses ne changent presque rien sur ce point."
    else:
        force = "nettement" if abs(ecart) >= 8 else "un peu"
        plus = "plus" if ecart > 0 else "moins"
        verdict = (f"C'est **{force} {plus} fréquent** que la moyenne "
                   f"({abs(ecart):.0f} points d'écart).")
    with st.container(border=True):
        a, b = st.columns([3, 1])
        with a:
            st.markdown(f"**{titre}**  \n{definition}")
        with b:
            st.markdown(f"### {p * 100:.0f} %")
        st.progress(min(max(p, 0.0), 1.0))
        st.markdown(f"Sur 100 personnes qui répondaient comme vous en terminale, environ **{p * 100:.0f}** "
                    f"avaient {PHRASES[sortie]} vers 30 ans. Dans l'ensemble de l'étude, c'était "
                    f"{base * 100:.0f} sur 100. {verdict}")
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
