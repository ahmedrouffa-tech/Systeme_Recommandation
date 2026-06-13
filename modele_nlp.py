# # code update
# -------------------------------
# Imports
# -------------------------------
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Chargement du modèle
MODELE = None

def load_model():
    """Charge le modèle une seule fois ou retourne None si impossible."""
    global MODELE
    if MODELE is not None:
        return MODELE
    try:
        print("Chargement du modèle NLP...")
        MODELE = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        print("Modèle OK")
    except Exception as e:
        print("⚠️  Impossible de charger le modèle NLP (network/SSL). Fallback activé.", e)
        MODELE = None
    return MODELE


# -------------------------------
# Fonctions de transformation en texte
# -------------------------------
def profil_en_texte(profil):
    niveau   = profil.get('niveau_etudes', '')
    domaine  = profil.get('domaine', '')
    pays     = profil.get('pays', '')
    objectif = profil.get('objectif', '')
    langue   = profil.get('langue', 'français')

    texte = (
        f"Etudiant niveau {niveau} en {domaine} "
        f"au {pays}, objectif {objectif}, "
        f"langue {langue}"
    )
    return texte


def formation_en_texte(formation):
    titre       = formation.get('titre', '')
    domaine     = formation.get('domaine', '')
    niveau      = formation.get('niveau_requis', '')
    pays        = formation.get('pays_disponible', 'international')
    langue      = formation.get('langue', 'français')
    gratuit     = 'gratuit' if formation.get('est_gratuit') else 'payante'
    organisme   = formation.get('organisme', '')
    description = formation.get('description', '')

    texte = (
        f"Formation {titre} en {domaine} "
        f"niveau {niveau}, disponible {pays}, "
        f"en {langue}, {gratuit}, "
        f"proposée par {organisme}. {description}"
    )
    return texte


def bourse_en_texte(bourse):
    titre       = bourse.get('titre', '')
    organisme   = bourse.get('organisme', '')
    niveau      = bourse.get('niveau_requis', '')
    pays        = bourse.get('pays_eligible', '')
    domaine     = bourse.get('domaine', '')
    montant     = bourse.get('montant', '')
    description = bourse.get('description', '')

    texte = (
        f"Bourse '{titre}' offerte par {organisme}, "
        f"niveau {niveau}, eligible {pays}, "
        f"domaine {domaine}, montant {montant}, "
        f"description: {description}"
    )
    return texte


# -------------------------------
# Fonction principale de recommandation
# -------------------------------
def recommender(profil, formations, bourses, nb=5):
    modele = load_model()
    texte_profil = profil_en_texte(profil)

    if modele is not None:
        vecteur_profil = modele.encode([texte_profil])

        formations_recommended = []
        if formations:
            textes_formations = [formation_en_texte(f) for f in formations]
            vecteurs_formations = modele.encode(textes_formations)
            scores = cosine_similarity(vecteur_profil, vecteurs_formations)[0]

            for i, formation in enumerate(formations):
                formations_recommended.append({
                    **formation,
                    'score': round(float(scores[i]), 4),
                    'pct': round(float(scores[i]) * 100, 1)
                })

            formations_recommended.sort(key=lambda x: x['score'], reverse=True)
            formations_recommended = formations_recommended[:nb]

        bourses_recommended = []
        if bourses:
            textes_bourses = [bourse_en_texte(b) for b in bourses]
            vecteurs_bourses = modele.encode(textes_bourses)
            scores = cosine_similarity(vecteur_profil, vecteurs_bourses)[0]

            for i, bourse in enumerate(bourses):
                bourses_recommended.append({
                    **bourse,
                    'score': round(float(scores[i]), 4),
                    'pct': round(float(scores[i]) * 100, 1)
                })

            bourses_recommended.sort(key=lambda x: x['score'], reverse=True)
            bourses_recommended = bourses_recommended[:nb]
    else:
        formations_recommended = []
        if formations:
            for formation in formations:
                score = 0.0
                if formation.get('domaine') and formation.get('domaine') == profil.get('domaine'):
                    score += 1.0
                if formation.get('niveau_requis') and formation.get('niveau_requis') == profil.get('niveau_etudes'):
                    score += 0.5
                formations_recommended.append({
                    **formation,
                    'score': score,
                    'pct': int(min(100, score * 40))
                })
            formations_recommended.sort(key=lambda x: x['score'], reverse=True)
            formations_recommended = formations_recommended[:nb]

        bourses_recommended = []
        if bourses:
            for bourse in bourses:
                score = 0.0
                if bourse.get('domaine') and bourse.get('domaine') == profil.get('domaine'):
                    score += 1.0
                if bourse.get('niveau_requis') and bourse.get('niveau_requis') == profil.get('niveau_etudes'):
                    score += 0.5
                bourses_recommended.append({
                    **bourse,
                    'score': score,
                    'pct': int(min(100, score * 40))
                })
            bourses_recommended.sort(key=lambda x: x['score'], reverse=True)
            bourses_recommended = bourses_recommended[:nb]

    return {
        'formations': formations_recommended,
        'bourses': bourses_recommended,
        'texte_profil': texte_profil
    }
