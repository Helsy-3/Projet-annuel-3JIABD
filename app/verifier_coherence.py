"""
verifier_coherence.py - Vérifie que le notebook et le serveur donnent les mêmes résultats.

Pour les mêmes photos et les mêmes fichiers de app/modeles/ :
  1. le prétraitement du serveur (app/donnees_reelles.py) donne exactement le même vecteur
     que la fonction du notebook ;
  2. l'ordre des catégories est le même dans le notebook et dans le serveur ;
  3. le PMC : les scores obtenus en appelant le C directement (comme le notebook) sont
     égaux à ceux du serveur ;
  4. les RBF : idem, un fichier par catégorie.

Les photos viennent de dataset-img/train : aucune photo de test n'est utilisée ici.

Utilisation (depuis la racine du projet, venv active) :
    python app/verifier_coherence.py
"""

import ctypes
import glob
import os
import sys

import numpy as np
from PIL import Image

DOSSIER = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER)
sys.path.insert(0, DOSSIER)

import donnees_reelles
import server  # charge les mêmes fichiers que l'application

P_DOUBLE = ctypes.POINTER(ctypes.c_double)
P_INT = ctypes.POINTER(ctypes.c_int)
P_DOUBLE_ARRAY = ctypes.POINTER(P_DOUBLE)

# Ordre des catégories tel qu'il est écrit dans le notebook (liste "categories")
CATEGORIES_NOTEBOOK = ["metal", "verre", "plastic"]

# Liaisons ctypes identiques à celles du notebook
lib_pmc = ctypes.CDLL(os.path.join(RACINE, "C-algorithms", "ETAPE3.PMC.so"))
lib_pmc.pmc_charger.argtypes = [ctypes.c_char_p, ctypes.c_int, P_INT, P_DOUBLE_ARRAY, P_DOUBLE_ARRAY]
lib_pmc.pmc_charger.restype = ctypes.c_int
lib_pmc.pmc_predire.argtypes = [P_DOUBLE, ctypes.c_int, P_INT, P_DOUBLE_ARRAY, P_DOUBLE_ARRAY, P_DOUBLE]
lib_pmc.pmc_predire.restype = ctypes.c_int

lib_rbf = ctypes.CDLL(os.path.join(RACINE, "C-algorithms", "ETAPE5.RBF.so"))
lib_rbf.rbf_charger.argtypes = [ctypes.c_char_p, P_DOUBLE, P_DOUBLE, P_INT, P_INT, P_DOUBLE]
lib_rbf.rbf_charger.restype = ctypes.c_int
lib_rbf.compute_dot_proximity_to_centroids.argtypes = [ctypes.c_int, P_DOUBLE, ctypes.c_int, P_DOUBLE, ctypes.c_double, P_DOUBLE]
lib_rbf.compute_dot_proximity_to_centroids.restype = None
lib_rbf.calculer_rbf_dot_output.argtypes = [ctypes.c_int, P_DOUBLE, P_DOUBLE]
lib_rbf.calculer_rbf_dot_output.restype = ctypes.c_double


def image_vers_vecteur_notebook(chemin):
    """Copie de la fonction image_vers_vecteur du notebook (cellule REGLAGES COMMUNS)."""
    img = Image.open(chemin).convert("RGB")
    img = img.resize((16, 16))
    array = np.array(img) / 255.0 - 0.5
    return array.flatten()


def scores_pmc_notebook(chemin, X):
    """Charge le PMC avec pmc_charger et calcule les sorties avec pmc_predire, comme le notebook."""
    with open(chemin, encoding="utf-8") as fichier:
        nb_couches = int(fichier.readline())
        dimensions = np.array(fichier.readline().split()[:nb_couches], dtype=np.int32)
    poids = [np.zeros(dimensions[i] * dimensions[i + 1]) for i in range(nb_couches - 1)]
    biais = [np.zeros(dimensions[i + 1]) for i in range(nb_couches - 1)]
    poids_ptr = (P_DOUBLE * (nb_couches - 1))(*[p.ctypes.data_as(P_DOUBLE) for p in poids])
    biais_ptr = (P_DOUBLE * (nb_couches - 1))(*[b.ctypes.data_as(P_DOUBLE) for b in biais])
    if lib_pmc.pmc_charger(chemin.encode(), nb_couches, dimensions.ctypes.data_as(P_INT), poids_ptr, biais_ptr) != 0:
        raise RuntimeError("Chargement PMC impossible : " + chemin)
    scores = []
    for x in X:
        x = np.ascontiguousarray(x, dtype=np.float64)
        sortie = np.zeros(dimensions[-1])
        lib_pmc.pmc_predire(x.ctypes.data_as(P_DOUBLE), nb_couches, dimensions.ctypes.data_as(P_INT),
                            poids_ptr, biais_ptr, sortie.ctypes.data_as(P_DOUBLE))
        scores.append(sortie)
    return np.array(scores)


def scores_rbf_notebook(chemin, X):
    """Charge un rbf_<categorie>.txt avec rbf_charger et calcule les scores, comme le notebook."""
    with open(chemin, encoding="utf-8") as fichier:
        k = int(fichier.readline().split()[0])
    centroids = np.zeros((k, X.shape[1]))
    poids = np.zeros(k)
    k_lu, dimension_lue, gamma_lu = ctypes.c_int(), ctypes.c_int(), ctypes.c_double()
    if lib_rbf.rbf_charger(chemin.encode(), centroids.ctypes.data_as(P_DOUBLE), poids.ctypes.data_as(P_DOUBLE),
                           ctypes.byref(k_lu), ctypes.byref(dimension_lue), ctypes.byref(gamma_lu)) != 0:
        raise RuntimeError("Chargement RBF impossible : " + chemin)
    scores = []
    activations = np.zeros(k)
    for x in X:
        x = np.ascontiguousarray(x, dtype=np.float64)
        lib_rbf.compute_dot_proximity_to_centroids(X.shape[1], x.ctypes.data_as(P_DOUBLE), k,
                                                   centroids.ctypes.data_as(P_DOUBLE), gamma_lu.value,
                                                   activations.ctypes.data_as(P_DOUBLE))
        scores.append(lib_rbf.calculer_rbf_dot_output(k, activations.ctypes.data_as(P_DOUBLE),
                                                      poids.ctypes.data_as(P_DOUBLE)))
    return np.array(scores)


def photos_de_verification(par_categorie=10):
    """Quelques photos de TRAIN par catégorie (le dossier test n'est pas utilisé ici)."""
    chemins = []
    for nom in donnees_reelles.NOMS_CLASSES:
        fichiers = sorted(glob.glob(os.path.join(RACINE, "dataset-img", "train", nom, "*")))
        fichiers = [f for f in fichiers if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
        chemins.extend(fichiers[:par_categorie])
    return chemins


def main():
    erreurs = []
    chemins = photos_de_verification()

    # 1. Prétraitement : même vecteur pour le serveur et pour le notebook
    ecart_pretraitement = max(
        np.abs(donnees_reelles.image_vers_vecteur(c) - image_vers_vecteur_notebook(c)).max() for c in chemins
    )
    print("1. Prétraitement serveur / notebook : écart max =", ecart_pretraitement)
    if ecart_pretraitement > 0:
        erreurs.append("prétraitement")

    # 2. Ordre des catégories
    print("2. Catégories serveur :", list(donnees_reelles.NOMS_CLASSES), "| notebook :", CATEGORIES_NOTEBOOK)
    if list(donnees_reelles.NOMS_CLASSES) != CATEGORIES_NOTEBOOK:
        erreurs.append("ordre des catégories")

    X = np.array([donnees_reelles.image_vers_vecteur(c) for c in chemins])

    # 3. PMC : app/modeles/pmc_final.txt
    chemin_pmc = os.path.join(DOSSIER, "modeles", "pmc_final.txt")
    if server.MODELE_PMC is None or not os.path.isfile(chemin_pmc):
        print("3. PMC : pmc_final.txt absent ou non chargé par le serveur")
        erreurs.append("PMC absent")
    else:
        scores_notebook = scores_pmc_notebook(chemin_pmc, X)
        scores_serveur = np.array([[server.calculer_scores_pmc(v)[nom] for nom in CATEGORIES_NOTEBOOK] for v in X])
        ecart = np.abs(scores_notebook - scores_serveur).max()
        meme_classe = np.array_equal(np.argmax(scores_notebook, 1), np.argmax(scores_serveur, 1))
        print(f"3. PMC : écart max notebook/serveur = {ecart} | mêmes classes : {meme_classe}")
        if ecart > 1e-9 or not meme_classe:
            erreurs.append("PMC")

    # 4. RBF : un fichier par catégorie
    for nom in CATEGORIES_NOTEBOOK:
        chemin = os.path.join(DOSSIER, "modeles", f"rbf_{nom}.txt")
        if not os.path.isfile(chemin) or nom not in server.MODELES:
            print(f"4. RBF {nom} : fichier absent ou non chargé par le serveur")
            erreurs.append(f"RBF {nom} absent")
            continue
        scores_notebook = scores_rbf_notebook(chemin, X)
        scores_serveur = np.array([server.calculer_score(server.MODELES[nom], v) for v in X])
        ecart = np.abs(scores_notebook - scores_serveur).max()
        print(f"4. RBF {nom} : écart max notebook/serveur = {ecart}")
        if ecart > 1e-9:
            erreurs.append(f"RBF {nom}")

    if erreurs:
        raise SystemExit("ECHEC : " + ", ".join(erreurs))
    print("OK : le notebook (C appelé directement) et le serveur donnent les mêmes résultats")


if __name__ == "__main__":
    main()
