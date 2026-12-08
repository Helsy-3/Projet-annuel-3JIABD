"""
verifier_coherence.py - Verifie que le notebook et le serveur donnent les memes resultats.

Pour les memes images et les memes fichiers de app/modeles/ :
  1. le prétraitement d'une photo (image_vers_vecteur) donne le même vecteur que le dataset ;
  2. le PMC : scores du C appelé directement (comme le notebook) = scores du serveur ;
  3. les RBF : scores du C appelé directement = scores du serveur ;
  4. l'ordre des catégories est le même (plastique, verre, metal).

Utilisation (depuis la racine du projet, venv active) :
    python app/verifier_coherence.py
"""

import ctypes
import os
import sys

import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER)
sys.path.insert(0, os.path.join(RACINE, "C-algorithms"))
sys.path.insert(0, DOSSIER)

from donnees_reelles import NOMS_CLASSES, DOSSIER_IMAGES, charger_images, charger_dataset_reel, image_vers_vecteur
import server  # charge les memes fichiers que l'application

P_DOUBLE = ctypes.POINTER(ctypes.c_double)
P_INT = ctypes.POINTER(ctypes.c_int)
P_DOUBLE_ARRAY = ctypes.POINTER(P_DOUBLE)

# Memes liaisons ctypes que le notebook
lib_pmc = ctypes.CDLL(os.path.join(RACINE, "C-algorithms", "ETAPE3.multiLayersPerceptron.so"))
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


def scores_pmc_notebook(chemin, X):
    """Charge pmc_final.txt avec pmc_charger et calcule les sorties avec pmc_predire (comme le notebook)."""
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


def score_rbf_notebook(chemin, X):
    """Charge un rbf_<nom>.txt avec rbf_charger et calcule le score (comme le notebook)."""
    with open(chemin, encoding="utf-8") as fichier:
        k = int(fichier.readline().split()[0])
    centroids = np.zeros((k, X.shape[1]))
    poids = np.zeros(k)
    k_c, dim_c, gamma_c = ctypes.c_int(), ctypes.c_int(), ctypes.c_double()
    if lib_rbf.rbf_charger(chemin.encode(), centroids.ctypes.data_as(P_DOUBLE), poids.ctypes.data_as(P_DOUBLE),
                           ctypes.byref(k_c), ctypes.byref(dim_c), ctypes.byref(gamma_c)) != 0:
        raise RuntimeError("Chargement RBF impossible : " + chemin)
    activations = np.zeros(k)
    scores = []
    for x in X:
        x = np.ascontiguousarray(x, dtype=np.float64)
        lib_rbf.compute_dot_proximity_to_centroids(X.shape[1], x.ctypes.data_as(P_DOUBLE), k,
                                                   centroids.ctypes.data_as(P_DOUBLE), gamma_c.value,
                                                   activations.ctypes.data_as(P_DOUBLE))
        scores.append(lib_rbf.calculer_rbf_dot_output(k, activations.ctypes.data_as(P_DOUBLE),
                                                      poids.ctypes.data_as(P_DOUBLE)))
    return np.array(scores)


def main():
    erreurs = []

    # 1. Prétraitement d'une photo = prétraitement du dataset (même fonction image_vers_vecteur)
    X_tous, y_tous, chemins = charger_images(DOSSIER_IMAGES, NOMS_CLASSES)
    ecart_photo = max(np.abs(image_vers_vecteur(chemins[i]) - X_tous[i]).max() for i in range(0, len(chemins), 300))
    print("1. Prétraitement photo/dataset : écart max =", ecart_photo)
    if ecart_photo > 1e-12:
        erreurs.append("prétraitement")

    # 2. Ordre des catégories
    print("2. Catégories serveur :", list(server.NOMS_CLASSES), "| notebook :", list(NOMS_CLASSES))
    if list(server.NOMS_CLASSES) != list(NOMS_CLASSES):
        erreurs.append("ordre des catégories")

    X = charger_dataset_reel("validation")[0][:50]

    # 3. PMC : fichier app/modeles/pmc_final.txt
    chemin_pmc = os.path.join(DOSSIER, "modeles", "pmc_final.txt")
    scores_notebook = scores_pmc_notebook(chemin_pmc, X)
    scores_serveur = np.array([[s[nom] for nom in NOMS_CLASSES] for s in (server.calculer_scores_pmc(v) for v in X)])
    ecart = np.abs(scores_notebook - scores_serveur).max()
    print("3. PMC : écart max notebook/serveur =", ecart,
          "| mêmes classes :", np.array_equal(np.argmax(scores_notebook, 1), np.argmax(scores_serveur, 1)))
    if ecart > 1e-9:
        erreurs.append("PMC")

    # 4. RBF : un fichier par catégorie
    for classe, nom in enumerate(NOMS_CLASSES):
        chemin = os.path.join(DOSSIER, "modeles", f"rbf_{nom}.txt")
        if not os.path.isfile(chemin) or nom not in server.MODELES:
            print(f"4. RBF {nom} : fichier absent ou non chargé par le serveur")
            erreurs.append(f"RBF {nom} absent")
            continue
        ecart = np.abs(score_rbf_notebook(chemin, X) - np.array([server.calculer_score(server.MODELES[nom], v) for v in X])).max()
        print(f"4. RBF {nom} : écart max notebook/serveur =", ecart)
        if ecart > 1e-9:
            erreurs.append(f"RBF {nom}")

    if erreurs:
        raise SystemExit("ECHEC : " + ", ".join(erreurs))
    print("OK : notebook (C direct) et serveur donnent les mêmes résultats")


if __name__ == "__main__":
    main()
