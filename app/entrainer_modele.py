"""
entrainer_modele.py - Entraine le SVM (ETAPE4.svm.c) sur le dataset reel et sauvegarde
un modele par classe (un contre tous) dans app/modeles/, pour que server.py puisse les
charger et predire sur de nouvelles photos, sans avoir a tout ré-entrainer a chaque fois.

Utilisation (depuis la racine du repo) :
    python app/entrainer_modele.py
"""

import ctypes
import os

import numpy as np
from PIL import Image

DOSSIER = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER)

NOM_LIB = "ETAPE4.svm.so"
lib = ctypes.CDLL(os.path.join(RACINE, "C-algorithms", NOM_LIB))

P_DOUBLE = ctypes.POINTER(ctypes.c_double)
P_INT = ctypes.POINTER(ctypes.c_int)

LINEAIRE, RBF = 0, 1

lib.svm_entrainer.argtypes = [P_DOUBLE, P_INT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_double, ctypes.c_double, ctypes.c_int, P_DOUBLE]
lib.svm_entrainer.restype = ctypes.c_int
lib.svm_sauvegarder.argtypes = [ctypes.c_char_p, P_DOUBLE, P_DOUBLE, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_double]
lib.svm_sauvegarder.restype = ctypes.c_int

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "C-algorithms"))
from donnees_reelles import NOMS_CLASSES, N_FEATURES, image_vers_vecteur, charger_dataset_reel


def main():
    vecteurs, classes = charger_dataset_reel("train")

    dossier_modeles = os.path.join(DOSSIER, "modeles")
    os.makedirs(dossier_modeles, exist_ok=True)

    for classe_id, nom in enumerate(NOMS_CLASSES):
        labels = np.where(classes == classe_id, 1, -1).astype(np.int32)
        coefs = np.zeros(len(vecteurs))
        n_supports = lib.svm_entrainer(
            vecteurs.ctypes.data_as(P_DOUBLE), labels.ctypes.data_as(P_INT),
            len(vecteurs), vecteurs.shape[1], RBF, 0.01, 10.0, 1000,
            coefs.ctypes.data_as(P_DOUBLE))

        chemin = os.path.join(dossier_modeles, f"svm_{nom}.txt")
        if n_supports <= 0:
            raise RuntimeError("Entraînement SVM échoué")
        sauvegarde = lib.svm_sauvegarder(chemin.encode(), vecteurs.ctypes.data_as(P_DOUBLE),
                            coefs.ctypes.data_as(P_DOUBLE), len(vecteurs), vecteurs.shape[1], RBF, 0.01)
        if sauvegarde < 0:
            raise OSError("Sauvegarde SVM échouée")
        print(f"{nom} : {n_supports} vecteurs de support sur {len(vecteurs)} photos, sauvegarde dans {chemin}")


if __name__ == "__main__":
    main()
