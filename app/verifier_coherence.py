"""
verifier_coherence.py - Verifie que le notebook et le serveur donnent les memes scores
pour les memes images et les memes poids (app/modeles/pmc_final.txt).

Le notebook et le serveur utilisent les memes fonctions de prétraitement (donnees_reelles.py)
et les memes fichiers de poids. Le script compare les scores PMC des deux cotes.

Utilisation (depuis la racine du repo) :
    python app/verifier_coherence.py
"""

import os
import sys

import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER)
sys.path.insert(0, os.path.join(RACINE, "C-algorithms"))
sys.path.insert(0, DOSSIER)

import test_etape3 as notebook_pmc  # meme chargement de poids que le notebook
from donnees_reelles import charger_dataset_reel
import server  # le serveur charge les memes poids au demarrage


def main():
    X_val, y_val = charger_dataset_reel("validation")
    X = X_val[:50]

    # Cote notebook : chargement des poids avec la fonction du notebook
    modele = notebook_pmc.charger_pmc(os.path.join(DOSSIER, "modeles", "pmc_final.txt"))
    scores_notebook = modele.predire_Perceptron_MultiCouches(X)

    # Cote serveur : meme fonction de calcul que la route /predict-pmc-vecteur
    scores_serveur = np.array([[s[nom] for nom in ("plastique", "verre", "metal")]
                               for s in (server.calculer_scores_pmc(v) for v in X)])

    ecart = np.abs(scores_notebook - scores_serveur).max()
    print("Images comparees :", len(X))
    print("Ecart maximal entre notebook et serveur :", ecart)
    print("Classes identiques :", np.array_equal(np.argmax(scores_notebook, axis=1), np.argmax(scores_serveur, axis=1)))
    if ecart > 1e-9:
        raise SystemExit("ECHEC : les predictions different")
    print("OK : predictions identiques")


if __name__ == "__main__":
    main()
