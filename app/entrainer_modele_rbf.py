"""
entrainer_modele_rbf.py - Entraine le RBF Network (ETAPE5.RBF.c) sur le dataset reel
et sauvegarde un modele par classe (un contre tous) dans app/modeles/, pour que
server.py puisse les charger et predire sur de nouvelles photos, sans avoir a tout
ré-entrainer a chaque fois.

Utilisation (depuis la racine du repo) :
    python app/entrainer_modele_rbf.py
"""

import os
import sys

import numpy as np

DOSSIER = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER)
sys.path.insert(0, os.path.join(RACINE, "C-algorithms"))

from test_etape5 import RBF  # reutilise la classe deja testee

from donnees_reelles import NOMS_CLASSES, charger_dataset_reel


def main():
    vecteurs, classes = charger_dataset_reel("train")

    dossier_modeles = os.path.join(DOSSIER, "modeles")
    os.makedirs(dossier_modeles, exist_ok=True)

    modeles = []
    for classe_id, nom in enumerate(NOMS_CLASSES):
        labels = np.where(classes == classe_id, 1, -1).astype(float)
        modele = RBF(k=8, epochs=30).entrainer(vecteurs, labels, essais=3)

        modeles.append(modele)
        chemin = os.path.join(dossier_modeles, f"rbf_{nom}.txt")
        if modele.sauvegarder(chemin) != 0:
            raise OSError(f"Impossible de sauvegarder {chemin}")
        accuracy = (modele.predire(vecteurs) == labels).mean()
        print(f"{nom} : {modele.k} centroides, accuracy binaire entrainement {accuracy:.0%}, sauvegarde dans {chemin}")

    X_test, y_test = charger_dataset_reel("test")
    for nom, X, y in [("train", vecteurs, classes), ("test", X_test, y_test)]:
        predictions = np.argmax([m.score(X) for m in modeles], axis=0)
        print(f"Accuracy multiclasse {nom} : {(predictions == y).mean():.2%}")


if __name__ == "__main__":
    main()
