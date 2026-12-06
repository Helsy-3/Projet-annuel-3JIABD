"""
test_etape3.py - Teste ETAPE3.multiLayersPerceptron.c depuis Python (ctypes)

Verifie que :
  1. le PMC (Perceptron Multi-Couches) reussit sur les 3 exemples de test fixes
  2. le PMC reussit aussi sur une portion du vrai dataset (photos de dechets),
     avec un vrai split entrainement/test (run_pmc_dataset() renvoie maintenant
     les poids appris, qu'on reutilise avec predire_pmc() sur les photos de test
     jamais vues pendant l'entrainement)

Utilisation (depuis la racine du repo), apres avoir compile la bibliotheque :
    python C-algorithms/test_etape3.py
"""

import ctypes
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DOSSIER = os.path.dirname(os.path.abspath(__file__))
NOM_LIB = "ETAPE3.multiLayersPerceptron.dll" if sys.platform.startswith("win") else "ETAPE3.multiLayersPerceptron.so"
lib = ctypes.CDLL(os.path.join(DOSSIER, NOM_LIB))

P_DOUBLE = ctypes.POINTER(ctypes.c_double)
P_INT = ctypes.POINTER(ctypes.c_int)


from donnees_reelles import charger_dataset_reel, image_vers_vecteur
P_DOUBLE_ARRAY = ctypes.POINTER(P_DOUBLE)
H_DIM, OUT_DIM = 8, 3
# Entraînement
lib.train_PMC.argtypes = [
    P_DOUBLE,
    ctypes.c_int,
    P_INT,
    ctypes.c_int,
    P_INT,
    P_DOUBLE_ARRAY,
    P_DOUBLE_ARRAY,
    ctypes.c_int,
    ctypes.c_double
]
lib.train_PMC.restype = ctypes.c_int

# Prédiction
lib.pmc_predire.argtypes = [
    P_DOUBLE,
    ctypes.c_int,
    P_INT,
    P_DOUBLE_ARRAY,
    P_DOUBLE_ARRAY,
    P_DOUBLE
]
lib.pmc_predire.restype = ctypes.c_int
class PerceptronMultiCouches:

    def __init__(self, dimensions, learning_rate=0.01, epochs=100):
        # init ne s'exécute qu'une seule fois, au moment de la création de l'objet
        self.dimensions = np.ascontiguousarray(dimensions, dtype=np.int32)
        self.nb_couches = len(dimensions)
        self.learning_rate = learning_rate
        self.epochs = epochs

        if self.nb_couches < 2 or np.any(self.dimensions <= 0):
            raise ValueError("Architecture invalide")

        # Initialisation des poids et biais
        self.rng = np.random.default_rng(42)
        self.weights = []
        self.biases = []

        for i in range(self.nb_couches - 1):
            nb_avant = self.dimensions[i]
            nb_apres = self.dimensions[i + 1]
            poids = self.rng.uniform(-0.1, 0.1, size=nb_avant * nb_apres).astype(np.float64)
            biais = self.rng.uniform(-0.1, 0.1, size=nb_apres).astype(np.float64)
            self.weights.append(np.ascontiguousarray(poids))
            self.biases.append(np.ascontiguousarray(biais))

        # Tableaux de pointeurs vers les poids et biais
        self.weights_ptr = (P_DOUBLE * len(self.weights))(*[w.ctypes.data_as(P_DOUBLE)for w in self.weights])
        self.biases_ptr = (P_DOUBLE * len(self.biases))(*[ b.ctypes.data_as(P_DOUBLE) for b in self.biases ])

    def train_PerceptronMultiCouches(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.int32)

        if X.ndim != 2 or X.shape[1] != self.dimensions[0]:
            raise ValueError("Dimensions du dataset incompatibles")
        
        if len(X) != len(y):
            raise ValueError("X et y doivent avoir la même longueur")
        
        self.dataset_length = len(X)

        # Appel de la fonction C
        self.erreurs = lib.train_PMC(
            X.ctypes.data_as(P_DOUBLE),
            self.dataset_length,
            y.ctypes.data_as(P_INT),
            self.nb_couches,
            self.dimensions.ctypes.data_as(P_INT),
            self.weights_ptr,
            self.biases_ptr,
            self.epochs,
            self.learning_rate
        )
        if self.erreurs < 0:
            raise RuntimeError("Erreur pendant l'entraînement C")
        return self

    def predire_Perceptron_MultiCouches(self, X):
        X = np.ascontiguousarray(np.atleast_2d(X), dtype=np.float64)
        if X.shape[1] != self.dimensions[0]:
            raise ValueError("Dimensions des données incompatibles")

        # Initialiser un tableau numpy rempli de zéros
        # self.dimensions[-1] permet de récupérer la dernière couche (= sortie) self.dimensions = [2, 3, 7, 8]
        sorties = np.zeros((len(X), self.dimensions[-1]), dtype=np.float64)

        for dot_index, dot in enumerate(X):
            success = lib.pmc_predire(
                dot.ctypes.data_as(P_DOUBLE),
                self.nb_couches,
                self.dimensions.ctypes.data_as(P_INT),
                self.weights_ptr,
                self.biases_ptr,
                sorties[dot_index].ctypes.data_as(P_DOUBLE)
            )
            if success != 0:
                raise RuntimeError("Erreur pendant la prédiction C")
            
        return sorties

    def predire(self, X):
        scores = self.predire_Perceptron_MultiCouches(X)
        return np.argmax(scores, axis=1)

lib.pmc_sauvegarder.argtypes = [ctypes.c_char_p, ctypes.c_int, P_INT, P_DOUBLE_ARRAY, P_DOUBLE_ARRAY]
lib.pmc_sauvegarder.restype = ctypes.c_int
lib.pmc_charger.argtypes = lib.pmc_sauvegarder.argtypes
lib.pmc_charger.restype = ctypes.c_int

def entrainer_pmc(vecteurs, classes, in_dim=None, h_dim=H_DIM, epochs=100, learning_rate=0.01):
    X = np.asarray(vecteurs)
    if in_dim is not None and in_dim != X.shape[1]:
        raise ValueError("Dimension incompatible")
    modele = PerceptronMultiCouches([X.shape[1], h_dim, OUT_DIM], learning_rate, epochs)
    modele.train_PerceptronMultiCouches(X, classes)
    return int(np.sum(modele.predire(X) == classes)), modele

def predire_pmc(vecteur, poids, in_dim=None):
    return int(poids.predire(vecteur)[0])

def sauvegarder_pmc(chemin, poids, in_dim=None):
    return lib.pmc_sauvegarder(os.fsencode(chemin), poids.nb_couches, poids.dimensions.ctypes.data_as(P_INT), poids.weights_ptr, poids.biases_ptr)

def charger_pmc(chemin, in_dim=None):
    with open(chemin) as f:
        n = int(f.readline()); dims = list(map(int, f.readline().split()))
    if len(dims) != n or (in_dim is not None and dims[0] != in_dim):
        raise ValueError("Architecture incompatible")
    modele = PerceptronMultiCouches(dims)
    if lib.pmc_charger(os.fsencode(chemin), n, modele.dimensions.ctypes.data_as(P_INT), modele.weights_ptr, modele.biases_ptr) != 0:
        raise IOError("Chargement PMC impossible")
    return modele

tout_ok = True


def verifier(nom, condition):
    global tout_ok
    tout_ok &= bool(condition)
    print(f"[{'OK' if condition else 'ECHEC'}] {nom}")


def main():
    print("=== Cas de test du prof (donnees dans le fichier C) ===")
    vecteurs_test = np.array([
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    ], dtype=np.float64)
    vraies_classes_test = np.array([2, 0, 1], dtype=np.int32)
    bonnes_test, _ = entrainer_pmc(vecteurs_test, vraies_classes_test, epochs=3000)
    verifier(f"Cas de test : {bonnes_test}/3 bonnes predictions", bonnes_test == 3)

    print("\n=== Donnees reelles envoyees depuis Python (photos de dechets) ===")
    vecteurs_train, classes_train = charger_dataset_reel("train")
    vecteurs_test, classes_test = charger_dataset_reel("validation")  # validation : le test est reserve

    bonnes_train, poids = entrainer_pmc(vecteurs_train, classes_train)
    precision_train = bonnes_train / len(vecteurs_train)

    predictions_test = np.array([predire_pmc(v, poids) for v in vecteurs_test])
    precision_test = (predictions_test == classes_test).mean()

    print(f"Entrainement : {len(vecteurs_train)} photos, Validation : {len(vecteurs_test)} photos (jeu de validation, pas le test)")
    verifier(f"Dataset reel - precision entrainement {precision_train:.0%}", precision_train >= 0.5)
    verifier(f"Dataset reel - precision test {precision_test:.0%}", precision_test >= 0.3)

    plt.figure(figsize=(4, 3))
    plt.bar(["Cas de test", "Entrainement", "Test"],
            [bonnes_test / 3, precision_train, precision_test], color=["steelblue", "steelblue", "green"])
    plt.ylim(0, 1)
    plt.ylabel("Precision")
    plt.title("PMC : cas de test, entrainement et test")
    chemin_fig = os.path.join(DOSSIER, "test_etape3.png")
    plt.savefig(chemin_fig, dpi=110)
    print(f"\nFigure enregistree : {chemin_fig}")

    print("\n=== Sauvegarde / chargement ===")
    chemin_modele = os.path.join(DOSSIER, "pmc_sauvegarde.txt")
    sauvegarder_pmc(chemin_modele, poids)
    poids_recharges = charger_pmc(chemin_modele)
    memes_poids = all(np.allclose(a, b) for a, b in zip(poids.weights + poids.biases, poids_recharges.weights + poids_recharges.biases))
    verifier("Modele recharge : memes poids", memes_poids)
    os.remove(chemin_modele)

    print("\n" + ("TOUS LES TESTS PASSENT" if tout_ok else "AU MOINS UN TEST ECHOUE"))
    plt.show()


if __name__ == "__main__":
    main()
