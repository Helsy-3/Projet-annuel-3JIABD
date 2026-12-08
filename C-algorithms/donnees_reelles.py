"""Chargement des images et prétraitement communs au notebook, aux tests et au serveur.

Le dataset est un dossier d'images, un sous-dossier par catégorie :
    dataset-img/source/plastique/*.jpg
    dataset-img/source/verre/*.jpg
    dataset-img/source/metal/*.jpg

Pour changer de dataset : modifier DOSSIER_IMAGES (et NOMS_CLASSES si les catégories changent).
Taille des images : modifier TAILLE, N_FEATURES se calcule à partir de TAILLE.
Ordre des catégories : indice 0, 1, 2 dans l'ordre de NOMS_CLASSES.
"""
from pathlib import Path

import numpy as np
from PIL import Image

RACINE = Path(__file__).resolve().parents[1]
DOSSIER_IMAGES = RACINE / "dataset-img" / "source"
NOMS_CLASSES = ("plastique", "verre", "metal")
TAILLE = 32                        # côté de l'image en pixels (carrée)
N_FEATURES = TAILLE * TAILLE * 3   # entrées des modèles : pixels x 3 couleurs (RVB)
EXTENSIONS_IMAGES = (".jpg", ".jpeg", ".png")

GRAINE_DECOUPAGE = 42
PART_VALIDATION = 0.16
PART_TEST = 0.20


def normaliser_pixels(X):
    """Pixels entre 0 et 1 -> entre -1 et 1 (2x - 1). Même transformation partout."""
    return np.ascontiguousarray(2 * np.asarray(X, dtype=np.float64) - 1)


def image_vers_vecteur(source, taille=TAILLE):
    """Photo (chemin ou fichier) -> vecteur de taille x taille x 3 valeurs entre -1 et 1.
    Même traitement pour l'entraînement, le notebook et le serveur : RVB, LANCZOS, puis 2x - 1."""
    with Image.open(source) as image:
        image = image.convert("RGB").resize((taille, taille), Image.LANCZOS)
        pixels = np.asarray(image, dtype=np.float64) / 255.0
    return normaliser_pixels(pixels.flatten())


def charger_images(dossier=DOSSIER_IMAGES, categories=NOMS_CLASSES, taille=TAILLE):
    """Lit toutes les images de chaque catégorie.
    Renvoie (X, y, chemins) : X de forme (nombre d'images, taille x taille x 3), y = indice de catégorie."""
    chemins, labels = [], []
    for indice, nom in enumerate(categories):
        for fichier in sorted((Path(dossier) / nom).iterdir()):
            if fichier.suffix.lower() in EXTENSIONS_IMAGES:
                chemins.append(fichier)
                labels.append(indice)
    X = np.array([image_vers_vecteur(chemin, taille) for chemin in chemins])
    return X, np.array(labels, dtype=np.int32), chemins


def decouper(y, graine=GRAINE_DECOUPAGE):
    """Découpage stratifié (par catégorie), reproductible : renvoie (idx_train, idx_validation, idx_test).
    Même graine = mêmes images dans chaque partie."""
    rng = np.random.default_rng(graine)
    idx_train, idx_val, idx_test = [], [], []
    for categorie in np.unique(y):
        idx = np.where(y == categorie)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * PART_TEST))
        n_val = int(round(len(idx) * PART_VALIDATION))
        idx_test += list(idx[:n_test])
        idx_val += list(idx[n_test:n_test + n_val])
        idx_train += list(idx[n_test + n_val:])
    return np.array(sorted(idx_train)), np.array(sorted(idx_val)), np.array(sorted(idx_test))


def charger_dataset_reel(partie):
    """Renvoie (X, y) pour 'train' ou 'validation'. Le jeu de test n'est pas chargé ici."""
    if partie == "test":
        raise ValueError("Le jeu de test est réservé à l'évaluation finale. Utiliser 'validation'.")
    if partie not in ("train", "validation"):
        raise ValueError("Partie inconnue : " + str(partie))
    X, y, _ = charger_images()
    idx_train, idx_val, _ = decouper(y)
    idx = idx_train if partie == "train" else idx_val
    return X[idx], y[idx]
