"""Dataset et prétraitement communs au notebook, aux scripts d'entraînement, aux tests et au serveur.

- Dataset unique : dataset-img/dataset_fusion.npz (3 634 images, 32x32 RVB, découpage fixe).
- Ordre des classes : 0 = plastique, 1 = verre, 2 = métal.
- Entrée des modèles : 3 072 valeurs (32 x 32 x 3), normalisées entre -1 et 1 (2x - 1).
- Le jeu de test n'est pas chargé ici : il est déjà consommé, et le jeu externe a son propre dossier.
"""
from pathlib import Path
import numpy as np
from PIL import Image

RACINE = Path(__file__).resolve().parents[1]
CHEMIN_DATASET = RACINE / "dataset-img" / "dataset_fusion.npz"
NOMS_CLASSES = ("plastique", "verre", "metal")
TAILLE = 32
N_FEATURES = TAILLE * TAILLE * 3  # 32 x 32 pixels, 3 couleurs (RVB)

# Nom de partie demandé -> clé dans le fichier .npz
PARTIES = {"train": "train", "validation": "val"}


def normaliser_pixels(X):
    """Pixels entre 0 et 1 -> entre -1 et 1 (2x - 1). Même transformation partout."""
    return np.ascontiguousarray(2 * np.asarray(X, dtype=np.float64) - 1)


def charger_dataset_reel(partie):
    """Renvoie (X, y) pour 'train' ou 'validation' ; X est normalisé entre -1 et 1."""
    if partie == "test":
        raise ValueError("Le jeu de test n'est pas utilisé ici (déjà consommé). Utiliser 'validation'.")
    if partie not in PARTIES:
        raise ValueError("Partie inconnue : " + str(partie))
    cle = PARTIES[partie]
    with np.load(CHEMIN_DATASET, allow_pickle=False) as data:
        noms = [str(nom) for nom in data["classes"]]
        conversion = np.array([NOMS_CLASSES.index(n) for n in noms])
        X_brut = np.asarray(data["X_" + cle], dtype=np.float64)
        y = np.ascontiguousarray(conversion[data["y_" + cle]], dtype=np.int32)
        if int(data["taille"]) != TAILLE or not bool(data["couleur"]) or X_brut.shape != (len(y), N_FEATURES):
            raise ValueError("Dataset incompatible : attendu 32x32 couleur")
        if not np.isfinite(X_brut).all() or np.any((X_brut < 0) | (X_brut > 1)):
            raise ValueError("Pixels invalides")
    return normaliser_pixels(X_brut), y


def image_vers_vecteur(source):
    """Photo (chemin ou fichier) -> vecteur de 3 072 valeurs entre -1 et 1.
    Même traitement que dataset-img/construire_dataset_fusion.py : RVB, LANCZOS 32x32, puis 2x - 1."""
    with Image.open(source) as image:
        image = image.convert("RGB").resize((TAILLE, TAILLE), Image.LANCZOS)
        pixels = np.asarray(image, dtype=np.float64) / 255.0
    return normaliser_pixels(pixels.flatten())
