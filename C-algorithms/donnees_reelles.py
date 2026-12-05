"""Format commun du dataset Kaggle et des images du client."""
from pathlib import Path
import numpy as np
from PIL import Image
RACINE = Path(__file__).resolve().parents[1]
NOMS_CLASSES = ("plastique", "verre", "metal")
TAILLE = 32
N_FEATURES = TAILLE ** 2

def charger_dataset_reel(partie):
    if partie not in ("train", "test"):
        raise ValueError("Partie inconnue")
    with np.load(RACINE / "dataset-img/dataset.npz", allow_pickle=False) as data:
        noms = list(data["classes"])
        conversion = np.array([NOMS_CLASSES.index(n) for n in noms])
        X = np.ascontiguousarray(data["X_" + partie], dtype=np.float64)
        y = np.ascontiguousarray(conversion[data["y_" + partie]], dtype=np.int32)
        if int(data["taille"]) != TAILLE or bool(data["couleur"]) or X.shape != (len(y), N_FEATURES):
            raise ValueError("Dataset incompatible : attendu 32x32 gris")
        if not np.isfinite(X).all() or np.any((X < 0) | (X > 1)):
            raise ValueError("Pixels invalides")
        return X, y

def image_vers_vecteur(source):
    with Image.open(source) as image:
        return (np.asarray(image.convert("L").resize((TAILLE, TAILLE)), dtype=np.float64) / 255).flatten()
