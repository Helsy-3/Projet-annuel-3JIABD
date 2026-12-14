"""
donnees_reelles.py - Réglages communs entre le serveur et le notebook.

Ce fichier contient :
  - l'ordre des catégories (le même que dans le notebook) ;
  - la taille des images (16 x 16 pixels, RVB) ;
  - la fonction qui transforme une photo en vecteur de 768 valeurs entre -0.5 et 0.5 (pixel / 255 - 0.5).

Le notebook garde sa propre copie de cette fonction pour rester autonome.
app/verifier_coherence.py vérifie que les deux donnent exactement le même vecteur.
"""

import numpy as np
from PIL import Image

# Même ordre que la liste "categories" du notebook (les numéros 0, 1, 2 en découlent).
NOMS_CLASSES = ["metal", "verre", "plastic"]

TAILLE_IMAGE = (16, 16)
NB_ENTREES = TAILLE_IMAGE[0] * TAILLE_IMAGE[1] * 3   # 16 x 16 x 3 couleurs = 768


def image_vers_vecteur(source):
    """source : chemin d'un fichier ou fichier ouvert (par exemple une photo envoyée au serveur).
    Renvoie un tableau de 768 valeurs entre -0.5 et 0.5 (pixel / 255 - 0.5)."""
    img = Image.open(source).convert("RGB").resize(TAILLE_IMAGE)
    return (np.asarray(img, dtype=np.float64) / 255.0 - 0.5).flatten()

