"""
prepare_dataset.py
Auteur : Helsy  (a completer : nom de chaque membre qui modifie ce fichier)

Transforme le dataset Kaggle "Drinking Waste Classification" (licence CC0)
(https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification)
en un dataset a 3 classes pret pour nos modeles C :

    0 = plastique   <- dossier "PET"     (bouteilles plastique)
    1 = verre       <- dossier "Glass"   (bouteilles en verre)
    2 = metal       <- dossier "AluCan"  (canettes alu)

Le dossier "HDPEM" (bouteilles de lait en plastique) est volontairement ignore.

Etapes :
    1. on lit les images des dossiers qui nous interessent
    2. on equilibre les classes (meme nombre d'images par classe)
    3. on redimensionne chaque image (32x32 par defaut) et on la normalise entre 0 et 1
    4. on applatit l'image en un vecteur (flatten)
    5. on separe en train (80 %) / test (20 %) en gardant les memes proportions par classe
    6. on sauvegarde tout dans un fichier .npz (format numpy)

Utilisation (depuis la racine du repo) :
    kaggle datasets download -d arkadiyhacks/drinking-waste-classification --unzip -p dataset-img/kaggle
    python dataset-img/prepare_dataset.py

Options utiles :
    --taille 32          taille des images (32 -> 32x32)
    --couleur            garder les couleurs RGB (sinon niveaux de gris)
    --max-par-classe 1000 nombre max d'images par classe
"""

import argparse
import os

import numpy as np
from PIL import Image

# Nom de la classe -> liste des dossiers Kaggle qui vont dedans
CLASSES = {
    "plastique": ["PET"],
    "verre": ["Glass"],
    "metal": ["AluCan"],
}
NOMS_CLASSES = list(CLASSES.keys())  # l'index dans cette liste = le numero de classe

EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def trouver_dossier(racine, nom):
    """Cherche un dossier qui s'appelle `nom` n'importe ou sous `racine`
    (le zip Kaggle contient un sous-dossier, on ne veut pas dependre de son nom)."""
    for chemin, sous_dossiers, _ in os.walk(racine):
        if nom in sous_dossiers:
            return os.path.join(chemin, nom)
    raise FileNotFoundError(f"Dossier '{nom}' introuvable dans {racine}")


def lister_images(dossier):
    fichiers = sorted(os.listdir(dossier))
    return [os.path.join(dossier, f) for f in fichiers if f.lower().endswith(EXTENSIONS)]


def image_vers_vecteur(chemin, taille, couleur):
    """Ouvre une image, la redimensionne, la normalise (0-1) et l'applatit."""
    image = Image.open(chemin)
    image = image.convert("RGB" if couleur else "L")  # "L" = niveaux de gris
    image = image.resize((taille, taille))
    tableau = np.asarray(image, dtype=np.float64) / 255.0
    return tableau.flatten()


def selectionner_chemins(racine, max_par_classe, rng):
    """Renvoie, pour chaque classe, une liste de chemins d'images equilibree."""
    chemins_par_classe = {}
    for nom_classe, dossiers_kaggle in CLASSES.items():
        # Pour le verre, on prend autant d'images de chaque couleur de verre,
        # sinon le modele risquerait d'apprendre "verre = marron" par exemple.
        listes = [lister_images(trouver_dossier(racine, d)) for d in dossiers_kaggle]
        for liste in listes:
            rng.shuffle(liste)
        par_dossier = max_par_classe // len(listes)
        chemins = []
        for liste in listes:
            chemins += liste[:par_dossier]
        chemins_par_classe[nom_classe] = chemins
        print(f"{nom_classe:10s}: " + ", ".join(
            f"{d}={len(l)}" for d, l in zip(dossiers_kaggle, listes)))

    # Equilibrage : toutes les classes ont le meme nombre d'images que la plus petite
    n = min(len(c) for c in chemins_par_classe.values())
    for nom_classe in chemins_par_classe:
        chemins_par_classe[nom_classe] = chemins_par_classe[nom_classe][:n]
    print(f"-> {n} images gardees par classe")
    return chemins_par_classe


def separer_train_test(X, y, part_test, rng):
    """Split stratifie : on prend part_test % de CHAQUE classe pour le test."""
    idx_train, idx_test = [], []
    for classe in np.unique(y):
        idx = np.where(y == classe)[0]
        rng.shuffle(idx)
        n_test = int(len(idx) * part_test)
        idx_test += list(idx[:n_test])
        idx_train += list(idx[n_test:])
    idx_train, idx_test = np.array(idx_train), np.array(idx_test)
    rng.shuffle(idx_train)
    rng.shuffle(idx_test)
    return X[idx_train], X[idx_test], y[idx_train], y[idx_test]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="dataset-img/kaggle")
    parser.add_argument("--sortie", default="dataset-img/dataset.npz")
    parser.add_argument("--taille", type=int, default=32)
    parser.add_argument("--couleur", action="store_true")
    parser.add_argument("--max-par-classe", type=int, default=1000)
    parser.add_argument("--part-test", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)  # meme seed -> meme dataset a chaque fois
    chemins_par_classe = selectionner_chemins(args.source, args.max_par_classe, rng)

    X, y = [], []
    for index_classe, nom_classe in enumerate(NOMS_CLASSES):
        for chemin in chemins_par_classe[nom_classe]:
            try:
                X.append(image_vers_vecteur(chemin, args.taille, args.couleur))
                y.append(index_classe)
            except OSError:
                print(f"Image illisible ignoree : {chemin}")
    X = np.array(X)
    y = np.array(y, dtype=np.int32)

    X_train, X_test, y_train, y_test = separer_train_test(X, y, args.part_test, rng)

    np.savez_compressed(
        args.sortie,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        classes=np.array(NOMS_CLASSES),
        taille=args.taille, couleur=args.couleur,
    )
    print(f"\nX_train : {X_train.shape}  y_train : {np.bincount(y_train)}")
    print(f"X_test  : {X_test.shape}  y_test  : {np.bincount(y_test)}")
    print(f"Sauvegarde dans {args.sortie}")


if __name__ == "__main__":
    main()