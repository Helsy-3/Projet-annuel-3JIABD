"""
construire_dataset_fusion.py
Construit dataset-img/dataset_fusion.npz a partir du dataset fusionne
(ressources-perso/EcoSort_dataset_fusionne).

Etapes (construction) :
    1. on retire les images exclues (ressources-perso/exclusions_validees.csv), sans supprimer de fichier
    2. on redimensionne chaque image en 32x32 RVB (LANCZOS) et on normalise entre 0 et 1
       (option --recadrer : on garde le centre de l'image avant le redimensionnement)
    3. on marque les images a fond blanc (bords quasi blancs)
    4. decoupage stratifie train 64 % / validation 16 % / test 20 %, graine fixe
    5. sauvegarde des donnees, des indices et de split_fusion.csv

Les options d'entrainement (equilibrage, augmentation) ne touchent que le train,
apres le decoupage : voir preparer_train() ci-dessous. Elles ne modifient pas le fichier .npz.

Utilisation (depuis la racine du repo) :
    python dataset-img/construire_dataset_fusion.py
    (option --recadrer : experience archivee, voir dataset-img/DATASET.md)
"""

import argparse
import csv
import os

import numpy as np
from PIL import Image

GRAINE = 42
PART_VALIDATION = 0.16
PART_TEST = 0.20
TAILLE = 32
SEUIL_BLANC = 0.85     # un pixel est blanc si ses 3 canaux sont > 0.85
PART_BORD_BLANC = 0.8  # une image est a fond blanc si 80 % de son cadre est blanc

# Meme ordre que le reste du projet : 0 = plastique, 1 = verre, 2 = metal
CLASSES = ["plastique", "verre", "metal"]
CORRESPONDANCE = {"plastic": 0, "glass": 1, "metal": 2}


def image_vers_vecteur(chemin, recadrer=False):
    """Ouvre une image, la met en 32x32 RVB (LANCZOS), la normalise et l'applatit.
    recadrer=True : on ne garde que le centre (80 % de la largeur et de la hauteur)."""
    image = Image.open(chemin).convert("RGB")
    if recadrer:
        l, h = image.size
        image = image.crop((int(0.1 * l), int(0.1 * h), int(0.9 * l), int(0.9 * h)))
    image = image.resize((TAILLE, TAILLE), Image.LANCZOS)
    return np.asarray(image, dtype=np.float64).flatten() / 255.0


def est_fond_blanc(vecteur):
    """True si la plus grande partie du cadre de l'image est blanche."""
    image = vecteur.reshape(TAILLE, TAILLE, 3)
    cadre = np.concatenate([
        image[:2].reshape(-1, 3), image[-2:].reshape(-1, 3),
        image[:, :2].reshape(-1, 3), image[:, -2:].reshape(-1, 3),
    ])
    return (cadre.min(axis=1) > SEUIL_BLANC).mean() > PART_BORD_BLANC


def lire_fichiers_retenus(racine):
    """Renvoie (fichier, classe) pour chaque image qui n'est pas exclue."""
    exclus = set()
    with open(os.path.join(racine, "exclusions_validees.csv"), encoding="utf-8") as f:
        for ligne in csv.DictReader(f):
            exclus.add(ligne["fichier_exclu"])
    retenus = []
    with open(os.path.join(racine, "EcoSort_dataset_fusionne", "manifest.csv"), encoding="utf-8-sig") as f:
        for ligne in csv.DictReader(f):
            if ligne["fichier"] not in exclus:
                retenus.append((ligne["fichier"], ligne["classe"]))
    return retenus


def decouper_stratifie(y, rng):
    """Renvoie trois tableaux d'indices (train, validation, test), par classe."""
    idx_train, idx_val, idx_test = [], [], []
    for classe in np.unique(y):
        idx = np.where(y == classe)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * PART_TEST))
        n_val = int(round(len(idx) * PART_VALIDATION))
        idx_test += list(idx[:n_test])
        idx_val += list(idx[n_test:n_test + n_val])
        idx_train += list(idx[n_test + n_val:])
    return np.array(sorted(idx_train)), np.array(sorted(idx_val)), np.array(sorted(idx_test))


def preparer_train(X, y, fond_blanc, rng, equilibrer=False, equilibrer_fond=False, augmenter=False):
    """Applique les options d'entrainement au train seulement.
    equilibrer       : meme nombre d'images par classe (celui de la plus petite classe)
    equilibrer_fond  : en plus, chaque classe garde autant d'images a fond blanc que de fond non blanc
                       (si une categorie manque d'images, on prend toutes celles qui existent
                       et on complete avec l'autre type de fond)
    augmenter        : ajoute une copie retournee horizontalement de chaque image
    Renvoie (X, y)."""
    if equilibrer or equilibrer_fond:
        n = min(np.sum(y == c) for c in np.unique(y))
        idx = []
        for c in np.unique(y):
            idx_c = np.where(y == c)[0]
            if not equilibrer_fond:
                idx += list(rng.choice(idx_c, n, replace=False))
                continue
            blancs = idx_c[fond_blanc[idx_c]]
            non_blancs = idx_c[~fond_blanc[idx_c]]
            n_blanc = min(n // 2, len(blancs))
            n_non_blanc = min(n - n_blanc, len(non_blancs))
            n_blanc = min(n - n_non_blanc, len(blancs))  # completer avec les blancs si besoin
            idx += list(rng.choice(blancs, n_blanc, replace=False))
            idx += list(rng.choice(non_blancs, n_non_blanc, replace=False))
        idx = np.array(sorted(idx))
        X, y = X[idx], y[idx]
    if augmenter:
        X_img = X.reshape(-1, TAILLE, TAILLE, 3)
        X_flip = X_img[:, :, ::-1, :].reshape(len(X), -1)
        X, y = np.concatenate([X, X_flip]), np.concatenate([y, y])
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", default="ressources-perso")
    parser.add_argument("--sortie", default="dataset-img/dataset_fusion.npz")
    parser.add_argument("--recadrer", action="store_true", help="garder le centre de chaque image")
    args = parser.parse_args()

    retenus = lire_fichiers_retenus(args.racine)
    dossier_images = os.path.join(args.racine, "EcoSort_dataset_fusionne")
    X = np.array([image_vers_vecteur(os.path.join(dossier_images, f), args.recadrer) for f, _ in retenus])
    y = np.array([CORRESPONDANCE[c] for _, c in retenus], dtype=np.int32)
    fichiers = np.array([f for f, _ in retenus])
    # Le fond est mesure sur l'image COMPLETE (sans recadrage) : les groupes de fond sont les memes
    # dans la version recadree et la version normale.
    fond_blanc = np.array([est_fond_blanc(image_vers_vecteur(os.path.join(dossier_images, f), False))
                           for f, _ in retenus])
    print(f"Images retenues : {len(y)}  par classe : {np.bincount(y)}")

    rng = np.random.default_rng(GRAINE)
    idx_train, idx_val, idx_test = decouper_stratifie(y, rng)

    np.savez_compressed(
        args.sortie,
        X_train=X[idx_train], y_train=y[idx_train], fond_train=fond_blanc[idx_train],
        X_val=X[idx_val], y_val=y[idx_val], fond_val=fond_blanc[idx_val],
        X_test=X[idx_test], y_test=y[idx_test], fond_test=fond_blanc[idx_test],
        idx_train=idx_train, idx_val=idx_val, idx_test=idx_test,
        fichiers=fichiers, classes=np.array(CLASSES),
        taille=TAILLE, couleur=True, graine=GRAINE, recadre=args.recadrer,
    )
    dossier_sortie = os.path.dirname(args.sortie)
    with open(os.path.join(dossier_sortie, "split_fusion.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "classe", "fond_blanc", "split"])
        for ensemble, idx in (("train", idx_train), ("validation", idx_val), ("test", idx_test)):
            for i in idx:
                w.writerow([fichiers[i], CLASSES[y[i]], bool(fond_blanc[i]), ensemble])

    for nom, idx in (("train", idx_train), ("validation", idx_val), ("test", idx_test)):
        print(f"{nom} : {len(idx)}  par classe : {np.bincount(y[idx])}  fond blanc : {fond_blanc[idx].sum()}")
    print(f"Sauvegarde dans {args.sortie}")


if __name__ == "__main__":
    main()
