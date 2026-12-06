"""
construire_dataset_fusion.py
Construit dataset-img/dataset_fusion.npz a partir des images sources (dataset-img/source/)
et de dataset-img/split_fusion.csv.

Entrees :
    - dataset-img/source/<classe>/<nom>.jpg : les 3 634 images retenues (plastique, verre, metal)
    - dataset-img/split_fusion.csv : une ligne par image (provenance, colonne ordre), plus les
      images exclues (split = exclue). Les lignes exclues ne sont jamais utilisees.

Etapes :
    1. on lit split_fusion.csv et on garde les lignes dont split n'est pas "exclue", dans l'ordre de la colonne ordre
    2. on redimensionne chaque image en 32x32 RVB (LANCZOS) et on normalise entre 0 et 1
       (option --recadrer : on garde le centre de l'image avant le redimensionnement)
    3. on marque les images a fond blanc (bords quasi blancs)
    4. decoupage stratifie train 64 % / validation 16 % / test 20 %, graine fixe
    5. sauvegarde des donnees et des indices dans le .npz, et reecriture de split_fusion.csv
       (le split et le fond blanc sont mis a jour, la provenance est conservee)

Les options d'entrainement (equilibrage, augmentation) ne touchent que le train,
apres le decoupage : voir preparer_train() ci-dessous. Elles ne modifient pas le fichier .npz.

Utilisation (depuis la racine du repo) :
    venv/bin/python dataset-img/construire_dataset_fusion.py
    (reecrit dataset_fusion.npz et split_fusion.csv : ne pas lancer sans raison)
    (option --recadrer : experience archivee, non utilisee pour le dataset de reference)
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

COLONNES = ["fichier", "classe", "fond_blanc", "split", "ordre", "groupe_similarite", "sha256_rgb32",
            "archive_source", "chemin_source", "raison_exclusion", "conserve_comme"]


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


def lire_split(chemin):
    """Renvoie toutes les lignes de split_fusion.csv (images retenues et exclues)."""
    with open(chemin, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chemin_source(dossier_source, ligne):
    """Chemin de l'image source : dossier_source/<classe>/<nom du fichier>."""
    return os.path.join(dossier_source, ligne["classe"], os.path.basename(ligne["fichier"]))


def ecrire_split_csv(chemin, lignes):
    """Ecrit split_fusion.csv avec les colonnes de COLONNES."""
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLONNES)
        w.writeheader()
        w.writerows(lignes)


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
    parser.add_argument("--source", default="dataset-img/source", help="dossier des images sources")
    parser.add_argument("--csv", default="dataset-img/split_fusion.csv", help="fichier de provenance et de decoupage")
    parser.add_argument("--sortie", default="dataset-img/dataset_fusion.npz")
    parser.add_argument("--recadrer", action="store_true", help="garder le centre de chaque image")
    args = parser.parse_args()

    lignes = lire_split(args.csv)
    retenues = sorted((l for l in lignes if l["split"] != "exclue"), key=lambda l: int(l["ordre"]))
    fichiers = np.array([l["fichier"] for l in retenues])
    y = np.array([CLASSES.index(l["classe"]) for l in retenues], dtype=np.int32)
    X = np.array([image_vers_vecteur(chemin_source(args.source, l), args.recadrer) for l in retenues])
    # Le fond est mesure sur l'image COMPLETE (sans recadrage) : les groupes de fond sont les memes
    # dans la version recadree et la version normale.
    fond_blanc = np.array([est_fond_blanc(image_vers_vecteur(chemin_source(args.source, l), False))
                           for l in retenues])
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

    # split_fusion.csv : lignes retenues (split et fond mis a jour), puis lignes exclues inchangees
    sortie_csv = []
    for ensemble, idx in (("train", idx_train), ("validation", idx_val), ("test", idx_test)):
        for i in idx:
            sortie_csv.append({**retenues[i], "fond_blanc": bool(fond_blanc[i]), "split": ensemble})
    sortie_csv += [l for l in lignes if l["split"] == "exclue"]
    ecrire_split_csv(os.path.join(os.path.dirname(args.sortie), "split_fusion.csv"), sortie_csv)

    for nom, idx in (("train", idx_train), ("validation", idx_val), ("test", idx_test)):
        print(f"{nom} : {len(idx)}  par classe : {np.bincount(y[idx])}  fond blanc : {fond_blanc[idx].sum()}")
    print(f"Sauvegarde dans {args.sortie}")


if __name__ == "__main__":
    main()
