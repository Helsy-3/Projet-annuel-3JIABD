"""
afficher_dataset.py
Auteur : Fatima (adapte de la version initiale de Helsy pour le dataset couleur)

Affiche le contenu de dataset-img/dataset_fusion.npz (genere par construire_dataset_fusion.py) :
    1. une grille d'exemples par classe, tels que le modele les "voit" (32x32 couleur)
    2. le nombre d'images par classe (train / validation)
    3. l'image moyenne de chaque classe (utile pour reperer un biais de fond ou de luminosite)

Les figures sont enregistrees en PNG dans resultats/figures/ (prefixe dataset_, ecrasees a chaque lancement).

Utilisation (depuis la racine du repo) :
    python dataset-img/afficher_dataset.py
"""

import os

import matplotlib.pyplot as plt
import numpy as np

FICHIER = "dataset-img/dataset_fusion.npz"
DOSSIER_FIGURES = "resultats/figures"
EXEMPLES_PAR_CLASSE = 8


def vecteur_vers_image(vecteur, taille, couleur):
    """Operation inverse du flatten() : liste de nombres -> image 2D."""
    if couleur:
        return vecteur.reshape(taille, taille, 3)
    return vecteur.reshape(taille, taille)


def afficher_exemples(X, y, classes, taille, couleur):
    """Grille : une ligne par classe, EXEMPLES_PAR_CLASSE images par ligne."""
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(classes), EXEMPLES_PAR_CLASSE,
                             figsize=(EXEMPLES_PAR_CLASSE * 1.3, len(classes) * 1.5))
    for index_classe, nom in enumerate(classes):
        indices = np.where(y == index_classe)[0]
        choix = rng.choice(indices, EXEMPLES_PAR_CLASSE, replace=False)
        for colonne, i in enumerate(choix):
            ax = axes[index_classe, colonne]
            ax.imshow(vecteur_vers_image(X[i], taille, couleur),
                      cmap=None if couleur else "gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[index_classe, 0].set_ylabel(nom, fontsize=11, rotation=0, ha="right", va="center")
    fig.suptitle(f"Exemples du dataset ({taille}x{taille} pixels, ce que voit le modele)")
    fig.tight_layout()
    return fig


def afficher_repartition(y_train, y_val, classes):
    """Diagramme en barres : nombre d'images par classe dans train et validation."""
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - 0.2, np.bincount(y_train), width=0.4, label="train")
    ax.bar(x + 0.2, np.bincount(y_val), width=0.4, label="validation")
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Nombre d'images")
    ax.set_title("Repartition des classes")
    ax.legend()
    fig.tight_layout()
    return fig


def afficher_images_moyennes(X, y, classes, taille, couleur):
    """Moyenne de toutes les images d'une classe, pixel par pixel.
    Si une classe est beaucoup plus claire/sombre, le modele risque
    d'apprendre la luminosite ou le fond plutot que l'objet."""
    fig, axes = plt.subplots(1, len(classes), figsize=(len(classes) * 2.5, 3))
    for index_classe, nom in enumerate(classes):
        moyenne = X[y == index_classe].mean(axis=0)
        axes[index_classe].imshow(vecteur_vers_image(moyenne, taille, couleur),
                                  cmap=None if couleur else "gray", vmin=0, vmax=1)
        axes[index_classe].set_title(f"{nom}\nluminosite moy. = {moyenne.mean():.2f}")
        axes[index_classe].axis("off")
    fig.suptitle("Image moyenne par classe")
    fig.tight_layout()
    return fig


def main():
    data = np.load(FICHIER)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    classes = [str(c) for c in data["classes"]]
    taille = int(data["taille"])
    couleur = bool(data["couleur"])

    print(f"Classes : {classes}")
    print(f"Couleur : {'oui (RVB)' if couleur else 'non (gris)'} | taille : {taille}x{taille}")
    print(f"Train : {X_train.shape[0]} images | Validation : {X_val.shape[0]} images")
    print(f"Chaque image = vecteur de {X_train.shape[1]} valeurs entre "
          f"{X_train.min():.2f} et {X_train.max():.2f}")

    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    figures = {
        "dataset_exemples.png": afficher_exemples(X_train, y_train, classes, taille, couleur),
        "dataset_repartition.png": afficher_repartition(y_train, y_val, classes),
        "dataset_images_moyennes.png": afficher_images_moyennes(X_train, y_train, classes, taille, couleur),
    }
    for nom, fig in figures.items():
        fig.savefig(os.path.join(DOSSIER_FIGURES, nom), dpi=150)
    print(f"Figures enregistrees dans {DOSSIER_FIGURES}/")

    plt.show()


if __name__ == "__main__":
    main()