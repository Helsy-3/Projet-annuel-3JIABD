"""
exporter_modele_pmc.py - Copie le PMC retenu dans app/modeles/ pour que le serveur le charge.

Le PMC n'est pas reentraine ici : il a deja ete entraine et sauvegarde dans le notebook
(resultats/poids/, un fichier .txt de poids + un .json de parametres).
Le serveur ne reentraine jamais au demarrage.

Utilisation (depuis la racine du repo), a relancer seulement si le modele retenu change :
    python app/exporter_modele_pmc.py
"""

import json
import os
import re
import shutil

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOSSIER_POIDS = os.path.join(RACINE, "resultats", "poids")
DOSSIER_MODELES = os.path.join(RACINE, "app", "modeles")

# Parametres du modele retenu (configuration 1 sans equilibrage, learning rate 0.001, graine 42)
PARAMETRES_RETENUS = {"couches": [32, 16], "learning_rate": 0.001, "graine": 42, "pretraitement": "2x-1"}


def trouver_experience():
    """Renvoie le nom (sans extension) de l'experience dont les parametres correspondent."""
    for fichier in sorted(os.listdir(DOSSIER_POIDS)):
        if not re.fullmatch(r"hyper_lr0\.001_couches32-16_graine42_[0-9a-f]{8}\.json", fichier):
            continue
        with open(os.path.join(DOSSIER_POIDS, fichier), encoding="utf-8") as f:
            parametres = json.load(f)["parametres"]
        if all(parametres[cle] == valeur for cle, valeur in PARAMETRES_RETENUS.items()):
            return fichier[:-5]
    raise FileNotFoundError("Aucune experience PMC correspondant aux parametres retenus.")


def main():
    nom = trouver_experience()
    os.makedirs(DOSSIER_MODELES, exist_ok=True)
    shutil.copyfile(os.path.join(DOSSIER_POIDS, nom + ".txt"), os.path.join(DOSSIER_MODELES, "pmc_final.txt"))
    shutil.copyfile(os.path.join(DOSSIER_POIDS, nom + ".json"), os.path.join(DOSSIER_MODELES, "pmc_final.json"))
    print("PMC exporte depuis :", nom)
    print("Fichiers :", os.path.join(DOSSIER_MODELES, "pmc_final.txt"), "et pmc_final.json")


if __name__ == "__main__":
    main()
