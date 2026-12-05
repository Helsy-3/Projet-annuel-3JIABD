import sys
import requests
from pathlib import Path

# Adresse du serveur Flask
URL = "http://127.0.0.1:5000"

# Désactiver l'utilisation des proxys système
session = requests.Session()
session.trust_env = False


# --------------------------------------------------
# 1. TRANSFORMER UNE IMAGE EN VECTEUR
# --------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "C-algorithms"))
from donnees_reelles import NOMS_CLASSES, image_vers_vecteur

# --------------------------------------------------
# 2. COMMUNIQUER AVEC LE SERVEUR ET PREDIRE
# --------------------------------------------------

def main():

    # Vérifier que le serveur fonctionne
    try:
        reponse = session.get(f"{URL}/ping", timeout=5)
        reponse.raise_for_status()

        etat = reponse.json()

        print("Connexion au serveur :", URL)
        print("Endpoint de vérification :", f"{URL}/ping")
        print("État du serveur :", etat)

        if len(etat.get("modeles_charges", [])) != len(NOMS_CLASSES):
            print("Erreur : les trois modèles RBF ne sont pas chargés.")
            return

    except requests.exceptions.RequestException as e:
        print("Impossible de contacter le serveur Flask.")
        print("Vérifie qu'il est bien démarré.")
        print("Détail :", e)
        return

    # Vérifier qu'une image a été fournie
    if len(sys.argv) < 2:
        print("Utilisation :")
        print("python3 app/client.py chemin/vers/image.jpg")
        return

    chemin_photo = sys.argv[1]

    try:

        # Transformer l'image en vecteur
        vecteur = image_vers_vecteur(chemin_photo)

        print("Image analysée :", chemin_photo)
        print("Nombre de caractéristiques :", len(vecteur))

        # Envoyer le vecteur au serveur Flask
        reponse = session.post(
            f"{URL}/predict",
            json={"vecteur": vecteur.tolist()},
            timeout=10
        )

        reponse.raise_for_status()

        resultat = reponse.json()

        # Afficher le résultat
        print("\nRésultat de la prédiction :")
        print("Classe prédite :", resultat["classe"])

        print("\nScores par classe :")

        for classe, score in resultat["scores"].items():
            print(f"{classe} : {score:.6f}")

    except FileNotFoundError as e:
        print("Erreur :", e)

    except requests.exceptions.HTTPError as e:
        print("Erreur HTTP :", e)
        try:
            print("Détail :", reponse.json())
        except ValueError:
            pass

    except requests.exceptions.RequestException as e:
        print("Erreur lors de la requête :", e)

    except Exception as e:
        print("Erreur :", e)


# --------------------------------------------------
# 3. POINT D'ENTREE DU PROGRAMME
# --------------------------------------------------

if __name__ == "__main__":
    main()