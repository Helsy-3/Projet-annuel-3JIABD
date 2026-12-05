import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "C-algorithms"))
from donnees_reelles import NOMS_CLASSES, N_FEATURES, image_vers_vecteur, charger_dataset_reel

from test_etape3 import PerceptronMultiCouches, sauvegarder_pmc, charger_pmc
import numpy as np

def main():
    X, y = charger_dataset_reel("train")
    Xt, yt = charger_dataset_reel("test")
    modele = PerceptronMultiCouches([N_FEATURES, 32, 16, len(NOMS_CLASSES)], epochs=30, learning_rate=0.01)
    modele.train_PerceptronMultiCouches(X, y)
    dossier = Path(__file__).resolve().parent / "modeles"
    dossier.mkdir(exist_ok=True)
    chemin = dossier / "pmc_weights.txt"
    if sauvegarder_pmc(chemin, modele) != 0:
        raise OSError("Sauvegarde PMC impossible")
    recharge = charger_pmc(chemin, N_FEATURES)
    assert np.allclose(modele.predire_Perceptron_MultiCouches(Xt[:10]), recharge.predire_Perceptron_MultiCouches(Xt[:10]))
    print("Accuracy train :", (modele.predire(X) == y).mean())
    print("Accuracy test :", (modele.predire(Xt) == yt).mean())

if __name__ == "__main__":
    main()
