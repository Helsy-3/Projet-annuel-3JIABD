"""Télécharge des photos de produits depuis Open Food Facts (licence CC BY-SA)
et les ajoute au dataset (train/test) pour les classes metal, plastic et verre.

Usage : python dataset-img/telecharger_openfoodfacts.py [--par-classe 1000] [--ratio-test 0.2]
"""
import argparse
import random
import time
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

RACINE = Path(__file__).resolve().parent
API = "https://world.openfoodfacts.org/api/v2/search"
HEADERS = {"User-Agent": "ESGIDatasetBuilder/1.0 (projet etudiant)"}
PAUSE_RECHERCHE = 7  # l'API limite les recherches à ~10 par minute

# classe -> (requêtes, tags d'emballage interdits)
CLASSES = {
    "plastic": (
        [{"categories_tags_en": "waters", "packaging_tags_en": "plastic"},
         {"categories_tags_en": "sodas", "packaging_tags_en": "plastic"},
         {"categories_tags_en": "beverages", "packaging_tags_en": "plastic"}],
        {"en:glass", "en:can", "en:metal", "en:aluminium"},
    ),
    "metal": (
        [{"categories_tags_en": "beverages", "packaging_tags_en": "can"}],
        {"en:glass", "en:plastic-bottle", "en:pet-bottle"},
    ),
    "verre": (
        [{"categories_tags_en": "beers", "packaging_tags_en": "glass"},
         {"categories_tags_en": "wines", "packaging_tags_en": "glass"},
         {"categories_tags_en": "beverages", "packaging_tags_en": "glass"}],
        {"en:can", "en:plastic-bottle", "en:pet-bottle", "en:aluminium"},
    ),
}


def rechercher(params, page, essais=6):
    p = {**params, "fields": "code,image_front_url,packaging_tags",
         "page_size": 100, "page": page}
    for i in range(essais):
        time.sleep(PAUSE_RECHERCHE)
        try:
            r = requests.get(API, params=p, headers=HEADERS, timeout=30)
            if r.headers.get("content-type", "").startswith("application/json"):
                return r.json().get("products", [])
        except requests.RequestException:
            pass
        attente = 15 * (i + 1)
        print(f"    limité par l'API, nouvel essai dans {attente}s")
        time.sleep(attente)
    return None


def candidats(classe, voulu, deja_vus):
    requetes, interdits = CLASSES[classe]
    trouves = []
    for params in requetes:
        page = 1
        while len(trouves) < voulu * 1.15:
            produits = rechercher(params, page)
            if not produits:
                break
            for prod in produits:
                url, code = prod.get("image_front_url"), prod.get("code")
                if not url or code in deja_vus:
                    continue
                if interdits & set(prod.get("packaging_tags", [])):
                    continue
                deja_vus.add(code)
                trouves.append((code, url))
            print(f"  [{classe}] {params} page {page} -> {len(trouves)} candidats")
            page += 1
        if len(trouves) >= voulu * 1.15:
            break
    return trouves


def prochain_numero(classe):
    nums = [int(f.stem) for d in ("train", "test")
            for f in (RACINE / d / classe).iterdir() if f.stem.isdigit()]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--par-classe", type=int, default=1000)
    ap.add_argument("--ratio-test", type=float, default=0.2)
    args = ap.parse_args()

    random.seed(42)
    deja_vus = set()
    session = requests.Session()
    session.headers.update(HEADERS)

    for classe in CLASSES:
        print(f"\n=== {classe} ===")
        liste = candidats(classe, args.par_classe, deja_vus)
        random.shuffle(liste)
        num = prochain_numero(classe)
        ok = 0
        for code, url in liste:
            if ok >= args.par_classe:
                break
            try:
                r = session.get(url, timeout=30)
                r.raise_for_status()
                img = Image.open(BytesIO(r.content)).convert("RGB")
            except Exception as e:
                print(f"  échec {code}: {e}")
                continue
            if min(img.size) < 100:
                continue
            split = "test" if random.random() < args.ratio_test else "train"
            img.save(RACINE / split / classe / f"{num:03d}.jpg", quality=92)
            num += 1
            ok += 1
            if ok % 50 == 0:
                print(f"  [{classe}] {ok}/{args.par_classe} images enregistrées")
            time.sleep(0.2)
        print(f"  [{classe}] terminé : {ok} images ajoutées")


if __name__ == "__main__":
    main()
