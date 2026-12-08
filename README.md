# Projet annuel 

## Mode d'emploi

Toutes les commandes se lancent depuis la **racine du projet** (le dossier qui contient `projet.ipynb`, `app/` et `C-algorithms/`), sauf indication contraire. Les commandes sont identiques sous Ubuntu et sous Mac, sauf la première installation.

### 1. Installer les outils (une seule fois)

- **Ubuntu** : `sudo apt install python3 python3-venv gcc`
- **Mac** : installer les outils de ligne de commande Xcode avec `xcode-select --install`. Ils fournissent `gcc` (en réalité Clang : les commandes restent les mêmes). Python 3 depuis python.org ou Homebrew.
- **VS Code** : extensions « Python » et « Jupyter ».

### 2. Créer l'environnement Python

Depuis la racine du projet :

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

- `source venv/bin/activate` : à refaire dans chaque nouveau terminal. Le préfixe `(venv)` doit apparaître.
- Chaque membre crée son propre dossier `venv/` ; ne pas copier celui d'un autre ordinateur.

### 3. Compiler les bibliothèques C

Depuis la racine du projet (même commandes sous Ubuntu et Mac) :

```bash
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE1.basicPerceptron.c -o C-algorithms/ETAPE1.basicPerceptron.so -lm
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE2.xor.c C-algorithms/ETAPE1.basicPerceptron.c -o C-algorithms/ETAPE2.xor.so -lm
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE3.multiLayersPerceptron.c C-algorithms/utils.c -o C-algorithms/ETAPE3.multiLayersPerceptron.so -lm
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE5.RBF.c C-algorithms/utils.c -o C-algorithms/ETAPE5.RBF.so -lm
```

- `ETAPE2.xor.c` appelle la fonction du perceptron simple : il faut donc aussi compiler `ETAPE1.basicPerceptron.c` avec lui.
- Les fichiers `.so` ne sont pas dans Git : à recompiler sur chaque machine, et après chaque modification d'un fichier `.c`.
- La compilation sur Mac n'a pas encore été testée sur la machine du projet. En cas de `gcc: command not found`, relancer `xcode-select --install`.

### 4. Préparer les images

Les images ne sont pas dans Git. Le dossier attendu est :

```
dataset-img/source/plastique/   766 images
dataset-img/source/verre/       766 images
dataset-img/source/metal/       766 images
```

Le dataset est équilibré : 766 images par catégorie (la classe la moins représentée, le métal, fixe la taille). La sélection des images gardées a été faite une fois, avec la graine 42, en répartissant les choix entre des groupes d'images visuellement proches. Les images retirées ne sont pas dans le dépôt. La liste des décisions est dans `ressources-perso/selection_equilibrage_2026-12-08.csv`.

Pour les obtenir, soit décompresser dans `dataset-img/` l'archive ZIP partagée (elle contient `source/`), soit télécharger les jeux Kaggle ci-dessous et copier les images dans ces trois dossiers, puis équilibrer à 766 par catégorie.

Contrôle (depuis la racine) : `ls dataset-img/source/plastique | wc -l` doit donner 766.

Le code lit ce dossier (`C-algorithms/donnees_reelles.py`) :
- images RVB redimensionnées en carré (`TAILLE = 32`, filtre LANCZOS), puis valeurs entre -1 et 1 (`2x - 1`) ;
- découpage stratifié par catégorie : 64 % entraînement, 16 % validation, 20 % test, graine 42 ;
- le jeu de test n'est pas utilisé par le notebook : il est réservé à l'évaluation finale.

Pour remplacer le dataset en gardant la même structure (`dataset-img/source/plastique/`, `verre/`, `metal/`) : aucun changement de code n'est nécessaire, car le chargeur lit toutes les images de chaque dossier et le découpage est stratifié. Il faut ensuite relancer le notebook (`Restart Kernel` puis `Run All`), puis exporter les nouveaux modèles (section 5) : les fichiers de `app/modeles/` ne correspondent qu'au dataset avec lequel ils ont été entraînés. Pour un dataset avec d'autres catégories ou une autre taille : modifier `DOSSIER_IMAGES`, `NOMS_CLASSES` et `TAILLE` dans `donnees_reelles.py`, et le serveur (`app/server.py`) doit suivre.

**Sources (jeux Kaggle).**

- `archive.zip` (3 602 images retenues) : [mostafaabla/garbage-classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification). Licence indiquée : « Database: Open Database, Contents: © Original Authors ».
- `archive(1).zip` (32 images retenues : 28 verre, 4 plastique) : [feyzazkefe/trashnet](https://www.kaggle.com/datasets/feyzazkefe/trashnet). Licence à relire sur la page Kaggle (non vérifiée ici). Dépôt d'origine : [garythung/trashnet](https://github.com/garythung/trashnet), indiqué MIT sur GitHub.

**Droits de redistribution.** La licence « Open Database » couvre la base de données ; les images restent © de leurs auteurs. Tant que ces droits ne sont pas vérifiés, les images ne doivent pas être publiées sur GitHub.

**Ancienne fusion.** Les fichiers de l'ancienne fusion (`dataset_fusion.npz`, `split_fusion.csv`, `construire_dataset_fusion.py`, `afficher_dataset.py`) et le dossier `test_externe/` ont été retirés du dépôt le 8/12/2026 : ils ne sont plus utilisés. Ils sont archivés localement (hors Git).

**Limite du protocole.** Le découpage est stratifié par catégorie, pas par groupe de similarité : des photos très proches peuvent se retrouver dans des ensembles différents. Cette limite doit être mentionnée dans le rapport.

### 5. Ouvrir et exécuter le notebook (VS Code)

1. Dans VS Code, ouvrir le dossier du projet (`File > Open Folder`), puis ouvrir `projet.ipynb`.
2. Choisir l'interpréteur : en haut à droite du notebook, `Select Kernel` > `Python Environments` > celui du dossier `venv` (`venv/bin/python`).
3. Relancer proprement : menu `Kernel` > `Restart Kernel`, puis `Run All` (ou `Run` > `Run All Cells`).
4. L'ordre des sections : données, fonctions communes, perceptron, XOR, PMC, RBF, export, comparaison.

Chaque modèle a une cellule **PARAMÈTRES** (learning rate, nombre de couches et de neurones, époques, arrêt anticipé, nombre de centres, gamma...). Pour tester une valeur : modifier la cellule, puis relancer cette cellule et les suivantes.

- Durée : les entraînements prennent plusieurs minutes. La durée complète n'a pas été mesurée sur les paramètres par défaut.
- Poids sauvegardés pendant les expériences : `resultats/essais/` (PMC : `.txt` et `.json` ; RBF : un `.txt` par catégorie). Ces fichiers ne sont pas dans Git et ne remplacent rien dans l'application.

**Réentraîner le RBF retenu (K = 16) et sauvegarder ses poids.** Le notebook est réglé sur `K_RBF = 16` (cellule « PARAMETRES DU RBF » : gamma ×1, learning rate 0,01, 30 époques). Le PMC (`[32, 16]`, learning rate 0,001, arrêt anticipé) et le perceptron (learning rate 0,01) ne changent pas.

Pour ne relancer que le RBF sans tout refaire (dans l'ordre) :

1. si le noyau vient d'être redémarré : cellules 3, 4, 6, 8, 15, 28, 33 et 34 (données, fonctions, liaison C, perceptron et PMC, environ 20 secondes au total) ;
2. cellule 37 : entraînement du RBF avec `K_RBF = 16` (quelques dizaines de secondes) ;
3. cellule 39 : sauvegarde dans `resultats/essais/rbf_<catégorie>_K16.txt`, puis rechargement et contrôle des prédictions ;
4. cellules 42 et 44 : tableau comparatif et accuracy de test.

Les fichiers `_K8` existants ne sont pas écrasés.

**Mettre à jour l'application avec les modèles retenus.** La dernière cellule du notebook (« EXPORT VERS L'APPLICATION ») fait tout le transfert :

1. elle vérifie que `pmc` et `rbf` en mémoire sont bien le PMC `[32, 16]` (lr 0,001) et le RBF K = 16 (gamma ×1, lr 0,01, 30 epochs). Sinon elle s'arrête sans rien écrire ;
2. elle copie l'ancien contenu de `app/modeles/` dans `ressources-perso/sauvegardes/app_modeles_avant_export_<date-heure>/` ;
3. elle écrit `app/modeles/pmc_final.txt` et `.json`, et `rbf_plastique`, `rbf_verre`, `rbf_metal` en `.txt` et `.json`. Les JSON contiennent les réglages et les précisions réellement mesurés.

Procédure : mettre `EXPORTER_VERS_APP = True`, relancer cette cellule seule, puis remettre `False`. Les expériences n'écrivent que dans `resultats/essais/` et ne touchent jamais `app/modeles/`.

Vérification ensuite : `python3 app/verifier_coherence.py` (écart attendu : 0.0 partout), puis lancer le serveur (section 6). Le serveur charge les poids de `app/modeles/` sans réentraînement.

### 6. Lancer l'application

L'application a deux morceaux : un serveur (qui charge les poids de `app/modeles/`, sans réentraîner) et un client ou une page web qui envoie une photo.

**Terminal 1 : le serveur** (racine du projet, venv activé) :

```bash
python3 app/server.py
```

Laisser ce terminal ouvert. Le serveur écoute sur http://127.0.0.1:5000.

**Terminal 2 : tester une photo.** Depuis la racine, venv activé :

```bash
python3 app/client.py /chemin/absolu/vers/ma_photo.jpg
```

- Ubuntu : `/home/prenom/Images/photo.jpg`
- Mac : `/Users/prenom/Desktop/photo.jpg` (entre guillemets si le chemin contient des espaces)

**Dans le navigateur** : ouvrir http://127.0.0.1:5000, cliquer sur le champ de choix de fichier pour sélectionner une photo de l'ordinateur, puis cliquer sur `Predire - RBF` ou `Prédire - PMC`.

Pour vérifier que le notebook et le serveur donnent les mêmes scores (depuis la racine, venv activé) :

```bash
python3 app/verifier_coherence.py
```

### 7. Lancer les scripts de test (optionnel)

Scripts courts de vérification des bibliothèques C. Depuis la racine, venv activé, un par un :

```bash
python3 C-algorithms/test_etape1.py
python3 C-algorithms/test_etape2.py
python3 C-algorithms/test_etape3.py
python3 C-algorithms/test_etape5.py
```

- Ils écrivent des figures `.png` dans `C-algorithms/`.
- `C-algorithms/test_sous_sur_apprentissage.py` est un long entraînement : ne pas le lancer pendant la préparation.
- Ces scripts ne sont plus nécessaires pour le notebook, qui appelle directement les bibliothèques C.

### 8. Résultats

- Dataset équilibré (766 par catégorie, découpage 1 470 / 369 / 459), exécution du 08/12 : perceptron lr 0,01, validation 53,66 %, test 50,98 % ; PMC `[32, 16]` lr 0,001 avec arrêt anticipé, validation 68,83 %, test 62,09 % ; RBF K = 16 gamma ×1 (retenu), validation 64,50 %, test 58,17 %. Pour information, RBF K = 8 : validation 56,64 %, test 49,89 %. Les scores de test déjà consultés ne servent plus à choisir un modèle.
- `resultats/essais/` : poids des essais du notebook (non versionnés).
- `resultats/recapitulatif_experiences.csv` et `resultats/figures/` : résultats de l'ancienne fusion, conservés pour l'historique.

---

# Historique du projet (notes de l'équipe)

> Notes écrites au fil du projet, conservées telles quelles. Elles décrivent des étapes antérieures : le SVM (`app/entrainer_modele.py`, supprimé), les dossiers `dataset-img/train/` et `dataset-img/test/`, le client à 2×2 pixels et la section « UTILS » (`ETAPE5.RBNF.c`) ne correspondent plus à la version actuelle. Le mode d'emploi ci-dessus fait foi.

# Etape 1 : Test sur des données linéairement séparables
Le Perceptron simple qui est codé en C n'a aucune couche cachée et ne possède qu'un seul neurone. Le Perceptron classique (inventé par Frank Rosenblatt) est le modèle le plus basique possible : les entrées sont directement reliées à un unique neurone de sortie. Il ne peut séparer que des données parfaitement linéaires.

Comme le perceptron classique n'a besoin que d'un seul neurone, nous utilisons dans notre code en C un tableau de poids qui consiste en un vecteur à une seule dimension ([w1, w2]) - VERSUS 1 couche avec plusieurs neurones = Un tableau à 2 dimensions (une matrice de poids).

Un algorithme beaucoup plus puissant est le Perceptron Multicouche (MLP) entraîné par rétropropagation du gradient.

L'objectif est de tester le modèle sur plusieurs cas simples et connus, avant de les appliquer à la problématique réelle. 
L'objectif est de commencer volontairement avec des problèmes très simples. Nous avons créé volontairement deux problèmes simples. 

On teste d'abord le projet avec des données linéairement séparables. 

X = np.array([
    [1, 1],
    [1, 2],
    [2, 1],
    [2, 2],
    [6, 6],
    [6, 7],
    [7, 6],
    [7, 7]
])

y = np.array([
    0, 0, 0, 0,
    1, 1, 1, 1
])

![hey](/img/01.png)

On observe que les deux groupes de données sont séparés. Il est facilement possible de tracer une droite entre les deux groupes. 


# Etape 2 : Test sur des données non linéairement séparables
Les données non linéairement séparables sont des données qu'on ne peut pas séparer correctement avec une simple droite (2D), ou un plan/hyperplan (dimension supérieure). Un modèle très simple comme un Perceptron classique cherche essentiellement à faire une séparation linéaire. Si les données sont non linéairement séparables, il peut être incapable de trouver une frontière qui sépare correctement les deux classes.


Pour cela, on utilise le problème XOR. 

modele_perceptron = Perceptron(
    max_iter=1000,
    random_state=42
)

- parenthèse sur le RANDOM STATE -
Ci-dessus, on crée un objet Perceptron et on le stocke dans la variable modele_perceptron. En mettant max_iter à 1000, on lui demande de faire 1000 itérations sur les données d'entraînement pour essayer d'apprendre. Le random_state fixé à 42 est un paramètre utilisé pour contrôler le hasard lors de l'entraînement d'un modèle comme le Perceptron. Avant de commencer à apprendre, le Perceptron doit attribuer des valeurs de départ (des poids) à ses connexions. Sans random_state, les poids sont initialisés de manière totalement aléatoire à chaque lancement. Le modèle peut donc converger vers des solutions légèrement différentes à chaque exécution. Avec random_state, le générateur de nombres aléatoires commence toujours au même "endroit". Les poids de départ seront strictement identiques à chaque fois. Le random state permet aussi de comparer les résultats obtenus: si l'on change un paramètre (comme le taux d'apprentissage), le random_state permet de mesurer que l'amélioration vient de ce changement, et non d'un coup de chance de l'initialisation aléatoire.

Graphiquement, voici les résultats :

![hey2](./img-readme/01.png)

On observe que le problème XOR n'est pas linéairement séparable. Le perceptron ne peut pas résoudre XOR car il ne peut pas construire une frontière de décision linéaire. 

Cela insiste sur la nécessité d'utiliser un PMC (Perceptron Multi Couches). Les couches de neurones cachées dans le PMC lui permettent d'apprendre des relations non linéaires. 



# Etape 3 : Perceptron Multi-Couches
L’idée est surtout de montrer que le MLP peut apprendre une séparation non linéaire entre les classes de déchets. Le modèle linéaire permet de rechercher une frontière de décision linéaire entre les différentes catégories. Cependant, les caractéristiques visuelles des déchets ne sont pas nécessairement séparables linéairement. Le perceptron multicouche introduit une ou plusieurs couches cachées ainsi que des fonctions d'activation non linéaires, ce qui permet au modèle d'apprendre des relations plus complexes entre les caractéristiques et les classes.

Première étape : Rassembler des photos de déchets 
Pour entraîner le PMC, il faut un dataset d'images étiquetées : chaque photo doit appartenir à une classe.

Deuxième étape: transformer les photos en vecteurs 
Un PMC ne peut pas directement comprendre un fichier .jpg. Il lui faut des nombres. Pour commencer simplement, on peut transformer chaque image en une petite image, par exemple 32 × 32 pixels, puis la transformer en un vecteur.


Rétropropagation
La fonction retropropager est le « professeur » du réseau. Son rôle est de corriger les erreurs. Elle analyse la réponse du réseau pour une image donnée et ajuste légèrement tous les poids (W1, W2) et biais (b1, b2) pour qu'il fasse mieux la prochaine fois.

Étape 1 : Tester l'image et voir ce que le réseau répond
forward(pixel_array, hidden, output, W1, b1, W2, b2, pixel_array_length, hidden_layer_length, output_length);

On commence par exécuter forward. Le réseau analyse l'image (pixel_array) et génère sa prédiction dans le tableau output (ex: 70% Plastique, 10% Verre, 20% Métal).


Mathématiquement, W1 ressemble à une matrice :

        couche_cachee[i] = pixel_array[j] * W1[i * couche_cachee_sizej];

- i indique quel neurone caché on regarde.
- j indique quel pixel/entrée on regarde. 
Pourquoi multiplier i par 12 ? Parce qu'avant d'arriver aux poids du neurone i, il faut sauter toutes les cases des neurones précédents.

# Implémentation en C et lien avec Python
On a écrit les algorithmes (perceptron, PMC) dans une bibliothèque en C, et on les relie ensuite à notre notebook Python pour les tester et comparer les résultats.

Concrètement, chaque algorithme (`ETAPE1.basicPerceptron.c`, `ETAPE2.xor.c`, `ETAPE3.multiLayersPerceptron.c`) est écrit sous forme de fonction, sans `main()` central bloquant l'exécution - par exemple `run_perceptron()` ou `run_pmc()`. Une fonction C classique, une fois compilée normalement, donne un programme exécutable qu'on ne peut lancer que depuis un terminal. Pour que Python puisse s'en servir, on compile ces fichiers différemment, en bibliothèque partagée (`.so`), avec la commande :

```bash
gcc -shared -fPIC ETAPE1.basicPerceptron.c -o ETAPE1.basicPerceptron.so
```

Depuis Python, le module `ctypes` (intégré à Python, rien à installer) permet ensuite de charger ce `.so` et d'appeler directement les fonctions C comme si c'était des fonctions Python :

```python
import ctypes

lib = ctypes.CDLL("C-algorithms/ETAPE1.basicPerceptron.so")
lib.run_perceptron.restype = ctypes.c_int
erreurs = lib.run_perceptron()
```

On a validé ce mécanisme sur les trois premières étapes, testées sur les cas de test :

- Étape 1 (perceptron linéaire) : 0 erreur sur les 8 points de test
- Étape 2 (XOR) : le perceptron simple échoue (2 erreurs sur 4) sur les données brutes, non linéairement séparables ; en ajoutant une caractéristique `x1 * x2` (transformation non linéaire), il converge et n'a plus aucune erreur
- Étape 3 (PMC) : après rétropropagation du gradient sur les 3 exemples de test, le réseau prédit correctement les 3 classes. Le PMC n'a qu'une seule couche cachée (8 neurones) pour rester simple à expliquer.

## Application sur une portion du vrai dataset

Une fois les algorithmes validés sur les cas de test, on les a aussi appliqués à quelques vraies photos de `dataset-img/`. Pour ça, chaque photo est réduite à 2×2 pixels (donc 12 valeurs, la même taille que les cas de test) puis normalisée entre 0 et 1, comme expliqué plus haut pour la transformation des images en vecteurs.

Première approche testée (à éviter) : calculer ces vecteurs en Python puis les recopier en dur dans le fichier `.c`. Ça ne relie pas vraiment C et Python, ça utilise juste Python comme calculatrice avant de figer les données. On a donc changé les fonctions C pour qu'elles reçoivent un pointeur vers les données, envoyées directement par Python à chaque exécution :

```c
int run_perceptron_dataset(double *vecteurs, int *labels, int n_exemples)
```

Côté Python, `ctypes` a besoin de savoir à quoi ressemblent les paramètres (`argtypes`) pour convertir correctement un tableau numpy en pointeur C :

```python
lib_etape1.run_perceptron_dataset.argtypes = [
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
]
erreurs = lib_etape1.run_perceptron_dataset(vecteurs_c, labels_c, len(labels))
```

## Entraînement et test : pourquoi on sépare les photos

Au début, chaque modèle était entraîné et évalué sur exactement les mêmes photos - donc la précision affichée ne disait rien de plus que "le modèle a-t-il appris ces photos par cœur", pas "est-ce qu'il reconnaîtrait une photo jamais vue". On a donc ajouté une vraie séparation entraînement/test (80%/20%, au moins 1 photo de test par catégorie même quand une catégorie est petite) pour le Perceptron (étape 1) et le RBF (étape 5) : on entraîne sur ~80% des photos, puis on mesure la précision sur les ~20% restantes, jamais vues pendant l'entraînement.

Ce split est maintenant **physique**, pas juste calculé en mémoire à chaque script : les photos sont rangées une fois pour toutes dans `dataset-img/train/<categorie>/` et `dataset-img/test/<categorie>/`. Tous les scripts (et le notebook) lisent directement ces deux dossiers - une seule source de vérité, plus simple à vérifier à l'œil (on peut ouvrir le dossier `test/` et voir exactement quelles photos n'ont jamais servi à l'entraînement).

Au départ, cette séparation n'était pas possible pour le PMC (étape 3) : `run_pmc_dataset()` entraînait un réseau tout neuf et l'évaluait immédiatement sur le même tableau, en une seule fonction, puis libérait (`free()`) les poids appris avant de retourner - Python ne récupérait jamais le réseau entraîné pour le réutiliser sur d'autres données. On a corrigé ça en modifiant `run_pmc_dataset()` pour qu'elle recopie les poids appris (W1, b1, W2, b2) dans des tableaux fournis par Python avant de les libérer, et en ajoutant une nouvelle fonction `predire_pmc()` qui prédit la classe d'un exemple à partir de poids déjà entraînés, sans ré-entraîner. Ça permet maintenant d'entraîner sur les photos d'entraînement puis de prédire sur les photos de test avec les mêmes poids, comme pour le Perceptron et le RBF.

Résultats actuels (82 photos : 10 plastique, 68 verre, 4 métal - un jeu provisoire, le dataset complet de 1000 photos/catégorie d'Helsy n'est pas encore intégré) :
- Modèle linéaire (étape 1, plastique vs métal) : 73% en entraînement, 67% en test - le modèle linéaire peine sur de vraies photos, cohérent avec sa limite déjà démontrée sur les cas non linéaires (XOR, Cross)
- PMC (étape 3) : 89% en entraînement, 82% en test
- RBF (étape 5) : 88% en entraînement, 94% en test

## Sauvegarde et chargement des modèles

Le SVM (étape 4) avait déjà `svm_sauvegarder()`/`svm_charger()`. On a ajouté la même possibilité pour le Perceptron (`perceptron_sauvegarder`/`perceptron_charger`), le PMC (`pmc_sauvegarder`/`pmc_charger`, en plus des poids maintenant exposés - voir plus haut) et le RBF (`rbf_sauvegarder`/`rbf_charger`). Le principe est le même partout : un fichier texte simple (une ligne d'en-tête avec les tailles, puis les nombres), écrit avec `fprintf`/lu avec `fscanf` - pas de format binaire compliqué. Chaque script `test_etapeN.py` vérifie qu'un modèle rechargé donne exactement les mêmes poids que l'original.

## Client/serveur : prédire sur une nouvelle photo

Le sujet demande une application qui communique avec une API hébergeant les modèles entraînés, capable de prédire sur de nouvelles données. `app/` contient :

- `app/entrainer_modele.py` : entraîne un SVM un-contre-tous (noyau RBF) et sauvegarde un fichier par classe dans `app/modeles/` (`svm_*.txt`, ignoré par git comme les `.so` - chacun régénère ses modèles localement)
- `app/entrainer_modele_rbf.py` : pareil, mais avec le RBF Network (`rbf_*.txt`) - c'est celui-ci que `server.py` utilise actuellement
- `app/server.py` : un serveur Flask qui charge les modèles RBF au démarrage et expose deux routes :
  - `/ping` : vérifie que le serveur tourne
  - `/predict` (POST) : reçoit un vecteur de 12 valeurs (une photo déjà réduite en 2×2 pixels et normalisée) en JSON, et renvoie la classe prédite avec le score de chaque modèle
- `app/client.py` : prend une photo en argument, la transforme en vecteur (`image_vers_vecteur()`, comme partout ailleurs), l'envoie au serveur et affiche la prédiction

Exemple d'utilisation (depuis la racine du repo, dans deux terminaux) :

```bash
python app/entrainer_modele_rbf.py      # une seule fois, pour creer app/modeles/
python app/server.py                    # terminal 1 : lance le serveur
python app/client.py dataset-img/verre/01.jpeg   # terminal 2 : demande une prediction
```

**Limite connue** : testé sur une photo de chaque catégorie, seule "verre" est systématiquement bien prédite ; plastique et métal sont parfois mal classés. Le dataset actuel (82 photos, très déséquilibré : 68 verre / 10 plastique / 4 métal) fait qu'un modèle "un contre tous" peut atteindre une précision élevée (93-96%) juste en prédisant "pas cette classe" la plupart du temps, sans bien reconnaître les rares vrais exemples des petites classes (un piège classique des classes déséquilibrées). Ça devrait s'améliorer une fois le dataset complet et équilibré d'Helsy (1000 photos/catégorie) intégré. La version SVM (`app/entrainer_modele.py`), testée sur le même dataset déséquilibré, avait donné les 3 prédictions correctes - à garder en tête si le déséquilibre reste un problème après le nouveau dataset.

# Etape 4 : SVM avec un noyau RBF
Un SVM avec un noyau RBF (Radial Basis Function, ou noyau gaussien) est un modèle de machine learning qui sert à classer des données ou à faire des prédictions lorsque les catégories ne peuvent pas être séparées par une simple ligne droite. 

L'astuce du noyau (kernel trick) : Quand les données forment des motifs complexes (par exemple, des cercles ou des formes entremêlées), le noyau RBF projette ces données mathématiquement dans un espace de dimension très élevée (voire infinie). 

La séparation : Dans cet espace virtuel, les données deviennent linéairement séparables, ce qui permet au SVM de tracer une frontière propre (un hyperplan) pour distinguer les différentes classes. 

Puis, le noyau RBF transforme les distances en score de similarité. Le noyau RBF applique cette formule :

![hey2](./img-readme/03.png)

Au lieu de décrire un nouveau point \(X\) par sa position géométrique (par exemple \(x_1=2, x_2=5\)), le noyau RBF va le décrire par sa ressemblance avec A, B et C.Le point X reçoit 3 nouvelles coordonnées (ses scores de similarité RBF) :
Position 1 : Similarité avec A (valeur entre 0 et 1)
Position 2 : Similarité avec B (valeur entre 0 et 1)
Position 3 : Similarité avec C (valeur entre 0 et 1)

Dans cet espace de similarité, les points qui appartiennent à la même catégorie vont naturellement se regrouper.Si \(X\) et \(A\) sont de la même classe (ex: Rouge) et proches géométriquement, leur score de similarité sera très élevé (proche de 1).Si \(B\) est d'une autre classe (ex: Bleu) et éloigné, son score avec \(X\) sera proche de 0.En répétant cela pour tous les points, les points "Rouges" se retrouvent avec des coordonnées élevées sur certains axes, et les "Bleus" sur d'autres axes. Magiquement, dans cette nouvelle dimension supérieure, les groupes se séparent et forment des blocs distincts.

Le tracé de l'hyperplan
C'est ici que le SVM fait son travail classique. Puisque les données sont désormais regroupées de façon logique dans cet espace à N dimensions, il devient possible de faire passer un hyperplan (une coupe parfaitement droite) entre le bloc des Rouges et le bloc des Bleus.

Le noyau RBF ne courbe pas l'hyperplan. L'hyperplan reste strictement droit. C'est le fait de redéfinir la position des points uniquement par leurs scores de proximité qui tord la réalité d'origine et permet à un outil rigide (l'hyperplan) de séparer des formes complexes.

# Etape 5 : RBF Network (Radial Basis Function Networks)
Les Réseaux de Fonctions de Base Radiale, ou Radial Basis Function Networks (RBFN), constituent une classe spécifique de réseaux de neurones artificiels. Leur caractéristique distinctive réside dans l’utilisation de fonctions de base radiale comme fonctions d’activation dans leur couche cachée. Un RBFN est typiquement structuré en trois couches : une couche d’entrée qui reçoit les données brutes, une couche cachée non linéaire basée sur des RBF, et une couche de sortie linéaire qui combine les activations de la couche cachée pour produire le résultat final. Ils sont principalement utilisés pour des tâches d’approximation de fonctions, de classification et de prédiction de séries temporelles.

Contrairement aux réseaux classiques qui utilisent des fonctions d'activation globales (comme les sigmoïdes ou ReLU) influençant tout l'espace d'entrée, chaque neurone de la couche cachée d'un RBF possède un centre et agit comme une « île d'influence ». Le neurone ne s'active que si l'entrée est proche de son centre (souvent via une fonction gaussienne). 

Théoriquement et structurellement, un réseau RBF ne comporte qu'une seule couche cachée, ce qui lui permet d'assurer une approximation universelle sans nécessiter la superposition de multiples couches intermédiaires. 

## Branchement de l'étape 5 : une particularité

Contrairement aux autres étapes, la fonction `RBNF()` du fichier C ne renvoie rien à Python - elle fait seulement des `printf()` côté C. On ne peut donc pas s'en servir comme point d'entrée unique. La solution, sans modifier le fichier C : on appelle depuis Python, dans le même ordre que `RBNF()` le fait en interne, les fonctions individuelles déjà exportées (`find_centroids`, `assign_clusters`, `update_centroids`, `calculer_sigma`, `recursive_train_weights`, `calculer_rbf_closeness_to_centroid`, `calculer_dot_output`) - ce qui permet de récupérer les centroïdes, le sigma et les poids appris directement dans des tableaux numpy, et de les réutiliser pour prédire sur de nouvelles données (voir la séparation entraînement/test plus bas).

Mise à jour des centres et clusters : K-means fonctionne par répétition de deux étapes :
- `assign_clusters` : chaque point rejoint le cluster dont le centroïde est le plus proche.
- `update_centroids` : chaque centroïde se déplace vers la moyenne des points de son cluster.

L'affectation des points dépend de la position des centroïdes. Or, après la mise à jour, les centroïdes changent de position - certains points peuvent donc changer de cluster. Il faut alors recommencer l'affectation à chaque itération, car, comme les centroïdes ont bougé, il faut revérifier si chaque point appartient toujours au bon cluster.

Pendant les tests, on avait trouvé un vrai bug numérique dans ce k-means : si un cluster se retrouvait vide à une itération, la mise à jour des centroïdes divisait par zéro et le centroïde devenait `NaN`, ce qui contaminait tout le modèle derrière (sigma, poids, prédictions). Ça a depuis été corrigé **directement dans le C** : `find_centroids` tire maintenant les centroïdes de départ sans répétition (mélange de Fisher-Yates, donc jamais deux centroïdes identiques au départ), et `update_centroids` garde l'ancien centroïde au lieu de diviser par zéro si un cluster se retrouve vide. Avant cette correction, on avait contourné le problème côté Python (plusieurs tirages aléatoires, on gardait le meilleur) - ce filet de sécurité est resté dans le code mais ne devrait plus jamais se déclencher.

Le calcul de `calculer_sigma` a aussi été amélioré : au lieu de la distance moyenne entre **toutes les paires** de centroïdes, c'est maintenant la distance moyenne de chaque centroïde à son **voisin le plus proche** - un sigma plus localisé, qui a amélioré la précision sur plusieurs cas de test (ex: Cross est passé de 78% à 95%).

**Mise à jour** : Multi Cross (un motif en damier fin) était auparavant documenté comme une limite connue du RBF - le sigma, calculé comme la distance moyenne entre toutes les paires de centroïdes, était trop grossier pour distinguer les bandes fines de ce damier. Depuis le nouveau calcul de sigma (plus proche voisin, voir plus haut) combiné à davantage de centroïdes (k=150, un peu plus qu'une case du damier 8×8), ce cas réussit maintenant à 94%. Les 6 cas de test et le dataset réel fonctionnent tous bien.

# Sous-apprentissage, sur-apprentissage et biais du dataset

Le sujet demande de montrer, avec des courbes, des phénomènes vus en cours : le sous-apprentissage, le sur-apprentissage, le biais dans le dataset, et la difficulté de trouver un modèle "ni trop simple, ni trop complexe". On explique ici ce qu'on a fait pour chacun, en gardant les choses simples (script `C-algorithms/test_sous_sur_apprentissage.py`).

## Sous-apprentissage et sur-apprentissage : courbe de complexité

Jusqu'ici, on affichait juste une précision finale (entraînement vs test). Mais ça ne montre pas *pourquoi* un modèle est trop simple ou trop compliqué. Pour ça, il faut faire varier la complexité du modèle et regarder comment la précision évolue :

- **Perceptron** : sa complexité est fixe (un seul neurone), donc on ne peut rien faire varier - on observe juste qu'il plafonne plus bas que les autres modèles, quel que soit le nombre d'epochs.
- **PMC** : on fait varier `h_dim`, la taille de la couche cachée (1, 2, 4, 8, 16, 32 neurones).
- **SVM** : on fait varier `gamma`, la largeur du noyau RBF.
- **RBF Network** : on fait varier `K`, le nombre de centroïdes.

Pour chaque valeur, on entraîne **uniquement sur les photos d'entraînement**, puis on calcule la précision à la fois sur l'entraînement et sur le test (jamais vu). On observe sur `test_sous_sur_apprentissage.png` :

- **Trop simple** (PMC avec 1 seul neurone caché) : la précision d'entraînement est nettement plus basse qu'avec plus de neurones (83% contre 89% dès 2 neurones) - c'est un début de sous-apprentissage, même si avec un dataset aussi petit (65 photos) un modèle très simple peut encore s'en sortir par chance sur certaines photos de test.
- **Trop complexe** (SVM avec gamma élevé, RBF avec beaucoup de centroïdes) : la précision d'entraînement grimpe (jusqu'à 100% pour le SVM, 97% pour le RBF) pendant que celle de test stagne ou redescend (de 94% à 82% pour le RBF) - c'est le sur-apprentissage, le modèle "apprend par cœur" les photos d'entraînement au lieu d'une règle générale.
- Entre les deux se trouve un "bon" compromis (ex: PMC avec `h_dim=4`, SVM avec un petit `gamma`).

## Biais dans le dataset : l'ordre des photos compte

En construisant la courbe du perceptron, on a remarqué un résultat bizarre : avec très peu d'epochs, il prédisait "métal" pour quasiment toutes les photos, peu importe leur vraie classe. En creusant, on a compris pourquoi : nos photos sont rangées **par classe** dans les dossiers (tout le plastique, puis tout le verre, puis tout le métal), et le perceptron apprend **point par point, dans l'ordre d'arrivée**. Avec peu d'epochs, il n'a pas le temps de "digérer" toutes les classes correctement - les derniers points qu'il voit (le métal, dernier dans l'ordre) ont une influence disproportionnée sur le résultat final.

C'est un exemple concret de biais introduit par l'organisation du dataset, pas par l'algorithme. La correction est simple : **mélanger** les photos avant l'entraînement (une pratique standard). Le graphique `test_biais_donnees.png` compare les deux : sans mélange, la précision reste très mauvaise (~6%) pendant longtemps ; avec mélange, elle est bonne (65-82%) dès la première epoch.

## Courbes d'apprentissage : précision au fil des epochs

En plus des courbes de complexité, on trace aussi des courbes d'apprentissage classiques : cette fois la complexité du modèle est **fixe**, et on regarde comment la précision évolue au fil des epochs d'entraînement (`test_courbes_apprentissage.png`) :

- **SVM** : monte progressivement de ~5% (quasi pas entraîné) à 100%/82%, puis reste stable - une courbe de convergence classique et propre.
- **RBF** : converge très vite (dès une dizaine d'epochs) et reste stable ensuite.
- **PMC** : un résultat plus surprenant - la précision de test monte jusqu'à 100% vers 1000 epochs, puis **redescend à 82% à 5000-10000 epochs** alors que la précision d'entraînement continue, elle, de monter lentement (83%→89%). Ce n'est pas un bug : le taux d'apprentissage du PMC est fixé en dur à 0.05 dans le C, sans aucune diminution au fil du temps. Avec trop d'epochs, les mises à jour des poids finissent par "dépasser" le meilleur point trouvé vers 1000 epochs - un exemple concret du problème classique "un taux d'apprentissage trop grand pour un entraînement trop long", même si l'effet est ici plus modéré qu'un effondrement complet.

# Difficultés rencontrées
Pour le choix des images, attention à ne pas prendre que des images avec un fond blanc, de peur que le modèle fasse de fausses prédictions. 

En reprenant les étapes 3 (PMC) et 5 (RBF) après la fusion du travail de l'équipe, les résultats étaient soit mauvais soit complètement incohérents, alors que le code compilait sans erreur. Pour le PMC, le forward pass mélangeait la taille de la couche d'entrée et celle de la couche cachée dans l'indexation des poids, et le softmax oubliait l'exponentielle avant de normaliser — deux erreurs de calcul silencieuses, sans crash ni warning, donc faciles à manquer.

Pour le RBF, le programme tournait mais produisait des prédictions aberrantes (des centaines de millions au lieu de nombres entre 0 et 7). En creusant, on s'est rendu compte que `utils.h` et `utils.c` ne parlaient pas la même langue : le header déclarait les fonctions utilitaires en anglais (`compute_output`, `compute_closest_centroid`), alors que le `.c` les définissait en français (`calculer_output`, `calculer_closest_centroid`) — une dérive de convention de nommage en cours de route plutôt que de simples fautes de frappe. Sans prototype correspondant au bon nom, le compilateur supposait par défaut qu'une fonction renvoyant un nombre à virgule flottante renvoyait en réalité un entier, corrompant silencieusement chaque résultat. Une fois les deux fichiers remis en cohérence (tout en français), le RBF s'est mis à converger normalement.

# Définitions de notions (annexes)

# Régression linéaire 
Quand on effectue une régression linéaire en machine learning, on cherche principalement à modéliser la relation linéaire entre une variable cible (ce que l'on veut prédire) et une ou plusieurs variables prédictives (les caractéristiques ou features) afin de faire des prédictions continues.

L'objectif est de trouver la "ligne" mathématique idéale. 

On cherche à déterminer l’équation d'une ligne droite (en 2D), d'un plan (en 3D) ou d'un hyperplan (en dimensions supérieures) qui passe au plus près de l'ensemble des points de données.

Mathématiquement, on cherche à calculer les coefficients optimaux (les poids w et l'ordonnée à l'origine b) de l'équation.

Pour trouver cette ligne idéale, l'algorithme cherche à minimiser une fonction de coût, le plus souvent l'Erreur Quadratique Moyenne (MSE - Mean Squared Error). En clair, on veut que l'écart (le résidu) entre les vraies valeurs de nos données et les valeurs prédites par notre ligne soit le plus petit possible.

Le sens de la relation : Un coefficient positif signifie que si la variable x augmente, la cible y augmente aussi.

# MSE
Le MSE (Mean Squared Error, ou erreur quadratique moyenne) est une mesure mathématique qui calcule la moyenne des carrés des écarts entre les valeurs prédites par un modèle et les valeurs réelles.

Pénalisation : Élever les erreurs au carré donne un poids beaucoup plus important aux grandes erreurs. Un modèle commettant une grosse erreur est donc très fortement pénalisé.

![hey2](./img-readme/MSE.png)


# Tangente hyperbolique (tanh)
Une tangente hyperbolique est une fonction d'activation non linéaire utilisée dans les réseaux de neurones pour transformer des valeurs d'entrée en une plage comprise entre -1 et 1.

La principale différence entre la fonction tanh (tangente hyperbolique) et la fonction sigmoïde réside dans leur plage de valeurs de sortie et leur centrage sur zéro. 

tanh: ses sorties oscillent entre -1 et 1. 

![hey2](./img-readme/tanh.png)

# Fonction sigmoïde 
La principale différence entre la fonction tanh (tangente hyperbolique) et la fonction sigmoïde réside dans leur plage de valeurs de sortie et leur centrage sur zéro. 

![hey2](./img-readme/tanh:sigmoïde.png)



# UTILS 

gcc -shared -fPIC ETAPE5.RBNF.c utils.c -o ETAPE5.RBNF.so

-shared : créer une bibliothèque partagée
Au lieu de créer un programme exécutable classique, cette option demande à gcc de créer une bibliothèque que d'autres programmes peuvent charger, par exemple Python avec ctypes.

-fPIC : générer du code indépendant de sa position
PIC signifie Position-Independent Code. En gros, cela permet au code compilé de fonctionner même si le système charge la bibliothèque à une adresse mémoire différente selon le programme. C'est couramment utilisé pour créer des bibliothèques partagées.



## Lancement

La procédure à jour (compilation, notebook, application) est dans « Mode d'emploi » en haut de ce fichier. Les anciennes commandes ci-dessous sont conservées pour l'historique.

Compiler: 

gcc -shared ETAPE1.basicPerceptron.c utils.c -o ETAPE1.basicPerceptron.so