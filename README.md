# Projet annuel 

## Mode d'emploi (version intermédiaire)

Cette partie explique comment on fait tourner le projet à partir du dépôt Git, sans avoir besoin des photos d'origine ni des poids intermédiaires.

### 1. Ce qu'il faut installer

- Python 3 et un compilateur C (`gcc`).
- Les bibliothèques Python du fichier `requirements.txt` (numpy, matplotlib, Pillow, scikit-learn, Flask, ...).

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

### 2. Compiler les bibliothèques C

Le notebook et le serveur chargent les bibliothèques C avec `ctypes`. Les fichiers `.so` ne sont pas dans Git : il faut les compiler une fois, depuis la racine du projet.

```bash
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE1.basicPerceptron.c -o C-algorithms/ETAPE1.basicPerceptron.so -lm
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE2.xor.c -o C-algorithms/ETAPE2.xor.so -lm
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE3.multiLayersPerceptron.c C-algorithms/utils.c -o C-algorithms/ETAPE3.multiLayersPerceptron.so -lm
gcc -Wall -O2 -shared -fPIC C-algorithms/ETAPE5.RBF.c C-algorithms/utils.c -o C-algorithms/ETAPE5.RBF.so -lm
```

- `-shared -fPIC` : on crée une bibliothèque partagée que Python peut charger (voir la section « UTILS » plus bas).
- `-O2` : optimisation du compilateur.
- `utils.c` est nécessaire pour l'étape 3 et l'étape 5, qui l'utilisent.

### 3. Le dataset

Un seul dataset sert à tout le projet : `dataset-img/dataset_fusion.npz`. Les photos d'origine ne sont pas dans le dépôt, et on n'en a pas besoin pour lancer le projet.

- 3 634 images retenues, en RVB 32 × 32 pixels (3 072 valeurs par image).
- Trois classes, dans cet ordre : 0 = plastique, 1 = verre, 2 = métal.
- Les valeurs sont stockées entre 0 et 1. Le notebook et le serveur appliquent ensuite `2x - 1` (fonction `normaliser_pixels` de `C-algorithms/donnees_reelles.py`).
- Découpage fixe, graine 42, stratifié par classe : 2 325 images d'entraînement, 582 de validation, 727 de test. Le test est déjà consommé : il ne sert plus à choisir un modèle.
- Un indicateur « fond blanc » est calculé pour chaque image (plus de 80 % des pixels du bord sont presque blancs). Il sert à mesurer les résultats séparément sur les fonds blancs et non blancs.

**Provenance.** Les images viennent de deux archives (`archive.zip` et `archive(1).zip`). Sur 3 656 images inventoriées, 22 ont été exclues : doublons visuels confirmés, une seule image gardée par groupe. `dataset-img/split_fusion.csv` donne, pour chaque image, la classe, le découpage, le groupe de similarité, le hash SHA-256 et l'archive d'origine. Les 22 images exclues y figurent avec `split = exclue` et la raison de l'exclusion. Elles ne sont utilisées nulle part.

Fichiers du dossier `dataset-img/` :

| Fichier | Rôle |
|---|---|
| `dataset_fusion.npz` | Données, indices du découpage, indicateur de fond blanc |
| `split_fusion.csv` | Traçabilité : provenance et découpage de chaque image |
| `construire_dataset_fusion.py` | Construit le `.npz` et le CSV à partir des images sources |
| `afficher_dataset.py` | Exemples, répartition et images moyennes (figures dans `resultats/figures/`) |
| `test_externe/` | Jeu de test externe, encore vide (voir ci-dessous) |

**Reconstruire le dataset à partir des images sources.** Les images ne sont pas dans Git (`dataset-img/source/` est ignoré). Deux façons de les obtenir :

- **Archive ZIP du dossier `source/`** (partagée hors de GitHub, sous réserve des droits de redistribution, voir plus bas) : la décompresser dans `dataset-img/`, ce qui donne `dataset-img/source/plastique/`, `dataset-img/source/verre/` et `dataset-img/source/metal/`.
- **Depuis Kaggle** : télécharger les deux jeux (liens ci-dessous), puis copier les images retenues dans `dataset-img/source/<classe>/`. Pour chaque ligne de `dataset-img/split_fusion.csv` dont `split` n'est pas `exclue` : le fichier à `chemin_source` dans l'archive d'origine est copié vers `dataset-img/source/<classe>/<nom>`, où `<classe>` est la colonne `classe` et `<nom>` la dernière partie de la colonne `fichier` (par exemple `garbage_classification/plastic/plastic611.jpg` devient `dataset-img/source/plastique/plastic_0001.jpg`). Vérification : 864 fichiers dans `plastique/`, 2 004 dans `verre/`, 766 dans `metal/`, soit 3 634 au total.

Ensuite, depuis la racine du dépôt :

```bash
venv/bin/python dataset-img/construire_dataset_fusion.py
```

Le script lit `dataset-img/split_fusion.csv` et les images de `dataset-img/source/`. Les lignes `exclue` sont ignorées. Il réécrit `dataset_fusion.npz` et `split_fusion.csv` (même contenu) : ne le lancer que pour une raison précise. Vérification faite : une reconstruction donne un `.npz` identique à celui du dépôt (mêmes tableaux, mêmes indices, mêmes labels, mêmes indicateurs de fond blanc).

**Sources (jeux Kaggle).**

- `archive.zip` (3 602 images retenues) : [mostafaabla/garbage-classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification). Licence indiquée sur la page : « Database: Open Database, Contents: © Original Authors ».
- `archive(1).zip` (32 images retenues : 28 verre, 4 plastique) : [feyzazkefe/trashnet](https://www.kaggle.com/datasets/feyzazkefe/trashnet). Licence à relire sur la page Kaggle (non vérifiée ici). Le dépôt d'origine est [garythung/trashnet](https://github.com/garythung/trashnet), indiqué MIT sur GitHub (à confirmer pour la version Kaggle).

**Droits de redistribution.** La licence « Open Database » couvre la base de données ; le contenu (les images) reste © de ses auteurs d'origine. Tant que ces droits ne sont pas vérifiés, le `.npz` et l'archive ZIP des images ne doivent pas être publiés sur GitHub. Le partage entre membres de l'équipe reste à décider au cas par cas.

**Limite du protocole : découpage par groupe de similarité.** Le découpage est stratifié par classe, pas par groupe de similarité. Deux groupes se retrouvent dans deux ensembles : `glass_1382` (train) et `glass_1159` (test) ont le même groupe, de même que `glass_0050` (validation) et `glass_1211` (test). Le découpage est conservé tel quel, pour ne pas invalider les expériences déjà faites. Cette limite doit être mentionnée dans le rapport.

Le jeu de test externe sert à une seule évaluation finale, sur des photos inédites. Il est prévu dans `dataset-img/test_externe/` (encore vide). Aucun script d'entraînement ne le lit. Le jeu de test interne a été utilisé une seule fois, sur un modèle déjà choisi, et n'a servi à aucune sélection ; ses chiffres ne figurent pas dans ce dépôt.

### 4. Lancer le notebook

Ouvrir `projet.ipynb` dans VS Code (ou Jupyter), puis « Exécuter tout ». Le notebook :

- charge le dataset, puis les bibliothèques C compilées à l'étape 2 ;
- entraîne le perceptron, le XOR, le PMC et le RBF, et compare les modèles sur la **validation** ;
- sauvegarde les poids dans `resultats/poids/`. Au lancement suivant, il les recharge si les paramètres n'ont pas changé. Sinon il réentraîne (il n'y a pas de rechargement silencieux d'anciens poids) ;
- prend environ 20 minutes au premier lancement (ordre de grandeur, la grille RBF est la plus longue). Les lancements suivants sont plus rapides, puisque les poids sont rechargés.

Les paramètres à modifier pour une expérience sont regroupés en haut du notebook (learning rate, nombre d'époques, couches cachées, nombre de centres du RBF...).

Le test n'est plus utilisé pour choisir un modèle. Les cellules qui l'évaluaient sont désactivées par défaut (`EVALUER_TEST_HISTORIQUE = False`).

### 5. Lancer l'application

L'application a deux morceaux : un serveur qui charge les modèles, et un client (ou une page web) qui envoie une photo.

Les modèles retenus sont déjà dans `app/modeles/` (fichiers `pmc_final.*` et `rbf_*.*`). Le serveur ne réentraîne rien au démarrage.

```bash
python3 app/server.py                              # terminal 1 : le serveur, sur http://127.0.0.1:5000
python3 app/client.py chemin/vers/une/photo.jpg    # terminal 2 : une prédiction
```

Le serveur sert aussi une page web sur http://127.0.0.1:5000 : on y envoie une photo et on voit les scores du PMC et du RBF.

Routes du serveur : `/ping` (vérification), `/predict` (vecteur RBF), `/predict-pmc-vecteur` (vecteur PMC), `/predict-image-pmc` et `/predict-image-rbf` (photo envoyée).

Pour vérifier que le notebook et le serveur donnent les mêmes prédictions :

```bash
python3 app/verifier_coherence.py
```

Pour régénérer les modèles de l'application (uniquement si le modèle retenu change) :

```bash
python3 app/exporter_modele_pmc.py     # copie le PMC retenu depuis resultats/poids/ (il faut avoir lance le notebook avant)
python3 app/entrainer_modele_rbf.py    # réentraîne les trois RBF (graine 42)
```

### 6. Où trouver les résultats

- `resultats/recapitulatif_experiences.csv` : une ligne par poids entraîné (configurations du dataset, grille du learning rate, configuration retenue). Pour chaque ligne : les paramètres (couches, learning rate, époques, patience, arrêt anticipé, graine, empreinte des données), le nombre d'époques, le temps d'entraînement réel, et les scores sur la validation (accuracy, F1 macro, accuracy sur fond blanc et non blanc). Les expériences rejetées y figurent avec leur statut.
- `resultats/figures/` : les figures du rapport (courbes d'apprentissage, vitesse de convergence, matrices de confusion sur la validation).

Ce qui n'est pas versionné (ignoré par Git, régénéré par le notebook) :

- `resultats/poids/` : les fichiers de poids et d'historique. Le notebook les recrée au premier lancement, puis les recharge tant que les paramètres ne changent pas.
- `resultats/courbes/` : historiques des trois scénarios de la cellule « courbes d'apprentissage ».
- `resultats/pmc_essais_*.csv` : un fichier horodaté par lancement de la cellule récapitulative. `recapitulatif_experiences.csv` le remplace.

Les anciens résultats (poids sans empreinte, anciens CSV) ne sont pas dans le dépôt.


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