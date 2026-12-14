# Projet annuel

# Version finale : mode d'emploi

Cette section décrit la version finale du projet, celle qui est rendue. Les parties plus bas gardent l'historique de nos essais : si elles contredisent cette section, c'est cette section qui compte.

## La configuration finale

On a fixé la configuration une seule fois, avant le rendu, et on ne l'a plus modifiée :

| Élément | Valeur |
|---|---|
| Catégories | `metal`, `verre`, `plastic` (766 photos chacune) |
| Dataset | 2 298 photos : 3 656 photos fusionnées, 22 exclues, puis tirage de 766 par catégorie (graine 42) |
| Découpage | 1 468 photos d'apprentissage, 368 de validation, 462 de test |
| Découpage apprentissage / validation | permutation à graine fixe (42), **non stratifiée** |
| Résolution | 16 × 16 pixels RVB, soit 768 valeurs |
| Normalisation | pixel / 255 − 0,5 (valeurs entre −0,5 et 0,5) |
| Graine | 42 (découpage, initialisation, mélange à chaque epoch) |
| Perceptron | learning rate 0,01 ; 90 epochs |
| PMC | couches cachées `[8, 16, 32]` ; learning rate 0,03 ; 90 epochs |
| RBF | K = 100 centres ; gamma = 0,07 ; learning rate 0,02 ; 62 epochs |

On n'a pas fait varier la normalisation seule : elle a changé en même temps que d'autres réglages. On ne peut donc pas attribuer un gain à la normalisation toute seule.

## Résultats définitifs

Résultats du notebook définitif (accuracy : part de bonnes réponses) :

| Modèle | Apprentissage | Validation | Test | Meilleure epoch |
|---|---|---|---|---|
| Perceptron | 66,69 % | 53,26 % | 53,68 % | — |
| PMC `[8, 16, 32]` | 73,64 % | 66,30 % | 61,26 % | 25 |
| RBF (K = 100, gamma = 0,07) | 68,94 % | **67,39 %** | **64,07 %** | 39 |

Les réglages ont été choisis sur la validation. Le test n'a servi qu'à comparer les modèles à la fin. Il avait déjà été lu lors d'essais techniques antérieurs, donc ses scores restent indicatifs. Tous les résultats viennent d'une seule graine : un écart de un ou deux points n'est pas significatif.

## Organisation du dépôt

```
C-algorithms/   algorithmes en C (perceptron, XOR, PMC, RBF) et utils.c / utils.h
dataset-img/    train/ (apprentissage + validation) et test/ (évaluation finale), dossiers metal, verre, plastic
app/            server.py, client.py, donnees_reelles.py, verifier_coherence.py, templates/, modeles/
projet.ipynb    notebook : données, perceptron, XOR, PMC, RBF, comparaison finale et export
```

## Le dataset

- Les photos viennent d'un dataset fusionné. Après fusion, on a 3 656 photos : 2 021 verres, 867 plastiques et 768 métaux. On a exclu 22 photos en double, ce qui donne 3 634 photos.
- Pour équilibrer les classes, on a tiré au hasard 766 photos par catégorie (graine 42). Le dataset final compte 2 298 photos.
- `dataset-img/train/` contient 612 photos par catégorie. Le notebook prend 80 % pour apprendre et 20 % pour la validation, sans stratification : chaque catégorie n'est donc pas forcément représentée à la même proportion dans les deux parties. Ce découpage est fait une fois et sert aux trois modèles.
- `dataset-img/test/` contient 154 photos par catégorie. On ne choisit jamais un réglage avec le test.
- Les photos sont redimensionnées en 16 × 16 pixels RVB (768 valeurs), puis transformées par pixel / 255 − 0,5. Le notebook ne lit que les formats `.jpg`, `.jpeg`, `.png` et `.webp` : les AVIF ont donc été convertis en PNG avant l'installation.
- Pour changer de dataset : on remplace le contenu de `train/` et de `test/` (mêmes noms de dossiers), puis on relance le notebook.

## Compiler les bibliothèques C

Depuis la racine du projet (testé sous Linux, sans avertissement avec `gcc -Wall`) :

```
cd C-algorithms
gcc -Wall -O2 -shared -fPIC -o ETAPE1.basicPerceptron.so ETAPE1.basicPerceptron.c utils.c -lm
gcc -Wall -O2 -shared -fPIC -o ETAPE2.xor.so ETAPE2.xor.c ETAPE1.basicPerceptron.c utils.c -lm
gcc -Wall -O2 -shared -fPIC -o ETAPE3.PMC.so ETAPE3.PMC.c utils.c -lm
gcc -Wall -O2 -shared -fPIC -o ETAPE5.RBF.so ETAPE5.RBF.c utils.c -lm
cd ..
```

Pourquoi `ETAPE1.basicPerceptron.c` apparaît dans la commande du XOR : le XOR transformé appelle la fonction `train_basic_perceptron`, qui est écrite dans le fichier de l'étape 1. Sans elle, la bibliothèque du XOR ne se charge pas correctement.

Sur macOS, on n'a pas encore testé. On pense que la même commande avec `clang` à la place de `gcc` fonctionne, mais ce n'est pas vérifié.

## Lancer le notebook

Depuis la racine du projet, dans l'environnement virtuel (`venv`) :

1. Ouvrir `projet.ipynb` (Jupyter ou VS Code).
2. Redémarrer le noyau, puis « Run All ». Les réglages se trouvent dans les cellules « PARAMETRES » (perceptron, PMC, RBF) : ce sont les valeurs de la configuration finale.
3. Les expériences (learning rate, architectures, K et gamma) produisent des courbes et des tableaux. Les modèles de ces essais restent dans `resultats/` (non versionné).
4. L'export vers l'application est désactivé par défaut (`EXPORTER_VERS_APP = False`). Dans la dernière cellule, on peut le mettre à `True` pour écrire les modèles dans `app/modeles/`. Les anciens fichiers de `app/modeles/` sont d'abord copiés dans `resultats/`. Dans la version rendue, on n'a pas relancé cet export : `app/modeles/` contient les modèles déjà entraînés.

## Lancer l'application

L'application n'entraîne aucun modèle. Elle utilise les modèles préentraînés déjà présents dans `app/modeles/` :

- `pmc_final.txt` et `pmc_final.json` : le PMC `[8, 16, 32]` et sa configuration ;
- `rbf_metal.txt`, `rbf_verre.txt` et `rbf_plastic.txt` : le RBF, un fichier par catégorie.

Le serveur charge ces fichiers au démarrage grâce aux bibliothèques C, puis répond aux demandes de prédiction.

```
python3 app/server.py                                   # terminal 1 : serveur sur http://127.0.0.1:5000
python3 app/client.py dataset-img/test/plastic/05.jpeg   # terminal 2 : prédiction sur une photo
```

Pour vérifier que le notebook et le serveur donnent les mêmes résultats :

```
python3 app/verifier_coherence.py
```

## Ce qui a été retiré

- Les anciens datasets, anciens résultats, fichiers `C-algorithms/pmc_weights.txt` et `C-algorithms/entrainer_pmc`, ainsi que le script de téléchargement et les figures du dataset, sont archivés dans `ressources-perso/archives_2026-12-09_nettoyage_final/`.
- Les scripts `test_etape*.py`, `test_sous_sur_apprentissage.py`, `app/entrainer_modele.py`, `app/entrainer_modele_rbf.py`, `dataset-img/dataset.py`, `prepare_dataset.py` et `afficher_dataset.py` sont archivés dans `ressources-perso/archives_code/2026-12-09_avant_harmonisation/`. Le notebook et l'application n'en dépendent plus.
- Le SVM n'est pas dans la version finale : il a été commencé, puis abandonné faute de temps après le retrait d'un membre du groupe.

## Limites connues

- Le test a été lu lors d'essais techniques antérieurs. Ses scores sont donc indicatifs.
- Une seule graine : on n'a pas mesuré la variabilité entre graines.
- Le découpage apprentissage / validation n'est pas stratifié.
- Le learning rate du perceptron n'a pas d'effet sur les résultats : les poids partent de zéro et tous les pas sont proportionnels au learning rate. La frontière apprise est donc la même. C'est un résultat réel, pas un bug.
- Sur deux machines (Ubuntu et macOS), le perceptron donne les mêmes résultats, mais le PMC et le RBF diffèrent de 1,08 point sur le test. Les valeurs Ubuntu sont un relevé du groupe, absent du notebook. La cause n'est pas établie.
- Le test de l'application a porté sur un petit nombre de photos (9 photos avec les modèles définitifs). Il ne permet pas de conclusion statistique.

---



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

Concrètement, chaque algorithme (`ETAPE1.basicPerceptron.c`, `ETAPE2.xor.c`, `ETAPE3.PMC.c`) est écrit sous forme de fonction, sans `main()` central bloquant l'exécution - par exemple `run_perceptron()` ou `run_pmc()`. Une fonction C classique, une fois compilée normalement, donne un programme exécutable qu'on ne peut lancer que depuis un terminal. Pour que Python puisse s'en servir, on compile ces fichiers différemment, en bibliothèque partagée (`.so`), avec la commande :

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

Une fois les algorithmes validés sur les cas de test, on les a aussi appliqués à quelques vraies photos de `dataset-img/`. Pour ça, chaque photo est réduite à 16×16 pixels (donc 768 valeurs : 16 × 16 pixels × 3 couleurs) puis normalisée entre 0 et 1 (pixels / 255). Depuis le 09/12, c'est la taille utilisée partout (notebook, serveur, client). Les 2×2 pixels de la première version ne permettaient pas de distinguer les matériaux.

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

Le SVM (étape 4) avait déjà `svm_sauvegarder()`/`svm_charger()`. On a ajouté la même possibilité pour le Perceptron (`perceptron_sauvegarder`/`perceptron_charger`), le PMC (`pmc_sauvegarder`/`pmc_charger`, en plus des poids maintenant exposés - voir plus haut) et le RBF (`rbf_sauvegarder`/`rbf_charger`). Le principe est le même partout : un fichier texte simple (une ligne d'en-tête avec les tailles, puis les nombres), écrit avec `fprintf`/lu avec `fscanf` - pas de format binaire compliqué. Les scripts `test_etapeN.py` faisaient ce contrôle. Ils sont archivés depuis le 09/12 : le notebook vérifie maintenant lui-même qu'un modèle rechargé donne les mêmes prédictions (cellules « SAUVEGARDE ET CHARGEMENT »).

## Client/serveur : prédire sur une nouvelle photo

Depuis le 09/12, le serveur ne réentraîne plus rien. Il charge les modèles retenus, qui sont dans `app/modeles/` (`pmc_final.txt`, `rbf_metal.txt`, `rbf_verre.txt`, `rbf_plastic.txt`). Ces fichiers sont écrits par la dernière cellule du notebook (export), et ils sont versionnés pour que l'application tourne sans relancer les entraînements.

On a repris la même logique partout :
- `app/donnees_reelles.py` contient l'ordre des catégories (`metal`, `verre`, `plastic`) et la fonction qui transforme une photo en 768 valeurs. Le serveur et le client utilisent cette fonction.
- `app/server.py` charge les modèles au démarrage et calcule les scores avec les fonctions C (via ctypes). Les routes `/predict`, `/predict-pmc-vecteur`, `/predict-image-pmc` et `/predict-image-rbf` acceptent soit un vecteur, soit une image.
- `app/client.py` envoie une photo au serveur et affiche la classe prédite avec les scores.
- `app/verifier_coherence.py` appelle les fonctions C directement (comme le notebook) et compare les scores avec ceux du serveur. Sur une copie de test, l'écart était de 0 pour le PMC et pour les trois RBF.

# Etape 4 : SVM avec un noyau RBF

> Note (09/12) : le SVM n'est plus dans la version finale (décision d'équipe, faute de temps). Cette partie reste pour l'historique des essais.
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

![hey2](./img-readme/tanh:simgoïde.png)



# UTILS 

gcc -Wall -O2 -shared -fPIC -o ETAPE5.RBF.so ETAPE5.RBF.c utils.c -lm   # nom à jour (voir « Compiler les bibliothèques C »)

-shared : créer une bibliothèque partagée
Au lieu de créer un programme exécutable classique, cette option demande à gcc de créer une bibliothèque que d'autres programmes peuvent charger, par exemple Python avec ctypes.

-fPIC : générer du code indépendant de sa position
PIC signifie Position-Independent Code. En gros, cela permet au code compilé de fonctionner même si le système charge la bibliothèque à une adresse mémoire différente selon le programme. C'est couramment utilisé pour créer des bibliothèques partagées.



## Lancement

Les commandes à jour sont dans la section « Version finale » en haut de ce fichier.
