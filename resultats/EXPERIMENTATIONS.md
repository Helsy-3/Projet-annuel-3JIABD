# Expérimentations EcoSort

Ce document résume les expériences du projet : les configurations, les résultats et ce qu'on en retient. Il ne contient aucun nouvel entraînement : tous les chiffres viennent des sorties du notebook (`projet.ipynb`) ou sont signalés comme rapportés par le groupe (⚠).

## 1. Cadre des expériences

- **Mesure** : l'accuracy, c'est-à-dire la part de bonnes réponses. Aucun F1 ni matrice de confusion chiffrée n'a été calculé.
- **Sélection** : chaque réglage a été choisi sur la **validation**. Pour le PMC et le RBF, on garde les poids de la meilleure epoch, choisie sur la validation.
- **Test** : il sert à comparer les modèles à la fin. Il a été lu lors d'essais techniques antérieurs, donc ses scores sont indicatifs et n'ont jamais servi à choisir un réglage.
- **Graine** : 42, pour le découpage et l'initialisation.
- **Un facteur à la fois** : on a fait varier un paramètre à la fois, sauf quand plusieurs changements ont été faits simultanément. Ces cas sont signalés.

Deux datasets ont été utilisés, et leurs résultats ne sont **pas** comparables directement :

| Phase | Dataset | Découpage | Normalisation |
|---|---|---|---|
| Phase exploratoire | 2 784 images (928 par classe) | apprentissage / validation stratifié (80 / 20 de `train/`) | `[0, 1]` (puis tests en `[−1, 1]`) |
| Phase finale | 2 298 images (766 par classe) | apprentissage / validation **non stratifié** (1 468 / 368), test 462 | `pixel / 255 − 0,5` (valeurs entre −0,5 et 0,5) |

## 2. Configuration finale et résultats définitifs

| Élément | Valeur |
|---|---|
| Catégories | `metal`, `verre`, `plastic` |
| Résolution | 16 × 16 pixels RVB (768 valeurs) |
| Perceptron | learning rate 0,01 ; 90 epochs |
| PMC | couches cachées `[8, 16, 32]` ; learning rate 0,03 ; 90 epochs |
| RBF | K = 100 centres ; gamma = 0,07 ; learning rate 0,02 ; 62 epochs |

Résultats (notebook définitif) :

| Modèle | Apprentissage | Validation | Test | Meilleure epoch |
|---|---|---|---|---|
| Perceptron | 66,69 % | 53,26 % | 53,68 % | — |
| PMC `[8, 16, 32]` | 73,64 % | 66,30 % | 61,26 % | 25 |
| RBF (K 100, gamma 0,07) | 68,94 % | **67,39 %** | **64,07 %** | 39 |

**Lecture.** Le RBF a la meilleure validation et le meilleur test. Le PMC a la meilleure accuracy d'apprentissage, mais son test est inférieur de 2,8 points à celui du RBF : il mémorise davantage. Le perceptron reste le plus faible, car une frontière linéaire par catégorie ne suffit pas à séparer ces trois matériaux. Aucun modèle ne dépasse 70 % en validation ni en test, et ces résultats viennent d'une seule graine : un écart d'un ou deux points n'est pas significatif.

Les temps d'entraînement ne sont pas affichés dans le notebook définitif pour ces trois modèles.

## 3. Perceptron

**Phase exploratoire (2 784 images)**

| Essai | Réglage | Normalisation | Validation |
|---|---|---|---|
| PER-01, PER-02, PER-03 | LR 0,01, 0,001 ou 0,1 ; 100 epochs | `[0, 1]` | 48,99 % (identique pour les trois LR) |
| PER-04 à PER-06 | idem | `[−1, 1]` | 42,73 % |

**Phase finale (2 298 images, notebook définitif)**

| Essai | Réglage | Validation | Test |
|---|---|---|---|
| B-PER-01 (retenu) | LR 0,01 ; 90 epochs | 53,26 % | 53,68 % |
| B-PER-02 | LR 0,001 et 0,1 | 53,26 % (identique) | — |

**Interprétation.** Le learning rate n'a aucun effet mesurable sur le perceptron : les trois courbes se superposent. Les poids partent de zéro et chaque pas est proportionnel au learning rate, donc la frontière apprise est la même. Ce n'est pas un bug : c'est une propriété de ce modèle. Le perceptron sous-apprend : son apprentissage atteint environ 67 %, mais sa validation reste autour de 53 %. Il ne sépare pas assez bien les trois matériaux.

Sur la tâche binaire « plastique ou pas » (PERB-01, non comparable aux modèles à trois classes), la validation atteint 63,31 % en `[0, 1]` et 67,93 % en version finale.

## 4. Perceptron multicouches (PMC)

**Essais sur 2 784 images, normalisation `[0, 1]`, 16 × 16**

| Essai | Couches | LR | Epochs | Validation | Remarque |
|---|---|---|---|---|---|
| PMC-02 | `[32, 8]` | 0,01 | 50 | 56,15 % | référence à 50 epochs |
| PMC-06 | `[32, 8]` | 0,01 | 100 | **56,82 %** | meilleure configuration de la phase |
| PMC-07 | `[32, 8]` | 0,005 | 100 | 56,38 % | |
| PMC-08 | `[64, 32]` | 0,01 | 100 | 56,38 % | plus de neurones, pas de gain |
| PMC-03, PMC-09 | `[32, 8]` | 0,001 | 50 / 100 | 53,47 % | apprentissage plus lent |
| PMC-04, PMC-10 | `[32, 8]` | 0,1 | 50 / 100 | 44,52 % | learning rate trop grand |
| PMC-05, PMC-11 | `[1]` | 0,01 | 50 / 100 | 50,56 % | une seule couche de 1 neurone : trop faible |
| PMC-01, PMC-12 | `[16]` | 0,01 | 50 / 100 | 53,02 % | |

**Essais en `[−1, 1]`** : PMC-13 (LR 0,001) 52,57 %, PMC-14 (LR 0,01) 53,24 %, PMC-15 (LR 0,1) 45,86 %, PMC-16 (`[1]`) 37,36 %, PMC-17 (`[16]`) 53,24 %.

**Phase finale (2 298 images, notebook définitif)**

| Essai | Couches | LR | Validation | Meilleure epoch | Remarque |
|---|---|---|---|---|---|
| B-PMC-01 (retenu) | `[8, 16, 32]` | 0,03 | **66,30 %** | 25 | apprentissage 73,64 %, test 61,26 % |
| B-PMC-08 | `[32, 8]` | 0,03 | 66,03 % | 43 | écart de 0,27 point avec le retenu |
| B-PMC-07 | `[32]` | 0,03 | 64,95 % | 19 | |
| B-PMC-06 | `[16]` | 0,03 | 63,32 % | 87 | |
| B-PMC-05 | `[1]` | 0,03 | 52,99 % | 10 | sous-apprentissage |
| B-PMC-02 / B-PMC-03 / B-PMC-04 | `[8, 16, 32]` | 0,001 / 0,01 / 0,1 | 64,13 % / 64,95 % / 57,88 % | 64 / 64 / 25 | LR 0,1 trop grand |

**Interprétation.**
- **Sous-apprentissage** : une seule couche de 1 neurone (`[1]`) stagne à environ 53 %. Le modèle est trop simple pour le problème.
- **Sur-apprentissage** : à la configuration retenue, l'accuracy d'apprentissage monte vers 0,77 tandis que la validation atteint son maximum (0,66) vers la 25e epoch, puis oscille entre 0,60 et 0,64. C'est pourquoi on garde les poids de la meilleure epoch. Le PMC a l'écart le plus important entre apprentissage et validation parmi les modèles retenus (7,34 points, contre 1,55 pour le RBF).
- **Learning rate** : 0,1 est trop grand et dégrade nettement le résultat. Entre 0,001 et 0,03, la validation varie peu.
- **Architecture** : `[8, 16, 32]` et `[32, 8]` sont très proches (écart de 0,27 point, non significatif avec une seule graine). Le choix de `[8, 16, 32]` vient de la meilleure validation, pas d'une supériorité démontrée.

## 5. Réseau à fonctions radiales (RBF)

**Essais sur 2 784 images, `[0, 1]`, 16 × 16**

| Essai | K | Gamma | Epochs | Validation | Remarque |
|---|---|---|---|---|---|
| RBF-02 | 20 | 0,01 | 50 | 50,34 % | référence de la phase |
| RBF-04 / RBF-05 / RBF-07 | 5 / 10 / 50 | 0,01 | 50 | 42,95 % / 47,87 % / 49,89 % | plus de centres, meilleure validation |
| RBF-03 | 20 | 0,001 | 50 | 33,33 % | gamma trop petit : aucun apprentissage |
| RBF-01 | 20 | 0,05 | 50 | 49,44 % | |
| RBF-08 | 20 | 0,01 (LR 0,01) | 50 | 49,22 % | |

**Phase finale (2 298 images, notebook définitif, gamma et K variés un à la fois)**

| Essai | K | Gamma | Validation | Apprentissage | Meilleure epoch |
|---|---|---|---|---|---|
| B-RBF-01 (retenu) | 100 | 0,07 | **67,39 %** | 68,94 % | 39 |
| B-RBF-06 | 100 | 0,05 | 67,39 % | 69,14 % | 39 |
| B-RBF-03 | 50 | 0,07 | 64,67 % | 67,37 % | 24 |
| B-RBF-02 | 20 | 0,07 | 62,50 % | 64,10 % | 29 |
| B-RBF-05 | 100 | 0,01 | 61,14 % | 65,53 % | 62 |
| B-RBF-04 | 100 | 0,005 | 36,41 % | 34,60 % | 25 |

**Interprétation.**
- **Gamma** : quand il est trop petit (0,005, 0,001), le noyau est si large que toutes les images se ressemblent : l'accuracy reste près du niveau du hasard (33 %). Avec gamma 0,01, la courbe de validation oscille fortement d'une epoch à l'autre (entre 0,33 et 0,6), ce qui rend la meilleure epoch peu fiable. Avec gamma 0,05 à 0,07, la courbe est stable autour de 0,67.
- **Nombre de centres K** : plus K augmente, plus la validation monte (K 20 à 62,50 %, K 50 à 64,67 %, K 100 à 67,39 %). Nous n'avons pas testé de valeur de K supérieure à 100 dans la version finale.
- **Gamma 0,05 et 0,07** : ils donnent la même validation dans nos relevés (67,39 %). Cette coïncidence n'a pas encore été expliquée ; à vérifier dans le notebook.
- **Stabilité** : le RBF a le plus petit écart entre apprentissage et validation (1,55 point). C'est le modèle qui généralise le mieux parmi les trois.

## 6. Résolution : 8 × 8, 16 × 16, 32 × 32

Hyperparamètres identiques : PMC `[32, 8]`, LR 0,01, 100 epochs ; RBF K 20, gamma 0,01, LR 0,03, 50 epochs. Normalisation `[0, 1]`, 2 784 images.

| Résolution | Entrées | Paramètres PMC (théoriques) | PMC validation | PMC temps | RBF validation | RBF temps |
|---|---|---|---|---|---|---|
| 8 × 8 | 192 | 6 467 | 54,59 % | 12,9 s | 40,94 % | 9,8 s |
| **16 × 16** | 768 | 24 899 | **56,82 %** | 42,8 s | **50,34 %** | 17,8 s |
| 32 × 32 | 3 072 | 98 627 | 52,57 % | 173,4 s | 49,44 % | 73,6 s |

**Interprétation.** Le 16 × 16 donne la meilleure validation pour les deux modèles. Le 8 × 8 perd 2,23 points (PMC) et 9,40 points (RBF) : les détails utiles disparaissent. Le 32 × 32 n'apporte rien et prend environ quatre fois plus de temps pour le PMC. Le 16 × 16 est donc le compromis retenu.

## 7. Normalisation

| Modèle | Réglage | `[0, 1]` | `[−1, 1]` | Écart |
|---|---|---|---|---|
| Perceptron | LR 0,01, 100 epochs | 48,99 % | 42,73 % | −6,26 pt |
| PMC | `[32, 8]`, LR 0,01, 100 epochs | **56,82 %** | 53,24 % | −3,58 pt |
| PMC | `[1]`, LR 0,01, 100 epochs | 50,56 % | 37,36 % | −13,20 pt |
| RBF | K 20, gamma 0,01 | 50,34 % | 50,56 % | +0,22 pt |

**Interprétation.** Sur 2 784 images, `[0, 1]` donne le meilleur résultat pour le PMC et le perceptron. Pour le RBF, l'écart est négligeable. Ce tableau ne peut pas servir à isoler l'effet de la normalisation sur la version finale, car la version finale change aussi le dataset, le découpage et les réglages.

**Normalisation centrée sur 2 298 images.** Elle est retenue pour la version finale. Elle n'a jamais été testée seule : elle a changé en même temps que d'autres réglages. Par exemple, le perceptron passe de 50,82 % (100 epochs, `[0, 1]`) à 53,26 % (90 epochs, centré). Ces écarts ne peuvent donc pas être attribués à la normalisation.

## 8. Évolution chronologique (validation)

Les lignes ne sont pas comparables d'un bloc à l'autre : le dataset et le découpage changent.

| Étape | Dataset | Perceptron | PMC | RBF |
|---|---|---|---|---|
| Référence de la phase exploratoire | 2 784, stratifié, `[0, 1]` | 48,99 % | 56,82 % | 50,34 % |
| Version d'Auriane, avant modification | 2 784, non stratifié, `[0, 1]` | 41,70 % | 53,81 % | 50,67 % |
| Version d'Auriane, après modification | 2 784, non stratifié, `[0, 1]` | 45,96 % | 54,93 % | 51,35 % |
| Notebook, anciennes références | 2 298, non stratifié, `[0, 1]` | 50,82 % | 63,86 % | 60,87 % |
| Notebook, réglages retenus à l'époque | 2 298, non stratifié, `[0, 1]` | 50,82 % | 66,03 % | 66,03 % |
| **Notebook définitif** | 2 298, non stratifié, centré | **53,26 %** | **66,30 %** | **67,39 %** |

**Interprétation.** Le passage de 2 784 à 2 298 images, avec des réglages proches, fait monter le PMC de 54,93 % à 63,86 % et le RBF de 51,35 % à 60,87 %. Ce gain ne peut pas être attribué au seul dataset : le découpage et les réglages changent aussi.

## 9. Tests de l'application sur photographies

Ces tests ne figurent pas dans le notebook : ils sont rapportés par le groupe. La provenance des photos n'est pas précisée ; il faut confirmer qu'elles ne viennent pas du jeu d'entraînement.

**Premier test, 15 photos (modèles de la phase exploratoire, `[0, 1]`)** : PMC `[16]` (LR 0,001) 10 / 15 ; RBF K 100, gamma 0,05 : 9 / 15.

**Second test, 9 photos (modèles définitifs, normalisation centrée)** : PMC 6 / 9 ; RBF 6 / 9.

| Catégorie | PMC | RBF |
|---|---|---|
| Plastique | 3 / 3 | 2 / 3 |
| Verre | 2 / 3 | 2 / 3 |
| Métal | 1 / 3 | 2 / 3 |

Sur les neuf photos communes, le passage des modèles de la phase exploratoire aux modèles définitifs change le total du RBF de 5 à 6 et laisse le PMC à 6. Ce passage a changé à la fois le modèle et la normalisation : il ne permet pas d'isoler un facteur.

**Lecture.** Les erreurs sont cohérentes avec les difficultés du problème : reflets, transparence, arrière-plan et faible résolution. Le verre à boire est confondu avec le plastique par les deux modèles. Le métal reste difficile. Neuf photos ne suffisent pas pour une conclusion statistique : une photo vaut 11,1 points.

## 10. Cas de test du sujet

Notebook définitif (jeux de points générés aléatoirement) :

| Cas | Perceptron | PMC | RBF |
|---|---|---|---|
| Linear Simple | 100 % | 100 % | 100 % |
| Linear Multiple | 100 % | 100 % | 100 % |
| XOR | 50 % | 100 % | 100 % |
| Cross | 63,8 % | 99,6 % | 97,8 % |
| Multi Linear 3 classes | 82,2 % | 100 % | 99,8 % |
| Multi Cross | 49,8 % | 97,6 % | 97,4 % |

**Interprétation.** Le perceptron simple échoue sur le XOR, qui n'est pas linéairement séparable. Avec les entrées transformées (x1, x2, x1·x2), il atteint 100 %, avec des poids (0,1 ; 0,1 ; −0,2) et un biais nul. Les PMC et RBF réussissent presque tous les cas.

Les valeurs de la section 2 du journal (perceptron Cross 37,4 %, Multi Cross 53,4 %) diffèrent de celles-ci. Les jeux de points sont générés aléatoirement ; l'écart vient vraisemblablement du générateur, à confirmer. Les deux séries ne doivent pas être mélangées.

## 11. Valeurs non vérifiées (⚠)

Les valeurs suivantes ont été **rapportées par le groupe** et ne figurent dans aucune sortie du notebook. Elles ne doivent pas être présentées comme des résultats vérifiés.

| Source | Réglage | Validation | Test |
|---|---|---|---|
| Message du 12/12 | perceptron, 90 epochs | 51,18 % | 55,74 % |
| Tableau du 13/12 | perceptron, 90 epochs | 53,53 % | 51,30 % |
| Message du 12/12 | PMC `[16]`, LR 0,02, 100 epochs | 67,72 % | 62,63 % |
| Tableau du 13/12 | PMC `[16]`, LR 0,02, 100 epochs | 60,60 % | 60,61 % |
| Tableau du 13/12 | PMC `[16]`, LR 0,003, 100 epochs | 63,04 % | 62,99 % |
| Message du 12/12 | RBF K 80, gamma 0,01, LR 0,002, 70 epochs | 65,35 % | 60,54 % |
| Tableau du 13/12 | RBF K 80, gamma 0,01, LR 0,002, 70 epochs | 64,13 % | 61,47 % |
| Section D du 13/12 (Ubuntu) | RBF K 100, gamma 0,07, 62 epochs | 67,12 % | 65,15 % |
| Section D du 13/12 (Ubuntu) | PMC `[8, 16, 32]`, LR 0,03, 90 epochs | 67,66 % | 62,34 % |

Les deux versions du message et du tableau pour les mêmes configurations divergent. Elles sont conservées toutes les deux. Les valeurs Ubuntu viennent d'une seconde machine : les écarts de test de 1,08 point qu'elles introduisent (PMC et RBF) n'ont pas encore de cause établie.

## 12. Ce que ces expériences n'établissent pas

- **Pas de significativité** : une seule graine. Un écart de un à deux points peut ne pas être reproductible.
- **Test consulté** : il a été lu lors d'essais techniques antérieurs. Ses scores sont indicatifs.
- **Découpage non stratifié** : en version finale, chaque catégorie n'est pas forcément représentée à la même proportion dans l'apprentissage et la validation.
- **Changements simultanés** : la normalisation, le dataset et les réglages ont changé ensemble. On ne peut pas attribuer un gain à un seul facteur.
- **Pas de F1 ni de matrice de confusion** : seule l'accuracy est mesurée.
- **Petit échantillon d'application** : 15 et 9 photos, de provenance non précisée.
- **Pas de SVM** : ce modèle a été commencé, puis abandonné faute de temps après le retrait d'un membre du groupe. Il n'est donc pas comparé ici.
