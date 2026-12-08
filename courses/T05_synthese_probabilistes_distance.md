# GUIDE SYNTHÉTIQUE : MÉTHODES PROBABILISTES & À BASE DE DISTANCE (T05)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 5 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Naive Bayes : le principe


### 1. À quoi ça sert ?

**Appliquer Bayes** : $P(classe|document)$ $\propto$ P(classe) × ∏ $P(mot|classe)$ — compter les mots par classe et multiplier les vraisemblances.

Vérifier que la bibliothèque fait exactement ce calcul manuel : elle n'a rien inventé, elle compte et stocke en log.


### 2. Calcul manuel

Bayes à la main sur 10 documents (5 baseball, 5 space) : comptes classe baseball [5 0 0 0], classe space [0 4 3 3] ; vraisemblances classe 0 : baseball 1.0, space 0.0 ; classe 1 : space 0.4, rocket 0.3, nasa 0.3.

$P(classe|'baseball')$ = 1.0000 baseball / 0.0000 space ; $P(classe|'nasa')$ = 0.0000 baseball / 1.0000 space — sklearn retrouve exactement ces chiffres, **a priori** [0.5 0.5].

**Exercice P1** : comptes [[0, 5], [7, 3]] → vraisemblances [[0.0, 1.0], [0.7, 0.3]] ; $P(spam|'gratuit')$ à la main = 1.0000 = vérification sklearn — sur vocabulaires disjoints un seul mot tranche ; sur du vrai texte c'est le produit de tous qui décide.


### 3. Code Python

```python
from sklearn.naive_bayes import MultinomialNB
nb = MultinomialNB(alpha=1.0).fit(X_counts_tr, y_tr)
print(nb.class_log_prior_)          # a priori learned from counts
print(nb.predict_proba([x_new]))
```


## P2 · Naive Bayes : hypothèse d'indépendance & lissage


### 1. À quoi ça sert ?

L'hypothèse naïve (les mots indépendants conditionnellement à la classe) est fausse mais la décision argmax tient presque toujours.

**Le lissage de Laplace évite le zéro absorbant** : un compte nul ne doit pas effacer une classe entière ; `alpha` se règle en validation.


### 2. Calcul manuel

**Zéro absorbant** : comptes classe 0 = [9, 0] → sans lissage le log-proba de la classe tombe à −29.8 — un unique mot absent efface la classe ; avec `alpha` = 1 (le compte 0 devient 1) : probabilités [0.0917 0.9083], la classe survit.

**Balayage de `alpha` (corpus 1200 messages)** : 1e-09 → 0.9667 ; 0.01 → 0.9889 (meilleur) ; 0.5 → 0.9806 ; 1.0 → 0.9750 ; 5.0 → 0.9694 — le meilleur n'est PAS le Laplace « classique » `alpha` = 1 : sur 4000 mots, `alpha` = 1 ajoute 4000 faux comptes par classe.

**Hypothèse naïve mesurée** : P(x1>0 ET x2>0) empirique 0.2400 contre 0.2424 par produit d'indépendance (écart relatif 1.0 %) — biaisée mais la décision tient ; le NB gaussien rend une confiance moyenne de 0.8103 sur un jeu bruité.

**Exercice P2** : sans lissage les probabilités [0. 1.] — un mot jamais vu devient une preuve absolue ; `alpha` = 0.05 → [0.0102 0.9898] ; `alpha` = 1.0 → [0.1497 0.8503].


### 3. Code Python

```python
for alpha in (1e-9, 0.01, 0.5, 1.0, 5.0):   # tune the smoother
    acc = MultinomialNB(alpha=alpha).fit(
        X_tr, y_tr).score(X_te, y_te)      # best ~0.9889 at 0.01
```


## P3 · K-Nearest Neighbors : principe


### 1. À quoi ça sert ?

Classer par vote majoritaire des k voisins les plus proches — aucun entraînement, toute la mémoire sert à la prédiction.

k est le compromis biais-variance de KNN : petit k épouse le bruit, grand k lisse les frontières.


### 2. Calcul manuel

**Vote à la main** : voisins triés par distance — [5.0, 5.0] d = 0.10 (classe 1), [4.8, 5.1] d = 0.14 (1), [5.2, 4.9] d = 0.32 (1), [5.1, 5.3] d = 0.36 (1), [0.1, 0.3] d = 6.72 (0) → `k=1` : classe 1 ; `k=3` : [1,1,1] → 1 ; `k=5` : [1,1,1,1,0] → 1 — identique à sklearn.

**Choix de k sur des lunes (`CV`)** : `k=1` → 0.8929 ; `k=3` → 0.9071 ; `k=5` → 0.9048 ; `k=25` → 0.9095 ; `k=101` → 0.9071 — petit k = variance (frontière épouse le bruit), grand k = biais.

**Exercice P3** : `k=7` avec voisins [0, 0, 0, 0, 0, 1, 1] → vote classe 0 : la majorité absolue écrase la proximité — cas d'école du sur-lissage.


### 3. Code Python

```python
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)
d, idx = knn.kneighbors([x_new])   # sorted neighbor distances
knn.predict([x_new])               # majority vote among k
```


## P4 · KNN : mise en pratique


### 1. À quoi ça sert ?

**Scaler est OBLIGATOIRE** : la distance est dominée par la colonne de plus grande amplitude ; le scaling n'arrête pas de détruire l'information.

En grande dimension la notion de voisinage se dissout (malédiction) — réduire la dimension ou sélectionner les variables avant KNN.


### 2. Calcul manuel

Même KNN, titanic : sans scaler 0.6949, avec scaler 0.8178 → écart +0.1229 — seule l'échelle des colonnes a changé ; amplitudes {'fare': 512.3, 'age': 80.0, 'pclass': 2.0, 'sibsp': 8.0, 'est_femme': 1.0} — le meilleur prédicteur (est_femme, amplitude 1) est annulé par fare.

**Pondération par la distance** : weights='uniform' 0.8178, weights='distance' 0.8093 — utile quand k est grand et les densités inégales.

**Malédiction de la dimension** : d=5 → accord 0.8778, rapport p95/p5 = 3.08 ; d=10 → 0.8333, rapport 2.14 ; d=50 → 0.7000, rapport 1.40 — à 50 dimensions le plus proche voisin est presque aussi loin que le plus lointain, KNN devient SANS OBJET.

**Exercice P4** : StandardScaler 0.8178, MinMaxScaler 0.7966, aucun 0.6949, 2 variables seules 0.7966 — deux variables pertinentes bien scalées battent cinq colonnes diluées.


### 3. Code Python

```python
from sklearn.pipeline import make_pipeline
knn = make_pipeline(StandardScaler(),
                    KNeighborsClassifier(n_neighbors=15,
                                         weights='uniform'))
knn.fit(Xtr, ytr)   # 0.6949 -> 0.8178 just by scaling
```


## P5 · SVM : marge & séparabilité


### 1. À quoi ça sert ?

**Séparer par le meilleur hyperplan** : maximiser la **marge**, avec les **vecteurs de support** comme seuls points qui comptent.

**C est le taux de change marge/erreurs** : petit C = **marge** immense et modèle flou ; grand C = tolérance nulle et **sur-apprentissage** sur données bruitées.


### 2. Calcul manuel

Balayage de `C` (titanic, linéaire) : `C=0.01` → test 0.8222, 290 **vecteurs de support** ; `C=0.1` → 0.8444, 177 SV ; `C=1.0` → 0.8444, 140 SV ; `C=10` → 0.8389, 134 SV ; `C=1000` → 0.8444, 133 SV.

**Le nombre de SV est un diagnostic** : beaucoup de SV = frontière floue (sous-apprenti), peu de SV = frontière franche.

Séparabilité imparfaite (bruit 0.05, `C=1`e6) : accord train 0.8750 (50 exemples du mauvais côté sur 400), 105 SV — un C énorme n'atteint PAS 1.0000 : aucune droite ne sépare ces points, les variables relâchées existent pour cela.

**Exercice P5** : zone plate (test au maximum à 0.005 près) C = [0.1, 1.0, 1000.0] → on choisit le C le plus PETIT : **marge** plus large, modèle plus stable — l'équivalent **SVM** de la règle 1-SE.


### 3. Code Python

```python
from sklearn.svm import SVC
svm = SVC(kernel='linear', C=1.0).fit(Xtr_s, ytr)
print(svm.n_support_)   # diagnostic: many SVs = fuzzy boundary
```


## P6 · SVM : noyaux


### 1. À quoi ça sert ?

Le **noyau** calcule les similarités sans construire les coordonnées : RBF sépare des anneaux qu'aucune droite ne sépare.

`gamma` est le rayon d'influence de chaque point : `gamma` petit = frontière lisse, `gamma` grand = fragmentation ; il se règle EN MÊME TEMPS que C (grille 2D). Le **noyau** coûte O(n²).


### 2. Calcul manuel

**Cercles concentriques** : linéaire train 0.6054 / test 0.5833 (près du hasard) ; RBF train 0.9964 / test 0.9917 ; polynomial degré 3 train 0.6357 / test 0.6042 — le ****noyau** RBF** construit les coordonnées radiales à la volée.

**Effet de `gamma`** : `gamma` = 100 → train 1.0000 / test 0.9917 mais 338 **vecteurs de support** (la frontière s'est fragmentée autour de chaque point) ; à `gamma` = 10 : 70 SV.

Coût réel du $n \times n$ : n = 1000 → 0.01 s ; n = 8000 → 0.28 s ; n = 16000 → 1.01 s — ratios par doublement [3.0, 3.1, 3.6] (quadratique) ; à 100 000 exemples la matrice de **noyau** = 10 milliards de flottants = 80 Go.

**Intégrateur texte** : MultinomialNB accord 0.9833 (0.0038 ms/doc) contre KNN 0.5833 et LinearSVC 0.9000 — KNN est inadapté au texte (O(n_train) par document + 1.6 Go en mémoire), et **SVM** RBF est écartée à 50 000 documents (**noyau** 50 000×50 000 = 20 Go).


### 3. Code Python

```python
svm = SVC(kernel='rbf', C=1.0, gamma='scale').fit(Xtr_s, ytr)
# tune gamma and C jointly on a 2D grid:
grid = {'C': [0.1, 1, 10], 'gamma': [0.1, 1, 10]}
```
