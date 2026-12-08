# GUIDE SYNTHÉTIQUE : INTRODUCTION AU MACHINE LEARNING (T01)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 1 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Qu'est-ce que l'apprentissage automatique ?


### 1. À quoi ça sert ?

Définir un système ML avec le triplet de Mitchell $T = (E, P, \mathrm{mesure})$ : une Tâche, une Expérience et une mesure de Performance.

Opposer programmation par règles (l'humain écrit les conditions) et apprentissage (le modèle induit les conditions depuis les données).


### 2. Calcul manuel

**Filtre anti-spam** — cadrage T/E/P : T = séparer spam / non-spam ; E = 100 000 e-mails déjà triés par les utilisateurs ; P = taux de bons classements sur de nouveaux e-mails.

**Cadrage churn** — T = classifier churn / non-churn à 30 jours ; E = 3 ans d'historique de connexion et de facturation + résiliation observée ; P = **rappel** sur les abonnés du mois suivant.

**Piège de la métrique** : sur ce churn déséquilibré, un classifieur « toujours non-churn » a déjà 98 % de **précision** — d'où le choix du **rappel** ou du $F_1$.


### 3. Code Python

```python
# Rules (program) vs learned model: same anti-spam task
from sklearn.tree import DecisionTreeClassifier
X = [[1], [0]]; y = [1, 0]   # feature: 'GRATUIT' present (1) or not (0)
clf = DecisionTreeClassifier().fit(X, y)
print(clf.predict([[1], [0]]))   # [1 0] — matches the rule-based answer
```


## P2 · Types d'apprentissage


### 1. À quoi ça sert ?

**Reconnaître les trois familles** : supervisé (étiquettes fournies), non supervisé (aucune étiquette), **apprentissage par renforcement** (récompense différée).

Le critère de tri opérationnel est la présence ou l'absence d'une étiquette par observation, et le type de la cible (continue ou discrète).


### 2. Calcul manuel

**California housing** : cible MedHouseVal continue, min 0.15, moyenne 2.07, max 5.0 → régression.

**Digits à 3 classes** : cible target ∈ {0, 1, 2} discrète → classification.

Sans aucune étiquette, **k-means** distingue déjà 3 groupes de chiffres : la structure existe avant l'étiquette — c'est pourquoi le non supervisé fonctionne.

**Exercice P2 (5 situations)** : fraude sur transactions qualifiées = supervisé-classification ; consommation kWh = supervisé-régression ; groupes d'articles sans thème défini = non supervisé ; robot qui apprend à marcher = renforcement.


### 3. Code Python

```python
# Label presence is THE sorting criterion
print(sorted(set(target)))          # [0, 1, 2] -> classification
print('min', y.min(), 'mean', y.mean(), 'max', y.max())  # continuous -> regression
# Unsupervised: no y at all -> clustering
from sklearn.cluster import KMeans
```


## P3 · Supervision & généralisation


### 1. À quoi ça sert ?

Distinguer erreur d'entraînement (mémorisation) et erreur de test (généralisation) : seul le second chiffre prédit le comportement en production.

Entraîner = minimiser l'erreur sur le train ; généraliser = conserver une erreur faible sur des données jamais vues.


### 2. Calcul manuel

**Arbre sur digits (3 chiffres)** : profondeur 2 → train 0.933 / test 0.914 (écart +0.020, équilibré) ; profondeur 5 → train 0.992 / test 0.944 (écart +0.048) ; profondeur illimitée → train 1.000 / test 0.944 (écart +0.056, **sur-apprentissage**).

**Exercice P3** — lecture d'une table erreur train/test : A écart +0.02 → **sous-apprentissage** ; B écart +0.18 → **sur-apprentissage** ; C écart +0.39 → sur-apprentissage.

**Choix production** : B (test = 0.81), modèle bien plus simple que C donc plus stable et explicable.


### 3. Code Python

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
clf = DecisionTreeClassifier(max_depth=2).fit(Xtr, ytr)
print(clf.score(Xtr, ytr), clf.score(Xte, yte))   # train vs test
```


## P4 · Sur-apprentissage & compromis biais-variance


### 1. À quoi ça sert ?

Repérer le **sous-apprentissage** (modèle trop simple, erreur élevée partout) et le **sur-apprentissage** (erreur train quasi nulle, erreur test qui remonte).

Lire la courbe en U de l'erreur de test en fonction de la complexité : c'est la traduction visuelle de la décomposition biais-variance-bruit.


### 2. Calcul manuel

**Polynôme bruité (MSE train / MSE test)** : degré 1 → 0.0243 / 0.0217 ; degré 3 → 0.0235 / 0.0223 ; degré 8 → 0.0206 / 0.0278 ; degré 15 → 0.0206 / 0.0277.

**Le MSE de test remonte après un certain degré** : c'est le creux en U ; ici le meilleur degré est 1 — le train continue de baisser pendant que le test se dégrade.

Exercice P4 (arbre, écart test − train) : depth 1 → −0.020 (biais élevé) ; depth 3 → −0.040 (zone utile) ; depth 6 → +0.120 ; depth 20 → +1.049 (variance élevée, **sur-apprentissage**).

**Meilleur `max_depth` au sens du MSE de test** : 6. À depth 20 le modèle mémorise le train (**MSE** ≈ 0) mais s'effondre en test (1.05) : il a appris le bruit, pas la loi.


### 3. Code Python

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
for deg in (1, 3, 8, 15):
    P = PolynomialFeatures(deg, include_bias=False)
    mdl = LinearRegression().fit(P.fit_transform(Xtr), ytr)
    print(deg, mean_squared_error(yte, mdl.predict(P.fit_transform(Xte))))
```


## P5 · Séparation train / validation / test


### 1. À quoi ça sert ?

Trois ensembles, trois rôles : le train ajuste les paramètres, la validation choisit les **hyperparamètres**, le test ne sert qu'une fois pour le chiffre final.

L'échantillonnage stratifié (stratify) préserve les proportions de classes — indispensable dès qu'une classe est rare.


### 2. Calcul manuel

Digits (3 chiffres), sans stratify, test : {0: 41, 1: 41, 2: 53} ; avec stratify : {0: 45, 1: 46, 2: 44} — près des proportions réelles {0: 0.331, 1: 0.339, 2: 0.330}.

**Trois ensembles** : train = 241, val = 80, test = 81 (somme 402 sur 537) ; on choisit sur la colonne « val », le test ne sert qu'au rapport final.

**Exercice P5** : train 402 / test 135 stratifié → proportions test {0: 0.333, 1: 0.341, 2: 0.326}, fidèles aux proportions globales.

**Classe à 2 %** : ~11 exemples au total, soit ~2 en test sans stratify → estimation de performance instable pour la classe rare.


### 3. Code Python

```python
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(
    X, y, train_size=402, stratify=y, random_state=0)
print(np.bincount(yte))   # proportions preserved by stratification
```


## P6 · Premier modèle end-to-end


### 1. À quoi ça sert ?

Chaîner en dix lignes le chargement, le split, le fit, le predict et l'accord — ici un **k-NN** sur digits.

Toujours comparer au **baseline** (classifieur majoritaire) avant de se féliciter d'un accord, et auditer les données (ratio $n/p$, **déséquilibre**) avant tout modèle.


### 2. Calcul manuel

**Baseline majoritaire** : 0.340 ; **k-NN** (`k=5`) : 0.994 → gain +0.654.

**k-NN** sur 5 splits : [0.994, 1.000, 1.000, 1.000, 1.000] → moyenne 0.999.

**Audit de données** : observations 537, variables 64 → ratio $n/p$ = 8.4 < 10 → il faudra régulariser ou réduire la dimension (**PCA**, voir T07).

**Exercice P6** : **baseline** 0.340, **k-NN**(3) = 1.000, gain +0.660 ; balayage k : `k=1` → 1.000 (trop sensible au bruit), `k=3` et 9 → 1.000 (zone utile), `k=25` → 0.988 (trop lisse) — le meilleur k n'est ni le plus petit ni le plus grand.

**Piège de l'accord trompeur** : sur données déséquilibrées (classes {0: 178, 1: 182, 2: 40}), le modèle majoritaire affiche accord 0.458 mais $F_1$ macro 0.210 — un tableau de bord sérieux affiche les deux.


### 3. Code Python

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
knn = KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr)
baseline = max(np.bincount(yte)) / len(yte)   # majority baseline
print(accuracy_score(yte, knn.predict(Xte)), baseline)
```
