# GUIDE SYNTHÉTIQUE : PRÉPARATION DES DONNÉES (T02)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 2 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Normalisation & standardisation


### 1. À quoi ça sert ?

Mettre les colonnes numériques sur une échelle comparable : indispensable pour les modèles à distances (**k-NN**, **SVM**) et linéaires régularisés, inutile pour les arbres.

**Le z-score centre puis réduit** : les paramètres (mu, sigma) du scaler doivent être appris sur le train uniquement.


### 2. Calcul manuel

**Tarif titanic avant standardisation** : moyenne 32.2042, écart-type 49.6934 ; après : moyenne 0.0000, écart-type 1.0000 (ddof=0) ; mu = 32.2042, sigma = 49.6655 (avec ddof=1 on trouverait 1.0006).

**Exercice P1** : colonne age → mu = 29.699, sigma = 14.516 ; z(74 ans) = 3.052 (à la frontière), z(80 ans) = 3.465 (doyen, dépasse le **seuil** $|z| > 3$).

pclass est déjà dans [1, 3] : scaler n'apporte presque rien, sauf pour comparer des coefficients linéaires entre eux.

**Invariant des arbres** : score 0.6679 sur données brutes = score 0.6679 sur données scalées — un arbre compare à un **seuil**, l'échelle est invariante par rang.


### 3. Code Python

```python
from sklearn.preprocessing import StandardScaler
sc = StandardScaler()
Z = sc.fit_transform(Xtr)          # fit on TRAIN only
Xte_s = sc.transform(Xte)         # transform test with train params
assert abs(Z.mean()) < 1e-12 and abs(Z.std() - 1) < 1e-9
```


## P2 · Encodage des variables catégorielles


### 1. À quoi ça sert ?

**OneHot pour les nominales (aucun ordre** : embarquement), Ordinal pour les ordinales (sens métier : Third < Second < First).

Gérer unknown (handle_unknown) et fuir les colonnes de cardinalité quasi-unique.


### 2. Calcul manuel

embarked (nominal) : {'S': 644, 'C': 168, 'Q': 77, nan: 2} → **one-hot** donne une matrice (891, 4), colonnes [C, Q, S, missing] ; 3 premières lignes : [0 0 1 0], [1 0 0 0], [0 0 1 0].

class (ordinal) : sans categories=, l'ordre alphabétique donne 'First' = 0 et 'Third' = 2 — l'effet socioéconomique est INVERSÉ (bug silencieux).

Avec le rang métier (Third=0, Second=1, First=2) : codes [0 2 0] — le premier passager 'Third' reçoit bien le code 0 (exercice P2).

**Cardinalité** : **one-hot** d'une colonne à 891 modalités = matrice (891, 891), 6.35 Mo pour UNE colonne où chaque ligne n'a qu'une valeur non nulle → supprimer, agréger, **target encoding** ou hash trick.


### 3. Code Python

```python
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
oh = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
oe = OrdinalEncoder(categories=[['Third', 'Second', 'First']])
codes = oe.fit_transform(t[['class']])   # business order, not alphabetical
```


## P3 · Gestion des valeurs manquantes


### 1. À quoi ça sert ?

Distinguer MCAR / MAR / MNAR avant de choisir l'imputation, et comparer SimpleImputer (mean/median/most_frequent) et KNNImputer.

**Ajouter un indicateur de manquance** : quand l'absence est informative, l'imputation seule détruit de l'information.


### 2. Calcul manuel

age manquant : 177 lignes sur 891 = 19.87 % ; survie si age connu 0.4062 contre 0.2938 si manquant → l'absence est INFORMATIVE (plutôt MNAR).

**Imputateurs comparés** : médiane apprise 28.0, moyenne apprise 29.699 ; KNN (3 colonnes, `k=3`) remplit les 3 premiers âges par [22, 38, 26] — le voisinage respecte les enfants à côté des enfants.

**Indicateur de manquance** : {0: 714, 1: 177} avec survie 0.4062 vs 0.2938 — l'information « était-ce manquant ? » est préservée dans une colonne dédiée.

**Exercice P3** : médiane apprise sur le train = 28.75, médiane du test = 27.5 (ne doit JAMAIS servir : ce serait regarder la copie) ; deck : survie 0.6700 (203 ponts connus) vs 0.2994 (688 manquants) → 688 manquances sont une FEATURE.


### 3. Code Python

```python
from sklearn.impute import SimpleImputer
imp = SimpleImputer(strategy='median').fit(Xtr_num)
Xtr_i = imp.transform(Xtr_num)
Xtr['age_missing'] = Xtr['age'].isna().astype(int)  # missingness indicator
```


## P4 · Valeurs aberrantes & doublons


### 1. À quoi ça sert ?

Détecter les **outliers** par la règle $1{,}5 \times \mathrm{IQR}$ ou $|z| > 3$, puis choisir honnêtement : borner (clip), transformer (log1p) ou conserver — jamais supprimer une file d'attente lourde.

**Supprimer les doublons AVANT le split** : des jumeaux train/test transforment l'évaluation en entraînement déguisé.


### 2. Calcul manuel

**Tarif** : Q1 = 7.9104, Q3 = 31.0000, **IQR** = 23.0896 → rectangle [−26.7240 ; 65.6344] ; 116 lignes « aberrantes » = 13.02 %, tarif max 512.3292 = 7.8× la borne → queue lourde, pas erreur de saisie.

Deux règles, même diagnostic : $|z| > 3$ → 20 lignes, **IQR** 1,5× → 116 lignes ; après clip : max 65.6344, écart-type 20.4816 (avant 49.69) ; après log1p : max 6.2409, écart-type 0.9690 — log1p préserve le rang.

**Doublons** : 107 lignes entièrement dupliquées sur 891 → 784 après drop_duplicates.

**Exercice P4** : 181 lignes du test sur 268 (67.5 %) ont un jumeau exact dans le train → un score sur ce split est un score d'entraînement déguisé ; dédupliquer AVANT toute séparation.


### 3. Code Python

```python
q1, q3 = s.quantile([0.25, 0.75])
iqr = q3 - q1
out = (s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)   # IQR fence
t = t.drop_duplicates()                           # BEFORE any split
s_clip = s.clip(q3 + 1.5*iqr)
```


## P5 · Introduction aux pipelines de traitement


### 1. À quoi ça sert ?

**Pipeline + ColumnTransformer** : les statistiques (médianes, mu, sigma) sont apprises dans fit, donc sur le train uniquement, y compris à chaque pli de **validation croisée**.

Une fuite n'est pas toujours visible dans le score : le Pipeline rend le protocole correct structurellement impossible à violer.


### 2. Calcul manuel

**Fuite invisible** : score avec scaler global (fuite) 0.6754 = score avec scaler appris sur train 0.6754 — mais les PARAMÈTRES diffèrent : mu(après tout) = 32.2042 contre mu(train) = 33.6784.

**Pipeline complet sur titanic** : accord test 0.8060 ; `CV` 5-fold 0.7879 ± 0.0198, plis [0.7765, 0.7865, 0.7809, 0.7697, 0.8258].

**Ce que le pipeline a appris (train seulement)** : médianes [14.5, 3.0, 0.0, 0.0, 28.75], sigma [54.065, 0.841, 1.075, 0.763, 12.846].

**Exercice P5** : à chaque pli ses propres médianes ([14.5 3. 28.], [14.46 3. 28.], [13.5 3. 28.], [13.86 3. 29.]) → 5 scores distincts ; un chiffre obtenu avec fuite n'a AUCUNE valeur.


### 3. Code Python

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
pre = ColumnTransformer([
    ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)])
pipe = make_pipeline(pre, LogisticRegression(max_iter=1000))
```


## P6 · Ingénierie de features


### 1. À quoi ça sert ?

Créer des variables qui portent le signal métier (taille de famille, « est_femme », tarif log) plutôt que de multiplier les transformations automatiques.

**PolynomialFeatures explose** : 4 variables → 14 colonnes en degre 2, 34 en degre 3 — réservé aux modèles linéaires à peu de variables.


### 2. Calcul manuel

taille_famille = sibsp + parch + 1 et taux de survie : 1 → 0.304 (537), 2 → 0.553 (161), 3 → 0.578 (102), 4 → 0.724 (29), puis effondrement : 5 → 0.200, 6 → 0.136 — relation NON monotone, invisible pour une variable linéaire.

$F_1$ macro incrémental (`CV`) : base 5 vars 0.6571 ; +taille_famille 0.6571 (+0.0000) ; +seul 0.6754 (+0.0184) ; +famille_large 0.6778 ; +fare_log 0.6656 ; +est_femme 0.7722 (+0.1151) — le gain vient de la feature MÉTIER.

**Coefficients standardisés** : est_femme 1.304 domine (pclass −0.776, sibsp −0.299, age −0.247, fare −0.056) — « femmes et enfants d'abord » retrouvé par le modèle.

**Exercice P6** : 6 variables → degre 2 = 27 colonnes ; $F_1$ sur 8 graines : min 0.6470, max 0.6653, étendue 0.0183 → un seul split peut donner ±0.02 sans que la feature y soit pour rien.


### 3. Code Python

```python
t['taille_famille'] = t['sibsp'] + t['parch'] + 1
t['fare_log'] = np.log1p(t['fare'])
t['est_femme'] = (t['sex'] == 'female').astype(int)
from sklearn.preprocessing import PolynomialFeatures
Poly = PolynomialFeatures(2, include_bias=False)
Poly.fit_transform(X[:, :4]).shape   # (n, 14): 4 + 10 squares/interactions
```
