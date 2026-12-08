# GUIDE SYNTHÉTIQUE : ENSEMBLISTE AVANCÉ & SÉLECTION DE VARIABLES (T07)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 7 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Voting classifiers : vote dur et vote mou


### 1. À quoi ça sert ?

Combiner plusieurs modèles par un simple mode des prédictions (vote dur) ou une moyenne des probabilités (vote mou).

Vérifier soi-même que le VotingClassifier ne fait rien de magique : il compte les voix colonne par colonne.


### 2. Calcul manuel

**Exercice P1** : trois modèles donnent 162, 162 et 161 bonnes réponses sur 162 — le vote manuel donne 1,0000.

**VotingClassifier (vote dur)** : 1,0000, identique au décompte à la main — le vote dur est un simple mode, colonne par colonne.


### 3. Code Python

```python
from sklearn.ensemble import VotingClassifier
# majority vote by hand: mode across the three prediction columns
ens = VotingClassifier(estimators, voting='hard').fit(X_tr, y_tr)
```


## P2 · Stacking & blending : apprendre à combiner


### 1. À quoi ça sert ?

Au lieu de voter, on entraîne un méta-modèle sur les prédictions hors-pli (OOF) des modèles de base.

Le méta-modèle ne peut pas être pire que le meilleur modèle seul : il récupère au moins sa performance.


### 2. Calcul manuel

**Exercice P2** : matrice OOF de forme (124, 3) pour **svm** / rf / knn — accords seuls : svm 1,0 ; rf 1,0 ; knn 0,963.

**Stacking (méta entraîné sur les OOF)** : 1,000 — egale le meilleur modèle seul : combiner ne coûte rien.


### 3. Code Python

```python
from sklearn.ensemble import StackingClassifier
# base predictions are computed out-of-fold, meta learns on them
stk = StackingClassifier(estimators, final_estimator=LogisticRegression())
```


## P3 · Combinaison de modèles hétérogènes : diversifier les erreurs


### 1. À quoi ça sert ?

Un ensemble n'a de valeur que si ses membres se trompent ailleurs : on cherche des erreurs décorrélées.

Avant de combiner, on mesure les taux d'erreur et la corrélation des erreurs deux à deux.


### 2. Calcul manuel

**Exercice P3** : taux d'erreur **svm** 0,0 ; rf 0,0 ; knn 0,037 sur wine.

**Corrélation des erreurs** : les paires sont indéfinies (NaN) dès qu'un modèle ne se trompe jamais — rien ne corrèle un modèle parfait.

**Leçon** : sur des données faciles, la diversification des erreurs ne sert à rien ; elle paie quand chaque modèle a ~5–20 % d'erreurs.


### 3. Code Python

```python
err = (preds != y[:, None]).astype(int)  # per-model error matrix
print(pd.DataFrame(err).corr())          # decorrelated errors help
```


## P4 · Sélection de variables par importance


### 1. À quoi ça sert ?

Demander à un modèle à arbres quelles variables comptent (feature_importances_) et ne garder que le haut du classement.

Un modèle plus petit est plus rapide, plus stable et explicable à un métier.


### 2. Calcul manuel

Exercice P4 (wine, 13 variables) : `k=7` variables gardées — alcohol, total_phenols, flavanoids, color_intensity, hue, od280/od315_of_diluted_wines, proline.

**Accord** : 1,000 avec 13 variables = 1,000 avec 7 — on garde 7/13 variables sans aucune perte.


### 3. Code Python

```python
imp = pd.Series(rf.feature_importances_, index=cols).sort_values()
keep = imp.index[-k:]                    # top-k features
# refit on the reduced frame and compare scores
```


## P5 · Sélection récursive : RFE et RFECV


### 1. À quoi ça sert ?

RFE élimine récursivement la moins importante des variables et réentraîne ; **RFECV** choisit k automatiquement par **validation croisée**.

La `CV` autorise à jeter plus de la moitié des variables sans perte significative.


### 2. Calcul manuel

**Exercice P5** : **RFECV** retient `k=6` variables sur 13 ; meilleur score `CV` = 0,951 ; k minimal utile = 6.

**Accord test** : `k=6` → 0,981 contre 1,000 avec les 13 variables — la perte est marginale au vu de la simplification.


### 3. Code Python

```python
from sklearn.feature_selection import RFECV
# estimator drives the ranking; CV picks the optimal k
sel = RFECV(EstimatorCV(), min_features_to_test=1).fit(X, y)
```


## P6 · PCA : réduction de dimensionnalité


### 1. À quoi ça sert ?

Projeter les données sur les directions de plus forte variance : garder l'information, pas les dimensions.

Choisir k par la variance cumulée, puis vérifier la performance en aval — la **PCA** paie quand les colonnes sont très corrélées.


### 2. Calcul manuel

Exercice P6 (digits, 64 pixels) : `k=19` composantes pour au moins 90 % de variance.

**Vérification** : cumsum[17] = 0,8916 < 0,$\1 \le \2$ = cumsum[18] — `k=19` est bien le premier **seuil** atteint.

**KNN sur 19 composantes** : 0,988 contre 0,994 sur les 64 pixels — 30 % des dimensions pour un accord comparable (P7 : **SVM** 0,994 dans les deux cas, **PCA** quasi gratuite ici).


### 3. Code Python

```python
from sklearn.decomposition import PCA
pca = PCA(n_components=0.90).fit(X_tr_s)  # first k with cumvar >= 90%
# feed the projection to the downstream estimator
```
