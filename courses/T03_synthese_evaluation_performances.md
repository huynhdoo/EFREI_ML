# GUIDE SYNTHÉTIQUE : ÉVALUATION DES PERFORMANCES (T03)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 3 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Métriques de classification


### 1. À quoi ça sert ?

Passer de la **matrice de confusion** (TP/FP/FN/TN) à la **précision** $\frac{TP}{TP+FP}$, au **rappel** $\frac{TP}{TP+FN}$ et au $F_1$, leur moyenne harmonique.

Choisir l'arbitrage **précision**/**rappel** selon le coût métier — l'accord seul est aveugle sur données déséquilibrées.


### 2. Calcul manuel

**Exemple 12 cas** : TN=4, FP=2, FN=3, TP=3 → accord = (4+3)/12 = 0.5833 ; **précision** = 3/5 = 0.6000 (sur 5 alertes, 3 justes → 40 % de fausses alertes) ; **rappel** = 3/6 = 0.5000 (3 malades trouvés sur 6) ; $F_1$ = 2·0.6·0.5/1.1 = 0.5455 — identique à sklearn.

**Exercice P1** : TP=30, FP=20, FN=10, TN=940 (total 1000) → accord 0.9700, **précision** 0.6000, **rappel** 0.7500, $F_1$ 0.6667.

**Déséquilibre** : 45 positifs sur 1000, le modèle « toujours non » atteint accord 0.9550 avec **rappel** 0.0000 — l'accord n'est PAS une métrique de détection ; aucun accord ne se cite sans le **baseline** majoritaire.

En dépistage, c'est le **rappel** qui décide : rater un malade coûte une vie, une fausse alerte une consultation — le choix de la métrique est éthique, pas technique.


### 3. Code Python

```python
from sklearn.metrics import confusion_matrix, classification_report
tn, fp, fn, tp = confusion_matrix(y, p).ravel()
prec = tp / (tp + fp); rec = tp / (tp + fn)
f1 = 2 * prec * rec / (prec + rec)   # 0.6, 0.5, 0.5455 on the 12-case table
```


## P2 · Courbes ROC / AUC


### 1. À quoi ça sert ?

Chaque point de la **ROC** est UN modèle (le même score, un autre **seuil**) ; l'**AUC** = probabilité qu'un positif soit mieux classé qu'un négatif, indépendante du seuil.

Sur **classes rares**, ne jamais citer une ****AUC**-**ROC**** seule : la courbe Precision-Recall est plus honnête.


### 2. Calcul manuel

**Balayage de seuils** : **seuil** 0.95 → **rappel** 0.25, fausses alertes 0.00 ; 0.75 → 0.75, 0.00 ; 0.55 → 0.75, 0.50 ; 0.45 → 1.00, 0.50 ; 0.15 → 1.00, 1.00.

**AUC calculée de deux façons indépendantes** : intégration (sklearn) 0.8750 = comptage de paires 14/16 = 0.8750.

**Exercice P2** : **seuil** 0.85 → TP=1 FP=0 FN=3 TN=4 (**rappel** 0.250, FPR 0.000) ; seuil 0.65 → 2,1,2,3 ; seuil 0.45 → 3,2,1,2 ; **AUC** par paires = 0.8125 = roc_auc_score.

**Classe rare** : 2000 cas dont 53 positifs (2.6 %) → ****AUC**-**ROC**** 0.9279 (jolie courbe) mais AUC Precision-Recall 0.7004 (base 0.026) et **précision** 0.026 pour attraper 90 % des positifs.


### 3. Code Python

```python
from sklearn.metrics import roc_curve, auc, roc_auc_score
fpr, tpr, thr = roc_curve(y, scores)
auc_val = auc(fpr, tpr)          # same as roc_auc_score(y, scores)
```


## P3 · Métriques de régression


### 1. À quoi ça sert ?

**MSE**, **RMSE**, **MAE** et $R^2$ : le $R^2$ se lit toujours contre le **baseline** « prédire la moyenne » ($R^2$ = 0 par définition).

Le ratio **RMSE**/**MAE** et le graphique des **résidus** diagnostiquent les gros rats et l'hétéroscédasticité.


### 2. Calcul manuel

**5 points à la main** : y = [3.0, −0.5, 2.0, 7.0, 1.0], $\hat{y}$ = [2.5, 0.1, 2.9, 7.2, 0.8] → **résidus** [0.5, −0.6, −0.9, −0.2, 0.2] ; **MSE** = (0.25+0.36+0.81+0.04+0.04)/5 = 0.3000 ; **RMSE** = 0.5477 ; **MAE** = 0.4800 ; $R^2$ = 1 − 1.5/32 = 0.9531 — identique à sklearn.

**Baseline** : prédire la moyenne (2.50) donne **MSE** 6.4000 et $R^2$ 0.0000 — le $R^2$ est la fraction de l'erreur de la moyenne absorbée (95.3 % de variance expliquée) ; $R^2$ < 0 est possible.

**California housing** : **RMSE** 0.7370, **MAE** 0.5362, $R^2$ 0.5926 ; le prédicteur « moyenne du train » ferait **RMSE** 1.1547 ; RMSE/**MAE** = 1.375 > 1.25 signale une poignée de gros rats.

**Exercice P3** : **résidus** [2, −5, 15, −2, 1] → **MAE** 5.0000, **MSE** 51.8000, **RMSE** 7.1972, $R^2$ 0.7175 ; corriger le seul cas C fait chuter **RMSE** à 2.6077 — le RMSE dit « un raté géant », le **MAE** dit « globalement correct ».


### 3. Code Python

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
mse = mean_squared_error(y, y_hat)     # 0.3000
mae = mean_absolute_error(y, y_hat)    # 0.4800
r2 = r2_score(y, y_hat)               # 0.9531
```


## P4 · Validation croisée k-fold


### 1. À quoi ça sert ?

**StratifiedKFold(shuffle=True) toujours** : chaque pli reproduit les proportions de classes et le mélange casse les effets de tri.

La moyenne ± écart-type des plis EST l'information : un pli unique peut faire croire n'importe quoi, et deux modèles ne se comparent que sur les MÊMES plis.


### 2. Calcul manuel

Digits (537 lignes, classes {0: 178, 1: 182, 2: 177}), 5 plis stratifiés : chaque pli de test ≈ 107–108 lignes avec ~[36, 36, 36] par classe — les 5 plis se recouvrent exactement une fois.

**KFold naïf sur lignes triées** : pli 0 = [108, 0, 0], pli 2 = [0, 107, 0], pli 4 = [0, 0, 107] — le modèle est évalué sur des classes jamais vues, l'accord moyen devient un mensonge.

**Répéter la `CV`** : 50 plis (10 graines × 5) → 0.6858 ± 0.0350, min 0.6242, max 0.7692 — l'étendue min-max dépasse l'écart entre deux modèles concurrents.

**Exercice P4** : proportions par pli [0.3333, 0.3333, 0.3333] etc. collent au jeu complet (stratification OK) ; cv=5 sans shuffle suit l'ORDRE des lignes — shuffle=True coûte un argument et prévient ce biais.


### 3. Code Python

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(clf, X, y, cv=cv)   # report mean +/- std
```


## P5 · Recherche d'hyperparamètres


### 1. À quoi ça sert ?

**GridSearchCV / RandomizedSearchCV** : le coût = (combinaisons) × (plis) — il se calcule sur un coin de table AVANT de laisser tourner la nuit.

**Le test du 1-SE** : dans la zone statistiquement équivalente au meilleur, on garde le modèle le plus simple (Occam), pas le n°1 du classement.


### 2. Calcul manuel

**Grille wine à 3 paramètres** : 24 combinaisons × 5 plis = 120 entraînements complets.

**Meilleur réglage** : `C=1,` l1_ratio=1.0 → score 0.7858 (±0.0291) ; mais le **seuil** 1-SE = 0.7566 et 10 réglages sont statistiquement équivalents au meilleur → choisir le C le plus petit (le plus régularisé).

**RandomizedSearchCV** : 120 candidats là où la grille ferait 600 ajustements (125 faits en 0.35 s), meilleur {'l1_ratio': 0.0, 'C': 0.3486} score 0.7858 — 20 % du coût pour un score comparable.

**Exercice P5** : à 2 s l'entraînement, la grille = 8.0 minutes ; écart 1er-2e = 0.004 pour un écart-type de plis 0.014 → 0.004 ≪ 0.014, pas de vainqueur — on garde `max_depth`=5, le plus simple.


### 3. Code Python

```python
from sklearn.model_selection import GridSearchCV
grid = {'clf__C': [0.1, 1, 10], 'clf__l1_ratio': [0.0, 1.0]}
gs = GridSearchCV(pipe, grid, cv=5).fit(Xtr, ytr)
print(gs.best_params_, gs.best_score_)
```


## P6 · Le piège du test set réutilisé


### 1. À quoi ça sert ?

Sélectionner sur le test est une fuite de PROCESSUS (pas de code) : le chiffre final devient un maximum d'échantillon, pas une estimation.

**Le protocole propre** : train pour les poids, validation pour les choix, test pour UN SEUL chiffre à la fin — ou nested `CV`.


### 2. Calcul manuel

**200 candidats** : médiane test 0.7927, étendue [0.5745 ; 0.8509] ; choisir le meilleur SUR LE TEST donne 0.8509 alors que sa vraie estimation (`CV`) est 0.7681 — biais de sélection +0.0218.

**Choisir sur la validation** : meilleur `CV` 0.7820, test jamais vu 0.8291 ; nested `CV` (propre) : 0.7799 ± 0.0418 — l'écart 0.8509 vs 0.7799 EST le prix de la tricherie.

Le même modèle, quatre protocoles : A hold-out unique 0.8220 ; B `CV` 5-fold 0.7700 ± 0.0451 ; C réglé sur le test 0.8263 ; D nested `CV` 0.7719 ± 0.0239 → écart total +0.0502 pour les mêmes données.

**Exercice P6** : 0.93 = max de 150 estimateurs bruyants ≈ 0.88 + 0.02·√(2 ln 150) ≈ 0.88 + 0.02×3.16 → ~0.06 de biais ; le dernier appel au test (légitime) : accord 0.8136, $F_1$ macro 0.8086, **AUC** 0.9039.


### 3. Code Python

```python
from sklearn.model_selection import cross_val_score
# honest protocol: tune on validation, touch test ONCE at the end
inner = GridSearchCV(pipe, grid, cv=5)          # tuning on CV folds
outer = cross_val_score(inner, X, y, cv=5)      # nested: test never used
```
