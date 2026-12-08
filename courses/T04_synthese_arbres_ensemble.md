# GUIDE SYNTHÉTIQUE : ARBRES DE DÉCISION & MÉTHODES ENSEMBLISTES (T04)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 4 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Arbre de décision : construction


### 1. À quoi ça sert ?

Choisir à chaque nœud la coupe qui purifie le plus : **Gini** $1-\sum p^2$ ou **entropie** $-\sum p\,\log_2 p$, et retenir le maximum de gain d'**impureté**.

**Régler `max_depth`** : l'arbre glouton memorise dès qu'on le laisse faire.


### 2. Calcul manuel

**Nœud 6 survies / 4 décès** : **Gini** = 1 − 0.6² − 0.4² = 0.4800 ; **entropie** = −0.6·log₂0.6 − 0.4·log₂0.4 = 0.9710 ; un nœud pur (10/0) donne 0, un nœud 5/5 donne Gini 0.50.

Coupe A → [(5,0), (1,4)] : **impureté** après = 0.5·0 + 0.5·(1 − 0.2² − 0.8²) = 0.1600 → gain 0.3200 ; coupe B → [(4,2), (2,2)] : impureté après 0.4667 → gain 0.0133 — l'arbre glouton garde A : on paie la PURETÉ, pas l'équilibre des effectifs.

**Exercice P1** : parent 10/10 → **Gini** 0.5000, **entropie** 1.0000 (maximums) ; gain A = 0.3200, gain B = 0.0200 → l'algorithme garde A ; vérif sklearn : $\1 \le \2$

**Courbe de mémorisation (train / test)** : depth 2 → 0.7555 / 0.8263 ; depth 5 → 0.8412 / 0.7754 ; depth 10 → 0.9745 / 0.7331 ; depth None → 1.0000 / 0.7203 — le meilleur réglage n'est jamais le plus profond (ici `max_depth` = 2, test 0.8263).


### 3. Code Python

```python
def gini(p): return 1 - p**2 - (1 - p)**2          # 6/4 -> 0.48
def entropy(p):
    return -(p*np.log2(p) + (1-p)*np.log2(1-p))     # 6/4 -> 0.971
from sklearn.tree import DecisionTreeClassifier
tree = DecisionTreeClassifier(max_depth=2).fit(Xtr, ytr)
```


## P2 · Interprétation & visualisation


### 1. À quoi ça sert ?

**Lire un arbre comme une suite de règles if/then** : la racine est la variable dominante, chaque nœud une condition.

Repérer les branches mortes et vérifier sa lecture contre predict_proba — si la lecture diffère du modèle, c'est qu'une règle a été mal lue.


### 2. Calcul manuel

**Arbre de profondeur 2 (export_text)** : $\1 \le \2$$\1 \le/> \2$ ; pclass > 2.$\1 \le/> \2$ — accord test 0.7076.

**Lecture métier** : d'abord la classe sociale, ensuite le prix du billet — « être en 1ère/2ème classe ET payer cher = survivre », l'ordre social de 1912.

**Branche morte** : sous pclass > 2.5, la 2e coupe (age) ne change rien — le critère d'**impureté** est LOCAL, il ne demande jamais si la décision a une conséquence globale.

**Exercice P2** : arbre est_femme / pclass ; prédiction annoncée à la main puis confirmée par le modèle : classe 0, probabilités [0.628 0.372].


### 3. Code Python

```python
from sklearn.tree import export_text
print(export_text(tree, feature_names=list(Xtr.columns)))
print(tree.predict([x_new]), tree.predict_proba([x_new]))  # [0] [0.628 0.372]
```


## P3 · Bagging


### 1. À quoi ça sert ?

Moyenner beaucoup d'arbres entraînés sur des bootstrap : la variance de la moyenne chute, les biais ne bougent pas.

La corrélation entre estimateurs (rho) est l'ennemie : décoreler les arbres plutôt que d'en empiler.


### 2. Calcul manuel

**Formule Var(mean) = σ²/n · (1 + (n−1)·rho)** : accord individuel d'un arbre 0.7391 ± 0.0289, corrélation moyenne rho = 0.2730.

**Variance si les arbres étaient indépendants** : 0.00640 ; variance par la formule (avec rho) : 0.05706 ; variance OBSERVÉE : 0.05700 — l'expérience confirme la formule à 0.00006 près, la variance réelle est ~8.9 fois celle espérée.

**Un arbre seul** : 0.7203 ; 30 arbres en vote majoritaire : 0.8263 (gain +0.1059).

**Exercice P3** : 5 estimateurs, rho = 0.5 → variance 0.600 = (1 + 4×0.5)/5 ; rho = 0 → 0.200 = 1/5 — la corrélation coûte un facteur 3.0 : décoreler (variables différentes par arbre) plutôt qu'ajouter des arbres.


### 3. Code Python

```python
from sklearn.ensemble import BaggingClassifier
bag = BaggingClassifier(DecisionTreeClassifier(),
                        n_estimators=30, bootstrap=True, random_state=0)
bag.fit(Xtr, ytr)   # majority vote of 30 -> 0.8263 vs 0.7203 single
```


## P4 · Random Forest


### 1. À quoi ça sert ?

Tirer un sous-ensemble de variables à chaque nœud pour décorrélé les arbres ; score OOB = garde-fou gratuit (les arbres évaluent les lignes hors bootstrap).

n_estimators est l'**hyperparamètre** le moins risqué : au-delà d'une centaine on ne règle plus l'accord, on augmente le coût.


### 2. Calcul manuel

n_estimators = 10 → test 0.8475 ; 50 → 0.8390 ; 300 → 0.8475 — de 10 à 300 arbres presque rien ne bouge.

**Exercice P4** : OOB = 0.7755, test à 300 arbres 0.8475, à 100 arbres 0.8559 ; le bruit d'un 5-fold sur le train est ±0.0551 → l'écart 0.0085 est SOUS le bruit : réglages indiscernables — ne pas régler ce qu'on ne peut pas mesurer.

**Importances d'impureté** : somme = 1.000 par construction ; top 5 = {'est_femme': 0.1868, 'bruit2': 0.1384, 'bruit1': 0.1339, 'fare_log': 0.1282, 'fare': 0.1265} — les colonnes de bruit en tête (voir P6).


### 3. Code Python

```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=300, oob_score=True,
                            random_state=0).fit(Xtr, ytr)
print(rf.oob_score_)           # 0.7755 — free internal check
print(rf.feature_importances_.sum())   # 1.0
```


## P5 · Boosting : AdaBoost, Gradient Boosting, XGBoost


### 1. À quoi ça sert ?

**Entraîner les arbres en série** : chacun corrige les erreurs (**résidus**) des précédents ; `learning_rate` = shrinkage, la PART de correction autorisée par arbre.

Un `learning_rate` petit avec un budget d'arbres donné généralise mieux qu'un grand pas qui colle au bruit.


### 2. Calcul manuel

**Gradient Boosting (200 arbres)** : lr 1.0 → train 1.0000 / test 0.8178 ; lr 0.30 → train 1.0000 / test 0.7966 ; lr 0.05 → train 0.9088 / test 0.8178 — à lr = 1.0 on a acheté de la mémorisation au prix fort.

**Exercice P5** : lr 1.0 → test 0.8051, écart +0.1949 ; lr 0.05 → test 0.8178, écart +0.1256 — le pas petit laisse du biais et généralise mieux, sans early stopping.

**AdaBoost (100)** : train 0.8011 / test 0.7839 — il remonte les poids des exemples ratés, plus sensible aux **outliers** sur un jeu bruité.

XGBoost (200, lr 0.05) : train 0.9909 / test 0.7966 — même idée, implémentation régularisée (L1/L2 sur les feuilles) ; aucune magie, la différence est dans le réglage et le coût.


### 3. Code Python

```python
from sklearn.ensemble import GradientBoostingClassifier
gb = GradientBoostingClassifier(learning_rate=0.05,
                                n_estimators=200, random_state=0)
gb.fit(Xtr, ytr)   # train 0.9088 / test 0.8178 on the course game
```


## P6 · Importance des variables


### 1. À quoi ça sert ?

L'importance d'**impureté** récompense toute variable qui PERMET DE COUPER — même du bruit pur ; la permutation pose la seule question qui vaille : si je permute cette colonne, l'accord baisse-t-il ?

La permutation mesure « irremplaçable », pas « inutile » : avec des variables redondantes (fare et fare_log) l'importance peut rester nulle.


### 2. Calcul manuel

Les deux colonnes de BRUIT pur (aucune information) : rang par importance d'**impureté** [3, 2] — en tête ! ; rang par permutation [10, 9] — dernières, comme il se doit.

fare vs fare_log (le log de la même variable) : importances par permutation NÉGATIVES (fare −0.0070, fare_log −0.0102) — quand on gèle fare, il reste fare_log.

**Exercice P6** : est_femme **impureté** 0.1758 / permutation 0.2119 ; bruit3 impureté 0.1071 / permutation 0.011 ; rang impureté 6/14 contre rang permutation 9/14 — en revue de modèle on ne présente QUE la colonne permutation.


### 3. Code Python

```python
from sklearn.inspection import permutation_importance
pi = permutation_importance(rf, Xte, yte, n_repeats=30, random_state=0)
print(pi.importances_mean)   # noise columns ~ 0, est_femme top
```
