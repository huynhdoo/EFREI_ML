# GUIDE SYNTHÉTIQUE : RÉGRESSION LINÉAIRE & SVR (T06)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 6 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentations en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Régression linéaire simple : les moindres carrés à la main


### 1. À quoi ça sert ?

Retrouver la droite $\hat{y}$ = α + βx sans bibliothèque : β = Sxy / Sxx, α = ȳ − β·x̄.

Vérifier que sklearn LinearRegression fait exactement ce calcul — la boîte noire n'a rien d'opaque.


### 2. Calcul manuel

**Sur les points du notebook** : x̄ = 1,5 ; ȳ = 4,0000 ; Sxy = 10,0000 ; Sxx = 5,0 → β = 2,000000.

α = 4,0000 − 2,0000 × 1,5 = 1,000000 ; prédiction en x = 4 : 9,0000.

**Exercice P1** : sklearn donne coef = 2,000000 et intercept = 1,000000, prédiction 9,0000 — le crayon et la bibliothèque concordent au epsilon près.


### 3. Code Python

```python
beta = Sxy / Sxx                       # closed-form slope
alpha = y_bar - beta * x_bar          # intercept through the mean
from sklearn.linear_model import LinearRegression
lin = LinearRegression().fit(X, y)    # coef_ and intercept_ must match
```


## P2 · Régression linéaire multiple : l'équation normale


### 1. À quoi ça sert ?

**Passer de 1 à p variables** : θ = (XᵀX)⁻¹Xᵀy, colonne constante en tête de la matrice X.

Comparer sa solution « au crayon » à celle de sklearn et surveiller le conditionnement de XᵀX.


### 2. Calcul manuel

**Exercice P2** : θ = [−0,016827, 0,446739, −0,023953, 0,017128] (constante en tête).

sklearn intercept_, coef_ : −0,016827 et [0,446739, −0,023953, 0,017128] — écart : 1,36e-13.

**Conditionnement** : 124 sur 4 colonnes (contre 8 avant) — 3 variables suffisent à retrouver les coefficients au epsilon près.


### 3. Code Python

```python
X1 = np.column_stack([np.ones(len(X)), X])   # leading constant column
theta = np.linalg.solve(X1.T @ X1, X1.T @ y)  # normal equation
print(np.linalg.cond(X1))                  # watch the condition number
```


## P3 · Interprétation des coefficients & colinéarité


### 1. À quoi ça sert ?

Lire un coefficient comme « effet toutes choses égales par ailleurs » — seulement si les variables ne se dupliquent pas entre elles.

Diagnostiquer la colinéarité avec le VIF avant de raconter une histoire avec les coefficients.


### 2. Calcul manuel

**Exercice P3 sur housing** : VIF Latitude 9,38 ; Longitude 9,05 ; AveRooms 8,74 ; AveBedrms 7,40 — quatre variables colinéaires.

**MedInc** : +0,832 écart-type de valeur médiane par écart-type de revenu médian — la variable réellement défendable.

Coefficients instables (AveOccup −0,0298, Population −0,0087) : des signes qui n'ont rien de structurel.


### 3. Code Python

```python
from statsmodels.stats.outliers_influence import variance_inflation_factor
# compute VIF per column on standardized data before interpreting signs
print(pd.Series(lin.coef_, index=feature_names).sort_values())
```


## P4 · Régularisation : Ridge, Lasso, ElasticNet


### 1. À quoi ça sert ?

Pénaliser la norme des coefficients pour stabiliser l'estimation (**Ridge**) ou éliminer des variables (**Lasso**).

**Régler `alpha` en validation** : trop faible, rien ne se passe ; trop fort, on jette du signal avec le bruit.


### 2. Calcul manuel

Exercice P4 (11 colonnes dont 3 colonnes de bruit) : `alpha`=0,001 → 11/11 coefficients non nuls, $R^2$ test 0,5911.

`alpha`=0,01 → 7/11 non nuls, les 3 bruits annulés, $R^2$ test 0,5857 ; `alpha`=0,05 → 4/11 non nuls, $R^2$ test 0,5234.

`alpha` = 0,01 est le point d'équilibre : il annule exactement les colonnes de bruit sans casser le signal.


### 3. Code Python

```python
from sklearn.linear_model import Lasso
for a in [0.001, 0.01, 0.05]:            # sweep the penalty
    m = Lasso(alpha=a).fit(X_tr, y_tr)  # zeroed coefs = dropped features
    print(a, np.sum(m.coef_ != 0), m.score(X_te, y_te))
```


## P5 · Support Vector Regression : le tube ε


### 1. À quoi ça sert ?

La **SVR** n'apprend que ce qui sort du tube de largeur ε autour de la prédiction : les erreurs plus petites que ε sont gratuites.

**Régler ε et C** : le tube décide quels points deviennent **vecteurs de support** (SV), donc la mémoire et le coût du modèle.


### 2. Calcul manuel

**Exercice P5** : ε=0,0 → $R^2$ test 0,7562 avec 100,0 % de SV ; ε=0,1 → $R^2$ 0,7580, SV 79,9 %.

ε=0,3 → $R^2$ 0,7558, SV 46,6 % ; ε=0,6 → $R^2$ 0,7460, SV 22,7 % — le pourcentage de SV décroît régulièrement, le $R^2$ presque pas.

**Figure** : outputs/06_exercice_tube.png — le tube dessine le compromis **précision** / parcimonie.


### 3. Code Python

```python
from sklearn.svm import SVR
for eps in [0.0, 0.1, 0.3, 0.6]:         # widen the epsilon tube
    m = SVR(kernel='rbf', epsilon=eps).fit(X_tr_s, y_tr)
    print(eps, m.score(X_te_s, y_te), len(m.support_))  # fewer SVs = leaner model
```


## P6 · Cas d'usage : prédire une valeur réelle, de bout en bout


### 1. À quoi ça sert ?

**Choisir le modèle selon la régularité du lien** : si la pente change selon la région, un linéaire ne peut pas suivre.

Comparer les modèles sur les mêmes métriques ($R^2$, **MAE**, **RMSE**) et sur des données standardisées pour le ****noyau** RBF**.


### 2. Calcul manuel

Exercice P6 (housing, échantillon) : le linéaire s'arrête à $R^2$ = 0,5912 — impossible de produire une pente qui change selon la région.

**SVR RBF** : $R^2$ = 0,7692 ; **MAE** = 0,3609 ; **RMSE** = 0,5523 — sa pente est différente à San Francisco et à Bakersfield.

**Leçon P7** : un $R^2$ de 0,90 n'est pas « deux fois mieux » qu'un $R^2$ de 0,45 — c'est une part de variance captée, pas une qualité linéaire.


### 3. Code Python

```python
# compare linear vs kernel models on the same standardized split
svr = SVR(kernel='rbf', C=10, epsilon=0.1).fit(X_tr_s, y_tr)
print('R2', svr.score(X_te_s, y_te), 'MAE', mean_absolute_error(y_te, pred))
```
