# DEVOIR 3 — Machine Learning I (ADIF71)

**Durée : 2 h — Calculatrice non autorisée — Sans document**
**Barème : 20 points**

*Tables utiles (fournies) : SVM canonique `y·f(x) ≥ 1` avec `f(x) = w·x + b`, marge `= 2/‖w‖` ; ‖(3, 4)‖ = 5 ; `1/√2 ≈ 0,707` ; inverse 2×2 : `inv([[a,b],[c,d]]) = (1/(ad−bc))·[[d,−b],[−c,a]]` ; équation caractéristique 2×2 : `λ² − tr(S)·λ + det(S) = 0` ; perte ε-insensible : `L = 0` si `|y − f(x)| ≤ ε` sinon `L = |y − f(x)| − ε`.*

---

## PARTIE A — SVM et équation normale (8 points)

**A1 (4 pts)** Un SVM sépare deux classes par `f(x₁, x₂) = 3x₁ + 4x₂ − 5` (donc `w = (3, 4)`, `b = −5`). Trois points d'entraînement : `P = (2, 0)` d'étiquette `y = +1`, `Q = (0, 1)` d'étiquette `y = −1`, `R = (1, 2)` d'étiquette `y = +1`.
a) Calculez `f` en P, Q, R puis les produits `y·f(x)`. Rappelez la condition canonique d'un SVM.
b) Parmi P, Q, R, lesquels sont des **vecteurs de support** ? Que dire du troisième ?
c) Calculez `‖w‖` puis la **marge** canonique `2/‖w‖`. Donnez les équations des deux hyperplans limites.
d) Classez le point `(1, 1)` et donnez sa distance à l'hyperplan `f = 0` (`d = |f|/‖w‖`).
e) Un camarade propose `w′ = 2w = (6, 8)`, `b′ = −10` : le séparateur (la droite `f′ = 0`) est-il changé ? Les produits `y·f′` sur les vecteurs de support valent-ils encore 1 — la normalisation canonique est-elle respectée ?

**A2 (4 pts)** On ajuste une droite `ŷ = θ₀ + θ₁x` par moindres carrés sur les trois points `(x, y) = (0, 1), (1, 2), (2, 5)`, avec la matrice design `X` (3 lignes, 2 colonnes : colonne de 1 puis colonne x) :
a) Écrivez `X` et `y`, calculez `XᵀX` puis son déterminant (vérifiez qu'il est non nul) et `Xᵀy`.
b) En déduire `θ = (XᵀX)⁻¹Xᵀy` à l'aide de la formule d'inverse 2×2 (détaillez).
c) Calculez les trois prédictions `ŷᵢ`, les résidus `yᵢ − ŷᵢ`, puis la somme des carrés des résidus (SSE, donnez la fraction exacte).
d) Interprétez `θ₁` (effet de x sur y, toutes choses égales par ailleurs).

---

## PARTIE B — SVR et PCA (6 points)

**B1 (3 pts)** Une SVR linéaire a été ajustée : `f(x) = 2x + 1` avec un tube `ε = 1`. Cinq observations : `(x, y_obs) = (0, 0,2) ; (1, 3,5) ; (2, 6,2) ; (3, 4) ; (4, 9,05)`.
a) Pour chaque point, calculez `f(x)`, le résidu `y_obs − f(x)`, dites s'il est **dans le tube** (|résidu| ≤ ε) et, sinon, le relâchement `ξ = |résidu| − ε`.
b) Quels points **violent le tube** ? Quelle est la pénalité totale `C·Σξ` avec `C = 1` ?
c) Que se passerait-il si l'on divisait ε par 2 — le nombre de points violant le tube augmente-t-il ? Quel est le rôle de `C` ?

**B2 (3 pts)** La matrice de covariance d'un jeu à 2 variables est `S = [[4, 2], [2, 4]]`.
a) Écrivez l'équation caractéristique `λ² − tr(S)λ + det(S) = 0` et résolvez : donnez les deux valeurs propres (grande d'abord).
b) Trouvez un vecteur propre unitaire de chaque valeur propre (par symétrie, testez `(1, 1)` et `(1, −1)`). Vérifiez qu'ils sont orthogonaux.
c) Quelle **part de la variance** la première composante principale capture-t-elle ? En gardant uniquement PC1, quelle fraction de variance est perdue ?
d) Projetez le point `x = (3, 1)` sur les deux composantes (donnez les deux coordonnées exactes puis décimales).

---

## PARTIE C — Ensembles et sélection de variables (6 points)

**C1 (3 pts)** Sur 5 exemples de test d'étiquettes `y = (1, 1, 0, 1, 0)`, trois modèles ont donné :
`M1 = (1, 1, 1, 1, 0)` ; `M2 = (1, 1, 0, 1, 1)` ; `M3 = (0, 1, 0, 1, 0)`.
a) Calculez l'exactitude de chaque modèle.
b) Construisez le **vote majoritaire dur** (la classe retenue est majoritaire parmi les 3) exemple par exemple, puis calculez l'exactitude de l'ensemble.
c) Comment l'ensemble peut-il battre ses trois membres ? Citez la condition clé sur les erreurs des modèles.

**C2 (3 pts)** Une **RFE** (backward elimination) sélectionne 2 variables parmi 5, avec les importances initiales : `f1 = 0,42`, `f2 = 0,28`, `f3 = 0,15`, `f4 = 0,10`, `f5 = 0,05`. À chaque tour, on entraîne le modèle sur les variables restantes, on élimine la moins importante, et on recommence ; un modèle final est réentraîné sur les 2 retenues.
a) Donnez l'ordre d'élimination des variables jusqu'à n'en garder que deux.
b) Combien d'entraînements (fits) au total, **sans** validation croisée ? Détaillez par tour.
c) Si chaque `fit` est en fait une `GridSearchCV` en 5-fold (5 fits par entraînement), combien de fits élémentaires au total ?
d) Pourquoi faut-il **réentraîner et recalculer les importances** après chaque suppression plutôt que de supprimer les 3 plus faibles d'un coup ?

---
*Fin du devoir — vérifiez vos réponses avant de rendre.*
