# CORRIGÉ — DEVOIR 3 · Machine Learning I (ADIF71)

*Valeurs numériques vérifiées numériquement (numpy).*

## PARTIE A (8 points)

**A1 (4 pts)**
- a) `f(P) = 3·2 + 4·0 − 5 = **1**` ⇒ `y·f(P) = **+1**` ; `f(Q) = 0 + 4 − 5 = **−1**` ⇒ `y·f(Q) = (−1)(−1) = **+1**` ; `f(R) = 3 + 8 − 5 = **6**` ⇒ `y·f(R) = **+6**`. Condition canonique : `y·f(x) ≥ 1` pour tout exemple entraîné, avec égalité = 1 pour les vecteurs de support.
- b) **P et Q** sont les vecteurs de support (`y·f = 1`, ils sont sur les hyperplans limites). R (`y·f = 6`) est correctement classé **loin de la marge** : il n'influence pas `w`.
- c) `‖w‖ = √(9+16) = **5**` ; marge `= 2/‖w‖ = **0,4**`. Hyperplans limites : `3x₁ + 4x₂ − 5 = +1` (côté +) et `3x₁ + 4x₂ − 5 = −1` (côté −).
- d) `f(1,1) = 3 + 4 − 5 = 2 > 0` ⇒ classe **+1** ; distance à `f = 0` : `|f|/‖w‖ = 2/5 = **0,4**` — le point est exactement sur l'hyperplan limite positif.
- e) `f′ = 2f` : la droite `f′ = 0` est **identique** (même séparateur). Mais sur les SV, `y·f′ = 2 ≠ 1` : la normalisation canonique (min `y·f` = 1) est **cassée** — d'où la formule marge `2/‖w‖` uniquement valide sur `(w, b)` canonique (sinon elle donnerait à tort `2/‖2w‖ = 0,2`). Le SVM impose cette normalisation par la contrainte `y·f ≥ 1`.

**A2 (4 pts)**
- a) `X = [[1,0],[1,1],[1,2]]`, `y = (1, 2, 5)`.
  `XᵀX = [[3, 0+1+4], ...] = [[3, 3], [3, 5]]` (3 exemples ; Σx = 3 ; Σx² = 5) ; `det = 3·5 − 3·3 = **6 ≠ 0**` (inversible ✓) ; `Xᵀy = (1+2+5, 0+2+10) = **(8, 12)**`.
- b) `inv(XᵀX) = (1/6)·[[5, −3], [−3, 3]] = [[0,8333, −0,5], [−0,5, 0,5]]` ;
  `θ = inv·(8, 12) = (5·8 − 3·12, −3·8 + 3·12)/6 = (40−36, −24+36)/6 = (4, 12)/6 = **θ₀ = 2/3 ≈ 0,667 ; θ₁ = 2**`.
  (contrôle `LinearRegression` : intercepte 0,667, coefficient 2 ✓)
- c) `ŷ = (2/3, 2/3+2 = 8/3, 2/3+4 = 14/3) ≈ (0,667 ; 2,667 ; 4,667)` ;
  résidus `y − ŷ = (1/3, −2/3, 1/3)` ; `SSE = 1/9 + 4/9 + 1/9 = 6/9 = **2/3 ≈ 0,667**`.
- d) `θ₁ = 2` : quand x augmente d'une unité, ŷ augmente de **2 unités**, toutes choses égales par ailleurs (ici seul régresseur). Le point (1, 2) est le seul sous la droite (résidu −2/3).

## PARTIE B (6 points)

**B1 (3 pts)**
- a) Tableau vérifié :

| x | f(x)=2x+1 | y_obs | résidu | dans le tube ? | ξ |
|---|---|---|---|---|---|
| 0 | 1 | 0,2 | −0,8 | oui (\|r\|≤1) | 0 |
| 1 | 3 | 3,5 | +0,5 | oui | 0 |
| 2 | 5 | 6,2 | +1,2 | **non** | **0,2** |
| 3 | 7 | 4 | −3 | **non** | **2** |
| 4 | 9 | 9,05 | +0,05 | oui | 0 |

- b) Les points **x = 2 et x = 3** violent le tube ; `Σξ = 0,2 + 2 = **2,2**`, pénalité `C·Σξ = **2,2**` pour `C = 1`.
- c) Avec `ε = 0,5` : les résidus (0,8 ; 0,5 ; 1,2 ; 3 ; 0,05) donnent **3** violateurs (x = 0, 2, 3 — le point x = 1, résidu 0,5, est exactement sur le bord). Un tube plus étroit ⇒ plus de violations ⇒ le modèle accepte plus d'erreurs pénalisées. `C` **pondère** cette pénalité contre la platitude de `f` : C grand = on serre le tube au risque de sur-apprendre.

**B2 (3 pts)**
- a) `tr(S) = 8`, `det(S) = 4·4 − 2·2 = 12` ; `λ² − 8λ + 12 = 0` ⇔ `(λ−6)(λ−2) = 0` ⇒ `λ₁ = **6**`, `λ₂ = **2**`.
- b) `S·(1,1) = (6, 6) = 6·(1,1)` ⇒ `v₁ = (1,1)/√2 ≈ (0,707 ; 0,707)` ; `S·(1,−1) = (2, −2) = 2·(1,−1)` ⇒ `v₂ = (1,−1)/√2 ≈ (0,707 ; −0,707)`. `v₁·v₂ = (1−1)/2 = 0` ✓ orthogonaux (toute matrice symétrique).
- c) Variance totale = trace = 8. PC1 : `6/8 = **0,75**` soit **75 %** ; garder PC1 seul perd `2/8 = **25 %**` de la variance.
- d) Coordonnées : `y₁ = x·v₁ = (3+1)/√2 = 2√2 ≈ **2,83**` ; `y₂ = x·v₂ = (3−1)/√2 = √2 ≈ **1,41**` (signe dépend du choix d'orientation de v₂).

## PARTIE C (6 points)

**C1 (3 pts)**
- a) `M1` : 4/5 = **0,8** (erreur en ex. 3) ; `M2` : 4/5 = **0,8** (erreur en ex. 5) ; `M3` : 4/5 = **0,8** (erreur en ex. 1).
- b) Votes exemple par exemple : `(1,1,1)→1` ✓ ; `(1,1,1)→1` ✓ ; `(1,0,0)→0` ✓ ; `(1,1,1)→1` ✓ ; `(0,1,0)→0` ✓. Prédictions d'ensemble `(1, 1, 0, 1, 0) = y` ⇒ exactitude `5/5 = **1,0**`.
- c) Chaque modèle se trompe sur un exemple **différent** : les erreurs sont **décorrélées**, donc le vote les annule. Condition clé : des membres exacts individuellement mais **divers** (erreurs indépendantes) ; des modèles copiant les mêmes erreurs n'apportent rien.

**C2 (3 pts)**
- a) Éliminations : `f5 (0,05)` puis `f4 (0,10)` puis `f3 (0,15)` → restent `f1, f2`.
- b) Fits : tour 1 avec 5 variables (1), tour 2 avec 4 (2), tour 3 avec 3 (3), puis **réentraînement final** sur les 2 retenues (4). Total `**4 fits**`.
- c) Chaque étape devenant une CV 5 plis : `4 × 5 = **20 fits**` élémentaires — c'est le coût caché de RFE + recherche d'hyperparamètres.
- d) Les importances **dépendent du modèle complet** : après suppression de f5, l'importance de f3 (corrélé à f5) peut s'effondrer ou grimper ; supprimer d'un coup sur des importances périmées risque de jeter une variable utile. La RFE recalcule à chaque tour, au prix des réentraînements de (b).
