# CORRIGÉ — DEVOIR 2 · Machine Learning I (ADIF71)

*Valeurs numériques vérifiées numériquement (numpy).*

## PARTIE A (6 points)

**A1 (3 pts)**
- a) Pli de test : `300/5 = **60**` (A), `150/5 = **30**` (B), `50/5 = **10**` (C) — soit 100 exemples par pli.
- b) Pli d'entraînement (4/5 de chaque classe) : `**240**` (A), `**120**` (B), `**40**` (C).
- c) Non stratifiée, un pli peut tirer **0 exemple de la classe C** (50 seulement) : la métrique de ce pli est alors aveugle à la classe minoritaire et la moyenne ± écart-type des scores devient instable. La stratification garantit 10 exemples de C par pli.

**A2 (3 pts)**
- a) `4 × 2 × 3 = **24**` combinaisons.
- b) `24 × 5 plis = **120 fits**`.
- c) `120 + 1 refit = **121 fits**`. Recherche seule : `120 × 2 s = 240 s = **4 min**` (+ 2 s pour le refit). C'est pourquoi une grille qui grossit en produit des heures : d'où `RandomizedSearchCV` ou une grille resserrée.

## PARTIE B (8 points)

**B1 (4 pts)**
- a) `H(parent) = −0,6·log₂0,6 − 0,4·log₂0,4 ≈ −0,6·(−0,737) − 0,4·(−1,322) = 0,442 + 0,529 ≈ **0,971**`.
- b) `H(E1) = −(5/7)log₂(5/7) − (2/7)log₂(2/7) ≈ (5/7)(0,485) + (2/7)(1,807) = 0,346 + 0,516 ≈ **0,863**` ;
  `H(E2) = −(1/3)log₂(1/3) − (2/3)log₂(2/3) ≈ (1/3)(1,585) + (2/3)(0,585) = 0,528 + 0,390 ≈ **0,918**` ;
  pondérée `= 0,7·0,863 + 0,3·0,918 = 0,604 + 0,275 ≈ **0,880**` ;
  gain `= 0,971 − 0,880 = **0,091**` > 0 ⇒ la coupe **réduit** l'impureté, elle est intéressante (mais faiblement : E2 reste très mélangé, 2P/4N).
- c) `Gini(parent) = 1 − 0,6² − 0,4² = 1 − 0,36 − 0,16 = **0,48**` ;
  `Gini(E1) = 1 − (5/7)² − (2/7)² = 1 − 25/49 − 4/49 = 20/49 ≈ **0,408**` ;
  `Gini(E2) = 1 − (1/3)² − (2/3)² = 1 − 1/9 − 4/9 = 4/9 ≈ **0,444**` ;
  pondéré `= 0,7·0,408 + 0,3·0,444 = 0,286 + 0,133 ≈ **0,419**` ;
  gain `= 0,48 − 0,419 = **0,061**`.
- d) Le Gini n'utilise **pas de logarithme** : calculs par nœud moins coûteux sur de grands jeux ; leurs frontières de décision sont quasi identiques, le choix change rarement l'arbre final.

**B2 (4 pts)**
- a) `P(spam) = 6/10 = **0,6**` ; `P(ham) = **0,4**`.
- b) Comptages (docs contenant le mot) : spam — gratuit 4, bonjour 2, urgent 3 (3 sans) ; ham — gratuit 1, bonjour 0, urgent 1 (3 sans). Avec `N_spam = 6`, `N_ham = 4` :
  `P(gratuit|spam) = (4+1)/(6+2) = 5/8 = **0,625**` ; `P(bonjour|spam) = (2+1)/8 = 3/8 = **0,375**` ; `P(pas urgent|spam) = (3+1)/8 = 4/8 = **0,5**` ;
  `P(gratuit|ham) = (1+1)/(4+2) = 2/6 ≈ **0,333**` ; `P(bonjour|ham) = (0+1)/6 = 1/6 ≈ **0,167**` ; `P(pas urgent|ham) = (3+1)/6 = 4/6 ≈ **0,667**`.
- c) `score(spam) = 0,6 · 0,625 · 0,375 · 0,5 = 0,6 · 60/512 = **0,0703**` ;
  `score(ham) = 0,4 · (1/3) · (1/6) · (2/3) = 0,4 · 8/216 = **0,0148**` ;
  somme `0,0851` ⇒ `P(spam|Q) = 0,0703/0,0851 ≈ **0,826**`, `P(ham|Q) ≈ **0,174**` ⇒ **Q est classé spam** (identique à `BernoulliNB(alpha=1)`, qui donne 0,82597).
- d) Sans lissage `P(bonjour|ham) = 0/4 = **0**` ⇒ `score(ham) = 0` et posterior spam = **1,0** : un seul mot jamais vu chez les ham **annule** toute la classe (produit de probabilités) avec une certitude absolue infondée. Le lissage de Laplace évite les zéros et borne la confiance.

## PARTIE C (6 points)

**C1 (3 pts)**
- a) Carrés des distances à `q=(2,3)` : `A:1 → d=1` ; `B:2 → √2≈1,41` ; `C:4 → 2` ; `D:5 → √5≈2,24` ; `E:8 → √8≈2,83` ; `F:9 → 3` ; `G:10 → √10≈3,16` ; `H:13 → √13≈3,61`. Ordre : **A, B, C, D, E, F, G, H** (toutes distinctes).
- b) `k=1` : {A} = 1(+)/0(−) ⇒ **+**. `k=3` : {A,B,C} = 1(+)/2(−) ⇒ **−**. `k=5` : {A..E} = 3(+)/2(−) ⇒ **+**. `k=7` : {A..G} = 3(+)/4(−) ⇒ **−**.
- c) La prédiction **bascule** (+, −, +, −) selon k : les votes locaux sont partagés. Avec `k=1` on suit le plus proche voisin ⇒ frontière bruitée, forte **variance** (sur-apprentissage local) ; un k moyen lisse le vote (vérifié identique à `KNeighborsClassifier`).

**C2 (2 pts)**
- a) Manhattan brutes : `d(q,P1) = |26−25| + |45−80| = 1 + 35 = 36` ; `d(q,P2) = 29 + 5 = **34**` ; `d(q,P3) = 29 + 15 = 44`. Plus proche = P2 ⇒ prédiction **−**.
- b) z-scores : `P1 (−1,41 ; 1,22)`, `P2 (0,71 ; −1,22)`, `P3 (0,71 ; 0,00)`, `q (−1,34 ; −0,92)`. Distances : `d' = 0,07+2,14 = **2,21** (P1)` ; `2,05+0,30 = **2,36** (P2)` ; `2,05+0,92 = **2,97** (P3)`. Plus proche = P1 ⇒ prédiction **+** : **la prédiction change**.
- c) En brut, le **salaire** (écarts de dizaines) écrase l'**âge** (écarts de quelques unités) : la distance est dominée par l'unité de mesure. Règle : **toujours standardiser avant KNN** (scaler appris sur le train uniquement).

**C3 (1 pt)**
- a) `1 − (1 − 1/n)ⁿ → 1 − 1/e ≈ **0,632**` (≈ 63 % des exemples présents, avec multiplicité) ; les ≈ 37 % absents sont les **hors-sacs (OOB)** et servent de **validation gratuite** : accord OOB ≈ score de généralisation sans jeu de validation séparé.
- b) Le bagging réduit la **variance** (moyenne de B modèles décorrellés) ; tirer des sous-ensembles de variables à chaque nœud **décorrèle davantage** les arbres (sinon tous les arbres utiliseraient la meilleure variable racine et convergeraient vers le même arbre).
