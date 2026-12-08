# CORRIGÉ — DEVOIR 1 · Machine Learning I (ADIF71)

*Valeurs numériques vérifiées numériquement (numpy).*

## PARTIE A (6 points)

**A1 (2 pts)**
- a) **E** : l'historique des 500 dossiers (heures de révision, présence, résultat) consultés lors de l'entraînement ; **P** : taux de bonnes décisions > 85 % sur de nouveaux dossiers ; **T** : prédire réussi/échoué à partir des deux variables.
- b) **Supervisé** : chaque dossier porte une étiquette (réussi/échoué) que le modèle apprend à reproduire.

**A2 (2 pts)**
- a) Degré **1** : erreur d'entraînement élevée (0,32) ET erreur de test élevée (0,35) — les deux sont proches : **biais** élevé, sous-apprentissage.
- b) Degré **15** : erreur d'entraînement quasi nulle (0,01) mais test 0,28 — écart de 0,27 : **variance** élevée, le modèle mémorise le train.
- c) Degré **3** (0,08/0,11, compromis biais-variance). La plus petite erreur d'entraînement (degré 15) mesure la **mémorisation**, pas la généralisation : c'est l'erreur de test qui décide.

**A3 (2 pts)**
- a) `1200×0,6 = **720**` train, `1200×0,2 = **240**` validation, `**240**` test.
- b) Stratifié : la classe « résilié » (120) se répartit `120×0,6 = **72**` / `120×0,2 = **24**` / `**24**`.
- c) Sans stratification, un tirage peut (surtout sur 20 %) sous-représenter ou manquer la classe rare (120/1200 seulement) : la validation/test ne ressemblerait plus à la population et les métriques de la classe rare seraient instables.

## PARTIE B (8 points)

**B1 (3 pts)**
- a) `Acc = (18+168)/200 = 186/200 = **0,93**` ; `P = 18/(18+12) = 18/30 = **0,60**` ; `R = 18/(18+2) = 18/20 = **0,90**` ; `F1 = 2·(0,6·0,9)/(0,6+0,9) = 1,08/1,5 = **0,72**`.
- b) Moins d'exemples déclarés positifs : les FP diminuent ⇒ **précision augmente** ; des fraudes réelles passent à la trappe, les FN augmentent ⇒ **rappel diminue**.
- c) Le **rappel** en priorité : une fraude manquée coûte cher (perte directe), un faux positif se rattrape par une vérification manuelle. On suit donc le rappel (ou le F1) plutôt que l'exactitude, ici gonflée par la classe majoritaire.

**B2 (3 pts)**
- a) Tableaux des seuils (FPR, TPR) — vérifié par balayage numpy :

| t | 0,9 | 0,8 | 0,7 | 0,55 | 0,5 | 0,4 | 0,3 | 0,2 | 0,1 |
|---|---|---|---|---|---|---|---|---|---|
| TP | 1 | 2 | 2 | 3 | 3 | 4 | 4 | 4 | 4 |
| FP | 0 | 0 | 1 | 1 | 2 | 2 | 3 | 4 | 4 |
| FPR | 0 | 0 | 0,25 | 0,25 | 0,5 | 0,5 | 0,75 | 1 | 1 |
| TPR | 0,25 | 0,5 | 0,5 | 0,75 | 0,75 | 1 | 1 | 1 | 1 |

  La ROC est l'enveloppe de ces 9 points (0,0)→(1,1).
- b) Paires gagnantes (positif > négatif) : P1 (0,9) bat 4 négatifs ; P2 (0,8) en bat 4 ; P3 (0,55) bat 0,5 ; 0,3 ; 0,2 → 3 ; P4 (0,4) bat 0,3 ; 0,2 → 2. Total `4+4+3+2 = 13` sur `4×4 = 16` : AUC = `13/16 = **0,8125**` (identique à `roc_auc_score`).
- c) AUC 0,5 = classifieur aléatoire (aucune capacité de classement) ; AUC 1,0 = séparabilité parfaite par les scores (tous les positifs au-dessus de tous les négatifs).

**B3 (2 pts)**
- a) Erreurs `y−ŷ = (1, −1, 1, −1)` ; `MSE = (1+1+1+1)/4 = **1**` ; `MAE = (1+1+1+1)/4 = **1**`.
- b) `ȳ = 24/4 = 6` ; `SSE = 4` ; `SST = (3−6)²+(5−6)²+(7−6)²+(9−6)² = 9+1+1+9 = 20` ; `R² = 1 − 4/20 = **0,8**` : le modèle explique **80 %** de la variance de y autour de la moyenne.

## PARTIE C (6 points)

**C1 (3 pts)**
- a) `μ = (10+20+30+40+50)/5 = **30**` ; écarts `(−20, −10, 0, 10, 20)`, `σ² = (400+100+0+100+400)/5 = 200`, `σ = √200 ≈ **14,14**`.
- b) `z = (−20, −10, 0, 10, 20)/14,14 ≈ **(−1,41 ; −0,71 ; 0 ; 0,71 ; 1,41)**` (vérifié numpy : `[-1.4142, -0.7071, 0.0, 0.7071, 1.4142]`) ; moyenne 0 et écart-type 1 par construction.
- c) `x′ = (x−10)/40 = **(0 ; 0,25 ; 0,5 ; 0,75 ; 1)**`. Le min-max **borne** les valeurs dans [0,1] (utile pour un perceptron, une distance), mais dépend des extrêmes ( sensibles aux outliers) ; le z-score ne borne pas et garde l'échelle en unités d'écart-type.

**C2 (3 pts)**
- a) μ et σ calculées sur les 1200 lignes **intègrent le futur test** : le test a « participé » à la transformation ⇒ fuite. Il faut découper **d'abord**, `fit_transform` sur le train, puis `transform` (mêmes μ, σ du train) sur validation et test.
- b) Même cause : la moyenne d'imputation vient des 1200 lignes. Il faut la moyenne du **train uniquement**, appliquée ensuite aux manquants de val/test (ou un `SimpleImputer` intégré au pipeline).
- c) Sélectionner 30 modèles **sur le test** transforme le test en validation : le meilleur score est un max biaisé vers le haut (sur-apprentissage du protocole). Protocole correct : hyperparamètres réglés sur la **validation** (ou CV), choix final, puis **un seul** score de référence sur le test gelé.
