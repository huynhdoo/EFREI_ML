# Plan détaillé des notebooks T01–T08 — ADIF71

> **Machine Learning I** (EFREI, semestre 7, 45 h : 30 h face à face + 15 h personnel).
> Base : [`docs/Syllabus_ADIF71-2.pdf`](docs/Syllabus_ADIF71-2.pdf).
>
> Même organisation que le repo jumeau **ADIF72 · MATHS** : chaque notebook de topic
> **T01–T08** est organisé en **6 points-sujets** (`## 1 ·` … `## 6 ·`), chacun contenant
> son **exercice corrigé Pn** (bloc de code, valeurs vérifiées et `assert`-ées).
> Le **point 7** (`## 7 ·`) n'est pas un nouveau sujet : il est réservé à la **synthèse
> globale** — tableau récapitulatif des 6 points + exemple intégrateur.
> Chaque notebook a un **script miroir** dans `code/` et une **synthèse DOCX** dans `courses/`.

**Convention de lecture**

| Symbole | Signification |
|---|---|
| `Pn` | Point n du notebook (1–6) : théorie + exemples exécutés (sorties visibles) |
| `P7` | Synthèse globale : récap des 6 points + exemple intégrateur (jamais un nouveau sujet) |
| `→ exo Pn` | Exercice corrigé du point n (à refaire sans regarder) |
| `*(Mitchell ch. X)*` | Aligné sur le chapitre X de T. Mitchell, *Machine Learning*, McGraw-Hill 1997 |
| `*(d2l ch. X.Y)*` | Aligné sur le chapitre X.Y de Zhang, Lipton, Li & Smola, *Dive into Deep Learning* |
| `*(ADIF72 T0X)*` | Rappel du cours jumeau ADIF72 (maths) — même promotion, semestre 7 |
| `*(sklearn · X)*` | Section correspondante du guide utilisateur scikit-learn |
| `###` | Sous-point (développement du point parent) |

**Correspondance syllabus → notebook** (le plan du cours en 8 topics du syllabus = les 8 séances CTP)

| Topic du syllabus | Séance CTP | Notebook |
|---|---|---|
| 1. Introduction au ML | S1 | `01_introduction_ml.ipynb` |
| 2. Préparation des données | S1 | `02_preparation_donnees.ipynb` |
| 3. Évaluation des performances | S2 | `03_evaluation_performances.ipynb` |
| 4. Arbres de décision & méthodes ensemblistes | S3 | `04_arbres_ensemble.ipynb` |
| 5. Méthodes probabilistes & à base de distance | S4–S5 | `05_probabilistes_distance.ipynb` |
| 6. Régression linéaire & SVR | S6 | `06_regression_svr.ipynb` |
| 7. Ensembliste avancé & sélection de variables | S7 | `07_ensemble_avance_selection.ipynb` |
| 8. Travaux pratiques & projet final | S8 | `08_projet_final.ipynb` |
| — (préparation DE / TP) | S8 | `09_examen_preparation.ipynb` |
| — (figures pédagogiques) | — | `10_graphiques.ipynb` |

---

## T01 — Introduction au Machine Learning

**Fichier** : `notebooks/01_introduction_ml.ipynb` · **Script miroir** : `code/01_introduction_ml.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Qu'est-ce que l'apprentissage automatique ? `*(Mitchell ch. 1)*` | Le jeu T = (E, P, mesure) de Mitchell ; apprentissage vs programmation | Exercice P1 : formaliser E/P/T d'un filtre anti-spam |
| 2 | Types d'apprentissage `*(d2l ch. 1.3)*` | Supervisé / non supervisé / renforcement (vue d'ensemble) ; les 2 familles de tâches | Exercice P2 : classer 5 situations en supervisé / non supervisé / RL |
| 3 | Supervision & généralisation | Étiquette, modèle, entraîner vs généraliser ; erreur d'entraînement vs erreur de test `*(d2l ch. 3.6)*` | Exercice P3 : lire une table erreur train/test et diagnostiquer |
| 4 | Sur-apprentissage & compromis biais-variance | Under/overfitting, décomposition biais-variance-bruit `*(ADIF72 T07)*` | Exercice P4 : degree polynomial 1/4/15 → qui sur-apprend ? |
| 5 | Séparation train / validation / test | Rôle de chaque ensemble, `train_test_split`, échantillonnage stratifié, fuites de données | Exercice P5 : `train_test_split` stratifié sur digits + compter |
| 6 | Premier modèle end-to-end | k-NN en 10 lignes, `fit`/`predict`, accord, limites du "premier modèle" | Exercice P6 : k-NN accuracy sur digits (3 chiffres) + baseline |
| 7 | **Synthèse globale** (récap des 6 points) + exemple intégrateur : un même dataset, trois modèles, le piège de l'accord trompeur | — | Exercice P7 : accord d'un classifieur "majoritaire" sur données déséquilibrées |

## T02 — Préparation des données

**Fichier** : `notebooks/02_preparation_donnees.ipynb` · **Script miroir** : `code/02_preparation_donnees.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Normalisation & standardisation | MinMax, Standard (z-score), Robust ; quand scaler (et quand ne pas le faire) `*(sklearn · preprocessing)*` | Exercice P1 : standardiser une colonne salaire + vérifier moy 0 / écart 1 |
| 2 | Encodage des variables catégorielles | OneHot (nominal) vs Ordinal (ordinal), `handle_unknown`, cardinalité élevée | Exercice P2 : OneHot sur `embarked`, Ordinal sur `class` (titanic) |
| 3 | Gestion des valeurs manquantes | MCAR/MAR/MNAR, `SimpleImputer` (mean/median/most_frequent), `KNNImputer`, indicateur de manquance | Exercice P3 : imputer `age` par médiane + colonne indicateur |
| 4 | Valeurs aberrantes & doublons | Règle 1,5·IQR, z-score, `drop_duplicates`, `clip` | Exercice P4 : détecter les outliers `fare` par IQR |
| 5 | Introduction aux pipelines de traitement | `Pipeline`, `ColumnTransformer`, `fit` vs `fit_transform`, **fuite de données du scaler** | Exercice P5 : mauvais pipeline (fit sur tout) vs bon pipeline (fit sur train) |
| 6 | Ingénierie de features | Interactions, `PolynomialFeatures`, bornage, variable temporelle, suppression de colonnes identité | Exercice P6 : créer `taille_famille = sibsp + parch + 1` et gagner en F1 |
| 7 | **Synthèse globale** (récap des 6 points) + exemple intégrateur : pipeline complet sur titanic (num + cat + manquants) avant/après | — | Exercice P7 : pourquoi le scaler doit être appris sur le train uniquement |

## T03 — Évaluation des performances

**Fichier** : `notebooks/03_evaluation_performances.ipynb` · **Script miroir** : `code/03_evaluation_performances.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Métriques de classification | Matrice de confusion, précision, rappel, F1, `classification_report` `*(Mitchell ch. 5)*` | Exercice P1 : TP/FP/FN/TN + P, R, F1 à la main sur une matrice |
| 2 | Courbes ROC / AUC | TPR/FPR, seuil, AUC, cas déséquilibré + courbe Precision-Recall | Exercice P2 : construire une ROC à la main sur 8 scores |
| 3 | Métriques de régression | MSE, RMSE, MAE, R², lecture des résidus `*(ADIF72 T05)*` | Exercice P3 : MSE/MAE/R² sur 5 points, à la main |
| 4 | Validation croisée k-fold | K-fold, **stratifiée**, shuffle, interpréter moyenne ± écart-type | Exercice P4 : 5-fold stratifiée sur digits, compter les plis |
| 5 | Recherche d'hyperparamètres | `GridSearchCV`, `RandomizedSearchCV`, coût combinatoire, `best_params_` `*(d2l ch. 19)*` | Exercice P5 : combien d'entraînements pour une grille 3×4×5 en 5-fold ? |
| 6 | Le piège du test set réutilisé | Sélection de modèle sur le test = fuite ; validation imbriquée (nested CV) `*(d2l ch. 4.6)*` | Exercice P6 : montrer le score gonflé après 200 recherches sur le test |
| 7 | **Synthèse globale** (récap des 6 points) + exemple intégrateur : le même modèle, quatre protocoles, quatre chiffres | — | Exercice P7 : choisir la métrique d'un dépistage médical (rappel vs précision) |

## T04 — Arbres de décision & méthodes ensemblistes

**Fichier** : `notebooks/04_arbres_ensemble.ipynb` · **Script miroir** : `code/04_arbres_ensemble.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Arbre de décision : construction | Impureté Gini & entropie, gain d'information, `max_depth` `*(Mitchell ch. 3)*` | Exercice P1 : entropie d'un nœud (6/4) + gain d'une coupe |
| 2 | Interprétation & visualisation | Règles if/then, `export_text`, profondeur vs lisibilité, arbre qui mémorise | Exercice P2 : lire les règles d'un arbre de profondeur 2 |
| 3 | Bagging | Bootstrap, moyenne des variances, réduction de variance `*(ADIF72 T05)*` | Exercice P3 : variance de la moyenne de 5 estimateurs corrélés |
| 4 | Random Forest | Tirage aléatoire des variables, score OOB, `n_estimators` | Exercice P4 : importance + accord OOB d'une RF sur digits |
| 5 | Boosting : AdaBoost, Gradient Boosting, XGBoost | Erreurs résiduelles, `learning_rate`, early stopping | Exercice P5 : `learning_rate` 1.0 vs 0.05 → which sur-apprend ? |
| 6 | Importance des variables | Importance d'impureté vs **importance par permutation** (fiable) | Exercice P6 : importance par permutation avec une feature bruit |
| 7 | **Synthèse globale** (tableau « arbre / forêt / boosting ») + exemple intégrateur : les trois sur le même jeu + courbe d'apprentissage | — | Exercice P7 : réglage `max_depth` d'un arbre unique (fuite de performance) |

## T05 — Méthodes probabilistes & à base de distance

**Fichier** : `notebooks/05_probabilistes_distance.ipynb` · **Script miroir** : `code/05_probabilistes_distance.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Naive Bayes : le principe | Bayes, vraisemblances, a priori `*(Mitchell ch. 6)*` `*(ADIF72 T04)*` | Exercice P1 : P(spam\|mot) à la main sur 10 documents |
| 2 | Naive Bayes : hypothèse d'indépendance & lissage | Indépendance naïve, Multinomial/Bernoulli/Gaussian, **lissage de Laplace** | Exercice P2 : compter sans/sans lissage → zéro qui annule tout |
| 3 | K-Nearest Neighbors : principe | Vote majoritaire, choix de k, métriques (euclidienne, manhattan, minkowski) `*(Mitchell ch. 8)*` | Exercice P3 : classer un point avec k=1 et k=5 à la main |
| 4 | KNN : mise en pratique | Scaling **obligatoire**, pondération par la distance, malédiction de la dimension | Exercice P4 : même KNN sans scaler → effondrement de l'accord |
| 5 | SVM : marge & séparabilité | Marge maximale, vecteurs de support, `C` (dureté de la marge), séparabilité imparfaite | Exercice P5 : SVM linéaire séparable vs non séparable + rôle de C |
| 6 | SVM : noyaux | Linéaire, RBF, polynomial, rôle de `gamma`, complexité en O(n²) | Exercice P6 : cercles concentriques, linéaire vs RBF |
| 7 | **Synthèse globale** (tableau NB / KNN / SVM) + exemple intégrateur : les trois sur digits + frontières de décision | — | Exercice P7 : quel modèle pour 50 000 documents texte ? |

## T06 — Régression linéaire & SVR

**Fichier** : `notebooks/06_regression_svr.ipynb` · **Script miroir** : `code/06_regression_svr.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Régression linéaire simple | Moindres carrés à la main : β = Sxy/Sxx, α = ȳ − βx̄ `*(ADIF72 T05)*` | Exercice P1 : droite des moindres carrés sur 4 points |
| 2 | Régression linéaire multiple | Forme matricielle θ = (XᵀX)⁻¹Xᵀy `*(ADIF72 T01)*`, hypothèses du modèle | Exercice P2 : résoudre θ par l'équation normale sur 3 variables |
| 3 | Interprétation des coefficients | Signe, effet toutes choses égales par ailleurs, coefficients sur données standardisées, colinéarité (VIF) | Exercice P3 : interpréter les 8 coefficients de California housing |
| 4 | Régularisation Ridge / Lasso / ElasticNet | Pénalité L2/L1, `alpha`, mise à zéro (Lasso), biais-variance `*(d2l ch. 3.7)*` | Exercice P4 : Lasso met à 0 les colonnes de bruit |
| 5 | Support Vector Regression (SVR) | Perte ε-insensible, tube, `C`, `gamma`, scaling obligatoire | Exercice P5 : lire le tube ε sur une droite + coût du noyau RBF |
| 6 | Cas d'usage : prédire une valeur réelle | California housing end-to-end, lignes de base (prédire la moyenne), choix de métrique | Exercice P6 : battre la baseline (R² > 0) puis interpréter |
| 7 | **Synthèse globale** (tableau LR / Ridge / Lasso / SVR) + exemple intégrateur : les quatre sur housing + résidus | — | Exercice P7 : pourquoi R² ne doit jamais être lu seul |

## T07 — Ensembliste avancé & sélection de variables

**Fichier** : `notebooks/07_ensemble_avance_selection.ipynb` · **Script miroir** : `code/07_ensemble_avance_selection.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Voting classifiers | Vote dur vs vote mou, pondérations, `VotingClassifier` | Exercice P1 : vote majoritaire à la main de 3 modèles |
| 2 | Stacking & blending | Meta-learner, `StackingClassifier`, sortir les prédictions de validation (OOF) | Exercice P2 : construire la matrice OOF d'un meta-learner |
| 3 | Combinaison de modèles hétérogènes | SVM + RF + KNN : diversifier les erreurs, quand l'ensemble gagne | Exercice P3 : corrélations des erreurs des 3 modèles |
| 4 | Sélection par importance d'features | Arbre/RF importance, `SelectFromModel`, seuil | Exercice P4 : `SelectFromModel` sur wine → garder k variables |
| 5 | Sélection récursive (RFE) | `RFE`, `RFECV` (choix automatique de k), coût | Exercice P5 : courbe RFECV = combien de variables suffisent ? |
| 6 | PCA : réduction de dimensionnalité | Variance expliquée, composantes, `n_components`, avant/après `*(ADIF72 T01)*` | Exercice P6 : PCA sur digits → combien de composantes pour 90 % |
| 7 | **Synthèse globale** (tableau « quel sélecteur / quel ensemble ») + exemple intégrateur : pipeline PCA + ensemble + `GridSearchCV` complet | — | Exercice P7 : PCA avant un modèle non linéaire vs après |

## T08 — Travaux pratiques & projet final

**Fichier** : `notebooks/08_projet_final.ipynb` · **Script miroir** : `code/08_projet_final.py` · **6 points-sujets + synthèse globale / 7 exercices**

| # | Point | Sous-points | Exercice corrigé (Pn) |
|---|---|---|---|
| 1 | Cadrer la problématique | Type de cible, métrique métier, contrainte de latence/interprétabilité, **choix de l'algorithme idéal** (arbre de décision méthodologique) | Exercice P1 : 5 cahiers des charges → choisir famille + métrique |
| 2 | Baseline & protocole | Prédire la moyenne / la majorité, `train_test_split`, CV, gel du test set | Exercice P2 : baseline majoritaire vs modèle sur données déséquilibrées |
| 3 | Évaluation & amélioration | Analyse des erreurs (confusion, résidus), grid search ciblée, colles classiques | Exercice P3 : lire une matrice de confusion 3×3 et proposer 2 correctifs |
| 4 | Interprétation des résultats | Coefficients, permutation importance, `explain` d'une prédiction, limites | Exercice P4 : expliquer une prédiction individuelle (top drivers) |
| 5 | Robustesse & passage à l'échelle | Données manquantes, dérive de distribution, reproductibilité (`random_state`), versionnage, coût d'inférence | Exercice P5 : même modèle, train de 200 vs 20 000 lignes |
| 6 | Livrable & soutenance | Structure du rendu, grille d'auto-évaluation, checklist anti-plagiat (citations), carte technique | Exercice P6 : remplir la grille sur un rendu d'exemple (notation /20) |
| 7 | **Synthèse globale** (la méthode complète en une page) + exemple intégrateur : projet de bout en bout (titanic classification vs housing régression) | — | Exercice P7 : justifier le choix final en 3 arguments chiffrés |

## 09 — Préparation examen (DE + interrogation TP)

**Fichier** : `notebooks/09_examen_preparation.ipynb` · **Script miroir** : `code/09_examen_preparation.py`

15 **drills « papier »** calés sur le **Devoir écrit (50 %)** : entropie/gain d'une coupe, Naive Bayes à la main,
vote KNN, matrice de confusion → F1, lecture de ROC/AUC, MSE/MAE/R² à la main, équation normale,
lissage de Laplace, décompte de grilles, marge SVM, PCA 2×2, biais-variance, comptage de plis de CV,
one-hot encoding, vote d'un stacking. Chaque drill : énoncé, **corrigé pas-à-pas**, puis
vérification Python (`assert`) de la réponse.

## 10 — Figures pédagogiques

**Fichier** : `notebooks/10_graphiques.ipynb` · **Script miroir** : `code/10_graphiques.py`

10 figures inline (et PNG dans `outputs/`) : erreur train/test vs complexité (U-shape), sur-apprentissage
polynomial, frontières k-NN (k=1/5/50), ROC multiples + AUC, arbre vs forêt vs boosting,
courbes d'apprentissage, marge SVM & effet de `gamma`, variance expliquée de la PCA + projection digits,
tube ε de la SVR, matrices de confusion (équilibré vs déséquilibré).

---

## Récapitulatif des exercices

| Notebook | Points | Exercices corrigés | Code cells |
|---|---|---|---|
| 01 · Introduction | 6 + synthèse | 7 | ≥ 25 |
| 02 · Préparation des données | 6 + synthèse | 7 | ≥ 25 |
| 03 · Évaluation | 6 + synthèse | 7 | ≥ 25 |
| 04 · Arbres & ensembles | 6 + synthèse | 7 | ≥ 25 |
| 05 · Probabilistes & distance | 6 + synthèse | 7 | ≥ 25 |
| 06 · Régression & SVR | 6 + synthèse | 7 | ≥ 25 |
| 07 · Ensembles avancés & sélection | 6 + synthèse | 7 | ≥ 25 |
| 08 · Projet final | 6 + synthèse | 7 | ≥ 25 |
| 09 · Préparation examen | 15 drills | 15 (corrigés intégrés) | ≥ 20 |
| 10 · Figures | 10 figures | — | ≥ 10 |

**Contrôle qualité automatique** : `code/_nbkit.py::check()` vérifie `## 1 ·` … `## 7 ·`,
le nombre d'exercices `Pn` et le nombre minimal de cellules de code avant d'écrire chaque notebook.
Les notebooks sont commités **avec leurs sorties exécutées** (lecture sans installation).
