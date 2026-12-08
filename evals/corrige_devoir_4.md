# CORRIGÉ — DEVOIR 4 (Examen blanc) · Machine Learning I (ADIF71)

*Valeurs numériques vérifiées numériquement (numpy).*

## PARTIE A (7 points)

**A1 (3 pts)**
- a) **Scénario 1 : biais élevé** — les deux courbes convergent vers un **palier élevé** (≈ 0,23-0,24) et l'écart train/validation est quasi nul (≈ 0,01-0,02) : le modèle est trop simple pour apprendre, ajouter des données ne change rien. **Scénario 2 : variance élevée** — erreur train très basse et croissante avec n (0,02→0,08) mais validation qui **redescend lentement depuis un niveau haut** (0,35→0,15) : écart persistant entre les deux courbes, le modèle mémorise les petits échantillons.
- b) Scénario 1 : **enrichir le modèle** (plus de complexité, meilleures variables, réseau plus grand) — régulariser l'aggraverait. Scénario 2 : **plus de données** + régularisation / early stopping (l'écart se comble à mesure que n augmente).
- c) Au **scénario 2** : sa courbe de validation **descend encore** à n = 10 000 (0,20 → 0,15) — les exemples supplémentaires réduisent la variance ; le scénario 1 est déjà à son **palier** (0,25 → 0,24) : ses 10 000 exemples de plus n'apporteraient rien, seul un modèle plus riche débloquerait l'erreur.

**A2 (2 pts)**
- a) Feuille préférée quand `0,40 + α ≤ 0,20 + 2α` ⇔ `0,20 ≤ α` ⇒ **α* = 0,2** (vérifié : à α = 0,2 les deux membres valent 0,60).
- b) `α = 0,1` : feuille `0,40+0,1 = 0,5` vs sous-arbre `0,20+0,2 = 0,4` ⇒ sous-arbre gagnant, **pas d'élagage**. `α = 0,3` : feuille `0,7` vs sous-arbre `0,8` ⇒ **élagage** (on remplace par la feuille).
- c) `α` est le **coût par feuille** (paramètre de complexité) : trop grand, tout l'arbre est réduit à la racine ⇒ **sous-apprentissage** (biais énorme, erreur de validation remonte).

**A3 (2 pts)**
- a) La variance cumulée franchit 0,95 à **k = 10** (0,962 ; k = 9 ne fait que 0,942) — valeurs réelles de `PCA` sur le jeu wine standardisé.
- b) Réduire 13 → 10 ne conserve que 96 % et coûte une perte d'information + une hyperparamètre : **pas le coup** si le modèle avale 13 colonnes sans difficulté (on ne fait de la PCA que pour la visualisation, le débruitage ou un modèle quadratiquement coûteux en dimensions).
- c) La PCA maximise la **variance des X**, sans jamais regarder y (non supervisée). Elle doit être ajustée sur le **train uniquement** puis appliquée aux autres ensembles (transformer les paramètres du scaler/PCA avec le futur test serait une fuite).

## PARTIE B (7 points)

**B1 (4 pts)**
- a) `t = 0,5` : scores ≥ 0,5 → {P1,P2,P3,P4, N1,N2,N3} : `TP = 4, FP = 3, FN = 1, TN = 2` ; `P = 4/7 ≈ **0,57**` ; `R = 4/5 = **0,80**`.
- b) `t = 0,8` : {P1,P2,P3} : `TP = 3, FP = 0, FN = 2, TN = 5` ; `P = **1,00**` ; `R = 3/5 = **0,60**`.
  `t = 0,9` : {P1} : `TP = 1, FP = 0, FN = 4, TN = 5` ; `P = **1,00**` ; `R = **0,20**`.
- c) **t = 0,5** : rappel 0,80, le plus haut — seul P4 (0,45) reste sous le seuil, les bons candidats sont presque tous auto-retenus ; les 3 faux positifs sont rattrapés en revue manuelle.
- d) **t = 0,8** (précision 1,00, aucun dossier auto-retenu à tort ; t = 0,9 est aussi parfait en précision mais plus sévère). Rappel chuté à 0,60 : **40 % des bons candidats** ne sont jamais vus automatiquement — le coût de l'oubli repose sur la prospection manuelle.

**B2 (3 pts)**
- a) `Acc = (16 + 951)/1000 = 967/1000 = **0,967**`.
- b) Toujours ham : 980 bonnes réponses (les ham) sur 1000 ⇒ **0,98** : **plus fort que le modèle** ! L'exactitude est inutilisable en déséquilibré (98 % de ham) ; c'est un piège classique.
- c) `P(spam) = TP/(TP+FP) = 16/45 ≈ **0,356**` (64 % des e-mails signalés sont des faux signalements) ; `R(spam) = 16/20 = **0,80**` ; `F1 spam = 2·(16/45)·0,8/((16/45)+0,8) ≈ **0,492**`.
- d) `TNR = 951/980 ≈ **0,970**` ; exactitude équilibrée `= (0,80 + 0,970)/2 ≈ **0,885**` ; macro-F1 `= (F1 spam + F1 ham)/2 = (0,492 + 0,983)/2 ≈ **0,738**`. On suit le **rappel/F1 des spams** (ou balanced accuracy), jamais l'accuracy : le coût métier est de laisser passer des spams (rappel) tout en ne bloquant pas le ham (précision).

## PARTIE C (6 points)

**C1 (3 pts)**
- a) **Arbre de décision peu profond (ou régression logistique)** : cible tabulaire supervisée, 2 000 dossiers (les gros modèles sur-apprendraient), et surtout l'**exigence réglementaire de justification** impose un modèle lisible (règles if/then ou coefficients signés) — la Random Forest, plus précise éventuellement, est ici écartée comme boîte noire.
- b) **Lasso (L1)** : la pénalité L1 met exactement à zéro les coefficients des variables de bruit ⇒ sélection automatique et modèle plus lisible ; Ridge (L2) garde toutes les variables avec des coefficients partagés entre variables corrélées — inutile quand on veut éliminer.
- c) **Naive Bayes multinomial** : entraînement linéaire `O(n·d)` en quelques minutes sur 50 000 documents creux, excellente base texte ; KNN exige un calcul de distance aux 50 000 exemples **par requête**, et un SVM RBF un noyau `O(n²)` — tous deux hors budget.

**C2 (3 pts)**
- a) `fit_transform` sur **toutes les lignes** calcule **μ et σ incluant le futur test** : les statistiques du test ont participé à la transformation vue à l'entraînement ⇒ **fuite de données** (data leakage) : le score de test est optimistement gonflé, il ne mesure plus la généralisation.
- b) Ordre correct (commentaires en anglais, code rendu en Python) :
```python
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)   # fit on train only
X_te_s = scaler.transform(X_te)       # reuse train stats on test
```
  Version pipeline (impossible de se tromper d'ordre) :
```python
Pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())])
Pipe.fit(X_tr, y_tr)                  # scaler fitted inside, on train folds only
Pipe.score(X_te, y_te)
```
- c) Par exemple : **imputation** (médiane/moyenne à calculer sur le train), **encodage** des catégorielles (catégories apprises sur le train), **sélection de variables supervisée** (chi², mutuelle info) et **PCA** : toute étape avec paramètres appris des données doit vivre dans le pipeline, calibrée sur le train.
