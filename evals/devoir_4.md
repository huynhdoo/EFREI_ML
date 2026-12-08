# DEVOIR 4 — Machine Learning I (ADIF71) — Examen blanc

**Durée : 2 h — Calculatrice non autorisée — Sans document**
**Barème : 20 points**

*Tables utiles (fournies) : `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, `F1 = 2PR/(P+R)` ; exactitude (accuracy) = bonnes prédictions / total ; `TNR = TN/(TN+FP)` (spécificité) ; exactitude équilibrée = `(TPR + TNR)/2` ; macro-F1 = moyenne des F1 par classe ; critère coût-complexité `R_α(T) = R(T) + α·|T|` où `R(T)` = erreur d'entraînement du sous-arbre et `|T|` = nombre de feuilles.*

---

## PARTIE A — Diagnostic de modèles (7 points)

**A1 (3 pts)** On trace les **courbes d'apprentissage** (erreur en fonction du nombre d'exemples d'entraînement) de deux modèles sur le même problème :

| n_train | 100 | 1 000 | 10 000 |
|---|---|---|---|
| **Scénario 1** — erreur train | 0,24 | 0,23 | 0,23 |
| **Scénario 1** — erreur validation | 0,26 | 0,25 | 0,24 |
| **Scénario 2** — erreur train | 0,02 | 0,05 | 0,08 |
| **Scénario 2** — erreur validation | 0,35 | 0,20 | 0,15 |

a) Diagnostics : pour chaque scénario, **biais élevé** (sous-apprentissage) ou **variance élevée** (sur-apprentissage) ? Justifiez par la position des deux courbes (niveau absolu et écart).
b) Pour chaque scénario, quelle action recommandez-vous : collecter beaucoup plus de données, enrichir le modèle (plus de complexité), régulariser / early stopping ?
c) Un budget pour ajouter 10 000 exemples : à quel scénario profite-t-il le plus ? Justifiez par la pente de la courbe de validation.

**A2 (2 pts)** Un arbre de décision contient un **sous-arbre T** à 2 feuilles qui classe mal **4 exemples sur 20** (erreur 0,20). Si on le **remplace par une feuille unique**, ce nœud classe mal **8 exemples sur 20** (erreur 0,40). On compare `R_α(sous-arbre) = 0,20 + 2α` et `R_α(feuille) = 0,40 + α`.
a) Résolvez l'inégalité : à partir de quelle valeur `α*` la feuille est-elle au moins aussi bonne que le sous-arbre ?
b) Pour `α = 0,1` puis `α = 0,3`, l'élagage est-il réalisé ? (comparez les deux membres)
c) Que représente `α` et quel risque court-on avec un `α` beaucoup trop grand ?

**A3 (2 pts)** Une PCA est ajustée sur un jeu à **13 variables** (13 composantes possibles). Variance **cumulée** expliquée par les k premières composantes (fournie) :

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| variance cumulée | 0,362 | 0,554 | 0,665 | 0,736 | 0,802 | 0,851 | 0,893 | 0,920 | 0,942 | 0,962 |

a) Combien de composantes faut-il pour atteindre **au moins 95 %** de variance expliquée ?
b) La réduction 13 → k vaut-elle le coup si le modèle aval suit très bien 13 dimensions numériques ? Argumentez avec le chiffre de (a).
c) Pourquoi la PCA est-elle dite **non supervisée**, et sur quel ensemble (train / validation / test) doit-on l'ajuster ?

---

## PARTIE B — Décider avec les scores (7 points)

**B1 (4 pts)** Un tri automatique de candidatures renvoie un score de « potentiel » entre 0 et 1. Sur 10 dossiers (5 bons candidats P, 5 candidats non retenus N) :

| Exemple | P1 | P2 | P3 | P4 | P5 | N1 | N2 | N3 | N4 | N5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Score | 0,95 | 0,88 | 0,82 | 0,61 | 0,45 | 0,78 | 0,70 | 0,52 | 0,30 | 0,12 |

On prédit « retenu automatiquement » si score ≥ t.
a) Pour `t = 0,5` : comptez TP, FP, FN, TN, puis calculez précision et rappel.
b) Pour `t = 0,8`, puis `t = 0,9` : même calcul.
c) Le DRH veut **ne rater aucun bon candidat** (même au prix de faux positifs revus manuellement) : quel seuil parmi {0,5 ; 0,8 ; 0,9} choisissez-vous ? Justifiez par le rappel.
d) Le DRH veut au contraire que **tout dossier auto-retenu soit un bon candidat** : quel seuil ? Que devient le rappel et que perd-on ?

**B2 (3 pts)** Un filtre anti-spam est évalué sur **1000 e-mails** dont 20 spams (classe positive) : `TP = 16`, `FN = 4`, `FP = 29`, `TN = 951`.
a) Calculez l'exactitude globale.
b) Quelle exactitude obtiendrait un classifieur **« toujours ham »** ? Que faut-il en conclure pour un problème déséquilibré ?
c) Calculez la précision et le rappel des spams (fractions exactes puis décimales), puis le F1 spam.
d) Calculez la **spécificité** des ham `TNR = 951/980`, l'**exactitude équilibrée** et la **macro-F1** (arrondies à 10⁻²). Laquelle de ces métriques suit-on ici et pourquoi ?

---

## PARTIE C — Décisions méthodologiques (6 points)

**C1 (3 pts)** Pour chacun des trois cahiers des charges, choisissez la famille d'algorithmes adaptée et **justifiez** en 2-3 phrases (données, cible, contrainte) :
a) **Scoring crédit** bancaire : ~50 variables tabulaires, le régulateur exige une **justification lisible** de chaque refus ; les données sont peu nombreuses (2 000 dossiers).
b) **Prédiction de prix immobiliers** : 200 variables **fortement corrélées** (nombre de pièces / surfaces déclinées / quartiers codés), on veut que le modèle **élimine automatiquement** les variables de bruit. Ridge ou Lasso ?
c) **Filtre anti-spam** sur 50 000 documents texte (matrice creuse de mots) : entraînement en quelques minutes exigé. Naive Bayes multinomial, KNN ou SVM à noyau RBF ?

**C2 (3 pts)** Un collègue prépare ses données ainsi :
```python
X_scaled = StandardScaler().fit_transform(X)          # scaler sur TOUTES les lignes
X_tr, X_te, y_tr, y_te = train_test_split(X_scaled, y, test_size=0.25, random_state=0)
```
a) Expliquez précisément quelle information du test « fuit » dans l'entraînement.
b) Réécrivez l'ordre correct des étapes (avec `fit_transform` / `transform` sur les bons sous-ensembles), puis donnez la version `Pipeline` qui rend l'erreur impossible.
c) Citez **deux** autres transformations victimes du même piège (à calibrer sur le train uniquement).

---
*Fin du devoir — vérifiez vos réponses avant de rendre.*
