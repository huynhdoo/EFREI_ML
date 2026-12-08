# PROJET ML : PROTOCOLE DE BOUT EN BOUT (CALCULS DÉTAILLÉS) (T08)

Cas d'étude complet du Notebook 8 (module Machine Learning I — ADIF71, EFREI) : mener un problème de bout en bout — cadrage métier, **baseline**, amélioration ciblée, interprétation, robustesse, soutenance. Toutes les valeurs sont vérifiées sur les sorties exécutées du notebook.

## Étape 1 — Cadrage métier

Cinq problématiques cadrez, chacune avec sa métrique alignee sur le cout reel :

churn -> **rappel** + cout evite ; facture -> **MAE** en euros ; produits -> **silhouette** + validation metier ;

capteurs -> **rappel** a taux de fausses alertes fixe ; pieces -> **MAE** par rayon.

Aucune ligne de modele n'est ecrite avant la validation de ce cadrage.


## Étape 2 — Protocole en cinq clés

**Protocole complet du projet** : ['unite', 'horizon', 'separation', '**baseline**', 'metrique'].

La separation train/val/test est figee des le depart ; le test n'est consulte qu'une seule fois, a la fin.

La **baseline** (classe majoritaire / moyenne) doit etre battue avant tout claim de performance.


## Étape 3 — Diagnostic & amélioration ciblée

digits (3 classes) : **matrice de confusion** diagonale 18 / 21 / 15, **rappel** 1,000 par classe.

Apres sur-echantillonnage de la classe minoritaire : **rappel** 1,000.

Avec 9 variables sur 13 (colonnes inutiles retirees) : accord 1,0000.

Deux corrections ciblées suffisent ; on ne change pas de famille de modele sans diagnostic.


## Étape 4 — Interprétation défendable

wine : prediction classe 0 (correcte), **marge** +1,757 sur la classe 1.

**Variables decisives** : proline (1,666), alcalinite_of_ash (0,745), ash (0,612).

La phrase de defense du livrable cite ces trois variables et leurs contributions.


## Étape 5 — Robustesse & échelle

**Decision prise en validation croisee** : `CV` = 0,8054 +/- 0,0063 ; test fige = 0,7920 (ecart dans le bruit des plis).

**Contre-exemple** : le script du collegue, sans melange ni graine, s'ecrase a $R^2$ = 0,4515 sur ces donnees.

**Limites declarees** : **rappel** 0,79 sur le cas designale, 20 % d'ages manquants remplis par 0,

entrainement > 10 s a 20 000 lignes — a 20 millions de lignes, RandomForest ne sera plus le bon choix.


## Étape 6 — Test d'honnêteté (ablation)

titanic : $F_1$ `CV` avec est_femme = 0,7286 +/- 0,0131 ; sans est_femme = 0,5411 +/- 0,0442.

**Perte** : +0,1875 en retirant UNE variable — une seule variable peut porter l'essentiel du resultat.

Le livrable declare ce qui reste vrai quand on retire la variable cle.


## Étape 7 — Vérification sklearn/numpy

```python
from sklearn.model_selection import cross_val_score
cv = cross_val_score(model, X_tr, y_tr, cv=5, scoring='accuracy')
assert abs(cv.mean() - 0.8054) < 0.01 and abs(cv.std() - 0.0063) < 0.01
# ablation score must drop by ~0.19 when the key column is removed
```
