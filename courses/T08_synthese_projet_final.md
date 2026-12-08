# GUIDE SYNTHÉTIQUE : TRAVAUX PRATIQUES & PROJET FINAL (T08)

Ce document rassemble les fiches de synthèse des 6 points du Notebook 8 (module Machine Learning I — ADIF71, EFREI), détaillant leurs objectifs, les calculs manuels de référence et leur implémentation en Python (valeurs vérifiées sur les sorties exécutées du notebook).

## P1 · Cadrer la problématique


### 1. À quoi ça sert ?

Traduire une demande métier en problème d'apprentissage : type de tâche, métrique alignée sur le coût réel, horizon.

Sans métrique métier décidée à l'avance, aucune « amélioration » du modèle n'est démontrable.


### 2. Calcul manuel

**Exercice P1** — le cadrage validé par le notebook : churn → **rappel** + coût évité ; facture → **MAE** en euros ; produits → **silhouette** + validation métier ; capteurs → rappel à taux de fausses alertes fixe ; pièces → MAE par rayon.

Une même matière première (des logs, des ventes) donne des problèmes différents selon la métrique métier choisie.


### 3. Code Python

```python
# pin down task type, metric, horizon before any model
framing = {'churn': 'recall + avoided cost', 'invoice': 'MAE in EUR'}
```


## P2 · Baseline & protocole


### 1. À quoi ça sert ?

Toujours battre une **baseline** stupide (classe majoritaire, moyenne) avant d'affirmer qu'un modèle est « bon ».

**Écrire le protocole en cinq items** — unité, horizon, séparation, **baseline**, métrique — et ne plus y toucher.


### 2. Calcul manuel

**Exercice P2** : le protocole complet du projet comporte les cinq clés ['unité', 'horizon', 'séparation', '**baseline**', 'métrique'] — l'absence d'une seule clé invalide la comparaison.

La séparation est figée dès le départ (test locked) : le test ne sert qu'une fois, à la fin.


### 3. Code Python

```python
protocol = {'unit': ..., 'horizon': ..., 'split': ..., 'baseline': ..., 'metric': ...}
# freeze the split first, then never look at test again
```


## P3 · Évaluation & amélioration


### 1. À quoi ça sert ?

**Diagnostiquer avant d'empiler des modèles** : **matrice de confusion**, classes ratées, colonnes utiles.

Corriger la cause (**déséquilibre**, features bruitées) plutôt que changer d'algorithme au hasard.


### 2. Calcul manuel

**Exercice P3 (digits 3 classes)** : confusion diagonale 18 / 21 / 15 — **rappel** 1,000 par classe après diagnostic.

**Après sur-échantillonnage de la classe 0** : **rappel** 1,000 ; avec 9 variables sur 13 : accord 1,0000.

Deux corrections ciblées (classe rare + colonnes inutiles) suffisent — pas besoin de changer de famille de modèle.


### 3. Code Python

```python
print(pd.crosstab(y_te, pred, rownames=['reel'], colnames=['predit']))
# oversample the rare class, drop useless columns, re-check recall
```


## P4 · Interprétation


### 1. À quoi ça sert ?

Défendre une prédiction avec ses variables décisives : sans explication, le livrable n'est pas crédible en soutenance.

La **marge** entre les deux meilleures classes dit si la décision est solide ou limite.


### 2. Calcul manuel

**Exercice P4 (wine)** : prédiction classe 0 (correcte) avec une **marge** de +1,757 sur la classe 1.

**Les trois variables qui ont décidé** : proline (1,666), alcalinité_of_ash (0,745), ash (0,612).

**Phrase de défense livrée avec le modèle** : « Ce vin est classé 0 surtout à cause de proline (plutôt haut pour cette classe), puis de l'alcalinité. »


### 3. Code Python

```python
# rank per-feature contributions for the single prediction
contrib = pd.Series(model.coef_[cls] * x, index=cols).sort_values()
margin = sorted_proba[-1] - sorted_proba[-2]   # decision confidence
```


## P5 · Robustesse & passage à l'échelle


### 1. À quoi ça sert ?

Comparer en **validation croisée** (moyenne ± écart-type), jamais sur un seul split chanceux.

**Anticiper l'échelle** : un modèle qui met 10 s à 20 000 lignes ne sera pas le bon choix à 20 millions.


### 2. Calcul manuel

**Exercice P5** : `CV` = 0,8054 ± 0,0063 ; test figé = 0,7920 — l'écart `CV`/test est dans le bruit des plis.

Le script du collègue, sur ces données : $R^2$ = 0,4515 — quatre défauts corrigés : mélange, graine, split officiel, décision prise en `CV`.

**P6** : **rappel** 0,79 (un survivant sur trois manqué), 20 % d'âges manquants remplis par 0, entraînement > 10 s à 20 000 lignes — trois limites à déclarer au client.


### 3. Code Python

```python
cv = cross_val_score(model, X_tr, y_tr, cv=5, scoring='accuracy')
print(f'CV: {cv.mean():.4f} +/- {cv.std():.4f}')  # report the spread too
```


## P6 · Livrable & soutenance


### 1. À quoi ça sert ?

Livrable = modèle + protocole + limites + ce qui reste vrai si on retire une variable clé.

**Le test d'honnêteté du projet** : retirer une variable et regarder la perte réelle de performance.


### 2. Calcul manuel

**Exercice P7 (titanic)** : $F_1$ `CV` avec est_femme = 0,7286 ± 0,0131 ; sans est_femme = 0,5411 ± 0,0442.

**Perte** : +0,1875 en retirant UNE variable — une seule variable peut porter l'essentiel du résultat.

**Leçon livrée en soutenance** : avant de livrer, savoir quoi retirer pour voir ce qui reste vraiment du modèle.


### 3. Code Python

```python
# ablation: drop one feature, refit, compare CV scores
score_without = cross_val_score(model, X_tr.drop(columns=[f]), y_tr, cv=5)
print('drop', f, '->', cv_with - score_without.mean())
```
