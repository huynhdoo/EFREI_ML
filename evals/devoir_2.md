# DEVOIR 2 — Machine Learning I (ADIF71)

**Durée : 2 h — Calculatrice non autorisée — Sans document**
**Barème : 20 points**

*Tables utiles (fournies) : `H(p) = −Σ pᵢ log₂ pᵢ` ; `Gini = 1 − Σ pᵢ²` ; Bayes `P(c|x) ∝ P(c)·∏ᵢ P(xᵢ|c)` ; lissage de Laplace (Bernoulli) `P(mot|c) = (n_mot,c + 1)/(N_c + 2)` ; distance euclidienne `d = √(Δx² + Δy²)`, manhattan `d = |Δx| + |Δy|` ; log₂ 0,6 ≈ −0,737 ; log₂ 0,4 ≈ −1,322 ; log₂(5/7) ≈ −0,485 ; log₂(2/7) ≈ −1,807 ; log₂(1/3) ≈ −1,585 ; log₂(2/3) ≈ −0,585 ; √2 ≈ 1,41 ; √5 ≈ 2,24 ; √8 ≈ 2,83 ; √10 ≈ 3,16 ; √13 ≈ 3,61 ; √200 ≈ 14,14 ; √(800/3) ≈ 16,33.*

---

## PARTIE A — Validation croisée et recherche d'hyperparamètres (6 points)

**A1 (3 pts)** Un jeu de données contient **500 images** réparties en trois classes : A = 300, B = 150, C = 50. On effectue une **validation croisée 5-fold stratifiée**.
a) Combien d'exemples de chaque classe dans chaque **pli de test** ?
b) Combien de chaque classe dans la partie **entraînement** de chaque pli ?
c) Pourquoi imposer la stratification (que pourrait contenir un pli non stratifié, en particulier pour la classe C) ?

**A2 (3 pts)** On recherche les hyperparamètres d'une Random Forest par `GridSearchCV` sur la grille : `max_depth ∈ {3, 5, 10, None}` × `n_estimators ∈ {100, 200}` × `min_samples_split ∈ {2, 5, 10}`, avec `cv=5`.
a) Combien de **combinaisons** d'hyperparamètres ?
b) Combien d'**entraînements** (`fit`) la recherche effectue-t-elle ? (indices : chaque combinaison est évaluée sur 5 plis)
c) `GridSearchCV` effectue en plus un **refit** final des meilleurs paramètres sur tout le train : combien d'entraînements au total ? Si un `fit` dure 2 secondes, quelle durée totale pour la recherche seule ?

---

## PARTIE B — Arbres et méthodes probabilistes (8 points)

**B1 (4 pts)** Un nœud de décision contient **20 exemples : 12 positifs (P) et 8 négatifs (N)**. Une coupe candidate le sépare en deux enfants : **E1 : 10 P et 4 N** (14 exemples) et **E2 : 2 P et 4 N** (6 exemples).
a) Calculez l'entropie `H` du nœud parent (utilisez log₂ 0,6 et log₂ 0,4).
b) Calculez `H(E1)` et `H(E2)`, puis l'entropie **pondérée** `(14/20)·H(E1) + (6/20)·H(E2)` et le **gain d'information** du parent vers les enfants. La coupe est-elle intéressante ?
c) Refaites le calcul avec l'indice de **Gini** (parent, E1, E2, pondéré, gain).
d) Citez une raison de préférer le Gini à l'entropie dans un arbre de décision industriel.

**B2 (4 pts)** Un classifieur **Naive Bayes Bernoulli avec lissage de Laplace** est entraîné sur 10 documents (mots : *gratuit*, *bonjour*, *urgent*), dont 6 spams :

| Document | S1 | S2 | S3 | S4 | S5 | S6 | H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|---|---|---|---|---|
| Classe | spam | spam | spam | spam | spam | spam | ham | ham | ham | ham |
| Mots présents | gratuit, urgent | gratuit, urgent | gratuit, bonjour | gratuit, bonjour | urgent | — | gratuit, urgent | — | — | — |

On classe le document requête **Q = {gratuit, bonjour}** (sans *urgent*).
a) Donnez les a priori `P(spam)` et `P(ham)`.
b) En comptant les documents de chaque classe contenant chaque mot, calculez les **six** probabilités avec lissage de Laplace : `P(gratuit|spam)`, `P(bonjour|spam)`, `P(pas urgent|spam)`, `P(gratuit|ham)`, `P(bonjour|ham)`, `P(pas urgent|ham)`.
c) Calculez les deux scores `P(c)·∏ P(mot|c)` puis la **posterior** de chaque classe (normalisation par la somme). Q est-il spam ?
d) Sans lissage, que vaut `P(bonjour|ham)` ? Que devient la posterior spam, et pourquoi est-ce un comportement pathologique ?

---

## PARTIE C — K-Nearest Neighbors (6 points)

**C1 (3 pts)** Dans le plan, un point requête est `q = (2, 3)` et les 8 voisins étiquetés sont :

| Point | A | B | C | D | E | F | G | H |
|---|---|---|---|---|---|---|---|---|
| Coordonnées | (2,4) | (3,4) | (4,3) | (4,4) | (4,5) | (5,3) | (5,4) | (4,6) |
| Classe | + | − | − | + | + | − | − | + |

a) Calculez les 8 distances euclidiennes à `q` (les carrés sont des entiers) et classez les points du plus proche au plus lointain.
b) Donnez la classe prédite pour `k = 1, 3, 5, 7` (vote majoritaire, détaillez le décompte des voix).
c) Que constate-t-on sur la stabilité de la prédiction quand `k` augmente ? Quel risque avec `k = 1` ?

**C2 (2 pts)** KNN avec la distance **de Manhattan** sur 3 exemples et la requête `q` : `P1 = (25, 80)` classe **+**, `P2 = (55, 40)` classe **−**, `P3 = (55, 60)` classe **−**, `q = (26, 45)` ; colonnes (âge, salaire). On standardise chaque colonne avec la moyenne et l'écart-type (population) des **exemples** : `μ = (45 ; 60)`, `σ_âge = √200 ≈ 14,14`, `σ_salaire = √(800/3) ≈ 16,33`.
a) Calculez les trois distances brutes et la classe du plus proche voisin (`k = 1`).
b) Convertissez les quatre points en z-scores (arrondis à 10⁻²) et recalculez les distances standardisées : la prédiction change-t-elle ?
c) Expliquez en une phrase pourquoi le résultat change et la règle pratique à retenir pour KNN.

**C3 (1 pt)** Le *bagging* (BaseClassifier / Random Forest) entraîne B modèles sur des échantillons **bootstrap** (tirages avec remise de même taille que le train).
a) Quelle proportion environ des exemples d'origine apparaissent dans un échantillon bootstrap (1 − (1 − 1/n)ⁿ → 1 − 1/e ≈ 0,63) ? Comment appelle-t-on les ≈ 37 % restants et à quoi servent-ils dans la Random Forest ?
b) En une phrase : sur quel terme de la décomposition biais-variance le bagging agit-il, et pourquoi tire-t-on aussi aléatoirement des **sous-ensembles de variables** à chaque nœud d'une Random Forest ?

---
*Fin du devoir — vérifiez vos réponses avant de rendre.*
