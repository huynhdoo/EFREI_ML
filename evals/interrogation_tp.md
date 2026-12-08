# INTERROGATION DE TP — Machine Learning I (ADIF71)

**Durée : 2 h — Travail en groupe (3 personnes, machine partagée) — Documents (notebooks de cours) autorisés — Corrigés de devoirs interdits**
**Barème : 20 points**

*Tables utiles (fournies) : exactitude = bonnes prédictions / total ; exactitude équilibrée = `(TPR + TNR)/2` ; `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, `F1 = 2PR/(P+R)` ; z-score `z = (x − μ)/σ` ; proportion hors-sac du bootstrap `1 − 1/e ≈ 0,37`. Rappel de règle d'or : **tout ajustement (scaler, imputation, sélection) se fait sur le train uniquement**.*

**Modalités.** Le script rendu est unique par groupe : `tp_groupe.py` (exécutable, commenté) + une fiche de réponses numériques. Les rôles tournent à chaque partie (un·e pilote au clavier, un·e navigateur·se, un·e vérificateur·rice). En fin d'épreuve, l'examinateur·rice choisit **une ligne au hasard** du script et l'explique un·e membre au hasard : la note orale de cette ligne compte pour les trois.

**Jeux de données (dossier `data/`, déjà utilisés en TP) :**
- `titanic.csv` — 891 lignes, cible binaire `survived` (0/1) ;
- `wine.csv` — 178 lignes, 13 variables chimiques, cible `target ∈ {0, 1, 2}` ;
- `digits_8x8.csv` — 537 images de chiffres manuscrits (64 colonnes `pixel_i_j`), cible `digit`.

Sauf mention contraire : `train_test_split(..., test_size=0.25, random_state=42, stratify=y)` et `random_state=42` partout. Les valeurs numériques attendues tolèrent ±0,02 selon le prétraitement retenu ; **la correction valorise la démarche et l'explication, pas la troisième décimale.**

---

## PARTIE A — Titanic : chasse à la fuite et déséquilibre (7 points)

**A1 (2 pts)** Chargez `titanic.csv`.
a) Quel pourcentage de l'effectif total a survécu ?
b) Un classifieur « bête » (`DummyClassifier(strategy="most_frequent")`) est entraîné sur le train et évalué sur le test : quelle exactitude obtient-il ?
c) Que faut-il en conclure avant de regarder l'exactitude d'un modèle sur ce jeu ?

**A2 (3 pts)** *Énoncé du problème professionnel :* une équipe précédente a entraîné une `RandomForestClassifier(random_state=42)` sur **toutes les colonnes sauf `survived`** (colonnes texte converties en 0/1 avec `pd.get_dummies`), après le split usuel. Elle annonce **100 % d'exactitude sur le test** et demande votre avis.
a) Reproduisez son résultat : confirmez-vous ?
b) Identifiez la colonne coupable. Donnez **une ligne de code** qui prouve qu'elle est déduite de l'étiquette (aucune valeur d'apprentissage n'est nécessaire).
c) Donnez la liste complète des colonnes à supprimer : la coupable **et** quatre colonnes redondantes dérivées de `sex`, `age` ou `survived` (dont une presque toujours vide, avec environ 77 % de valeurs manquantes). Recalculées après suppression, quelle est l'exactitude **réaliste** du même modèle sur le test ?

**A3 (2 pts)** Sur le modèle propre de A2c :
a) Donnez l'exactitude, l'exactitude équilibrée, la précision et le rappel sur la classe « rescapé ».
b) Donnez l'**AUC** obtenue avec les scores `predict_proba`.
c) La compagnie veut détecter **au moins 80 % des rescapés** (rappel ≥ 0,80). En utilisant `precision_recall_curve` sur les scores du test, trouvez le **seuil le plus élevé** qui satisfait cette contrainte, la précision qui en résulte, et concluez en une phrase sur le compromis précision/rappel.

---

## PARTIE B — Wine : mise à l'échelle, validation croisée, sélection (7 points)

*Rappel des ranges utiles (à vérifier vous-mêmes) : la variable `proline` va d'environ 278 à 1 680 ; `hue` de 0,48 à 1,71.*

**B1 (2.5 pts)** Split usuel, `KNeighborsClassifier(n_neighbors=5)`.
a) Exactitude sur le test **sans** mise à l'échelle ?
b) Exactitude avec un `StandardScaler` **ajusté sur le train uniquement** (transformation du test) ?
c) Expliquez l'écart en vous appuyant sur les ranges de `proline` et `hue`, et énoncez la règle pratique pour KNN.

**B2 (2.5 pts)** On construit `Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier())])` et on lance `GridSearchCV(pipe, {"knn__n_neighbors": [1, 3, 5, 7, 9]}, cv=5)` sur le **train**.
a) Combien de `fit` la recherche effectue-t-elle (grille × plis) ? Et en comptant le refit final ?
b) Quel `k` est retenu et quel score moyen de validation croisée ?
c) Quelle exactitude sur le test ? Comparez à B1b — le choix de `k` valait-il le coup ?

**B3 (2 pts)** On empile `Pipeline([("scaler", StandardScaler()), ("pca", PCA()), ("svm", SVC())])` et on grille `pca__n_components ∈ {2, 4, 6}` × `svm__C ∈ {1, 10}` (`cv=5`, train uniquement).
a) Quelle configuration est retenue, avec quel score CV et quelle exactitude test ?
b) Repère fourni : le même pipeline **sans** PCA (scaler + SVC, C=1) obtient **0,978** sur le test. Que « coûte » la réduction à 2 composantes (en nombre d'images mal classées sur 45) et que gagne-t-on ?

---

## PARTIE C — Chiffres manuscrits : arbres, forêts, évaluation (6 points)

*Setup : `X` = les 64 colonnes `pixel_i_j`, `y = digit` ; split usuel (le test compte **135 images**).*

**C1 (2 pts)** Trois modèles, mêmes données : `DecisionTreeClassifier(random_state=42)` sans limite de profondeur ; le même avec `max_depth=5` ; `RandomForestClassifier(random_state=42)` (défaut).
a) Donnez les trois exactitudes sur le test.
b) Expliquez l'écart arbre complet → forêt par la décomposition biais–variance (le bagging agit sur quel terme ? pourquoi les arbres doivent-ils être décorrellés ?).
c) Pourquoi la contrainte `max_depth=5` ne coûte-t-elle presque rien ici ?

**C2 (2 pts)** Matrice de confusion de l'arbre `max_depth=5` (test) :
a) Quelle est l'erreur la plus fréquente (vrai chiffre → chiffre prédit) et combien de fois apparaît-elle ?
b) Quelles classes obtiennent le **F1 par classe** minimal et maximal ?

**C3 (2 pts)** On relance la forêt avec `RandomForestClassifier(random_state=42, oob_score=True)`.
a) Que vaut `oob_score_` ? Comparez à l'exactitude test de C1.
b) Pourquoi dit-on que le score OOB est une « validation gratuite » (rappelez le tirage bootstrap et la proportion hors-sac) ?
c) Sur 135 images, combien d'erreurs fait perdre un point d'exactitude ? Que conclure sur un « 100 % test » ?

---
*Fin de l'interrogation — rendez `tp_groupe.py` et la fiche de réponses signées par les trois membres ; chaque membre doit pouvoir défendre n'importe quelle ligne.*
