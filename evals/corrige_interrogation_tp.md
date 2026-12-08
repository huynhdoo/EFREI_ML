# CORRIGÉ — INTERROGATION DE TP · Machine Learning I (ADIF71)

*Valeurs numériques vérifiées par `code/_verify_tp.py` (scikit-learn 1.x, pandas, `random_state=42`). Un modèle `RandomForest` accepte les NaN depuis scikit-learn 1.4 : aucune imputation n'est imposée (les valeurs manquantes de `age` sont laissées telles quelles) ; une imputation par la médiane est une variante légitime qui décale les scores au plus de ±0,02.*

## PARTIE A (7 points)

**A1 (2 pts)**
- a) `df.survived.mean()` = 0,3838 ⇒ **38,4 %** de rescapés (342 sur 891).
- b) Dans le test (223 lignes), la classe majoritaire est « décédé » : le dummy obtient **0,614**.
- c) Toute exactitude doit se comparer à cette **base line de 0,614** : un modèle à 0,65 n'est pas « bon », il bat à peine le hasard dirigé. Sur un problème déséquilibré on regarde aussi l'exactitude équilibrée et les métriques par classe.

**A2 (3 pts)**
- a) Reproduit : exactitude test = **1,000**. Suspicion confirmée.
- b) Coupable : **`alive`** — c'est `survived` écrit en toutes lettres. Preuve en une ligne :
  ```python
  (df["alive"].eq("yes").astype(int) == df["survived"]).all()   # -> True
  ```
  Le modèle n'apprend rien : il recopie l'étiquette (fuite de données / *label leakage*).
- c) À supprimer : `alive` (fuite), `adult_male`, `who`, `alone` (dérivés de `sex`/`age`/`survived`) et `deck` (≈ 77 % de valeurs manquantes, quasi inutilisable). Le modèle propre garde `pclass, sex, age, sibsp, parch, fare, embarked, class, embark_town` (`class` et `embark_town` redondent avec `pclass`/`embarked` mais ne sont pas des fuites : les garder ne change pas l'ordre de grandeur). Exactitude test réaliste : **0,771** — on est passé de « parfait » à plausible, à peine au-dessus de la base line par la précision brute, d'où A3.

**A3 (2 pts)** Sur le modèle propre :
- a) exactitude **0,771** ; exactitude équilibrée **0,751** ; précision **0,722** ; rappel (classe rescapé) **0,663**. La précision seule surestime : le modèle manque quand même un rescapé sur trois.
- b) AUC sur `predict_proba(Xte)[:, 1]` = **0,827** : pouvoir de discriminant correct, très loin du 1,000 « truqué » de A2.
- c) `precision_recall_curve(yte, proba)` puis le **plus haut seuil** encore à recall ≥ 0,80 : **seuil ≈ 0,20** → rappel **0,826**, précision **0,577**. Conclusion : imposer 80 % de détection fait chuter la précision d'environ 15 points — chaque « faux rescapé » annoncé en plus coûte ; le seuil se choisit avec le métier, pas avec le modèle.
  ```python
  prec, rec, thr = precision_recall_curve(yte, proba)
  i = np.where(rec[:-1] >= 0.80)[0][-1]          # highest usable threshold
  thr[i], prec[i], rec[i]                        # 0.20, 0.577, 0.826
  ```

## PARTIE B (7 points)

**B1 (2.5 pts)**
- a) KNN k=5 sans scaling : **0,778** (35/45).
- b) Avec `StandardScaler` ajusté sur le train : **0,933** (42/45) — **+15,5 points**.
- c) `proline` (278 à 1 680) écrase `hue` (0,48 à 1,71) dans la distance euclidienne : les voisins sont choisis presque uniquement sur `proline`. Après z-score chaque variable pèse pareil. Règle : **toujours standardiser avant KNN** (et toute méthode à base de distance), scaler appris sur le **train uniquement**.

**B2 (2.5 pts)**
- a) 5 valeurs de k × 5 plis = **25 fits** ; + 1 refit final = **26 fits**.
- b) Meilleur **k = 7**, score CV moyen **0,962**.
- c) Test **0,978** (44/45) : oui, la recherche a gagné un point sur B1b (0,933) — et le test confirme le CV sans l'avoir servi (aucune fuite : grille et plis sur le train seul).

**B3 (2 pts)**
- a) Configuration retenue : **`pca__n_components = 2`, `svm__C = 1`** ; score CV **0,977** ; exactitude test **0,956** (43/45).
- b) Face au repère sans PCA (0,978 = 44/45), la compression à 2 composantes **coûte 1 image** sur 45 (un point d'exactitude) et fait passer les 13 variables à **2 axes** : calculs plus légers, visualisation directe en 2D, fin de la colinéarité. Sur 178 échantillons ce marché est raisonnable ; sur 13 variables déjà peu corrélées, le 4 composantes (souvent retenu par la variance cumulée) serait un meilleur compromis — à discuter, pas à réciter.

## PARTIE C (6 points)

**C1 (2 pts)**
- a) Arbre complet **0,941** (127/135) ; arbre `max_depth=5` **0,933** (126/135) ; forêt **1,000** (135/135).
- b) Le bagging attaque la **variance** : chaque arbre seul est instable (une image de plus change la frontière), mais la moyenne de B arbres **décorrélés** annule une grande partie de leurs erreurs individuelles ; d'où le tirage aléatoire des **sous-ensembles de variables** à chaque nœud (sinon tous les arbres utiliseraient les mêmes meilleures variables et convergeraient vers le même arbre).
- c) L'essentiel du signal des chiffres est capté par les premiers splits (gros blocs de pixels) : limiter à 5 niveaux ne coûte **qu'une image** (127 → 126/135). L'arbre complet se bat pour des détails de dernier niveau.

**C2 (2 pts)** Sur la matrice de confusion de l'arbre depth-5 :
- a) Erreur la plus fréquente : **vrai 1 → prédit 2**, **3 fois** (le « 1 » avec jambe/serpente imite le bas du « 2 »).
- b) F1 par classe : minimum classe **2** (**0,911**), maximum classe **0** (**0,966**) — cohérent avec (a) : le 2 encaisse les confusions entrantes et sortantes.

**C3 (2 pts)**
- a) `oob_score_` = **0,995** ; test = **1,000**. Les deux sont d'accord : le modèle est excellent, mais l'OOB, calculé sur ~37 % des données d'entraînement jamais vues par chaque arbre, est le chiffre le plus informatif des deux.
- b) Chaque arbre est entraîné sur un bootstrap (≈ 63 % des exemples, avec remise) ; les ≈ 37 % **hors-sac** servent de jeu de validation **sans coût** : on agrège les prédictions OOB de chaque arbre sur ses propres exclus → estimation de généralisation sans split de validation séparé.
- c) 135 images : **1 erreur = 0,74 point**, un point ≈ 1,35 erreur. Un « 100 % test » sur 135 images se joue à **une image près** ; l'OOB à 0,995 est l'estimation crédible. À rendre : « ≈ 99,5 % », pas « parfait ».

---
*Grille de notation orale : une réponse numérique juste sans explication = la moitié des points ; une explication correcte avec chiffre décalé de ±0,02 = points pleins.*
