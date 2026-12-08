# DEVOIR 1 — Machine Learning I (ADIF71)

**Durée : 2 h — Calculatrice non autorisée — Sans document**
**Barème : 20 points**

*Tables utiles (fournies) : z-score `z = (x − μ)/σ` ; min-max `x′ = (x − x_min)/(x_max − x_min)` ; `Acc = (TP+TN)/n`, `P = TP/(TP+FP)`, `R = TP/(TP+FN)`, `F1 = 2PR/(P+R)` ; `TPR = TP/(TP+FN)`, `FPR = FP/(FP+TN)` ; AUC = fraction des paires (positif, négatif) correctement ordonnées ; `MSE = (1/n)Σ(yᵢ−ŷᵢ)²`, `MAE = (1/n)Σ|yᵢ−ŷᵢ|`, `R² = 1 − SSE/SST` avec `SSE = Σ(yᵢ−ŷᵢ)²`, `SST = Σ(yᵢ−ȳ)²` ; √200 ≈ 14,14.*

---

## PARTIE A — Formaliser et généraliser (6 points)

**A1 (2 pts)** Un ingénieur entraîne un système qui prédit la **réussite d'un examen** (réussi / échoué) à partir des heures de révision et du taux de présence en cours, à partir de 500 dossiers d'étudiants de l'année précédente. Le système est considéré comme performant si son taux de bonnes décisions dépasse 85 %.
a) Identifiez les trois composantes **E** (expérience), **P** (performance) et **T** (tâche) de la définition de Mitchell.
b) Ce problème relève-t-il d'un apprentissage supervisé, non supervisé ou par renforcement ? Justifiez en une phrase (indice : la présence ou non d'étiquettes).

**A2 (2 pts)** On ajuste des régressions polynomiales de degré variable sur un jeu de données ; voici les erreurs relevées :

| Degré du modèle | Erreur d'entraînement | Erreur de test |
|---|---|---|
| 1 | 0,32 | 0,35 |
| 3 | 0,08 | 0,11 |
| 15 | 0,01 | 0,28 |

a) Quel modèle est en **sous-apprentissage** ? Justifiez avec les deux colonnes (biais élevé).
b) Quel modèle est en **sur-apprentissage** ? Justifiez avec l'écart entre les deux colonnes (variance élevée).
c) Quel modèle choisissez-vous et pourquoi ne pas choisir celui qui a la plus petite erreur d'entraînement ?

**A3 (2 pts)** Un jeu de données contient **1200 clients**, dont **10 %** (soit 120) ont résilié leur abonnement (classe « résilié »). On le découpe en entraînement (60 %), validation (20 %) et test (20 %).
a) Combien de lignes dans chaque ensemble ?
b) En découpage **stratifié**, combien de clients « résilié » dans chacun des trois ensembles ?
c) Pourquoi stratifier la classe rare plutôt que de tirer au hasard ?

---

## PARTIE B — Métriques de classification et de régression (8 points)

**B1 (3 pts)** Un modèle de **détection de fraude** sur 200 transactions produit la matrice de confusion suivante (classe positive = « fraude ») :

| | Prédit fraude | Prédit normal |
|---|---|---|
| **Réel fraude** | TP = 18 | FN = 2 |
| **Réel normal** | FP = 12 | TN = 168 |

a) Calculez l'exactitude (*accuracy*), la précision, le rappel et le F1 (détaillez chaque fraction).
b) Si l'on **relève le seuil de décision** (on ne déclare fraude que les scores très élevés), que deviennent la précision et le rappel ? (justifiez par le sort des FP et des FN)
c) Pour la fraude bancaire, privilégieriez-vous la précision ou le rappel ? Justifiez en une phrase.

**B2 (3 pts)** Un classifieur probabiliste renvoie 8 scores, 4 pour des positives (P) et 4 pour des négatives (N) :

| Exemple | P1 | P2 | P3 | P4 | N1 | N2 | N3 | N4 |
|---|---|---|---|---|---|---|---|---|
| Score | 0,9 | 0,8 | 0,55 | 0,4 | 0,7 | 0,5 | 0,3 | 0,2 |

a) Pour chaque seuil `t ∈ {0,9 ; 0,8 ; 0,7 ; 0,55 ; 0,5 ; 0,4 ; 0,3 ; 0,2 ; 0,1}` (on prédit positif si score ≥ t), calculez le couple (FPR, TPR). Reportez les 9 points obtenus sur la courbe ROC (axes quadrillés fournis).
b) Calculez l'**AUC** en comptant les paires (positif, négatif) : sur les 16 paires possibles, combien ont un score positif strictement supérieur au score négatif ? Donnez l'AUC sous forme de fraction puis de décimal.
c) Que signifierait une AUC de 0,5 ? de 1,0 ?

**B3 (2 pts)** Un modèle de régression produit, sur 4 points de test :

| i | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| yᵢ | 3 | 5 | 7 | 9 |
| ŷᵢ | 2 | 6 | 6 | 10 |

a) Calculez la MSE et la MAE.
b) Calculez ȳ, puis le SSE et le SST, puis le R². Que signifie cette valeur (part de variance expliquée) ?

---

## PARTIE C — Préparation des données et fuites (6 points)

**C1 (3 pts)** La colonne « note » vaut `(10, 20, 30, 40, 50)`.
a) Calculez la moyenne μ et l'écart-type σ (σ² = moyenne des carrés des écarts ; σ² = 200).
b) Donnez les valeurs standardisées (z-scores), arrondies à 10⁻², puis vérifiez que leur moyenne vaut 0 et leur écart-type 1.
c) Donnez les valeurs normalisées min-max sur [0, 1]. Quelle information la transformation min-max conserve-t-elle que le z-score ne fixe pas ?

**C2 (3 pts)** Un stagiaire prépare un modèle sur 1200 clients (dont la colonne « âge » a des manquants) et écrit les trois étapes suivantes, **avant tout découpage** :
1. standardisation de toutes les colonnes numériques sur les 1200 lignes ;
2. imputation des âges manquants par la moyenne des âges observés sur les 1200 lignes ;
3. entraînement de 30 modèles et choix du meilleur d'après le score sur l'ensemble de test.

a) Pourquoi l'étape 1 constitue-t-elle une **fuite de données** ? Que faut-il scaler, et avec quels paramètres ?
b) Même question pour l'étape 2.
c) Pourquoi l'étape 3 rend-elle le score de test trompeur ? Quel protocole correct proposer (rôles train / validation / test) ?

---
*Fin du devoir — vérifiez vos réponses avant de rendre.*
