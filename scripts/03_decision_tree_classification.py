"""
Modèle 3 : Decision Tree (Arbre de Décision) — Classification Binaire
Objectif ML : Prédire la gravité d'une victime (Serious = 1 vs Slight = 0)
à partir du dataset déjà nettoyé (~/Downloads/casualty_clean.csv).
"""

import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

RANDOM_STATE = 42
# Les arbres de décision sont très rapides : None utilise 100% des ~644k lignes.
SAMPLE_SIZE = None

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# ÉTAPE 1 : Chargement & Préparation minimale des features
# ==============================================================================
print("\n[Étape 1] Chargement et préparation minimale...")

data_path = Path.home() / "Downloads" / "casualty_clean.csv"
df = pd.read_csv(data_path, low_memory=False)
if df.shape[1] == 1:
    df = pd.read_csv(data_path, sep=";", low_memory=False)

# Filtrer les cas Fatal (1) et définir la cible binaire : Serious (2 -> 1) vs Slight (3 -> 0)
df = df[df["casualty_severity"] != 1].copy()
df["is_serious"] = (df["casualty_severity"] == 2).astype(int)

# Regroupement minimal des catégories
casualty_type_map = {
    0: "Pedestrian", 1: "Cyclist",
    2: "Motorcycle", 3: "Motorcycle", 4: "Motorcycle", 5: "Motorcycle", 23: "Motorcycle", 97: "Motorcycle",
    9: "Car", 8: "Taxi", 10: "Bus_Coach", 11: "Bus_Coach",
    19: "Van_Goods", 20: "Van_Goods", 21: "Van_Goods", 98: "Van_Goods",
    16: "Other", 17: "Other", 18: "Other", 22: "Other", 33: "Other", 90: "Other",
}
ped_loc_map = {
    0: "not_pedestrian",
    1: "in_carriageway", 2: "in_carriageway", 3: "in_carriageway", 7: "in_carriageway",
    4: "on_footway_verge", 8: "on_footway_verge",
    5: "at_crossing", 6: "at_crossing", 9: "other_location", 10: "other_location",
}
ped_mov_map = {
    0: "not_pedestrian",
    1: "crossing", 2: "crossing", 3: "crossing", 4: "crossing", 5: "crossing",
    6: "walking_in_road", 7: "walking_in_road", 8: "stationary_other", 9: "stationary_other",
}

df["casualty_type_group"] = df["casualty_type"].map(casualty_type_map).fillna("Other")
df["ped_location_group"] = df["pedestrian_location"].map(ped_loc_map).fillna("other_location")
df["ped_movement_group"] = df["pedestrian_movement"].map(ped_mov_map).fillna("stationary_other")
df["sex_of_casualty"] = df["sex_of_casualty"].map({1: 0, 2: 1}).fillna(0).astype(int)

cols_to_drop = [
    "casualty_severity", "casualty_adjusted_severity_serious", "casualty_adjusted_severity_slight",
    "casualty_injury_based", "casualty_severity_label",
    "collision_index", "collision_year", "vehicle_reference", "casualty_reference",
    "lsoa_of_casualty", "lsoa_unknown", "age_band_of_casualty",
    "casualty_class_label", "sex_of_casualty_label", "age_band_of_casualty_label", "casualty_type_label",
    "casualty_type", "pedestrian_location", "pedestrian_movement", "type_group",
]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

cat_cols = [
    "casualty_class", "car_passenger", "bus_or_coach_passenger",
    "casualty_type_group", "ped_location_group", "ped_movement_group",
]
df = pd.get_dummies(df, columns=[c for c in cat_cols if c in df.columns], drop_first=True, dtype=int)

if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(df):
    df, _ = train_test_split(df, train_size=SAMPLE_SIZE, stratify=df["is_serious"], random_state=RANDOM_STATE)

X = df.drop(columns=["is_serious"])
y = df["is_serious"]

print(f"Dataset utilisé : {X.shape[0]:,} lignes x {X.shape[1]} features")
print(f"Répartition cible : Serious (1) = {y.mean()*100:.2f}% | Slight (0) = {(1-y.mean())*100:.2f}%")

# Train-Test Split (80% / 20% stratifié) — pas besoin de StandardScaler pour un arbre
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"Train : {X_train.shape[0]:,} lignes | Test : {X_test.shape[0]:,} lignes")


# ==============================================================================
# ÉTAPE 2 : Choix du critère et de max_depth (Validation Croisée 5-Fold)
# ==============================================================================
print("\n[Étape 2] Validation croisée 5-Fold pour choisir criterion et max_depth...")

cv_size = min(100_000, len(X_train))
X_cv, _, y_cv, _ = train_test_split(
    X_train, y_train, train_size=cv_size, stratify=y_train, random_state=RANDOM_STATE
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
criteria = ["gini", "entropy"]
depths = [3, 5, 7, 10, 15, None]

cv_results = []
for crit in criteria:
    for d in depths:
        dt = DecisionTreeClassifier(criterion=crit, max_depth=d, min_samples_leaf=20, random_state=RANDOM_STATE)
        scores = cross_val_score(dt, X_cv, y_cv, cv=cv, scoring="accuracy", n_jobs=-1)
        cv_results.append({
            "criterion": crit,
            "max_depth": "None" if d is None else str(d),
            "depth_val": d,
            "cv_accuracy_mean": scores.mean(),
            "cv_accuracy_std": scores.std(),
        })
        print(f"criterion={crit:<7} | max_depth={str(d):<4} | CV Accuracy = {scores.mean():.4f} +/- {scores.std():.4f}")

cv_df = pd.DataFrame(cv_results)
best_row = cv_df.loc[cv_df["cv_accuracy_mean"].idxmax()]
best_crit = best_row["criterion"]
best_depth = None if best_row["max_depth"] == "None" else int(best_row["max_depth"])
print(f"\nMeilleurs paramètres CV : criterion='{best_crit}', max_depth={best_depth} (Accuracy = {best_row['cv_accuracy_mean']:.4f})")

# Graphique CV Accuracy selon max_depth
plt.figure(figsize=(8, 4))
for crit in criteria:
    sub = cv_df[cv_df["criterion"] == crit]
    plt.plot(sub["max_depth"], sub["cv_accuracy_mean"], marker="o", label=f"Critère {crit}")
plt.title("Choix de max_depth par Validation Croisée (5-Fold)")
plt.xlabel("Profondeur maximale (max_depth)")
plt.ylabel("Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "03_dt_cv_depth_selection.png", dpi=120)
plt.close()


# ==============================================================================
# ÉTAPE 3 : Entraînement final & Évaluation sur le Test Set
# ==============================================================================
print("\n[Étape 3] Entraînement et évaluation sur le Test Set...")

best_dt = DecisionTreeClassifier(
    criterion=best_crit,
    max_depth=best_depth,
    min_samples_leaf=20,
    random_state=RANDOM_STATE,
)

t0 = time.perf_counter()
best_dt.fit(X_train, y_train)
train_time = time.perf_counter() - t0

t1 = time.perf_counter()
y_pred = best_dt.predict(X_test)
y_proba = best_dt.predict_proba(X_test)[:, 1]
predict_time = time.perf_counter() - t1

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)
loss = log_loss(y_test, y_proba)

print("=" * 55)
print(f"RÉSULTATS TEST — Decision Tree ({best_crit}, depth={best_depth})")
print("=" * 55)
print(f"Accuracy          : {accuracy:.4f}")
print(f"Log Loss          : {loss:.4f}")
print(f"Precision         : {precision:.4f}")
print(f"Recall (Sensit.)  : {recall:.4f}")
print(f"Specificity       : {specificity:.4f}")
print(f"F1-Score          : {f1:.4f}")
print(f"ROC-AUC           : {roc_auc:.4f}")
print(f"Training time     : {train_time:.4f} s")
print(f"Prediction time   : {predict_time:.4f} s")
print(f"Confusion Matrix  : TN={tn:,} | FP={fp:,} | FN={fn:,} | TP={tp:,}")

# Top 10 des variables les plus importantes
importances = pd.Series(best_dt.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
print("\nTop 10 des features les plus importantes :")
for feat, imp in importances.items():
    print(f"  {feat:<38} : {imp:.4f}")

# Matrice de confusion + Courbe ROC + Importance des features
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
sns.heatmap(
    cm, annot=True, fmt=",d", cmap="Blues", ax=axes[0],
    xticklabels=["Slight (0)", "Serious (1)"],
    yticklabels=["Slight (0)", "Serious (1)"],
)
axes[0].set_title(f"Matrice de confusion — DT (depth={best_depth})")
axes[0].set_xlabel("Valeur prédite")
axes[0].set_ylabel("Valeur réelle")

fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[1].plot(fpr, tpr, label=f"Decision Tree (AUC = {roc_auc:.4f})")
axes[1].plot([0, 1], [0, 1], "k--", label="Aléatoire (AUC = 0.50)")
axes[1].set_title("Courbe ROC — Decision Tree")
axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].legend()

importances.sort_values().plot(kind="barh", ax=axes[2], color="teal")
axes[2].set_title("Top 10 Feature Importances")
axes[2].set_xlabel("Importance")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "03_dt_evaluation.png", dpi=120)
plt.close()

# Visualisation de l'arbre de décision lui-même (3 premiers niveaux pour rester lisible)
plt.figure(figsize=(20, 10))
plot_tree(
    best_dt,
    max_depth=3,
    feature_names=list(X.columns),
    class_names=["Slight", "Serious"],
    filled=True,
    rounded=True,
    proportion=True,
    fontsize=9,
)
plt.title(f"Structure du Decision Tree (3 premiers niveaux — critère={best_crit}, depth={best_depth})")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "03_dt_tree_structure.png", dpi=150)
plt.close()

# Sauvegarde des métriques pour la comparaison finale
summary_path = RESULTS_DIR / "metrics_summary.csv"
row = pd.DataFrame([{
    "Model": f"Decision Tree ({best_crit}, depth={best_depth})",
    "Accuracy": round(accuracy, 4),
    "Log_Loss": round(loss, 4),
    "Precision": round(precision, 4),
    "Recall": round(recall, 4),
    "Specificity": round(specificity, 4),
    "F1_Score": round(f1, 4),
    "ROC_AUC": round(roc_auc, 4),
    "Train_Time_s": round(train_time, 4),
    "Predict_Time_s": round(predict_time, 4),
}])

if summary_path.exists():
    existing = pd.read_csv(summary_path)
    existing = existing[~existing["Model"].str.startswith("Decision Tree")]
    pd.concat([existing, row], ignore_index=True).to_csv(summary_path, index=False)
else:
    row.to_csv(summary_path, index=False)

print(f"\nGraphiques sauvegardés dans : {FIGURES_DIR}")
print(f"Métriques sauvegardées dans : {summary_path}")


# ==============================================================================
# ÉTAPE 4 : Hypothèses d'amélioration pour Decision Tree (pistes théoriques uniquement)
# ==============================================================================
# 1. Élagage (Cost-Complexity Pruning, ccp_alpha) :
#    Optimiser ccp_alpha afin d'élaguer les feuilles peu discriminantes et limiter
#    le surapprentissage sur les branches profondes.
# 2. Gestion du déséquilibre de classes :
#    Tester class_weight="balanced" et ajuster le seuil de décision pour augmenter
#    le Recall sur la classe minoritaire Serious (1).
# 3. Régularisation structurelle fine :
#    Explorer conjointement min_samples_split, min_samples_leaf et max_leaf_nodes
#    pour obtenir des probabilités mieux calibrées (réduire le Log Loss).
# 4. Méthodes d'ensemble (prochaines étapes) :
#    Un arbre seul a une forte variance ; l'agréger via Bagging, Random Forest ou
#    Boosting (XGBoost) améliore nettement la stabilité et l'AUC.
# 5. Enrichissement métier :
#    Ajouter les variables de la table Collisions/Vehicles (vitesse limite, météo,
#    type de route) pour offrir des règles de séparation plus informatives.
