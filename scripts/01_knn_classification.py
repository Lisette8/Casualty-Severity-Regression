"""
Modèle 1 : K-Nearest Neighbors (KNN) — Classification Binaire
Objectif ML : Prédire la gravité d'une victime (Serious = 1 vs Slight = 0)
à partir du dataset déjà nettoyé (~/Downloads/casualty_clean.csv).
Référence cours : Chapter 1: Supervised Learning — Classification
"""

import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Permet l'exécution directe depuis le terminal / Zed sans bloquer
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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

RANDOM_STATE = 42
# Remarque (Cours Slide 33) : KNN garde tout le train en mémoire pour calculer les distances.
# Mettre SAMPLE_SIZE = None pour exécuter sur 100% des lignes (~644k), ou garder 100_000 pour un test rapide.
SAMPLE_SIZE = 100_000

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

# Regroupement minimal des catégories (aligné avec le notebook Data Prep)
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

# Suppression des colonnes leakage, IDs, redondances et labels texte
cols_to_drop = [
    "casualty_severity", "casualty_adjusted_severity_serious", "casualty_adjusted_severity_slight",
    "casualty_injury_based", "casualty_severity_label",
    "collision_index", "collision_year", "vehicle_reference", "casualty_reference",
    "lsoa_of_casualty", "lsoa_unknown", "age_band_of_casualty",
    "casualty_class_label", "sex_of_casualty_label", "age_band_of_casualty_label", "casualty_type_label",
    "casualty_type", "pedestrian_location", "pedestrian_movement", "type_group",
]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# One-Hot Encoding des variables nominales
cat_cols = [
    "casualty_class", "car_passenger", "bus_or_coach_passenger",
    "casualty_type_group", "ped_location_group", "ped_movement_group",
]
df = pd.get_dummies(df, columns=[c for c in cat_cols if c in df.columns], drop_first=True, dtype=int)

# Sous-échantillonnage stratifié optionnel (pour exécution rapide de KNN)
if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(df):
    df, _ = train_test_split(df, train_size=SAMPLE_SIZE, stratify=df["is_serious"], random_state=RANDOM_STATE)

X = df.drop(columns=["is_serious"])
y = df["is_serious"]

print(f"Dataset utilisé : {X.shape[0]:,} lignes x {X.shape[1]} features")
print(f"Répartition cible : Serious (1) = {y.mean()*100:.2f}% | Slight (0) = {(1-y.mean())*100:.2f}%")

# Train-Test Split (80% / 20% stratifié) + Standardisation (fit sur train uniquement)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"Train : {X_train_scaled.shape[0]:,} lignes | Test : {X_test_scaled.shape[0]:,} lignes")


# ==============================================================================
# ÉTAPE 2 : Choix optimal de K et de la distance (Validation Croisée 5-Fold)
# ==============================================================================
print("\n[Étape 2] Validation croisée 5-Fold pour choisir K et la distance...")

cv_size = min(25_000, len(X_train_scaled))
X_cv, _, y_cv, _ = train_test_split(
    X_train_scaled, y_train, train_size=cv_size, stratify=y_train, random_state=RANDOM_STATE
)

k_values = [3, 5, 7, 9, 11]
metrics = ["euclidean", "manhattan"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_results = []
for m in metrics:
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k, metric=m, n_jobs=-1)
        scores = cross_val_score(knn, X_cv, y_cv, cv=cv, scoring="accuracy", n_jobs=-1)
        cv_results.append({
            "metric": m,
            "K": k,
            "cv_accuracy_mean": scores.mean(),
            "cv_accuracy_std": scores.std(),
        })
        print(f"metric={m:<9} | K={k:>2} | CV Accuracy = {scores.mean():.4f} +/- {scores.std():.4f}")

cv_df = pd.DataFrame(cv_results)
best_row = cv_df.loc[cv_df["cv_accuracy_mean"].idxmax()]
best_k = int(best_row["K"])
best_metric = best_row["metric"]
print(f"\nMeilleurs paramètres CV : K = {best_k}, metric = {best_metric} (Accuracy = {best_row['cv_accuracy_mean']:.4f})")

# Graphique Validation Accuracy vs K (Cours Slide 32)
plt.figure(figsize=(8, 4))
for m in metrics:
    sub = cv_df[cv_df["metric"] == m]
    plt.plot(sub["K"], sub["cv_accuracy_mean"], marker="o", label=f"Distance {m.capitalize()}")
plt.title("Choix de K optimal par Validation Croisée (5-Fold)")
plt.xlabel("Nombre de voisins (K)")
plt.ylabel("Validation Accuracy")
plt.xticks(k_values)
plt.legend()
plt.tight_layout()
cv_plot_path = FIGURES_DIR / "01_knn_cv_k_selection.png"
plt.savefig(cv_plot_path, dpi=120)
plt.close()


# ==============================================================================
# ÉTAPE 3 : Entraînement final & Évaluation sur le Test Set
# ==============================================================================
print("\n[Étape 3] Entraînement et évaluation sur le Test Set...")

best_knn = KNeighborsClassifier(n_neighbors=best_k, metric=best_metric, n_jobs=-1)

t0 = time.perf_counter()
best_knn.fit(X_train_scaled, y_train)
train_time = time.perf_counter() - t0

t1 = time.perf_counter()
y_pred = best_knn.predict(X_test_scaled)
y_proba = best_knn.predict_proba(X_test_scaled)[:, 1]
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
print(f"RÉSULTATS TEST — KNN (K={best_k}, metric={best_metric})")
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

# Matrice de confusion + Courbe ROC
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.heatmap(
    cm, annot=True, fmt=",d", cmap="Blues", ax=axes[0],
    xticklabels=["Slight (0)", "Serious (1)"],
    yticklabels=["Slight (0)", "Serious (1)"],
)
axes[0].set_title(f"Matrice de confusion — KNN (K={best_k})")
axes[0].set_xlabel("Valeur prédite")
axes[0].set_ylabel("Valeur réelle")

fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[1].plot(fpr, tpr, label=f"KNN (AUC = {roc_auc:.4f})")
axes[1].plot([0, 1], [0, 1], "k--", label="Aléatoire (AUC = 0.50)")
axes[1].set_title("Courbe ROC — KNN")
axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].legend()

plt.tight_layout()
eval_plot_path = FIGURES_DIR / "01_knn_evaluation.png"
plt.savefig(eval_plot_path, dpi=120)
plt.close()

# Sauvegarde des métriques pour la comparaison finale
summary_path = RESULTS_DIR / "metrics_summary.csv"
row = pd.DataFrame([{
    "Model": f"KNN (K={best_k}, {best_metric})",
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
    existing = existing[~existing["Model"].str.startswith("KNN")]
    pd.concat([existing, row], ignore_index=True).to_csv(summary_path, index=False)
else:
    row.to_csv(summary_path, index=False)

print(f"\nGraphiques sauvegardés dans : {FIGURES_DIR}")
print(f"Métriques sauvegardées dans : {summary_path}")


# ==============================================================================
# ÉTAPE 4 : Hypothèses d'amélioration pour KNN (pistes théoriques uniquement)
# ==============================================================================
# 1. Traitement du déséquilibre de classes (Imbalanced Data, Slide 33) :
#    La classe Serious (1) étant minoritaire, on pourrait tester weights="distance",
#    ajuster le seuil de décision (au lieu de 0.5) ou appliquer un rééchantillonnage
#    (SMOTE / undersampling) sur le train uniquement.
# 2. Pondération et sélection des variables :
#    Après One-Hot Encoding (~25 colonnes binaires pour 2 continues), la sélection
#    de variables réduirait la malédiction de la dimensionnalité sur les distances.
# 3. Élargissement de la grille :
#    Tester K plus grand (15, 21, 31) pour réduire la variance, ainsi que des distances
#    adaptées aux variables binaires (Hamming / Jaccard).
# 4. Passage à l'échelle :
#    Évaluer sur l'intégralité des ~644k lignes (SAMPLE_SIZE = None) avec indexation
#    spatiale (kd_tree / ball_tree) ou recherche approximative (ANN).
# 5. Enrichissement métier :
#    Ajouter les variables de la table Collisions/Vehicles (vitesse limite, météo, route).
