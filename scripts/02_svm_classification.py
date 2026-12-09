"""
Modèle 2 : Support Vector Machine (SVM) — Classification Binaire
Objectif ML : Prédire la gravité d'une victime (Serious = 1 vs Slight = 0)
à partir du dataset déjà nettoyé (~/Downloads/casualty_clean.csv).
Référence cours : Chapter 1: Supervised Learning — Classification (Slides 34–68)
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

RANDOM_STATE = 42
# Remarque (Cours Slide 68) : "When data is too voluminous, SVMs tend to drop in performance."
# Les SVM à noyau ont une complexité O(n^2 à n^3). Un échantillon stratifié de 20 000 lignes
# permet de comparer rapidement les noyaux (linear, rbf, poly, sigmoid) en quelques secondes.
SAMPLE_SIZE = 20_000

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

# Sous-échantillonnage stratifié adapté aux SVM à noyaux (Slide 68)
if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(df):
    df, _ = train_test_split(df, train_size=SAMPLE_SIZE, stratify=df["is_serious"], random_state=RANDOM_STATE)

X = df.drop(columns=["is_serious"])
y = df["is_serious"]

print(f"Dataset utilisé : {X.shape[0]:,} lignes x {X.shape[1]} features")
print(f"Répartition cible : Serious (1) = {y.mean()*100:.2f}% | Slight (0) = {(1-y.mean())*100:.2f}%")

# Train-Test Split (80% / 20% stratifié) + Standardisation (indispensable pour SVM)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print(f"Train : {X_train_scaled.shape[0]:,} lignes | Test : {X_test_scaled.shape[0]:,} lignes")


# ==============================================================================
# ÉTAPE 2 : Choix du noyau (Kernel Trick) et de C (Validation Croisée 5-Fold)
# ==============================================================================
print("\n[Étape 2] Validation croisée 5-Fold : comparaison des noyaux et de C...")

cv_size = min(8_000, len(X_train_scaled))
X_cv, _, y_cv, _ = train_test_split(
    X_train_scaled, y_train, train_size=cv_size, stratify=y_train, random_state=RANDOM_STATE
)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# 2.1 Comparaison des 4 noyaux du cours (Slide 59-60)
kernels = ["linear", "rbf", "poly", "sigmoid"]
kernel_results = []
for k in kernels:
    svm = SVC(kernel=k, C=1.0, random_state=RANDOM_STATE)
    scores = cross_val_score(svm, X_cv, y_cv, cv=cv, scoring="accuracy", n_jobs=-1)
    kernel_results.append({
        "kernel": k,
        "cv_accuracy_mean": scores.mean(),
        "cv_accuracy_std": scores.std(),
    })
    print(f"kernel={k:<7} (C=1.0) | CV Accuracy = {scores.mean():.4f} +/- {scores.std():.4f}")

kernel_df = pd.DataFrame(kernel_results)
best_kernel = kernel_df.loc[kernel_df["cv_accuracy_mean"].idxmax(), "kernel"]

# 2.2 Ajustement du paramètre de régularisation C (Slide 52) sur le meilleur noyau
c_values = [0.1, 1.0, 10.0]
c_results = []
print(f"\nTuning de C pour le meilleur noyau ({best_kernel}) :")
for c in c_values:
    svm = SVC(kernel=best_kernel, C=c, random_state=RANDOM_STATE)
    scores = cross_val_score(svm, X_cv, y_cv, cv=cv, scoring="accuracy", n_jobs=-1)
    c_results.append({
        "C": c,
        "cv_accuracy_mean": scores.mean(),
        "cv_accuracy_std": scores.std(),
    })
    print(f"C={c:<4} | CV Accuracy = {scores.mean():.4f} +/- {scores.std():.4f}")

c_df = pd.DataFrame(c_results)
best_c = float(c_df.loc[c_df["cv_accuracy_mean"].idxmax(), "C"])
print(f"\nMeilleurs paramètres CV : kernel = '{best_kernel}', C = {best_c}")

# Graphique comparaison des noyaux et de C
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(kernel_df["kernel"], kernel_df["cv_accuracy_mean"], color="steelblue")
axes[0].set_title("Validation Accuracy par noyau (C=1.0)")
axes[0].set_ylabel("CV Accuracy")
axes[0].set_ylim(max(0.5, kernel_df["cv_accuracy_mean"].min() - 0.05), 1.0)

axes[1].plot([str(c) for c in c_df["C"]], c_df["cv_accuracy_mean"], marker="o", color="darkorange")
axes[1].set_title(f"Tuning de C (kernel='{best_kernel}')")
axes[1].set_xlabel("Paramètre C")
axes[1].set_ylabel("CV Accuracy")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "02_svm_cv_selection.png", dpi=120)
plt.close()


# ==============================================================================
# ÉTAPE 3 : Entraînement final & Évaluation sur le Test Set
# ==============================================================================
print("\n[Étape 3] Entraînement et évaluation sur le Test Set...")

# probability=True active la calibration de Platt pour obtenir predict_proba (Log Loss & ROC)
best_svm = SVC(kernel=best_kernel, C=best_c, probability=True, random_state=RANDOM_STATE)

t0 = time.perf_counter()
best_svm.fit(X_train_scaled, y_train)
train_time = time.perf_counter() - t0

t1 = time.perf_counter()
y_pred = best_svm.predict(X_test_scaled)
y_proba = best_svm.predict_proba(X_test_scaled)[:, 1]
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
print(f"RÉSULTATS TEST — SVM (kernel={best_kernel}, C={best_c})")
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
axes[0].set_title(f"Matrice de confusion — SVM ({best_kernel}, C={best_c})")
axes[0].set_xlabel("Valeur prédite")
axes[0].set_ylabel("Valeur réelle")

fpr, tpr, _ = roc_curve(y_test, y_proba)
axes[1].plot(fpr, tpr, label=f"SVM (AUC = {roc_auc:.4f})")
axes[1].plot([0, 1], [0, 1], "k--", label="Aléatoire (AUC = 0.50)")
axes[1].set_title("Courbe ROC — SVM")
axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].legend()

plt.tight_layout()
plt.savefig(FIGURES_DIR / "02_svm_evaluation.png", dpi=120)
plt.close()

# Sauvegarde des métriques pour la comparaison finale
summary_path = RESULTS_DIR / "metrics_summary.csv"
row = pd.DataFrame([{
    "Model": f"SVM ({best_kernel}, C={best_c})",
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
    existing = existing[~existing["Model"].str.startswith("SVM")]
    pd.concat([existing, row], ignore_index=True).to_csv(summary_path, index=False)
else:
    row.to_csv(summary_path, index=False)

print(f"\nGraphiques sauvegardés dans : {FIGURES_DIR}")
print(f"Métriques sauvegardées dans : {summary_path}")


# ==============================================================================
# ÉTAPE 4 : Hypothèses d'amélioration pour SVM (pistes théoriques uniquement)
# ==============================================================================
# 1. Gestion du déséquilibre de classes :
#    Utiliser class_weight="balanced" dans SVC afin de pénaliser davantage les
#    faux négatifs sur la classe minoritaire Serious (1), puis optimiser le seuil.
# 2. Grille fine (C, gamma, degree) :
#    Pour RBF, explorer conjointement C et gamma (ex. [0.01, 0.1, 'scale', 1]) ;
#    pour Poly, tester degree in [2, 3, 4].
# 3. Passage à l'échelle sur ~644k lignes (Slide 68) :
#    SVC à noyau ne passe pas à l'échelle sur >100k lignes. On pourrait utiliser
#    LinearSVC / SGDClassifier(loss="hinge") ou une approximation de noyau (Nystroem)
#    pour exploiter l'ensemble du dataset.
# 4. Sélection de variables :
#    Éliminer les colonnes OHE peu informatives (régularisation L1 ou sélection
#    statistique) pour réduire le bruit autour de l'hyperplan séparateur.
# 5. Enrichissement métier :
#    Joindre les données Collision/Vehicle (vitesse limite, météo, type de route)
#    pour renforcer la séparabilité des cas graves.
