"""
Étape Finale : Comparaison de tous les modèles supervisés (Classification Binaire)
1. Lit results/metrics_summary.csv (métriques, barplots, compromis temps/performance).
2. Trace les courbes ROC et Precision-Recall superposées de tous les modèles
   sur le même jeu de test (style Cours Slide 20), avec le meilleur modèle en évidence.
"""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = RESULTS_DIR / "metrics_summary.csv"


# ==============================================================================
# ÉTAPE 1 : Chargement du tableau récapitulatif
# ==============================================================================
if not SUMMARY_PATH.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {SUMMARY_PATH}. Exécutez d'abord les scripts 01 à 06."
    )

df = pd.read_csv(SUMMARY_PATH)
df_sorted = df.sort_values(by=["ROC_AUC", "Accuracy"], ascending=[False, False]).reset_index(drop=True)

print("\n" + "=" * 95)
print("COMPARAISON FINALE DES MODÈLES (classés par ROC-AUC décroissant)")
print("=" * 95)
print(df_sorted.to_string(index=False))

best_auc_row = df_sorted.iloc[0]
best_acc_row = df.loc[df["Accuracy"].idxmax()]
best_loss_row = df.loc[df["Log_Loss"].idxmin()]
best_f1_row = df.loc[df["F1_Score"].idxmax()]
fastest_pred_row = df.loc[df["Predict_Time_s"].idxmin()]

print("\n--- Champions par critère ---")
print(f"Meilleur ROC-AUC    : {best_auc_row['Model']} ({best_auc_row['ROC_AUC']:.4f})")
print(f"Meilleure Accuracy  : {best_acc_row['Model']} ({best_acc_row['Accuracy']:.4f})")
print(f"Meilleure Log Loss  : {best_loss_row['Model']} ({best_loss_row['Log_Loss']:.4f})")
print(f"Meilleur F1-Score   : {best_f1_row['Model']} ({best_f1_row['F1_Score']:.4f})")
print(f"Prédiction + rapide : {fastest_pred_row['Model']} ({fastest_pred_row['Predict_Time_s']:.4f} s)")


# ==============================================================================
# ÉTAPE 2 : Graphiques comparatifs (Barplots + Compromis Temps/AUC)
# ==============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
order = df_sorted["Model"]

sns.barplot(data=df_sorted, y="Model", x="ROC_AUC", order=order, palette="viridis", ax=axes[0, 0])
axes[0, 0].set_title("ROC-AUC (plus haut = meilleur pouvoir discriminant)")
axes[0, 0].set_xlim(0.45, min(1.0, df_sorted["ROC_AUC"].max() + 0.08))

sns.barplot(data=df_sorted, y="Model", x="Accuracy", order=order, palette="Blues_r", ax=axes[0, 1])
axes[0, 1].set_title("Accuracy sur Test Set")
axes[0, 1].set_xlim(max(0.5, df_sorted["Accuracy"].min() - 0.05), min(1.0, df_sorted["Accuracy"].max() + 0.05))

sns.barplot(data=df_sorted, y="Model", x="Log_Loss", order=order, palette="Reds", ax=axes[1, 0])
axes[1, 0].set_title("Log Loss (plus bas = probabilités mieux calibrées)")

sns.barplot(data=df_sorted, y="Model", x="F1_Score", order=order, palette="Oranges_r", ax=axes[1, 1])
axes[1, 1].set_title("F1-Score (classe Serious = 1 au seuil 0.5)")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "07_final_comparison_metrics.png", dpi=130)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for _, r in df_sorted.iterrows():
    axes[0].scatter(r["Train_Time_s"], r["ROC_AUC"], s=110)
    axes[0].annotate(r["Model"].split(" (")[0], (r["Train_Time_s"], r["ROC_AUC"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
axes[0].set_title("Compromis ROC-AUC vs Temps d'entraînement")
axes[0].set_xlabel("Training Time (s)")
axes[0].set_ylabel("ROC-AUC")

for _, r in df_sorted.iterrows():
    axes[1].scatter(r["Predict_Time_s"], r["ROC_AUC"], s=110)
    axes[1].annotate(r["Model"].split(" (")[0], (r["Predict_Time_s"], r["ROC_AUC"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
axes[1].set_title("Compromis ROC-AUC vs Temps de prédiction")
axes[1].set_xlabel("Prediction Time (s)")
axes[1].set_ylabel("ROC-AUC")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "07_final_comparison_speed_vs_auc.png", dpi=130)
plt.close()


# ==============================================================================
# ÉTAPE 3 : Courbes superposées (ROC & Precision-Recall, style Cours Slide 20)
# ==============================================================================
print("\n[Étape 3] Génération des courbes ROC & Precision-Recall superposées...")

data_path = Path.home() / "Downloads" / "casualty_clean.csv"
raw = pd.read_csv(data_path, low_memory=False)
if raw.shape[1] == 1:
    raw = pd.read_csv(data_path, sep=";", low_memory=False)

raw = raw[raw["casualty_severity"] != 1].copy()
raw["is_serious"] = (raw["casualty_severity"] == 2).astype(int)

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

raw["casualty_type_group"] = raw["casualty_type"].map(casualty_type_map).fillna("Other")
raw["ped_location_group"] = raw["pedestrian_location"].map(ped_loc_map).fillna("other_location")
raw["ped_movement_group"] = raw["pedestrian_movement"].map(ped_mov_map).fillna("stationary_other")
raw["sex_of_casualty"] = raw["sex_of_casualty"].map({1: 0, 2: 1}).fillna(0).astype(int)

cols_to_drop = [
    "casualty_severity", "casualty_adjusted_severity_serious", "casualty_adjusted_severity_slight",
    "casualty_injury_based", "casualty_severity_label",
    "collision_index", "collision_year", "vehicle_reference", "casualty_reference",
    "lsoa_of_casualty", "lsoa_unknown", "age_band_of_casualty",
    "casualty_class_label", "sex_of_casualty_label", "age_band_of_casualty_label", "casualty_type_label",
    "casualty_type", "pedestrian_location", "pedestrian_movement", "type_group",
]
raw = raw.drop(columns=[c for c in cols_to_drop if c in raw.columns])

cat_cols = [
    "casualty_class", "car_passenger", "bus_or_coach_passenger",
    "casualty_type_group", "ped_location_group", "ped_movement_group",
]
raw = pd.get_dummies(raw, columns=[c for c in cat_cols if c in raw.columns], drop_first=True, dtype=int)

X_all = raw.drop(columns=["is_serious"])
y_all = raw["is_serious"]
X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=RANDOM_STATE)

# Jeu de test commun stratifié (30 000 lignes) pour tracer des courbes rapides et comparables
X_te_eval, _, y_te_eval, _ = train_test_split(
    X_te, y_te, train_size=min(30_000, len(X_te)), stratify=y_te, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_tr_scaled = scaler.fit_transform(X_tr)
X_te_eval_scaled = scaler.transform(X_te_eval)

X_tr_knn, _, y_tr_knn, _ = train_test_split(X_tr_scaled, y_tr, train_size=min(80_000, len(X_tr)), stratify=y_tr, random_state=RANDOM_STATE)
X_tr_svm, _, y_tr_svm, _ = train_test_split(X_tr_scaled, y_tr, train_size=min(16_000, len(X_tr)), stratify=y_tr, random_state=RANDOM_STATE)

models_probas = {}

# 1. KNN
knn = KNeighborsClassifier(n_neighbors=11, metric="manhattan", n_jobs=-1)
knn.fit(X_tr_knn, y_tr_knn)
models_probas["KNN (K=11, manhattan)"] = knn.predict_proba(X_te_eval_scaled)[:, 1]

# 2. SVM
svm = SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE)
svm.fit(X_tr_svm, y_tr_svm)
models_probas["SVM (rbf, C=1.0)"] = svm.predict_proba(X_te_eval_scaled)[:, 1]

# 3. Decision Tree
dt = DecisionTreeClassifier(criterion="entropy", max_depth=10, min_samples_leaf=20, random_state=RANDOM_STATE)
dt.fit(X_tr, y_tr)
models_probas["Decision Tree (entropy, depth=10)"] = dt.predict_proba(X_te_eval)[:, 1]

# 4. Bagging
bag = BaggingClassifier(
    estimator=DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=RANDOM_STATE),
    n_estimators=50, n_jobs=-1, random_state=RANDOM_STATE,
)
bag.fit(X_tr, y_tr)
models_probas["Bagging (n=50, depth=10)"] = bag.predict_proba(X_te_eval)[:, 1]

# 5. Random Forest
rf = RandomForestClassifier(
    n_estimators=50, max_depth=10, min_samples_leaf=20,
    max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE,
)
rf.fit(X_tr, y_tr)
models_probas["Random Forest (n=50, depth=10)"] = rf.predict_proba(X_te_eval)[:, 1]

# 6. XGBoost
xgb = XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=4,
    tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=RANDOM_STATE,
)
xgb.fit(X_tr, y_tr)
models_probas["XGBoost (n=200, lr=0.05, depth=4)"] = xgb.predict_proba(X_te_eval)[:, 1]

# Tri des courbes par AUC décroissant pour que la légende mette le meilleur en premier
ranked_curves = sorted(
    models_probas.items(),
    key=lambda kv: roc_auc_score(y_te_eval, kv[1]),
    reverse=True,
)

colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]

# --- Figure A : Courbes ROC superposées (style Cours Slide 20) ---
plt.figure(figsize=(9, 6))
for idx, (name, proba) in enumerate(ranked_curves):
    fpr, tpr, _ = roc_curve(y_te_eval, proba)
    auc_val = roc_auc_score(y_te_eval, proba)
    lw = 2.8 if idx == 0 else (2.1 if idx == 1 else 1.5)
    ls = "-" if idx < 4 else "--"
    label = f"{name} (AUC = {auc_val:.4f})" + ("  ★ MEILLEUR" if idx == 0 else "")
    plt.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=lw, linestyle=ls, label=label)

plt.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Aléatoire / Reference (AUC = 0.50)")
plt.title("Courbes ROC comparées — Tous les modèles (meilleur au-dessus)")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity / Recall)")
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "07_final_roc_curves.png", dpi=140)
plt.close()

# --- Figure B : Courbes Precision-Recall superposées + Courbe de progression ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for idx, (name, proba) in enumerate(ranked_curves):
    prec_c, rec_c, _ = precision_recall_curve(y_te_eval, proba)
    ap_val = average_precision_score(y_te_eval, proba)
    lw = 2.8 if idx == 0 else (2.1 if idx == 1 else 1.5)
    ls = "-" if idx < 4 else "--"
    axes[0].plot(rec_c, prec_c, color=colors[idx % len(colors)], linewidth=lw, linestyle=ls, label=f"{name.split(' (')[0]} (AP = {ap_val:.4f})")

baseline_pos = y_te_eval.mean()
axes[0].axhline(baseline_pos, color="k", linestyle=":", label=f"Baseline aléatoire ({baseline_pos:.2f})")
axes[0].set_title("Courbes Precision-Recall comparées")
axes[0].set_xlabel("Recall (Sensitivity)")
axes[0].set_ylabel("Precision")
axes[0].legend(loc="upper right", fontsize=9)

# Courbe de progression des métriques à travers l'ordre des modèles du projet
short_names = [m.split(" (")[0] for m in df["Model"]]
axes[1].plot(short_names, df["ROC_AUC"], marker="o", linewidth=2.4, color="#d62728", label="ROC-AUC")
axes[1].plot(short_names, df["Accuracy"], marker="s", linewidth=2.0, color="#1f77b4", label="Accuracy")
axes[1].plot(short_names, 1 - df["Log_Loss"], marker="^", linewidth=1.8, linestyle="--", color="#2ca02c", label="1 - Log Loss")
axes[1].set_title("Progression de la performance d'un modèle à l'autre")
axes[1].set_ylabel("Score")
axes[1].tick_params(axis="x", rotation=20)
axes[1].legend(loc="lower right", fontsize=9)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "07_final_pr_and_progression_curves.png", dpi=140)
plt.close()


# ==============================================================================
# ÉTAPE 4 : Décision finale pour l'objectif métier
# ==============================================================================
print("\n" + "=" * 95)
print("DÉCISION FINALE RECOMMANDÉE")
print("=" * 95)
print(
    f"1. Meilleur score pur (ROC-AUC / Accuracy / Log Loss) : {best_auc_row['Model']}\n"
    "2. Remarque clé sur le déséquilibre (~80% Slight / ~20% Serious) :\n"
    "   L'Accuracy seule (~0.80) est trompeuse (ex. SVM prédit 100% Slight avec Recall=0).\n"
    "   Les courbes ROC et Precision-Recall montrent clairement la supériorité de\n"
    "   Bagging et XGBoost au-dessus de KNN, SVM et de l'arbre simple.\n"
    "3. Recommandation production : XGBoost ou Bagging (quasi ex aequo en AUC/Log Loss,\n"
    "   XGBoost étant nettement plus rapide en entraînement et en prédiction sur 644k lignes),\n"
    "   combiné ultérieurement avec une pondération de classe et un seuil ajusté (< 0.5)\n"
    "   pour augmenter la détection des blessés graves (Recall)."
)
print(f"\nGraphiques enregistrés dans : {FIGURES_DIR}")
