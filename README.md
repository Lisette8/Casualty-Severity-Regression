# Road Safety — Casualty Severity Classification (ML)

Projet de classification binaire (**Serious = 1** vs **Slight = 0**) sur le dataset nettoyé `casualty_clean.csv` (DfT STATS19, cas fatals exclus).

## Structure du projet
- `notebooks/` : 1 notebook `.ipynb` minimaliste et étape par étape par algorithme + comparaison finale
  1. `01_KNN_Classification.ipynb` — K-Nearest Neighbors (Cours Chap. 1)
  2. `02_SVM_Classification.ipynb` — Support Vector Machine (Cours Chap. 1)
  3. `03_Decision_Tree_Classification.ipynb` — Decision Tree
  4. `04_Bagging_Classification.ipynb` — Bagging (Bootstrap Aggregating)
  5. `05_Random_Forest_Classification.ipynb` — Random Forest
  6. `06_XGBoost_Classification.ipynb` — Boosting / XGBoost
  7. `07_Final_Comparison.ipynb` — Comparaison finale & décision
- `scripts/` : versions `.py` autonomes et directement exécutables (pour Zed / terminal)
  1. `01_knn_classification.py` — K-Nearest Neighbors
  2. `02_svm_classification.py` — Support Vector Machine
  3. `03_decision_tree_classification.py` — Decision Tree
  4. `04_bagging_classification.py` — Bagging
  5. `05_random_forest_classification.py` — Random Forest
  6. `06_xgboost_classification.py` — Boosting / XGBoost
  7. `07_final_comparison.py` — Comparaison finale & décision
- `results/` : métriques (`metrics_summary.csv`) et graphiques (`figures/`) générés automatiquement
- `requirements.txt` : dépendances Python

## Exécution rapide (Zed / Terminal)
```bash
python3 scripts/01_knn_classification.py
python3 scripts/02_svm_classification.py
python3 scripts/03_decision_tree_classification.py
python3 scripts/04_bagging_classification.py
python3 scripts/05_random_forest_classification.py
python3 scripts/06_xgboost_classification.py
python3 scripts/07_final_comparison.py
```

## Dataset
- Source : `~/Downloads/casualty_clean.csv`
- Cible : `is_serious` (`1` si `casualty_severity == 2`, `0` si `casualty_severity == 3`, après suppression de `casualty_severity == 1` Fatal)
