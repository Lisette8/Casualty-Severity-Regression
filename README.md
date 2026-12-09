# Road Safety — Casualty Severity Classification (ML)

Projet de classification binaire (**Serious = 1** vs **Slight = 0**) sur le dataset nettoyé `casualty_clean.csv` (DfT STATS19, cas fatals exclus).

## Structure du projet
- `notebooks/` : 1 notebook `.ipynb` minimaliste et étape par étape par algorithme
  1. `01_KNN_Classification.ipynb` — K-Nearest Neighbors (Cours Chap. 1)
- `scripts/` : versions `.py` autonomes et directement exécutables (pour Zed / terminal)
  1. `01_knn_classification.py` — K-Nearest Neighbors
- `results/` : métriques (`metrics_summary.csv`) et graphiques (`figures/`) générés automatiquement
- `requirements.txt` : dépendances Python

## Exécution rapide (Zed / Terminal)
```bash
python3 scripts/01_knn_classification.py
```

## Dataset
- Source : `~/Downloads/casualty_clean.csv`
- Cible : `is_serious` (`1` si `casualty_severity == 2`, `0` si `casualty_severity == 3`, après suppression de `casualty_severity == 1` Fatal)
