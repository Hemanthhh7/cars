# Fuel economy: statistics, line fitting and k-means clustering

Report for the Applied Data Science module (clustering and fitting assignment).
Dataset: Auto MPG (UCI), 398 cars, via the seaborn-data mirror (`data/mpg.csv`).

## Structure
- `src/data.py` – loading and cleaning (duplicates, missing horsepower)
- `src/analysis.py` – statistics, `curve_fit` line fits (linear and inverse), correlation heatmap, elbow/silhouette, k-means; writes `figures/` and `results.json`
- `src/build_report.py` – builds `report/report.pdf` (3 pages) from `results.json`, so every number in the text comes from the code
- `report/report.pdf` – final report

## Reproduce
```bash
pip install -r requirements.txt
cd src
python analysis.py
python build_report.py
```
Random seeds are fixed (`random_state=42`), so results are reproducible.
