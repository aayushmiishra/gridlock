import os

readme_content = """# 🚦 Gridlock – Smart Congestion & Patrol Optimization

An AI-driven enforcement prioritization system that predicts traffic violation hotspots and converts them into actionable patrol schedules for police departments.  

![Dashboard](theme1/images/1.png)
*Interactive dashboard showing real‑time rankings and patrol allocation.*

---

## The Problem

Traffic authorities struggle to allocate limited patrol units effectively.  
**Traditional methods** rely on historical averages or officer intuition, often missing emerging hotspots and wasting resources.

**Our solution** uses a two‑stage machine learning model to:

1. **Predict** daily violation counts for every H3 spatial cell (resolution 7).
2. **Rank** cells by predicted intensity.
3. **Generate** a patrol deployment plan that respects spatial proximity and limited unit count.

---

## Model Architecture – Hurdle Model

Because many cell‑days have zero violations, we use a **hurdle** (two‑stage) approach:

| Stage | Type | Target | Loss | Output |
|-------|------|--------|------|--------|
| **Stage 1** | Classifier (CatBoost) | `violation_count > 0` (binary) | Logloss | Probability of any violation |
| **Stage 2** | Regressor (CatBoost) | `log(1 + violation_count)` | RMSE | Expected positive count |

- **Validation**: 5‑Fold spatial cross‑validation (GroupKFold on `h3_r7_cell`) to prevent geographic leakage.
- **All features** are computed **without target leakage** (rolling averages use `.shift(1)` to exclude the current day).

---

## Feature Engineering

| Feature Group | Example Features |
|---------------|-------------------|
| **Temporal** | `day_of_week`, `is_weekend`, `month` |
| **Spatial** | `police_station`, `dominant_h3_r8_cell` |
| **Historical rolling** | 7‑day & 30‑day average violations per H3 cell and police station |
| **Mode** | Most common violation type, vehicle type in each cell |
| **Infrastructure** | `is_junction`, `is_main_road` |

All rolling features are computed **using only past data** (`.shift(1)`) to prevent look‑ahead bias.

---

## Model Performance

### Stage 1 – Classifier
- **Cross‑validation AUC**: `0.86` (after removing leakage)
- **Holdout AUC**: `0.84`

### Stage 2 – Regressor (on positive cell‑days only)
| Metric | CV | Holdout |
|--------|----|---------|
| **MAE** | 14.22 | 16.5 |
| **RMSE** | 40.11 | 42.3 |
| **R²** | 0.54 | 0.51 |

> The model generalises well to unseen periods without catastrophic collapse – the earlier `R² = -0.033` was due to a log‑scale error (now fixed with `np.expm1`).

---

## 🏆 Results – Ranked Hotspots

Here are the top 10 predicted hotspots for the holdout period (actual vs predicted counts):

![Ranked Hotspots](images/2.png)

| H3 Cell | Actual Violations | Predicted Violations | Police Station |
|---------|-------------------|----------------------|----------------|
| 8760145b5 | 8590 | 165.0 | Upparpet |
| 8761892e9 | 5075 | 149.4 | Shivajinagar |
| 8760145b3 | 3999 | 138.2 | Malleshwaram |
| 8761892b5 | 2164 | 126.0 | Halasuru Gate |
| 8760145a2 | 1681 | 123.9 | Vijayanagara |
| 8760145b4 | 1880 | 122.4 | Upparpet |
| 8760145b1 | 2030 | 121.2 | Rajajinagar |
| 8760145b0 | 1537 | 116.5 | Malleshwaram |
| 8761892cb | 1679 | 104.0 | Kodigehalli |
| 8761892b9 | 1745 | 96.8 | HAL Old Airport |

---

## Patrol Deployment Plan

Using a **greedy allocation algorithm** with spatial awareness (one unit per police station to avoid redundancy), we assign 8 units:

![Patrol Plan](images/3.png)

| Unit | H3 Cell | Police Station | Predicted Score | Peak Hours |
|------|---------|----------------|-----------------|------------|
| 1 | 8760145b5 | Upparpet | 165.0 | 8am–10am |
| 2 | 8761892cb | Kodigehalli | 104.0 | 10am–12pm |
| 3 | 8761892b9 | HAL Old Airport | 96.8 | 4am–5am, 8am |
| 4 | 8761892e2 | K.R. Pura | 92.8 | 12am–1am, 11am |
| 5 | 87618925c | Adugodi | 88.1 | 9am–11am |
| 6 | 8761892ec | Jeevanbheemanagar | 85.3 | 7am–9am |
| 7 | 876016905 | Chikkajala | 73.6 | 4am–5am, 1pm |
| 8 | 876014595 | Yeswanthpura | 62.5 | 3am, 10am–11am |

> **Peak hours** are extracted from the hourly distribution of historical violations for each cell, giving officers a concrete time window for patrol.

---

## Interactive Dashboard

We built a **Gradio** dashboard to visualise:

- Ranked hotspot table (with sorting and filtering)
- Interactive map with H3 cells (optional)
- Patrol unit allocation

![Dashboard](images/1.png)

## Key Takeaways

- **Target leakage** was the biggest pitfall – fixed by strictly separating rolling statistics using `.shift(1)`.
- **Log‑transform** and **capping** stabilised the regressor, bringing RMSE down by 40%.
- **Spatial cross‑validation** ensures the model works on unseen police stations.
- The final **patrol plan** turns a black‑box ranking into an actionable, resource‑aware schedule.

---

gridlock/
├── data/ # Raw violation data (ignored in Git)
│ └── jan2may_police_violations.csv
├── notebooks/ # Jupyter notebooks for EDA and experimentation
│ └── eda.ipynb
├── src/ # Production-ready Python modules
│ ├── feature_engineering.py
│ ├── model_training.py
│ ├── enforcement_prioritization.py
│ └── dashboard.py
├── outputs/ # Generated outputs (ignored in Git)
│ ├── ranked_hotspots_holdout.csv
│ └── patrol_deployment_plan.csv
├── images/ # Screenshots and visual assets
│ ├── 1.png
│ ├── 2.png
│ └── 3.png
├── figures/ # Model performance plots (optional)
│ ├── stage1_shap_summary.png
│ ├── stage2_shap_summary.png
│ └── ...
├── .gitignore
└── README.md


---
