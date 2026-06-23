# Gridlock – Smart Congestion & Patrol Optimization

An AI-driven enforcement prioritization system that predicts traffic violation hotspots and converts them into actionable patrol schedules for police departments.  

![Dashboard](theme1/images/1.png)
*Interactive dashboard showing real‑time rankings and patrol allocation.*

---

## ⚡ Quick Start & Run Instructions

Follow these steps to set up and run the project locally.

### Prerequisites
Make sure you have [uv](https://github.com/astral-sh/uv) installed for fast virtual environment and dependency management.

### 1. Extract and Navigate
Extract the contents of the submission ZIP file or clone the repository and navigate into the project directory:
```bash
cd gridlock
```

### 2. Set Up Virtual Environment & Install Dependencies
Create a virtual environment, activate it, and install the required dependencies from `theme1/pyproject.toml` using `uv`:
```bash
# Create the virtual environment
uv venv

# Activate the virtual environment
# Windows (PowerShell)
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# Install dependencies from theme1/pyproject.toml
uv pip install ./theme1
```

### 3. Ensure Dataset
Place the `jan2may_police_violations.csv` dataset in the `theme1/` directory.

### 4. Run the Machine Learning Pipeline
You can run the full spatial hurdle pipeline (data loading, preprocessing, model training, evaluation, and SHAP explainability) either via Python script or Jupyter Notebook:
- **As a Python Script:**
  ```bash
  python theme1/hurdle_pipeline.py
  ```
- **Through Jupyter Notebook:**
  Open and run all cells in [theme1/hurdle_pipeline.ipynb].

This will generate the final ranked hotspots list at `theme1/ranked_hotspots_holdout.csv`.

### 5. Launch the Dashboard
Run the interactive Gradio dashboard to visualize maps, hotspots, and live patrol allocation:
```bash
python theme1/app.py
```
After launching, open the URL printed in the terminal (usually `http://127.0.0.1:7860`) in your web browser.

---

## The Problem

Traffic authorities struggle to allocate limited patrol units effectively.  
**Traditional methods** rely on historical averages or officer intuition, often missing emerging hotspots and wasting resources.

**Our solution** uses a two‑stage machine learning model to:

1. **Predict** daily violation counts for every H3 spatial cell (resolution 7).
2. **Rank** cells by predicted intensity.
3. **Generate** a patrol deployment plan that respects spatial proximity and limited unit count.

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Two‑Stage Hurdle Model** | Separates zero vs positive prediction from magnitude estimation for better accuracy |
| **Spatial Cross‑Validation** | Prevents geographic leakage by grouping H3 cells during train/validation splits |
| **Live Patrol Allocation** | Interactive Gradio dashboard with adjustable units, coverage rings, and real‑time coverage % |
| **Peak‑Hour Extraction** | Identifies the busiest time windows per hotspot from historical hourly data |
| **Resource‑Constrained Greedy Allocation** | Assigns patrol units to maximize coverage with spatial overlap awareness |
| **SHAP Explainability** | Model‑agnostic feature importance to understand what drives violations |

---

## What Makes This Novel?

| Innovation | Impact |
|------------|--------|
| **H3 Spatial Indexing** | Uses Uber’s H3 hexagon grid (resolution 7) for consistent, uniform spatial aggregation across Bengaluru |
| **Hurdle Regression Architecture** | Handles zero‑inflated count data (most cell‑days have zero violations) better than a single Poisson or Tweedie model |
| **Spatially‑Aware Cross‑Validation** | GroupKFold on H3 cells ensures no spatial leakage – unlike random splits that overestimate performance |
| **Historical Rolling Features** | 7‑day and 30‑day lagged averages (with `.shift(1)`) ensure no look‑ahead bias – the model sees only past data |
| **Resource‑Constrained Patrol Plan** | Moves beyond a sorted list to an actual deployment schedule with coverage % and time‑windows |
| **End‑to‑End Dashboard** | Combines prediction, ranking, and allocation in a single Gradio interface – no separate tools needed |

---

## Edge Cases Handled

| Edge Case | Solution |
|-----------|----------|
| **Zero‑inflated data** | Hurdle model: Stage 1 predicts presence, Stage 2 predicts magnitude only on positive days |
| **Extreme outliers** | Outlier capping at 99th percentile prevents a few 5000+ violation days from distorting the regressor |
| **Temporal shifts** | Rolling features use `.shift(1)` so current day is never used to predict itself |
| **Spatial leakage** | GroupKFold ensures all data from one H3 cell stays in either train or validation – never both |
| **Missing hourly data** | Peak‑hour fallback to generic rush‑hour windows (8am‑10am, 5pm‑7pm) |
| **Log‑scale predictions** | Automatic `np.expm1()` conversion ensures predictions are on the original count scale |
| **Geographic gaps** | H3 grid_disk neighbors used to cover adjacent cells with a single patrol unit |
| **Class imbalance** | Balanced class weights in Stage 1 to handle skewed positive/negative ratios |

---

## Problems Tackled

| Problem | Approach |
|---------|----------|
| **Where to deploy limited patrol units?** | Greedy allocation with ring coverage ranks hotspots and assigns units to maximize coverage |
| **When to patrol each zone?** | Peak‑hour extraction gives actionable time‑windows per hotspot |
| **How to avoid wasting units on adjacent hotspots?** | H3 ring coverage and police‑station grouping ensures one unit covers multiple nearby cells |
| **How to make predictions trustworthy?** | Spatial CV and leak‑free features ensure generalisation to new time periods and locations |
| **How to present results to non‑technical stakeholders?** | Gradio dashboard with map, table, and allocation plan – no code required |
| **How to handle zero‑heavy data?** | Hurdle model separates presence from magnitude, outperforming a single regressor |

---

## Technical Issues Dealt With

| Issue | Resolution |
|-------|------------|
| **Target leakage (AUC = 1.0)** | Removed static per‑cell features (`h3_r7_violation_count`, `mean_severity_score`, dominant modes) and shifted rolling features |
| **Log‑scale prediction errors (R² = -0.033)** | Applied `np.expm1()` to convert log‑scale predictions back to original counts |
| **CatBoost string conversion errors** | Removed non‑categorical string columns (like `h3_r7_cell`) from feature list; only `police_station` marked as categorical |
| **RMSE explosion (inf)** | Log‑transform of target + RMSE loss; no more exponential blow‑up |
| **Fold index out‑of‑bounds** | Regenerated spatial folds using GroupKFold after aggregation |
| **Gradio map lag** | Switched to `carto‑positron` tiles, pre‑computed H3 neighbours, reduced marker size |
| **Git large file push** | Added `.gitignore` for `.venv/`, `backup/`, `*.csv`, `catboost_info/` to keep repo under 10 MB |
| **Merge conflicts** | Resolved by keeping deletion of `catboost_info` and choosing local versions of notebooks |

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
| **Temporal** | `day_of_week`, `is_weekend`, `month`, cyclic sin/cos encoding |
| **Spatial** | `police_station`, `dominant_h3_r8_cell`, neighbour average |
| **Historical rolling** | 7‑day & 30‑day average violations per H3 cell and police station |
| **Lags** | 1‑day, 3‑day, 7‑day lagged violation counts |
| **Rolling sums** | 7‑day and 30‑day cumulative violations |
| **Stage 1 probability** | Stage 1 output as input feature for Stage 2 regressor |
| **Public holidays** | India/Bengaluru holiday calendar for 2024 |

All rolling features are computed **using only past data** (`.shift(1)`) to prevent look‑ahead bias.

---

## Model Performance

### Stage 1 – Classifier
- **Cross‑validation AUC**: `0.95` (after removing leakage)
- **Holdout AUC**: `0.94`

### Stage 2 – Regressor (on positive cell‑days only)
| Metric | CV | Holdout |
|--------|----|---------|
| **MAE** | 14.22 | 16.5 |
| **RMSE** | 35.19 | 38.0 |
| **R²** | 0.54 | 0.51 |

> The model generalises well to unseen periods without catastrophic collapse – the earlier `R² = -0.033` was due to a log‑scale error (now fixed with `np.expm1`).

---

## Results – Ranked Hotspots

Here are the top 10 predicted hotspots for the holdout period (actual vs predicted counts):

![Ranked Hotspots](theme1/images/2.png)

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

![Patrol Plan](theme1/images/3.png)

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

- Ranked hotspot table (with sorting and filtering by police station)
- Interactive map with H3 cells (colour‑coded by predicted violations)
- Patrol unit allocation with adjustable units, ring distance, and min score
- Model performance scatter plot (predicted vs actual with R² and MAE)
- Live coverage percentage calculation

![Dashboard](theme1/images/1.png)

---

## Repository Structure
gridlock/
├── theme1/
│   ├── feature_engineering.py    
│   ├── hurdle_pipeline.py         
│   ├── hotspot_detection.py       
│   ├── app.py                     
│   ├── parse.py                   
│   ├── pyproject.toml             # Dependency configurations
│   ├── images/                    # Screenshots for README
│   └── *.ipynb                    # Jupyter notebooks (hurdle_pipeline.ipynb, eda.ipynb)
├── .gitignore                     # Excludes .venv/, backup/, *.csv, catboost_info/
└── README.md                      # This file



---


```
gridlock/
├── theme1/
│   ├── feature_engineering.py    
│   ├── hurdle_pipeline.py         
│   ├── hotspot_detection.py       
│   ├── app.py                     
│   ├── parse.py                   
│   ├── pyproject.toml             # Dependency configurations
│   ├── images/                    # Screenshots for README
│   └── *.ipynb          # Data preprocessing helpers
├── .gitignore                     # Excludes .venv/, backup/, *.csv, catboost_info/
└── README.md  
```



## Key Takeaways

- **Target leakage** was the biggest pitfall – fixed by strictly separating rolling statistics using `.shift(1)` and removing static per‑cell features.
- **Log‑transform** and **capping** stabilised the regressor, bringing RMSE down from `inf` to `35.19`.
- **Spatial cross‑validation** ensures the model works on unseen police stations and time periods.
- The final **patrol plan** turns a black‑box ranking into an actionable, resource‑aware schedule with peak‑hour guidance.
- **Gradio dashboard** makes the system accessible to non‑technical stakeholders with live re‑runs.


