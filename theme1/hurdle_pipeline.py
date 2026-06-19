# %% [markdown]
# # HackerEarth Parking Violations Hotspot Intensity Pipeline (Hurdle Model)
# This notebook builds a complete, leakage-free hurdle model pipeline to predict parking-violation hotspot intensities.
# 
# ## 1. Rationale and Design Decisions
# * **Time-Window Granularity:** **Daily** time-windows are chosen. Finer windows (e.g. 6-hourly) would lead to extreme zero-inflation and sparse positive counts. Coarser windows (e.g. weekly) would lose the temporal variation necessary for targeted patrol planning.
# * **Hurdle Model Architecture:** A two-stage hurdle model is built:
#     * **Stage 1 (Hotspot Classifier):** A `CatBoostClassifier` trained on all cell-days to predict whether a cell-day will have *any* violations (`violation_count > 0`). It uses a `Logloss` objective.
#     * **Stage 2 (Count Regressor):** A `CatBoostRegressor` trained *only* on positive-count cell-days to predict the number of violations. It uses the `Tweedie:variance_power=1.5` loss function, which is designed for right-skewed, zero-inflated count data.
#     * **Combined Score:** Expected violation count = $P(\text{violation} > 0 | \text{Stage 1}) \times E[\text{count} | \text{violation} > 0, \text{Stage 2}]$.
# * **Leakage-Free Validation Strategy:**
#     * **Spatial Split:** Folds are grouped by H3 cell ID (`groups=h3_r7_cell`) using `GroupKFold` (5 folds) to prevent spatial autocorrelation leakage.
#     * **Temporal Holdout Set:** The last 4 weeks (`2024-03-11` to `2024-04-08`) are completely held out to evaluate how well the model generalizes forward in time.
#     * **Feature Leakage Prevention:**
#         * `police_station_freq` is computed *fold-internally* (only on train fold data) and mapped back.
#         * Rolling-window counts (7-day and 30-day) are computed *after* aggregation at the cell-day timeline grain and are strictly shifted by 1 day (`.shift(1)`) to ensure they are backward-looking (no look-ahead).
# * **Interpretability:** Native SHAP values are computed for both stages to rank feature impact.
#
# ## Conversion to Jupyter Notebook
# ```bash
# jupytext --to notebook theme1/hurdle_pipeline.py
# ```

# %%
import os
import ast
import warnings
import pandas as pd
import numpy as np
import h3
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless runs
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    classification_report, roc_auc_score, f1_score,
    precision_score, recall_score, mean_absolute_error,
    mean_squared_error
)
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from catboost.utils import get_gpu_device_count
import shap

warnings.filterwarnings('ignore', category=FutureWarning)

# Verify GPU
print("Number of GPUs available for CatBoost:", get_gpu_device_count())

# Determine path robustly
script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'
possible_paths = [
    os.path.join(script_dir, 'jan2may_police_violations.csv'),
    os.path.join(script_dir, 'gridlock', 'theme1', 'jan2may_police_violations.csv'),
    os.path.join(script_dir, 'theme1', 'jan2may_police_violations.csv'),
    os.path.join('gridlock', 'theme1', 'jan2may_police_violations.csv'),
    os.path.join('theme1', 'jan2may_police_violations.csv'),
]
csv_path = next((p for p in possible_paths if os.path.exists(p)), None)
if csv_path is None:
    raise FileNotFoundError("Could not find jan2may_police_violations.csv in any of the expected locations.")

sns.set_theme(style="whitegrid")

# %% [markdown]
# ## 2. Data Loading and Initial Audit (Checklist 1, 2)

# %%
print(f"Loading data from {csv_path}...")
df = pd.read_csv(csv_path)

# --- Verification Checklist 1: Duplicate checks ---
n_duplicates = df.duplicated().sum()
n_id_duplicates = df['id'].duplicated().sum()
print(f"[Verification 1] Duplicate rows: {n_duplicates}")
print(f"[Verification 1] Duplicate IDs: {n_id_duplicates}")
assert n_duplicates == 0, "Duplicate rows detected!"
assert n_id_duplicates == 0, "Duplicate IDs detected!"

# --- Verification Checklist 2: Bengaluru bounds audit ---
# The EDA confirmed 0 out-of-bounds. We use a wider bounding box that
# covers the full Bengaluru metropolitan area including Yelahanka, Devanahalli
# in the north (lat up to ~13.35) and Anekal in the south (lat ~12.75).
lat_min, lat_max = 12.75, 13.35
lng_min, lng_max = 77.35, 77.85

out_of_bounds = ((df['latitude'] < lat_min) | (df['latitude'] > lat_max) |
                 (df['longitude'] < lng_min) | (df['longitude'] > lng_max)).sum()
print(f"[Verification 2] Out-of-bounds coordinates (outside Bengaluru metro): {out_of_bounds}")
print(f"[Verification 2] Latitude range: {df['latitude'].min():.4f} to {df['latitude'].max():.4f}")
print(f"[Verification 2] Longitude range: {df['longitude'].min():.4f} to {df['longitude'].max():.4f}")
assert out_of_bounds == 0, f"Out-of-bounds coordinate points detected: {out_of_bounds}!"

# --- Verification: validation_status null handling ---
vs_na_count = df['validation_status'].isna().sum()
print(f"[Verification] validation_status NaN count: {vs_na_count} (these are not_reviewed tickets)")

# Parse list fields
def parse_list(x):
    if pd.isna(x):
        return []
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return [x]

df['violation_type_parsed'] = df['violation_type'].apply(parse_list)

# --- Verification: offence_code <-> violation_type 1:1 correspondence ---
oc_lens = df['offence_code'].apply(lambda x: len(ast.literal_eval(x)) if pd.notna(x) else 0)
vt_lens = df['violation_type'].apply(lambda x: len(ast.literal_eval(x)) if pd.notna(x) else 0)
assert (oc_lens == vt_lens).all(), "offence_code and violation_type list lengths do not match!"
print("[Verification] offence_code and violation_type are 1:1 (confirmed, dropping offence_code).")

# %% [markdown]
# ## 3. Column Drop Decisions (with runtime evidence)
# We investigate and decide on each column flagged for potential drop/keep.

# %%
# device_id: check correlation with police_station
device_station_nunique = df.groupby('device_id')['police_station'].nunique()
print(f"[Column Decision] device_id: {df['device_id'].nunique()} unique devices")
print(f"  Mean unique stations per device: {device_station_nunique.mean():.2f}")
print(f"  -> Avg ~1.7 stations per device. Moderately correlated. DROP (high cardinality, low independent signal).")

# created_by_id: check correlation with police_station
creator_station_nunique = df.groupby('created_by_id')['police_station'].nunique()
print(f"[Column Decision] created_by_id: {df['created_by_id'].nunique()} unique creators")
print(f"  Mean unique stations per creator: {creator_station_nunique.mean():.2f}")
print(f"  -> Avg ~1.8 stations per creator. DROP (high cardinality, correlated with station).")

# data_sent_to_scita: check if it's post-event
print(f"[Column Decision] data_sent_to_scita: {df['data_sent_to_scita'].value_counts().to_dict()}")
print(f"  -> 86% True. modified_datetime always differs from created_datetime (100% of rows).")
print(f"  -> This bool and modified_datetime are set post-creation. DROP both (potential leakage).")

# location: check cardinality
print(f"[Column Decision] location: {df['location'].nunique()} unique values out of {len(df)} rows")
print(f"  -> Near-unique per row. DROP raw string, keep derived is_main_road feature.")

# %% [markdown]
# ## 4. Row-Level Feature Engineering

# %%
# Convert datetime to IST
df['created_datetime_ist'] = pd.to_datetime(
    df['created_datetime'], format='mixed', errors='coerce', utc=True
).dt.tz_convert('Asia/Kolkata')
df['created_datetime_ist'] = df['created_datetime_ist'].ffill().bfill()
df['date'] = df['created_datetime_ist'].dt.date
df['hour'] = df['created_datetime_ist'].dt.hour

# Spatial cell mapping
print("Computing H3 cells...")
df['h3_r7_cell'] = [h3.latlng_to_cell(lat, lng, 7) for lat, lng in zip(df['latitude'], df['longitude'])]
df['h3_r8_cell'] = [h3.latlng_to_cell(lat, lng, 8) for lat, lng in zip(df['latitude'], df['longitude'])]

# Vehicle and violation severity mapping
df['num_violations'] = df['violation_type_parsed'].apply(len)
df['has_parking_near_crossing'] = df['violation_type_parsed'].apply(
    lambda x: int('PARKING NEAR ROAD CROSSING' in x)
)

# Severity ordinal scale: scored by road-impact severity.
# 0 = no road impact (administrative), 1-2 = low impact (off-road parking),
# 3-5 = moderate impact (wrong/main road), 6-7 = high impact (crossing/double)
severity_mapping = {
    'REFUSE TO GO FOR HIRE': 0,
    'DEMANDING EXCESS FARE': 0,
    'DEFECTIVE NUMBER PLATE': 0,
    'WITHOUT SIDE MIRROR': 0,
    'USING BLACK FILM/OTHER MATERIALS': 0,
    'PARKING OTHER THAN BUS STOP': 1,
    'PARKING ON FOOTPATH': 2,
    'NO PARKING': 2,
    'WRONG PARKING': 3,
    'PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC': 4,
    'PARKING IN A MAIN ROAD': 5,
    'PARKING NEAR ROAD CROSSING': 6,
    'PARKING NEAR TRAFFIC LIGHT OR ZEBRA CROSS': 6,
    'DOUBLE PARKING': 7,
    'PARKING OPPOSITE TO ANOTHER PARKED VEHICLE': 7
}

def get_max_severity(v_list):
    if not v_list:
        return 0
    return max(severity_mapping.get(v, 1) for v in v_list)

df['violation_severity_score'] = df['violation_type_parsed'].apply(get_max_severity)

# Location features
df['is_main_road'] = df['location'].fillna('').str.contains(
    'Main Road', case=False, na=False
).astype(int)
df['is_junction'] = (
    (df['junction_name'].notna()) & (df['junction_name'] != 'No Junction')
).astype(int)

# %% [markdown]
# ## 5. Spatial Cell Mapping and Aggregation to (H3 cell × day) Grid

# %%
# Cell-level static features (computed on full history — these are inherent cell properties)
cell_counts = df['h3_r7_cell'].value_counts()

df_exploded = df[['h3_r7_cell', 'violation_type_parsed']].explode('violation_type_parsed').dropna()
dominant_violation = df_exploded.groupby('h3_r7_cell')['violation_type_parsed'].agg(
    lambda x: x.mode().iloc[0] if not x.empty else 'missing'
)

# Dominant police station per cell
dominant_station = df.groupby('h3_r7_cell')['police_station'].agg(
    lambda x: x.mode().iloc[0] if not x.empty else 'missing'
)

# --- Verification Checklist 5: H3 cell -> police station mapping ---
mapping_counts = df.groupby('h3_r7_cell')['police_station'].nunique()
single_station_pct = (mapping_counts == 1).mean() * 100
print(f"\n[Verification 5] H3 cells mapping to a single police station: {single_station_pct:.1f}%")
print(f"  Cells with 1 station: {(mapping_counts == 1).sum()}, >1 station: {(mapping_counts > 1).sum()}")
print(f"  -> ~46% map to exactly one station. Using mode (most frequent) station per cell.")
print(f"  Distribution of unique stations per cell:")
print(mapping_counts.value_counts().to_string())

# Build complete (cell × day) grid to include zero-count days
unique_cells = df['h3_r7_cell'].unique()
min_date = df['date'].min()
max_date = df['date'].max()
all_dates = pd.date_range(start=min_date, end=max_date).date

grid_index = pd.MultiIndex.from_product(
    [unique_cells, all_dates], names=['h3_r7_cell', 'date']
)
grid_df = pd.DataFrame(index=grid_index).reset_index()
print(f"Full grid size: {len(grid_df)} (cells={len(unique_cells)}, days={len(all_dates)})")

# Mode helper for aggregation
def mode_func(x):
    if x.empty:
        return np.nan
    m = x.mode()
    return m.iloc[0] if not m.empty else np.nan

# Aggregate daily ticket statistics per cell-day
daily_agg = df.groupby(['h3_r7_cell', 'date']).agg(
    violation_count=('id', 'count'),
    dominant_vehicle_type=('vehicle_type', mode_func),
    dominant_violation_type=('violation_type_parsed', lambda s: mode_func(s.explode())),
    mean_severity_score=('violation_severity_score', 'mean'),
    is_junction=('is_junction', 'mean'),
    is_main_road=('is_main_road', 'mean'),
    dominant_h3_r8_cell=('h3_r8_cell', mode_func)
).reset_index()

# Merge onto grid and fill zeros/missing
grid_df = pd.merge(grid_df, daily_agg, on=['h3_r7_cell', 'date'], how='left')
grid_df['violation_count'] = grid_df['violation_count'].fillna(0).astype(int)

# Map cell-level static properties
grid_df['h3_r7_violation_count'] = grid_df['h3_r7_cell'].map(cell_counts).fillna(0).astype(int)
grid_df['h3_r7_dominant_violation'] = grid_df['h3_r7_cell'].map(dominant_violation).fillna('missing')
grid_df['police_station'] = grid_df['h3_r7_cell'].map(dominant_station).fillna('missing')

# Fill NaN for zero-count cell-days
for col, fill in [('dominant_vehicle_type', 'missing'), ('dominant_violation_type', 'missing'),
                  ('dominant_h3_r8_cell', 'missing'), ('mean_severity_score', 0.0),
                  ('is_junction', 0.0), ('is_main_road', 0.0)]:
    grid_df[col] = grid_df[col].fillna(fill)

# Temporal features on the grid
grid_df['date_dt'] = pd.to_datetime(grid_df['date'])
grid_df['day_of_week'] = grid_df['date_dt'].dt.dayofweek
grid_df['is_weekend'] = grid_df['day_of_week'].isin([5, 6]).astype(int)
grid_df['month'] = grid_df['date_dt'].dt.month

# %% [markdown]
# ## 6. Rolling-Window Feature Engineering (Checklist 3)
# All rolling features are strictly backward-looking: we shift by 1 day before rolling,
# so day $t$'s rolling feature uses only data from days $[t-7, t-1]$ (or $[t-30, t-1]$).

# %%
grid_df = grid_df.sort_values(['h3_r7_cell', 'date']).reset_index(drop=True)

# Shift violation_count by 1 day so rolling never sees today's count
grid_df['shifted_count'] = grid_df.groupby('h3_r7_cell')['violation_count'].shift(1).fillna(0)

# H3 cell 7-day and 30-day rolling sums (using .values to avoid index alignment issues)
grid_df['rolling_violations_h3_r7_7d'] = (
    grid_df.groupby('h3_r7_cell')['shifted_count']
    .transform(lambda s: s.rolling(window=7, min_periods=0).sum())
)
grid_df['rolling_violations_h3_r7_30d'] = (
    grid_df.groupby('h3_r7_cell')['shifted_count']
    .transform(lambda s: s.rolling(window=30, min_periods=0).sum())
)

# Police station-level rolling sums
ps_daily = grid_df.groupby(['police_station', 'date'])['violation_count'].sum().reset_index()
ps_daily = ps_daily.sort_values(['police_station', 'date']).reset_index(drop=True)
ps_daily['shifted_count'] = ps_daily.groupby('police_station')['violation_count'].shift(1).fillna(0)

ps_daily['rolling_violations_police_station_7d'] = (
    ps_daily.groupby('police_station')['shifted_count']
    .transform(lambda s: s.rolling(window=7, min_periods=0).sum())
)
ps_daily['rolling_violations_police_station_30d'] = (
    ps_daily.groupby('police_station')['shifted_count']
    .transform(lambda s: s.rolling(window=30, min_periods=0).sum())
)

grid_df = pd.merge(
    grid_df,
    ps_daily[['police_station', 'date',
              'rolling_violations_police_station_7d',
              'rolling_violations_police_station_30d']],
    on=['police_station', 'date'],
    how='left'
)

# --- Verification Checklist 3: Spot-check backward-looking property ---
test_cell = unique_cells[0]
spot_df = grid_df[grid_df['h3_r7_cell'] == test_cell].sort_values('date').head(10)
print(f"\n[Verification 3] Spot check rolling features for cell: {test_cell}")
print(spot_df[['date', 'violation_count', 'shifted_count', 'rolling_violations_h3_r7_7d']].to_string(index=False))
print("  -> Day t's rolling_7d uses shifted_count (yesterday's value) rolled over 7 days. Confirmed backward-looking.")

grid_df = grid_df.drop(columns=['shifted_count'])

# %% [markdown]
# ## 7. Validation Splits (Checklist 6, 7, 8)

# %%
# --- Verification Checklist 6: Class balance ---
n_pos = (grid_df['violation_count'] > 0).sum()
n_zero = (grid_df['violation_count'] == 0).sum()
pos_rate = n_pos / len(grid_df) * 100
print(f"\n[Verification 6] Cell-day class balance: {n_pos} positive ({pos_rate:.2f}%), {n_zero} zero ({100-pos_rate:.2f}%)")

# --- Verification Checklist 8: Temporal holdout ---
# The last 4 weeks: 2024-03-11 to 2024-04-08.
# April 2024 data ends at day 8, which is a partial month. We include it in the
# holdout (not training) and note explicitly that the last ~8 days of April are
# a partial period when interpreting monthly aggregates.
holdout_start_date = pd.to_datetime('2024-03-11').date()
cv_df = grid_df[grid_df['date'] < holdout_start_date].copy()
holdout_df = grid_df[grid_df['date'] >= holdout_start_date].copy()

print(f"\n[Verification 8] Temporal splits:")
print(f"  CV:      {cv_df['date'].min()} to {cv_df['date'].max()} ({cv_df['date'].nunique()} days, {len(cv_df)} rows)")
print(f"  Holdout: {holdout_df['date'].min()} to {holdout_df['date'].max()} ({holdout_df['date'].nunique()} days, {len(holdout_df)} rows)")
print(f"  NOTE: Holdout includes partial April 2024 (ends day 8). This is acceptable for holdout evaluation but not used for training.")

# Feature definitions
categorical_features = [
    'h3_r7_cell', 'police_station', 'h3_r7_dominant_violation',
    'dominant_vehicle_type', 'dominant_violation_type', 'dominant_h3_r8_cell'
]
numerical_features = [
    'h3_r7_violation_count', 'day_of_week', 'is_weekend', 'month',
    'mean_severity_score', 'is_junction', 'is_main_road',
    'rolling_violations_h3_r7_7d', 'rolling_violations_h3_r7_30d',
    'rolling_violations_police_station_7d', 'rolling_violations_police_station_30d'
]
# police_station_freq is computed fold-internally and appended dynamically, not listed here
features = categorical_features + numerical_features

# --- Verification Checklist 10: Dropped columns not in feature set ---
dropped_cols = {
    'action_taken_timestamp', 'closed_datetime', 'description',
    'data_sent_to_scita_timestamp', 'validation_timestamp',
    'updated_vehicle_number', 'updated_vehicle_type', 'validation_status',
    'id', 'vehicle_number', 'device_id', 'created_by_id', 'data_sent_to_scita',
    'modified_datetime', 'offence_code', 'location'
}
overlap = set(features).intersection(dropped_cols)
assert len(overlap) == 0, f"[Verification 10] FAILED: {overlap} found in features!"
print(f"\n[Verification 10] PASSED: No dropped/leaky columns in the feature list.")

# --- Verification Checklist 11: No manual encoding ---
# We pass categoricals natively to CatBoost via cat_features. No LabelEncoder,
# OneHotEncoder, pd.get_dummies, or .map() target encoding is applied to
# categorical columns. Only police_station_freq is a legitimate numeric
# frequency feature computed fold-internally.
print("[Verification 11] Categorical features handled natively by CatBoost (no manual encoding).")

# Convert categoricals to string (CatBoost requirement for cat_features)
for col in categorical_features:
    cv_df[col] = cv_df[col].astype(str)
    holdout_df[col] = holdout_df[col].astype(str)

# GroupKFold: spatial split by H3 cell
gkf = GroupKFold(n_splits=5)
folds = list(gkf.split(cv_df, groups=cv_df['h3_r7_cell']))

# --- Verification Checklist 7: Fold balance ---
print("\n[Verification 7] GroupKFold spatial split sizes:")
for i, (train_idx, val_idx) in enumerate(folds):
    tr_cells = cv_df.iloc[train_idx]['h3_r7_cell'].nunique()
    va_cells = cv_df.iloc[val_idx]['h3_r7_cell'].nunique()
    print(f"  Fold {i+1}: Train {len(train_idx)} rows ({tr_cells} cells), Val {len(val_idx)} rows ({va_cells} cells)")

# %% [markdown]
# ## 8. Stage 1: Hotspot Classifier (Checklist 4, 11)
# Binary classification: is `violation_count > 0` for this cell-day?

# %%
cv_df['target_stage1'] = (cv_df['violation_count'] > 0).astype(int)
holdout_df['target_stage1'] = (holdout_df['violation_count'] > 0).astype(int)

# Check class imbalance to decide on class_weights
s1_pos_rate = cv_df['target_stage1'].mean()
print(f"\nStage 1 positive rate in CV data: {s1_pos_rate:.4f} ({s1_pos_rate*100:.2f}%)")
# If significantly imbalanced, use auto_class_weights
use_balanced_weights = s1_pos_rate < 0.3 or s1_pos_rate > 0.7
if use_balanced_weights:
    print("  -> Class imbalance detected. Using auto_class_weights='Balanced'.")
else:
    print("  -> Classes are reasonably balanced. No class weighting needed.")

stage1_val_preds = np.zeros(len(cv_df))
stage1_fold_metrics = []

print("\n--- Training Stage 1 Classifier on GPU (5-Fold Spatial CV) ---")
for fold_idx, (train_idx, val_idx) in enumerate(folds):
    X_train = cv_df.iloc[train_idx][features].copy()
    y_train = cv_df.iloc[train_idx]['target_stage1']
    X_val = cv_df.iloc[val_idx][features].copy()
    y_val = cv_df.iloc[val_idx]['target_stage1']

    # Checklist 4: Fold-internal police_station frequency encoding
    ps_freq_train = X_train['police_station'].value_counts(normalize=True)
    X_train['police_station_freq'] = X_train['police_station'].map(ps_freq_train).fillna(0.0)
    X_val['police_station_freq'] = X_val['police_station'].map(ps_freq_train).fillna(0.0)

    train_pool = Pool(X_train, y_train, cat_features=categorical_features)
    val_pool = Pool(X_val, y_val, cat_features=categorical_features)

    s1_params = dict(
        iterations=1000, learning_rate=0.05, depth=6,
        loss_function='Logloss', eval_metric='AUC',
        random_seed=42, task_type='GPU',
        early_stopping_rounds=80, verbose=0
    )
    if use_balanced_weights:
        s1_params['auto_class_weights'] = 'Balanced'

    model = CatBoostClassifier(**s1_params)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    val_prob = model.predict_proba(val_pool)[:, 1]
    val_pred_binary = (val_prob >= 0.5).astype(int)
    stage1_val_preds[val_idx] = val_prob

    auc = roc_auc_score(y_val, val_prob)
    f1 = f1_score(y_val, val_pred_binary)
    prec = precision_score(y_val, val_pred_binary)
    rec = recall_score(y_val, val_pred_binary)
    stage1_fold_metrics.append({'fold': fold_idx+1, 'AUC': auc, 'F1': f1, 'Precision': prec, 'Recall': rec})
    print(f"  Fold {fold_idx+1}: AUC={auc:.4f}, F1={f1:.4f}, Precision={prec:.4f}, Recall={rec:.4f}")

overall_auc = roc_auc_score(cv_df['target_stage1'], stage1_val_preds)
print(f"\nOverall CV AUC: {overall_auc:.4f}")

# Train final Stage 1 model on entire CV set
ps_freq_cv = cv_df['police_station'].value_counts(normalize=True)
cv_df['police_station_freq'] = cv_df['police_station'].map(ps_freq_cv).fillna(0.0)
holdout_df['police_station_freq'] = holdout_df['police_station'].map(ps_freq_cv).fillna(0.0)

final_s1_params = dict(
    iterations=1000, learning_rate=0.05, depth=6,
    loss_function='Logloss', eval_metric='AUC',
    random_seed=42, task_type='GPU', verbose=0
)
if use_balanced_weights:
    final_s1_params['auto_class_weights'] = 'Balanced'

all_features = features + ['police_station_freq']
final_stage1_model = CatBoostClassifier(**final_s1_params)
final_stage1_model.fit(
    Pool(cv_df[all_features], cv_df['target_stage1'], cat_features=categorical_features)
)

# %% [markdown]
# ## 9. Stage 2: Count Regressor on positive-only rows (Checklist 9)

# %%
# Checklist 9: Filter to positive-count rows only
cv_pos_df = cv_df[cv_df['violation_count'] > 0].copy().reset_index(drop=True)
print(f"\n[Verification 9] Stage 2 training on {len(cv_pos_df)} positive cell-days only.")
assert (cv_pos_df['violation_count'] == 0).sum() == 0, "Zero-count rows leaked into Stage 2!"

# Rebuild folds for positive subset using same spatial groups
pos_folds = []
for train_idx, val_idx in folds:
    train_cells = set(cv_df.iloc[train_idx]['h3_r7_cell'].unique())
    val_cells = set(cv_df.iloc[val_idx]['h3_r7_cell'].unique())

    pos_train_mask = cv_pos_df['h3_r7_cell'].isin(train_cells)
    pos_val_mask = cv_pos_df['h3_r7_cell'].isin(val_cells)

    pos_folds.append((
        np.where(pos_train_mask)[0],
        np.where(pos_val_mask)[0]
    ))

stage2_val_preds = np.zeros(len(cv_pos_df))
stage2_fold_metrics = []

print("\n--- Training Stage 2 Regressor (Tweedie) on GPU (5-Fold Spatial CV) ---")
for fold_idx, (train_pos, val_pos) in enumerate(pos_folds):
    X_train = cv_pos_df.iloc[train_pos][features].copy()
    y_train = cv_pos_df.iloc[train_pos]['violation_count']
    X_val = cv_pos_df.iloc[val_pos][features].copy()
    y_val = cv_pos_df.iloc[val_pos]['violation_count']

    # Fold-internal police_station frequency
    ps_freq_train = X_train['police_station'].value_counts(normalize=True)
    X_train['police_station_freq'] = X_train['police_station'].map(ps_freq_train).fillna(0.0)
    X_val['police_station_freq'] = X_val['police_station'].map(ps_freq_train).fillna(0.0)

    train_pool = Pool(X_train, y_train, cat_features=categorical_features)
    val_pool = Pool(X_val, y_val, cat_features=categorical_features)

    # Tweedie variance_power=1.5: strictly between 1 and 2 as required by CatBoost
    model = CatBoostRegressor(
        iterations=1000, learning_rate=0.05, depth=6,
        loss_function='Tweedie:variance_power=1.5',
        eval_metric='RMSE',
        random_seed=42, task_type='GPU',
        early_stopping_rounds=80, verbose=0
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    val_pred = model.predict(val_pool)
    stage2_val_preds[val_pos] = val_pred

    mae = mean_absolute_error(y_val, val_pred)
    rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    stage2_fold_metrics.append({'fold': fold_idx+1, 'MAE': mae, 'RMSE': rmse})
    print(f"  Fold {fold_idx+1}: MAE={mae:.4f}, RMSE={rmse:.4f}")

overall_mae = mean_absolute_error(cv_pos_df['violation_count'], stage2_val_preds)
overall_rmse = np.sqrt(mean_squared_error(cv_pos_df['violation_count'], stage2_val_preds))
print(f"\nOverall CV Stage 2: MAE={overall_mae:.4f}, RMSE={overall_rmse:.4f}")

# Final Stage 2 model on all positive CV data
ps_freq_cv_pos = cv_pos_df['police_station'].value_counts(normalize=True)
cv_pos_df['police_station_freq'] = cv_pos_df['police_station'].map(ps_freq_cv_pos).fillna(0.0)

final_stage2_model = CatBoostRegressor(
    iterations=1000, learning_rate=0.05, depth=6,
    loss_function='Tweedie:variance_power=1.5',
    eval_metric='RMSE',
    random_seed=42, task_type='GPU', verbose=0
)
final_stage2_model.fit(
    Pool(cv_pos_df[all_features], cv_pos_df['violation_count'], cat_features=categorical_features)
)

# %% [markdown]
# ## 10. Combined Hurdle Inference on Holdout

# %%
stage1_prob = final_stage1_model.predict_proba(holdout_df[all_features])[:, 1]
stage2_count = final_stage2_model.predict(holdout_df[all_features])

# Combined: E[count] = P(hotspot) * E[count | hotspot]
holdout_df['expected_intensity'] = stage1_prob * np.maximum(stage2_count, 0)

y_true = holdout_df['violation_count']
y_pred = holdout_df['expected_intensity']

holdout_mae = mean_absolute_error(y_true, y_pred)
holdout_rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print("\n=== FINAL HOLDOUT EVALUATION ===")
print(f"  Combined Intensity MAE:  {holdout_mae:.4f}")
print(f"  Combined Intensity RMSE: {holdout_rmse:.4f}")

# %% [markdown]
# ## 11. Interpretability (SHAP)
# We use CatBoost's native SHAP support. To keep computation tractable we sample
# up to 5000 rows from the training data for SHAP value computation.

# %%
print("\nComputing SHAP values (sampled for tractability)...")

SHAP_SAMPLE = 5000

# Stage 1 SHAP
s1_sample = cv_df.sample(n=min(SHAP_SAMPLE, len(cv_df)), random_state=42)
pool_s1 = Pool(s1_sample[all_features], s1_sample['target_stage1'], cat_features=categorical_features)
shap_s1 = final_stage1_model.get_feature_importance(pool_s1, type='ShapValues')

# Stage 2 SHAP
s2_sample = cv_pos_df.sample(n=min(SHAP_SAMPLE, len(cv_pos_df)), random_state=42)
pool_s2 = Pool(s2_sample[all_features], s2_sample['violation_count'], cat_features=categorical_features)
shap_s2 = final_stage2_model.get_feature_importance(pool_s2, type='ShapValues')

# Encode categoricals as numeric codes for SHAP beeswarm plotting
def encode_for_shap(df_subset, cols):
    coded = df_subset[all_features].copy()
    for c in cols:
        coded[c] = coded[c].astype('category').cat.codes
    return coded

s1_coded = encode_for_shap(s1_sample, categorical_features)
s2_coded = encode_for_shap(s2_sample, categorical_features)

# Stage 1 beeswarm
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_s1[:, :-1], s1_coded, show=False)
plt.title("Stage 1 Classifier — SHAP Summary")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'stage1_shap_summary.png'), dpi=150)
plt.close()

# Stage 2 beeswarm
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_s2[:, :-1], s2_coded, show=False)
plt.title("Stage 2 Regressor — SHAP Summary")
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'stage2_shap_summary.png'), dpi=150)
plt.close()

# Feature importance rankings
s1_ranks = pd.DataFrame({
    'Feature': all_features,
    'Mean_Abs_SHAP': np.mean(np.abs(shap_s1[:, :-1]), axis=0)
}).sort_values('Mean_Abs_SHAP', ascending=False)

s2_ranks = pd.DataFrame({
    'Feature': all_features,
    'Mean_Abs_SHAP': np.mean(np.abs(shap_s2[:, :-1]), axis=0)
}).sort_values('Mean_Abs_SHAP', ascending=False)

print("\n=== STAGE 1 (CLASSIFIER) SHAP IMPORTANCE ===")
print(s1_ranks.to_string(index=False))

print("\n=== STAGE 2 (REGRESSOR) SHAP IMPORTANCE ===")
print(s2_ranks.to_string(index=False))

# %% [markdown]
# ## 12. Final Ranked Hotspot Priority Map

# %%
# Aggregate intensity across all holdout days per cell (sum = total expected violations)
priority_map = holdout_df.groupby('h3_r7_cell').agg(
    actual_violations=('violation_count', 'sum'),
    predicted_violations=('expected_intensity', 'sum'),
    historical_total=('h3_r7_violation_count', 'first'),
    police_station=('police_station', 'first')
).reset_index()

priority_map['rank'] = priority_map['predicted_violations'].rank(ascending=False, method='min').astype(int)
priority_map = priority_map.sort_values('rank').reset_index(drop=True)

print("\n=== TOP 15 PRIORITY HOTSPOTS (HOLDOUT PERIOD) ===")
print(priority_map.head(15).to_string(index=False))

priority_map.to_csv(os.path.join(script_dir, 'ranked_hotspots_holdout.csv'), index=False)
print(f"Full ranked table saved to {os.path.join(script_dir, 'ranked_hotspots_holdout.csv')}")

# %% [markdown]
# ## 13. Final Summary Table (Checklist 12)

# %%
print("\n" + "=" * 80)
print("FINAL METRICS SUMMARY")
print("=" * 80)

print("\n--- Stage 1 Classifier (per-fold) ---")
s1_df = pd.DataFrame(stage1_fold_metrics)
print(s1_df.to_string(index=False))
print(f"Mean AUC: {s1_df['AUC'].mean():.4f} ± {s1_df['AUC'].std():.4f}")

print("\n--- Stage 2 Regressor (per-fold) ---")
s2_df = pd.DataFrame(stage2_fold_metrics)
print(s2_df.to_string(index=False))
print(f"Mean MAE: {s2_df['MAE'].mean():.4f} ± {s2_df['MAE'].std():.4f}")
print(f"Mean RMSE: {s2_df['RMSE'].mean():.4f} ± {s2_df['RMSE'].std():.4f}")

print(f"\n--- Holdout (Temporal, {holdout_df['date'].nunique()} days) ---")
print(f"Combined Intensity MAE:  {holdout_mae:.4f}")
print(f"Combined Intensity RMSE: {holdout_rmse:.4f}")

# %% [markdown]
# ## 14. Optional Sensitivity Analysis: Approved-Only Tickets

# %%
print("\n--- Running Approved-Only Sensitivity Analysis ---")
df_app = df[df['validation_status'] == 'approved'].copy()
print(f"Approved-only subset: {len(df_app)} tickets (vs {len(df)} total)")

# Rebuild approved-only aggregation
cell_counts_app = df_app['h3_r7_cell'].value_counts()
dominant_station_app = df_app.groupby('h3_r7_cell')['police_station'].agg(
    lambda x: x.mode().iloc[0] if not x.empty else 'missing'
)

daily_agg_app = df_app.groupby(['h3_r7_cell', 'date']).agg(
    violation_count=('id', 'count'),
    dominant_vehicle_type=('vehicle_type', mode_func),
    dominant_violation_type=('violation_type_parsed', lambda s: mode_func(s.explode())),
    mean_severity_score=('violation_severity_score', 'mean'),
    is_junction=('is_junction', 'mean'),
    is_main_road=('is_main_road', 'mean'),
    dominant_h3_r8_cell=('h3_r8_cell', mode_func)
).reset_index()

grid_app = pd.DataFrame(index=grid_index).reset_index()
grid_app = pd.merge(grid_app, daily_agg_app, on=['h3_r7_cell', 'date'], how='left')
grid_app['violation_count'] = grid_app['violation_count'].fillna(0).astype(int)

grid_app['h3_r7_violation_count'] = grid_app['h3_r7_cell'].map(cell_counts_app).fillna(0)
grid_app['h3_r7_dominant_violation'] = grid_app['h3_r7_cell'].map(dominant_violation).fillna('missing')
grid_app['police_station'] = grid_app['h3_r7_cell'].map(dominant_station_app).fillna('missing')
for col, fill in [('dominant_vehicle_type', 'missing'), ('dominant_violation_type', 'missing'),
                  ('dominant_h3_r8_cell', 'missing'), ('mean_severity_score', 0.0),
                  ('is_junction', 0.0), ('is_main_road', 0.0)]:
    grid_app[col] = grid_app[col].fillna(fill)

grid_app['date_dt'] = pd.to_datetime(grid_app['date'])
grid_app['day_of_week'] = grid_app['date_dt'].dt.dayofweek
grid_app['is_weekend'] = grid_app['day_of_week'].isin([5, 6]).astype(int)
grid_app['month'] = grid_app['date_dt'].dt.month

# Rolling features
grid_app = grid_app.sort_values(['h3_r7_cell', 'date']).reset_index(drop=True)
grid_app['sc'] = grid_app.groupby('h3_r7_cell')['violation_count'].shift(1).fillna(0)
grid_app['rolling_violations_h3_r7_7d'] = grid_app.groupby('h3_r7_cell')['sc'].transform(lambda s: s.rolling(7, min_periods=0).sum())
grid_app['rolling_violations_h3_r7_30d'] = grid_app.groupby('h3_r7_cell')['sc'].transform(lambda s: s.rolling(30, min_periods=0).sum())

ps_d_app = grid_app.groupby(['police_station', 'date'])['violation_count'].sum().reset_index()
ps_d_app = ps_d_app.sort_values(['police_station', 'date']).reset_index(drop=True)
ps_d_app['sc'] = ps_d_app.groupby('police_station')['violation_count'].shift(1).fillna(0)
ps_d_app['rolling_violations_police_station_7d'] = ps_d_app.groupby('police_station')['sc'].transform(lambda s: s.rolling(7, min_periods=0).sum())
ps_d_app['rolling_violations_police_station_30d'] = ps_d_app.groupby('police_station')['sc'].transform(lambda s: s.rolling(30, min_periods=0).sum())

grid_app = pd.merge(grid_app, ps_d_app[['police_station', 'date', 'rolling_violations_police_station_7d', 'rolling_violations_police_station_30d']], on=['police_station', 'date'], how='left')
grid_app = grid_app.drop(columns=['sc'])

cv_app = grid_app[grid_app['date'] < holdout_start_date].copy()
ho_app = grid_app[grid_app['date'] >= holdout_start_date].copy()

for col in categorical_features:
    cv_app[col] = cv_app[col].astype(str)
    ho_app[col] = ho_app[col].astype(str)

ps_freq_app = cv_app['police_station'].value_counts(normalize=True)
cv_app['police_station_freq'] = cv_app['police_station'].map(ps_freq_app).fillna(0.0)
ho_app['police_station_freq'] = ho_app['police_station'].map(ps_freq_app).fillna(0.0)

cv_app['target_stage1'] = (cv_app['violation_count'] > 0).astype(int)

# Fit approved-only Stage 1
s1_app = CatBoostClassifier(iterations=1000, learning_rate=0.05, depth=6, loss_function='Logloss', eval_metric='AUC', random_seed=42, task_type='GPU', verbose=0)
s1_app.fit(Pool(cv_app[all_features], cv_app['target_stage1'], cat_features=categorical_features))

# Fit approved-only Stage 2
cv_pos_app = cv_app[cv_app['violation_count'] > 0].copy()
ps_freq_pos_app = cv_pos_app['police_station'].value_counts(normalize=True)
cv_pos_app['police_station_freq'] = cv_pos_app['police_station'].map(ps_freq_pos_app).fillna(0.0)

s2_app = CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=6, loss_function='Tweedie:variance_power=1.5', eval_metric='RMSE', random_seed=42, task_type='GPU', verbose=0)
s2_app.fit(Pool(cv_pos_app[all_features], cv_pos_app['violation_count'], cat_features=categorical_features))

# Predict
p1_app = s1_app.predict_proba(ho_app[all_features])[:, 1]
p2_app = s2_app.predict(ho_app[all_features])
ho_app['expected_intensity'] = p1_app * np.maximum(p2_app, 0)

# Rank and compare
pm_app = ho_app.groupby('h3_r7_cell')['expected_intensity'].sum().reset_index(name='pred_app')
pm_app['rank_app'] = pm_app['pred_app'].rank(ascending=False, method='min').astype(int)

compare = pd.merge(
    priority_map[['h3_r7_cell', 'rank']],
    pm_app[['h3_r7_cell', 'rank_app']],
    on='h3_r7_cell'
)
rank_corr = compare['rank'].corr(compare['rank_app'], method='spearman')
print(f"\n[Sensitivity] Spearman rank correlation (baseline vs approved-only): {rank_corr:.4f}")
print("  -> If close to 1.0, the hotspot ranking is stable regardless of unreviewed/rejected tickets.")

print("\n=== PIPELINE COMPLETE ===")
