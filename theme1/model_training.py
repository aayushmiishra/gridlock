# %% [markdown]
# # Violation Ticket Validation - CatBoost GPU Model
# This script trains a CatBoost classifier on the GPU to predict the validation status (`approved` vs `rejected`) of traffic violation tickets.
# It uses spatial, temporal, vehicle, location, and density features.
# 
# ## Conversion to Jupyter Notebook
# You can easily convert this file into a `.ipynb` notebook by running:
# ```bash
# jupytext --to notebook theme1/model_training.py
# -- or --
# ipynb-py-convert theme1/model_training.py theme1/model_training.ipynb
# ```

# %%
import os
import ast
import pandas as pd
import numpy as np
import h3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve
from catboost import CatBoostClassifier, Pool
from catboost.utils import get_gpu_device_count

# Verify GPU availability
print("Number of GPUs available for CatBoost:", get_gpu_device_count())

# Set plot style for premium visuals
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'figure.figsize': (10, 6),
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# %% [markdown]
# ## 1. Load Data
# We load the cleaned police violations dataset and parse list-like columns.

# %%
def parse_list(x):
    if pd.isna(x):
        return []
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return [x]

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

print(f"Loading data from {csv_path}...")
df = pd.read_csv(csv_path)

# Parse list fields
df['violation_type_parsed'] = df['violation_type'].apply(parse_list)

# %% [markdown]
# ## 2. Feature Engineering
# We define functions to construct spatial, temporal, vehicle-violation, location, and rolling hotspot features.

# %%
def perform_spatial_feature_engineering(df):
    print("Performing Spatial Feature Engineering...")
    # 1. H3 cell resolutions 7 and 8
    df['h3_r7_cell'] = [h3.latlng_to_cell(lat, lng, 7) for lat, lng in zip(df['latitude'], df['longitude'])]
    df['h3_r8_cell'] = [h3.latlng_to_cell(lat, lng, 8) for lat, lng in zip(df['latitude'], df['longitude'])]
    
    # 2. Historical violations in that hex
    r7_counts = df['h3_r7_cell'].value_counts()
    df['h3_r7_violation_count'] = df['h3_r7_cell'].map(r7_counts)
    
    # 3. Dominant violation type per cell
    df_exploded = df[['h3_r7_cell', 'violation_type_parsed']].explode('violation_type_parsed')
    df_exploded = df_exploded.dropna(subset=['violation_type_parsed'])
    
    dominant_violation = df_exploded.groupby('h3_r7_cell')['violation_type_parsed'].agg(
        lambda x: x.mode().iloc[0] if not x.empty else np.nan
    )
    df['h3_r7_dominant_violation'] = df['h3_r7_cell'].map(dominant_violation)
    return df

def perform_temporal_feature_engineering(df):
    print("Performing Temporal Feature Engineering...")
    # Extract datetime components
    df['created_datetime_ist'] = pd.to_datetime(df['created_datetime'], format='mixed', errors='coerce', utc=True).dt.tz_convert('Asia/Kolkata')
    df['created_datetime_ist'] = df['created_datetime_ist'].ffill().bfill()
    df['hour'] = df['created_datetime_ist'].dt.hour
    df['day_of_week'] = df['created_datetime_ist'].dt.dayofweek
    df['month'] = df['created_datetime_ist'].dt.month
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    # Cyclical encoding for hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0)
    
    # Peak hour flag (9 AM to 12 PM - inclusive of 9, 10, 11)
    df['is_peak_hour'] = df['hour'].between(9, 11).astype(int)
    return df

def perform_vehicle_violation_interactions(df):
    print("Performing Vehicle x Violation Interaction...")
    # 1. Number of violations per ticket
    df['num_violations'] = df['violation_type_parsed'].apply(len)
    
    # 2. has_parking_near_crossing
    df['has_parking_near_crossing'] = df['violation_type_parsed'].apply(
        lambda x: int('PARKING NEAR ROAD CROSSING' in x)
    )
    
    # 3. violation_severity_score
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
    return df

def perform_location_string_features(df):
    print("Performing Location String Feature Engineering...")
    # 1. is_main_road
    df['is_main_road'] = df['location'].fillna('').str.contains('Main Road', case=False, na=False).astype(int)
    
    # 2. is_junction
    df['is_junction'] = ((df['junction_name'].notna()) & (df['junction_name'] != 'No Junction')).astype(int)
    
    # 3. police_station frequency encoding
    ps_freq = df['police_station'].value_counts() / len(df)
    df['police_station_freq'] = df['police_station'].map(ps_freq)
    return df

def perform_hotspot_density(df):
    print("Performing Hotspot Density Feature Engineering (Rolling Window)...")
    
    original_index = df.index
    # 1. Same police station in last 7/30 days
    df_sorted = df.copy()
    df_sorted = df_sorted.sort_values(['police_station', 'created_datetime_ist'], na_position='last')
    
    rolled_7d_ps = df_sorted.groupby('police_station', dropna=False).rolling('7D', on='created_datetime_ist')['id'].count()
    df_sorted['rolling_violations_police_station_7d'] = rolled_7d_ps.values
    
    rolled_30d_ps = df_sorted.groupby('police_station', dropna=False).rolling('30D', on='created_datetime_ist')['id'].count()
    df_sorted['rolling_violations_police_station_30d'] = rolled_30d_ps.values
    
    # 2. Same H3 cell in last 7/30 days
    df_sorted = df_sorted.sort_values(['h3_r7_cell', 'created_datetime_ist'], na_position='last')
    
    rolled_7d_h3 = df_sorted.groupby('h3_r7_cell', dropna=False).rolling('7D', on='created_datetime_ist')['id'].count()
    df_sorted['rolling_violations_h3_r7_7d'] = rolled_7d_h3.values
    
    rolled_30d_h3 = df_sorted.groupby('h3_r7_cell', dropna=False).rolling('30D', on='created_datetime_ist')['id'].count()
    df_sorted['rolling_violations_h3_r7_30d'] = rolled_30d_h3.values
    
    # Map back to original order
    df['rolling_violations_police_station_7d'] = df_sorted['rolling_violations_police_station_7d'].loc[original_index]
    df['rolling_violations_police_station_30d'] = df_sorted['rolling_violations_police_station_30d'].loc[original_index]
    df['rolling_violations_h3_r7_7d'] = df_sorted['rolling_violations_h3_r7_7d'].loc[original_index]
    df['rolling_violations_h3_r7_30d'] = df_sorted['rolling_violations_h3_r7_30d'].loc[original_index]
    
    return df

# %% [markdown]
# Run the pipeline to construct the feature matrix:

# %%
df = perform_spatial_feature_engineering(df)
df = perform_temporal_feature_engineering(df)
df = perform_vehicle_violation_interactions(df)
df = perform_location_string_features(df)
df = perform_hotspot_density(df)

# %% [markdown]
# ## 3. Prepare Target and Split Data
# We select tickets that have been reviewed (either `approved` or `rejected`), encode the target to `0/1`, define features, and split the data.

# %%
# Filter for reviews
model_df = df[df['validation_status'].isin(['approved', 'rejected'])].copy()

# Encode target variable (approved = 1, rejected = 0)
model_df['target'] = (model_df['validation_status'] == 'approved').astype(int)

# Define feature columns
categorical_features = ['vehicle_type', 'police_station', 'h3_r7_cell', 'h3_r7_dominant_violation']
numerical_features = [
    'h3_r7_violation_count', 'hour', 'day_of_week', 'month', 'is_weekend',
    'hour_sin', 'hour_cos', 'is_peak_hour', 'num_violations', 'has_parking_near_crossing',
    'violation_severity_score', 'is_main_road', 'is_junction', 'police_station_freq',
    'rolling_violations_police_station_7d', 'rolling_violations_police_station_30d',
    'rolling_violations_h3_r7_7d', 'rolling_violations_h3_r7_30d'
]

features = categorical_features + numerical_features

# Fill missing values for categorical features
for col in categorical_features:
    model_df[col] = model_df[col].fillna('missing').astype(str)

# Select X and y
X = model_df[features]
y = model_df['target']

# Stratified split to preserve class ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train set size: {X_train.shape[0]} rows")
print(f"Test set size: {X_test.shape[0]} rows")
print(f"Class ratio (approved / rejected) in Train: {y_train.mean():.3f}")

# %% [markdown]
# ## 4. Train CatBoost Model on GPU
# We define the CatBoost pools and specify the `task_type='GPU'` to offload calculations to the graphics card.

# %%
# Define CatBoost Pools
train_pool = Pool(X_train, y_train, cat_features=categorical_features)
test_pool = Pool(X_test, y_test, cat_features=categorical_features)

# Configure CatBoost Classifier to run on GPU
model = CatBoostClassifier(
    iterations=1200,
    learning_rate=0.06,
    depth=6,
    loss_function='Logloss',
    eval_metric='AUC',
    random_seed=42,
    task_type='GPU',            # RUNNING ON GPU
    early_stopping_rounds=100,  # Prevent overfitting
    verbose=100                 # Output progress every 100 iterations
)

# Train the model
print("Training CatBoost classifier on GPU...")
model.fit(train_pool, eval_set=test_pool, use_best_model=True)

# %% [markdown]
# ## 5. Evaluate the Model
# We evaluate the performance of our GPU-trained CatBoost model on the test dataset.

# %%
# Generate predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Classification Report
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred, target_names=['rejected', 'approved']))

# ROC AUC
auc_score = roc_auc_score(y_test, y_prob)
print(f"ROC AUC Score: {auc_score:.4f}")

# %% [markdown]
# ### Confusion Matrix Visualization

# %%
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Rejected', 'Approved'], yticklabels=['Rejected', 'Approved'])
plt.title('Confusion Matrix')
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'model_confusion_matrix.png'), dpi=150)
plt.show()

# %% [markdown]
# ### ROC and Precision-Recall Curves

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_score:.3f})')
axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
axes[0].set_xlim([0.0, 1.0])
axes[0].set_ylim([0.0, 1.05])
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('Receiver Operating Characteristic (ROC)')
axes[0].legend(loc="lower right")

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_prob)
axes[1].plot(recall, precision, color='forestgreen', lw=2, label='Precision-Recall Curve')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall Curve')
axes[1].legend(loc="lower left")

plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'model_evaluation_curves.png'), dpi=150)
plt.show()

# %% [markdown]
# ## 6. Feature Importances
# We analyze feature contributions to understand the decision-making logic of the model.

# %%
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': model.get_feature_importance()
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis')
plt.title('CatBoost Feature Importance')
plt.xlabel('Feature Importance Value')
plt.ylabel('Features')
plt.tight_layout()
plt.savefig(os.path.join(script_dir, 'model_feature_importance.png'), dpi=150)
plt.show()

print("\n=== FEATURE IMPORTANCE RANKING ===")
print(importance_df.to_string(index=False))

# %% [markdown]
# ## 7. Save Model
# Finally, we save the trained CatBoost model for inference.

# %%
model_save_path = os.path.join(script_dir, 'catboost_validation_model.cbm')
model.save_model(model_save_path)
print(f"\nTrained model successfully saved to: {model_save_path}")
