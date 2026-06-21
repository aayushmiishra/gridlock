import os
import ast
import pandas as pd
import numpy as np
import h3
import matplotlib.pyplot as plt
import seaborn as sns

def parse_list(x):
    if pd.isna(x):
        return []
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return [x]

def perform_spatial_feature_engineering(df):
    print("Performing Spatial Feature Engineering...")
    # 1. H3 cell resolutions 7 and 8
    df['h3_r7_cell'] = [h3.latlng_to_cell(lat, lng, 7) for lat, lng in zip(df['latitude'], df['longitude'])]
    df['h3_r8_cell'] = [h3.latlng_to_cell(lat, lng, 8) for lat, lng in zip(df['latitude'], df['longitude'])]
    
    # 2. Historical violations in that hex (h3_r7_violation_count)
    r7_counts = df['h3_r7_cell'].value_counts()
    df['h3_r7_violation_count'] = df['h3_r7_cell'].map(r7_counts)
    
    # 3. Dominant violation type per cell
    df_exploded = df[['h3_r7_cell', 'violation_type_parsed']].explode('violation_type_parsed')
    df_exploded = df_exploded.dropna(subset=['violation_type_parsed'])
    
    # Group by cell and get the mode (most common violation type)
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
    
    # 1. Same police station in last 7/30 days
    original_index = df.index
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
    
    # Map back to original dataframe order
    df['rolling_violations_police_station_7d'] = df_sorted['rolling_violations_police_station_7d'].loc[original_index]
    df['rolling_violations_police_station_30d'] = df_sorted['rolling_violations_police_station_30d'].loc[original_index]
    df['rolling_violations_h3_r7_7d'] = df_sorted['rolling_violations_h3_r7_7d'].loc[original_index]
    df['rolling_violations_h3_r7_30d'] = df_sorted['rolling_violations_h3_r7_30d'].loc[original_index]
    
    return df

def analyze_validation_status(df, output_path='theme1/validation_status_analysis.png'):
    print("Generating Validation Status Analysis Plots...")
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Slice by Hour
    hour_val = pd.crosstab(df['hour'], df['validation_status'], normalize='index') * 100
    hour_val.plot(kind='bar', stacked=True, ax=axes[0, 0], color=['#2b5c8f', '#d95f02'])
    axes[0, 0].set_title('Validation Status Distribution by Hour of Day')
    axes[0, 0].set_ylabel('Percentage (%)')
    axes[0, 0].set_xlabel('Hour of Day')
    
    # 2. Slice by Police Station (Top 10)
    top_stations = df['police_station'].value_counts().head(10).index
    df_top_stations = df[df['police_station'].isin(top_stations)]
    station_val = pd.crosstab(df_top_stations['police_station'], df_top_stations['validation_status'], normalize='index') * 100
    station_val.plot(kind='barh', stacked=True, ax=axes[0, 1], color=['#2b5c8f', '#d95f02'])
    axes[0, 1].set_title('Validation Status Distribution by Top 10 Police Stations')
    axes[0, 1].set_xlabel('Percentage (%)')
    axes[0, 1].set_ylabel('Police Station')
    
    # 3. Slice by Vehicle Type (Top 10)
    top_vehicles = df['vehicle_type'].value_counts().head(10).index
    df_top_vehicles = df[df['vehicle_type'].isin(top_vehicles)]
    vehicle_val = pd.crosstab(df_top_vehicles['vehicle_type'], df_top_vehicles['validation_status'], normalize='index') * 100
    vehicle_val.plot(kind='barh', stacked=True, ax=axes[1, 0], color=['#2b5c8f', '#d95f02'])
    axes[1, 0].set_title('Validation Status Distribution by Top 10 Vehicle Types')
    axes[1, 0].set_xlabel('Percentage (%)')
    axes[1, 0].set_ylabel('Vehicle Type')
    
    # 4. Slice by Violation Type
    df_exploded_val = df[['validation_status', 'violation_type_parsed']].explode('violation_type_parsed').reset_index(drop=True)
    df_exploded_val = df_exploded_val.dropna(subset=['violation_type_parsed'])
    top_violations = df_exploded_val['violation_type_parsed'].value_counts().head(10).index
    df_top_violations = df_exploded_val[df_exploded_val['violation_type_parsed'].isin(top_violations)]
    violation_val = pd.crosstab(df_top_violations['violation_type_parsed'], df_top_violations['validation_status'], normalize='index') * 100
    violation_val.plot(kind='barh', stacked=True, ax=axes[1, 1], color=['#2b5c8f', '#d95f02'])
    axes[1, 1].set_title('Validation Status Distribution by Top 10 Violation Types')
    axes[1, 1].set_xlabel('Percentage (%)')
    axes[1, 1].set_ylabel('Violation Type')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Validation status analysis saved to {output_path}")

def main():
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
    
    # Parse lists
    df['violation_type_parsed'] = df['violation_type'].apply(parse_list)
    
    # Apply all feature engineering pipelines
    df = perform_spatial_feature_engineering(df)
    df = perform_temporal_feature_engineering(df)
    df = perform_vehicle_violation_interactions(df)
    df = perform_location_string_features(df)
    df = perform_hotspot_density(df)
    
    # Generate validation status plots
    analyze_validation_status(df)
    
    # Save a small sample of the new features to verify
    sample_columns = [
        'id', 'h3_r7_cell', 'h3_r7_violation_count', 'h3_r7_dominant_violation',
        'hour', 'is_peak_hour', 'num_violations', 'violation_severity_score',
        'is_main_road', 'rolling_violations_police_station_7d', 'rolling_violations_h3_r7_7d'
    ]
    print("\nSample of Engineered Features:")
    print(df[sample_columns].head(10))

if __name__ == '__main__':
    main()
