import numpy as np
import pandas as pd
import h3
import os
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
df = pd.read_csv(csv_path)


# def parse_list(x):
#         return []
#     try:
#         return ast.literal_eval(x)
#     except (ValueError, SyntaxError):
#         return [x]

df['violation_type_parsed'] = df['violation_type'].apply(parse_list)
df['num_violations'] = df['violation_type_parsed'].apply(len)

ROAD_IMPACT_WEIGHTS = {
    'DOUBLE PARKING': 1.0,
    'PARKING OPPOSITE TO ANOTHER PARKED VEHICLE': 1.0,
    'PARKING IN A MAIN ROAD': 0.9,
    'PARKING NEAR ROAD CROSSING': 0.9,
    'PARKING NEAR TRAFFIC LIGHT OR ZEBRA CROSS': 0.9,
    'PARKING NEAR BUSTOP/SCHOOL/HOSPITAL ETC': 0.7,
    'WRONG PARKING': 0.6,
    'PARKING ON FOOTPATH': 0.5,
    'NO PARKING': 0.5,
    'PARKING OTHER THAN BUS STOP': 0.4,
    'REFUSE TO GO FOR HIRE': 0.0,
    'DEMANDING EXCESS FARE': 0.0,
    'DEFECTIVE NUMBER PLATE': 0.0,
    'WITHOUT SIDE MIRROR': 0.0,
    'USING BLACK FILM/OTHER MATERIALS': 0.0,
}
DEFAULT_WEIGHT = 0.5

def max_impact_weight(violation_list):
    if not violation_list:
        return DEFAULT_WEIGHT
    return max(ROAD_IMPACT_WEIGHTS.get(v, DEFAULT_WEIGHT) for v in violation_list)

df['road_impact_weight'] = df['violation_type_parsed'].apply(max_impact_weight)

# peak hr flags here
hourly_counts = df['hour'].value_counts()
peak_threshold = float(hourly_counts.median())
peak_hours = set(hourly_counts[hourly_counts.gt(peak_threshold)].index)
df['is_peak_hour'] = df['hour'].isin(peak_hours)

print('Peak hours (volume above median):', sorted(peak_hours))


# spatial index
H3_RESOLUTION = 9 
df['h3_cell'] = [h3.latlng_to_cell(lat, lng, H3_RESOLUTION) for lat, lng in zip(df['latitude'], df['longitude'])]
print('Rows:', len(df))
print('Unique H3 cells:', df['h3_cell'].nunique())