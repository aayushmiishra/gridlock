import h3
import pandas as pd
import numpy as np

df = pd.read_csv('jan2may_police_violations.csv')

hotspots = df.groupby('h3_cell').agg(
    violation_count=('id', 'count'),
    avg_impact_weight=('road_impact_weight', 'mean'),
    total_impact_weight=('road_impact_weight', 'sum'),
    peak_hour_share=('is_peak_hour', 'mean'),
).reset_index()

centers = hotspots['h3_cell'].apply(lambda c: h3.cell_to_latlng(c))
hotspots['center_lat'] = centers.apply(lambda x: x[0])
hotspots['center_lon'] = centers.apply(lambda x: x[1])

# z-score on log-count (counts are heavily right-skewed)
hotspots['log_count'] = np.log1p(hotspots['violation_count'])
hotspots['density_zscore'] = (
    (hotspots['log_count'] - hotspots['log_count'].mean()) / hotspots['log_count'].std()
)
hotspots['is_hotspot'] = hotspots['density_zscore'] > 1.5  # roughly top 7% of cells

hotspots = hotspots.sort_values('violation_count', ascending=False).reset_index(drop=True)

print('Total H3 cells:', len(hotspots))
print('Statistical hotspots:', hotspots['is_hotspot'].sum())
print('Hotspots cover %.1f%% of all violations' %
      (hotspots.loc[hotspots['is_hotspot'], 'violation_count'].sum() / hotspots['violation_count'].sum() * 100))
print(hotspots.head(15)[['h3_cell', 'violation_count', 'avg_impact_weight', 'peak_hour_share', 'is_hotspot']])