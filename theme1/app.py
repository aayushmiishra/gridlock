import os
import pandas as pd
import h3
import gradio as gr
import plotly.express as px
import plotly.graph_objects as go

# Determine paths dynamically relative to the script directory
script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'

# Find ranked_hotspots_holdout.csv
possible_ranked_paths = [
    os.path.join(script_dir, 'ranked_hotspots_holdout.csv'),
    os.path.join(script_dir, 'theme1', 'ranked_hotspots_holdout.csv'),
    os.path.join(script_dir, '..', 'theme1', 'ranked_hotspots_holdout.csv'),
    os.path.join('theme1', 'ranked_hotspots_holdout.csv'),
    'ranked_hotspots_holdout.csv'
]
RANKED_PATH = next((p for p in possible_ranked_paths if os.path.exists(p)), None)
if RANKED_PATH is None:
    RANKED_PATH = os.path.join(script_dir, 'ranked_hotspots_holdout.csv')

# Find jan2may_police_violations.csv
possible_raw_paths = [
    os.path.join(script_dir, 'jan2may_police_violations.csv'),
    os.path.join(script_dir, 'theme1', 'jan2may_police_violations.csv'),
    os.path.join(script_dir, '..', 'theme1', 'jan2may_police_violations.csv'),
    os.path.join('theme1', 'jan2may_police_violations.csv'),
    'jan2may_police_violations.csv'
]
RAW_PATH = next((p for p in possible_raw_paths if os.path.exists(p)), None)
if RAW_PATH is None:
    RAW_PATH = os.path.join(script_dir, 'jan2may_police_violations.csv')

print(f"Loading ranked hotspots from: {RANKED_PATH}")
ranked_df = pd.read_csv(RANKED_PATH)

# Attach lat/lon centers for mapping
centers = ranked_df['h3_r7_cell'].apply(lambda c: h3.cell_to_latlng(c))
ranked_df['lat'] = centers.apply(lambda x: x[0])
ranked_df['lon'] = centers.apply(lambda x: x[1])

STATIONS = sorted(ranked_df['police_station'].dropna().unique().tolist())

# ---- Build hourly distribution map once, for peak-hour labels ----
print(f"Loading raw violations from: {RAW_PATH}")
cv_df = pd.read_csv(RAW_PATH)
cv_df['violation_datetime'] = pd.to_datetime(cv_df['created_datetime'], errors='coerce', utc=True)
cv_df = cv_df.dropna(subset=['violation_datetime']).copy()
cv_df['violation_datetime'] = cv_df['violation_datetime'].dt.tz_convert('Asia/Kolkata')
cv_df['hour'] = cv_df['violation_datetime'].dt.hour
cv_df = cv_df.dropna(subset=['latitude', 'longitude']).copy()
cv_df['h3_r7_cell'] = [h3.latlng_to_cell(lat, lng, 7) for lat, lng in zip(cv_df['latitude'], cv_df['longitude'])]

hourly_pivot = cv_df.groupby(['h3_r7_cell', 'hour']).size().unstack(fill_value=0)
hourly_distribution_map = hourly_pivot.div(hourly_pivot.sum(axis=1), axis=0).to_dict(orient='index')
print(f'Ready. {len(ranked_df)} ranked hotspots, hourly profiles for {len(hourly_distribution_map)} cells.')


def format_hour(h):
    if h == 0:
        return "12am"
    elif h < 12:
        return f"{h}am"
    elif h == 12:
        return "12pm"
    else:
        return f"{h-12}pm"


def get_peak_hours(cell, top_n=3):
    if cell not in hourly_distribution_map:
        return "8am-10am, 5pm-7pm (generic rush)"
    hours = hourly_distribution_map[cell]
    top_indices = sorted(hours.items(), key=lambda x: x[1], reverse=True)[:top_n]
    top_indices = sorted(int(float(item[0])) for item in top_indices)

    ranges = []
    i = 0
    while i < len(top_indices):
        start = top_indices[i]
        end = start
        while i + 1 < len(top_indices) and top_indices[i + 1] == top_indices[i] + 1:
            end = top_indices[i + 1]
            i += 1
        ranges.append(format_hour(start) if start == end else f"{format_hour(start)}-{format_hour(end)}")
        i += 1
    return ", ".join(ranges)


def greedy_patrol_allocation(df, n_units, ring_distance, min_score):
    available = df[df['predicted_violations'] >= min_score].sort_values(
        'predicted_violations', ascending=False
    ).copy()
    available['covered'] = False
    selected = []

    for unit in range(1, n_units + 1):
        uncovered = available[~available['covered']]
        if uncovered.empty:
            break
        candidate = uncovered.iloc[0]
        cell = candidate['h3_r7_cell']
        neighbors = h3.grid_disk(cell, ring_distance)
        same_station_cells = available[
            available['police_station'] == candidate['police_station']
        ]['h3_r7_cell'].tolist()
        cover_set = set(neighbors).union(same_station_cells)

        selected.append({
            'unit': unit,
            'h3_cell': cell,
            'station': candidate['police_station'],
            'pred_score': candidate['predicted_violations'],
            'actual': candidate.get('actual_violations'),
            'historical_total': candidate.get('historical_total'),
            'peak_hours': get_peak_hours(cell),
            'lat': candidate['lat'],
            'lon': candidate['lon'],
        })
        available.loc[available['h3_r7_cell'].isin(cover_set), 'covered'] = True

    return pd.DataFrame(selected)

def build_map(plan_df, top_n_display):
    display_df = ranked_df.head(top_n_display)

    fig = px.scatter_mapbox(
        display_df,
        lat='lat', lon='lon',
        size='predicted_violations',
        color='predicted_violations',
        color_continuous_scale='OrRd',
        hover_name='police_station',
        hover_data={'rank': True, 'actual_violations': True, 'historical_total': True, 'lat': False, 'lon': False},
        size_max=28,
        zoom=10.3,
        height=560,
    )
    fig.update_traces(marker=dict(opacity=0.65), selector=dict(mode='markers'))

    if not plan_df.empty:
        fig.add_trace(go.Scattermapbox(
            lat=plan_df['lat'], lon=plan_df['lon'],
            mode='markers+text',
            marker=dict(size=22, color='red', symbol='circle'),
            text=[f"Unit {u}" for u in plan_df['unit']],
            textposition='top right',
            textfont=dict(color='black', size=12),
            hovertext=[f"Unit {row.unit} — {row.station}<br>Peak: {row.peak_hours}" for row in plan_df.itertuples()],
            hoverinfo='text',
            name='Patrol unit assigned',
        ))

    fig.update_layout(
        mapbox_style='open-street-map',
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01),
    )
    return fig

def run_allocation(n_units, ring_distance, min_score, top_n_display, station_filter):
    plan_df = greedy_patrol_allocation(ranked_df, int(n_units), int(ring_distance), float(min_score))

    coverage_pct = 0.0
    if not plan_df.empty:
        covered_cells = set()
        for cell in plan_df['h3_cell']:
            covered_cells |= set(h3.grid_disk(cell, int(ring_distance)))
        covered_score = ranked_df.loc[ranked_df['h3_r7_cell'].isin(covered_cells), 'predicted_violations'].sum()
        coverage_pct = covered_score / ranked_df['predicted_violations'].sum() * 100

    summary = (f"**{len(plan_df)} patrol units assigned** — covering an estimated "
               f"**{coverage_pct:.1f}%** of total predicted violation volume across "
               f"{len(ranked_df)} ranked hotspots.")

    plan_display = plan_df.drop(columns=['lat', 'lon']) if not plan_df.empty else plan_df
    map_fig = build_map(plan_df, int(top_n_display))

    return summary, plan_display, map_fig


def filter_ranked_table(station_filter, top_n_display):
    df = ranked_df.copy()
    if station_filter and station_filter != 'All':
        df = df[df['police_station'] == station_filter]
    return df.head(int(top_n_display)).drop(columns=['lat', 'lon'])

with gr.Blocks(title='Parking Intelligence Dashboard') as demo:
    gr.Markdown("#  Parking Intelligence Dashboard")
    gr.Markdown("Smart Congestion & Patrol Optimization")

    with gr.Tab('Map & Patrol Allocation'):
        with gr.Row():
            with gr.Column(scale=1):
                n_units = gr.Slider(1, 20, value=8, step=1, label='Patrol units available')
                ring_distance = gr.Slider(1, 4, value=2, step=1, label='Coverage ring (H3 rings per unit)')
                min_score = gr.Number(value=0, label='Minimum predicted-violation score to consider')
                top_n_display = gr.Slider(10, 180, value=60, step=10, label='Hotspots shown on map')
                station_filter_map = gr.Dropdown(['All'] + STATIONS, value='All', label='Filter by station (table below)')
                run_btn = gr.Button('Run Allocation', variant='primary')
                summary_box = gr.Markdown()
            with gr.Column(scale=2):
                map_plot = gr.Plot()

        gr.Markdown("### Assigned Patrol Plan")
        plan_table = gr.Dataframe(interactive=False)

        run_btn.click(
            run_allocation,
            inputs=[n_units, ring_distance, min_score, top_n_display, station_filter_map],
            outputs=[summary_box, plan_table, map_plot],
        )
        demo.load(
            run_allocation,
            inputs=[n_units, ring_distance, min_score, top_n_display, station_filter_map],
            outputs=[summary_box, plan_table, map_plot],
        )

    with gr.Tab('Ranked Hotspots'):
        with gr.Row():
            station_filter = gr.Dropdown(['All'] + STATIONS, value='All', label='Police station')
            top_n_table = gr.Slider(10, 180, value=180, step=10, label='Rows to show')
        ranked_table = gr.Dataframe(value=ranked_df.drop(columns=['lat', 'lon']), interactive=False)

        station_filter.change(filter_ranked_table, inputs=[station_filter, top_n_table], outputs=ranked_table)
        top_n_table.change(filter_ranked_table, inputs=[station_filter, top_n_table], outputs=ranked_table)

if __name__ == '__main__':
    demo.launch(theme=gr.themes.Soft())
