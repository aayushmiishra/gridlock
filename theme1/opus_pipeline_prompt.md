# Task: build a complete, leakage-free CatBoost hurdle-model pipeline for parking-violation hotspot intensity prediction

## Context you must respect

This is a HackerEarth hackathon submission. The official rule (verbatim, non-negotiable):

> Participants must use only the datasets provided by HackerEarth for Problem Statements 1 and 2. The use of external datasets may result in disqualification and the submission will not be considered for evaluation.

This means: no external POI data, no external road-network graphs, no external weather/traffic data, no pretrained embeddings trained on other geo datasets. All features must be derivable from the columns already in the provided dataset (raw columns + engineered features computed from them). H3 hex indexing is fine because it's a deterministic geometric transform of `latitude`/`longitude` already in the dataset — it adds no external information, just re-keys existing coordinates.

Problem statement being solved (verbatim):

> Poor Visibility on Parking-Induced Congestion. On-street illegal parking and spillover parking near commercial areas, metro stations, and events choke carriageways and intersections. Enforcement is patrol-based and reactive. No heatmap of parking violations vs. congestion impact. Difficult to prioritize enforcement zones. How can AI-driven parking intelligence detect illegal parking hotspots and quantify their impact on traffic flow to enable targeted enforcement?

The deliverable is a ranked hotspot intensity map at the H3-cell × time-window level, with an interpretable model (CatBoost, no manual target/frequency encoding — let CatBoost handle categoricals natively) and a defensible validation strategy.

## Dataset specification (do not assume anything beyond this — these are the actual columns and actual EDA outputs)

298,450 rows, date range 2023-11-09 19:11:46+00:00 to 2024-04-08 17:30:46+00:00, 0 duplicate rows, 0 duplicate IDs, 0 out-of-Bengaluru coordinates.

### Raw columns (from `.info()`)

| # | Column | Non-null | Dtype |
|---|---|---|---|
| 0 | id | 298450 | str |
| 1 | latitude | 298450 | float64 |
| 2 | longitude | 298450 | float64 |
| 3 | location | 295409 | str |
| 4 | vehicle_number | 298450 | str |
| 5 | vehicle_type | 298450 | str |
| 6 | description | 0 | float64 |
| 7 | violation_type | 298450 | str (stringified list, e.g. `["WRONG PARKING","PARKING NEAR ROAD CROSSING"]`) |
| 8 | offence_code | 298450 | str (stringified list, e.g. `[112,104]`) |
| 9 | created_datetime | 298450 | str (timestamp, UTC, e.g. `2023-11-20 00:28:46+00`) |
| 10 | closed_datetime | 0 | float64 |
| 11 | modified_datetime | 298450 | str |
| 12 | device_id | 298450 | str |
| 13 | created_by_id | 298445 | str |
| 14 | center_code | 287190 | float64 |
| 15 | police_station | 298445 | str |
| 16 | data_sent_to_scita | 298450 | bool |
| 17 | junction_name | 298445 | str |
| 18 | action_taken_timestamp | 0 | float64 |
| 19 | data_sent_to_scita_timestamp | 42161 | str |
| 20 | updated_vehicle_number | 173196 | str |
| 21 | updated_vehicle_type | 173196 | str |
| 22 | validation_status | 173196 | str |
| 23 | validation_timestamp | 173196 | str |

Note: `validation_status` has 173,196 non-null out of 298,450 — the remainder are `not_reviewed` (confirmed from value_counts below, so `not_reviewed` is present as an explicit string value, not represented as null in some exports — verify this when you load the actual file: if `not_reviewed` appears in `.value_counts()` but the column shows only 173,196 non-null in `.info()`, then `not_reviewed` rows are NaN in the raw file and get filled with the string `"not_reviewed"` downstream before that value_counts was run. Check this explicitly in code with `df['validation_status'].isna().sum()` before assuming. Do not silently assume which case it is.)

### EDA outputs already computed (ground truth — use these to sanity-check your own code's output, don't recompute blindly and accept silently different numbers without flagging the discrepancy)

```
MULTI-VIOLATION TICKETS (>1 violation type): 40110 (13.4%)

TOP 5 VEHICLE TYPES:
SCOOTER           94856
CAR               88870
MOTOR CYCLE       40811
PASSENGER AUTO    37813
MAXI-CAB          11372

TOP 5 VIOLATION TYPES (violation_type_parsed, i.e. exploded/parsed from the stringified list):
WRONG PARKING             164977
NO PARKING                139050
PARKING IN A MAIN ROAD     23943
DEFECTIVE NUMBER PLATE      7848
PARKING ON FOOTPATH         3757

VALIDATION STATUS:
not_reviewed    125254
approved        115400
rejected         49754
created1          7044
processing         678
duplicate          320

PEAK HOUR: 10:00 with 32580 violations
PEAK DAY OF WEEK: Sunday
BUSIEST POLICE STATION: Upparpet with 34468 violations
OUT-OF-BENGALURU COORDS: 0
```

Validation status, sliced by hour / police station / vehicle type / violation type, was plotted and is **nearly flat everywhere (60-75% approved range regardless of slice)** — this was visually confirmed across all four breakdown charts. This is an important finding: it means `validation_status` is **weakly predictable from the available features** and should NOT be the primary modeling target. It is not strongly informative of hotspot intensity either — it reflects officer/back-office review outcomes, not violation frequency or congestion impact. Do not build the primary pipeline around predicting `validation_status`. It may optionally be used as an auxiliary data-quality filter (see "approved-only sensitivity check" below) but never as the main target.

### Already-completed feature engineering (the prior EDA session ran this; you must re-derive it from scratch in your pipeline code so it's self-contained, reproducing the same logic)

**Spatial (H3, resolution 7 and 8, derived purely from `latitude`/`longitude` — no external data):**
```
h3_r7_cell, h3_r8_cell        — H3 hex IDs
h3_r7_violation_count          — count of violations historically in that hex
h3_r7_dominant_violation       — most common violation type in that hex
```
Sample output confirmed working:
```
latitude    longitude   h3_r7_cell        h3_r8_cell         h3_r7_violation_count  h3_r7_dominant_violation
12.925557   77.618665   87618925cffffff   88618925c1fffff    3111                   NO PARKING
12.905463   77.700778   876189272ffffff   8861892729fffff    405                    WRONG PARKING
```

**Temporal:**
```
created_datetime_ist (converted from UTC to IST, UTC+5:30)
hour, day_of_week, is_weekend
hour_sin, hour_cos (cyclical encoding)
is_peak_hour (binary, defined as hour in 9am-12pm based on observed peak at hour 10)
```

**Vehicle × violation interaction:**
```
num_violations (count of parsed violation_type list items per row)
has_parking_near_crossing (binary)
violation_severity_score (ordinal score, e.g. WRONG PARKING + PARKING NEAR ROAD CROSSING = 6 in the sample, NO PARKING alone = 2, WRONG PARKING + PARKING IN A MAIN ROAD = 5 — the exact ordinal mapping used previously is not fully specified; you must define and document an explicit, justified severity ordinal scale rather than guessing the prior one)
```

**Location string features:**
```
is_main_road (binary, regex match on "Main Road" in location string)
is_junction (binary, derived from junction_name != "No Junction")
police_station_freq (frequency of that police_station value)
```
**CRITICAL WARNING:** in the prior EDA, `police_station_freq` was computed as a global frequency across the full 298,450-row dataset before any train/validation split. This is target-adjacent leakage risk if frequency correlates with the target and the same global frequency value leaks test-fold information into training folds. In your pipeline, if you keep any frequency-style feature, you MUST recompute it fold-internally (train-fold-only) inside cross-validation, never on the full dataset. State this explicitly in your pipeline as a fixed bug from the EDA-stage code.

**Hotspot density (rolling window):**
```
rolling_violations_police_station_7d
rolling_violations_h3_r7_7d
```
Sample output confirmed working:
```
id            police_station     rolling_violations_police_station_7d   h3_r7_cell        rolling_violations_h3_r7_7d
FKID000000    Madiwala           21.0                                   87618925cffffff   148.0
FKID000001    Bellandur          277.0                                  876189272ffffff   65.0
```
These rolling counts were computed using `created_datetime`, which is correct in principle (only uses past data relative to each row) but you must verify in code that the rolling window is strictly backward-looking (uses `.rolling(window='7D', closed='left')` or equivalent — not a centered or look-ahead window) before reusing this feature. If the prior implementation used a leaky (centered/forward-looking) window, fix it.

## Why this is a hurdle-model count-regression problem, not row-level classification (decision rationale — do not deviate without justification)

The problem statement asks to "detect illegal parking hotspots and quantify their impact... to enable targeted enforcement." This is a request for a ranked, continuous hotspot **intensity** measure over space and time, not a per-ticket classification. Per-ticket level (298,450 rows) is the wrong unit of analysis for this ask — a ticket is an observed event, not the prediction target. The prediction target should be: given a location (H3 cell) and a time window, how many violations should we expect, and is this a hotspot at all?

Research basis for the architecture (already gathered and validated in this conversation, do not re-derive from scratch, but you may verify if you have search access):
- A two-stage CatBoost hurdle model (classify whether a unit has any positive count, then regress the count conditional on being positive) is an established, published approach for zero-inflated geographic/road-segment count data — used for road-crash frequency modeling with CatBoost specifically, using a customized loss for the imbalanced classification stage and a customized count loss for the regression stage.
- CatBoost has native `Tweedie:variance_power=X` loss support (`X` strictly between 1 and 2, e.g. `1.5`), explicitly designed and documented by CatBoost for right-skewed, zero-heavy count targets — directly applicable to per-cell violation counts, which will be extremely zero/low-inflated at fine H3 resolution and high count at a small number of true hotspot cells (e.g. Upparpet-area cells showed rolling counts above 1000+ in the sample EDA output above).
- GBDT/CatBoost-family models are empirically shown to outperform deep learning approaches (FT-Transformer, TabNet, ResNet/MLP) specifically on irregular, heavy-tailed, skewed tabular feature distributions — which describes this dataset (violation counts, lat/lng, frequency-style features are all heavy-tailed). This justifies sticking to CatBoost only and not building a parallel deep learning model for the primary submission.
- Spatial cross-validation (grouping folds by H3 cell or police station, not random row splits) is necessary because random K-fold on point-level event data within the same hex cell leaks spatial autocorrelation between train and validation, producing an overoptimistic and non-generalizable CV score — and the task explicitly requires generalizing the enforcement-zone ranking, which is a spatial generalization claim.

If you disagree with any part of this architecture based on something concrete in the data (e.g., if aggregation collapses too much signal at chosen H3 resolution, or there are too few positive-cell rows for a meaningful 2-stage split), explicitly flag the disagreement and the data-driven reason before deviating. Do not silently substitute a different approach.

## Hard requirements

### 1. Columns to drop, and the exact justification for each (verify these against the actual loaded dataframe — do not drop blind)

| Column | Reason to drop |
|---|---|
| `action_taken_timestamp` | 0/298450 non-null. No information content. |
| `closed_datetime` | 0/298450 non-null. No information content. |
| `description` | 0/298450 non-null (dtype float64, i.e. entirely NaN). No information content. |
| `data_sent_to_scita_timestamp` | Only 42,161/298,450 populated; populated only after backend processing, i.e. post-event/post-prediction-time. Leakage. |
| `validation_timestamp` | Post-event (set only after manual review completes). Leakage if predicting anything related to review outcome or timing. |
| `updated_vehicle_number` | Set only after manual correction during review — post-event, leakage. |
| `updated_vehicle_type` | Same as above — post-event, leakage. |
| `validation_status` | This is a review-outcome label, weakly correlated with the features per the EDA (flat ~60-75% approval rate across every slice examined). It is not the modeling target for this pipeline (see rationale above) and using it as an input feature would leak review-process information not available at prediction time for new tickets. Drop from the feature set; optionally retain only for an isolated, clearly-labeled sensitivity analysis (see optional section below), never merged into the primary training features. |
| `id` | Identifier, not a feature. Retain separately as an index/key for joining predictions back to source rows, never as a model input. |
| `vehicle_number` | Direct vehicle identifier, no generalizable signal, extremely high cardinality, not related to hotspot location/time intensity. Drop from features (may retain for record-keeping/audit only). |
| `device_id` | Equipment identifier. Investigate cardinality and distribution in code before deciding: if it's highly correlated with `police_station` (i.e., one device per station) it's redundant; if it has independent signal (e.g. some devices are mobile and used across many locations) state that and justify whether to keep or drop. Do not drop or keep this without first checking `df.groupby('device_id')['police_station'].nunique().describe()` or equivalent. |
| `created_by_id` | Officer/operator identifier. Same treatment as `device_id` — check cardinality and correlation with station before deciding; document the decision with the actual numbers from code output, not assumption. |
| `data_sent_to_scita` (bool) | Investigate whether this flag is set at ticket-creation time (in which case it's a legitimate feature) or set later as part of backend processing (in which case it's leakage, similar to its timestamp counterpart). Check correlation/timing against `created_datetime` vs `modified_datetime` before deciding. Document the finding and the decision explicitly in code comments. |
| `modified_datetime` | Investigate whether modification can occur after review (leakage) or only at creation/immediately after (safe). If in doubt, drop — do not assume safety. |
| `offence_code` | Stringified list paired 1:1 with `violation_type` (same array length, same order, e.g. `[112,104]` matching `["WRONG PARKING","PARKING NEAR ROAD CROSSING"]`). This is a numeric encoding of the same information already captured by `violation_type_parsed` / `num_violations` / `violation_severity_score`. Verify this 1:1 correspondence in code (e.g. check that `len(offence_code_list) == len(violation_type_list)` for all rows), then drop to avoid redundant/duplicate-information features, OR if the mapping is not perfectly redundant, retain only as a categorical feature in its parsed/exploded form, not as a raw stringified list.
| `location` (raw string) | Retain only derived binary features (`is_main_road`); the raw free-text string itself should not be fed to CatBoost as a high-cardinality near-unique text field. Confirm cardinality (`df['location'].nunique()`) before any other handling — if it's closer to unique-per-row than meaningfully repeating, this confirms it should not be used directly. |

Columns to explicitly KEEP and use as features (raw or engineered): `latitude`, `longitude`, `vehicle_type`, `violation_type` (parsed), `police_station`, `junction_name`, `center_code`, `created_datetime` (as the time-window source), plus all engineered features listed in the "already-completed feature engineering" section above (after fixing the leakage/look-ahead issues flagged there).

### 2. Aggregation: row-level events to (H3 cell × time window) modeling table

Do not train CatBoost on the 298,450-row ticket table directly as the primary model. Aggregate to a `(h3_r7_cell, time_window)` grain. Choose and justify a time window granularity explicitly in code/comments (e.g. daily, or 6-hour blocks) — daily is the safer default given ~5 months of data and the need for enough positive examples per cell-day to make the count regression meaningful; state the tradeoff (finer windows = more zero-inflation and sparser positive signal; coarser windows = less actionable for "targeted enforcement" timing) and pick one, with the reasoning visible in code comments.

For each `(h3_r7_cell, time_window)` group, the target is `violation_count` = number of ticket rows in that cell-window. Carry forward aggregated features: dominant `vehicle_type` (mode), dominant `violation_type_parsed` (mode), `police_station` (mode, since a cell should map mostly to one station — verify this assumption in code with a crosstab and flag if it's not actually mostly 1:1), mean `violation_severity_score`, `is_weekend`, `hour`-derived features aggregated appropriately for the chosen window (e.g. if daily, you lose hour granularity at the row level — decide whether to keep an `hour_of_peak_violations_in_window` feature or drop hour-level cyclical features at the aggregate grain, and document the choice), `is_junction`, `is_main_road` (mean/proportion), `h3_r8_cell` (finer-grain context, mode), and the H3-level historical/rolling features — but recompute these rolling/historical features AFTER aggregation, not by carrying forward the row-level rolling features blindly, since the row-level rolling features were computed against a different (ticket-level) timeline.

### 3. Train/validation split — spatial group K-fold, not random row split

Use `sklearn.model_selection.GroupKFold` (or `StratifiedGroupKFold` if balancing the positive/zero ratio per fold is also needed — justify whichever is chosen) with `groups = h3_r7_cell` so that all time-windows belonging to the same hex cell stay together in either train or validation, never split across both. This prevents spatial leakage where the same physical location's patterns appear in both train and validation. Use at least 5 folds. Report metrics per fold, not just the average, so variance across spatial regions is visible (a hackathon judge will want to see this is not cherry-picked).

Additionally hold out a final **temporal** test slice (e.g. the last 3-4 weeks of the date range, since data runs 2023-11-09 to 2024-04-08) as a true holdout that is never touched during CV or hyperparameter tuning, to validate the model also generalizes forward in time, not just across the cells used for cross-validation. State explicitly in code comments which weeks are reserved for this and why (e.g. avoiding the anomalously low April 2024 partial-month volume visible in the EDA "Monthly trend" chart, where April shows roughly a quarter of other months' volume because the data simply ends mid-month — decide whether to exclude that partial month from both training and evaluation entirely, or to keep it and explicitly normalize/note the partial-month effect; do not silently let a partial month distort a monthly aggregate feature or a temporal holdout's interpretation).

### 4. Stage 1 — binary hotspot classifier (CatBoostClassifier)

- Target: binary, 1 if `violation_count > 0` for that cell-window, 0 otherwise (i.e., is this cell-window a "hotspot occurrence" at all). State the actual class balance found in the aggregated data (compute and print it — do not assume it is balanced or assume any specific imbalance ratio).
- Categorical features passed via CatBoost's native `cat_features` parameter (column names or indices) — explicitly do NOT manually one-hot encode, target-encode, or frequency-encode any categorical column yourself. This includes `h3_r7_cell`, `h3_r8_cell`, `police_station`, `junction_name`, `vehicle_type` (mode), `violation_type_parsed` (mode), `day_of_week`. Let CatBoost's internal ordered target statistics handle this — that is the entire point of using CatBoost here, confirmed as best practice for high-cardinality categoricals like hex cell IDs and station names.
- Loss function: start with `Logloss`; if class imbalance found in the actual data is severe (e.g. positive rate far from 50%), use `class_weights` or `scale_pos_weight`-equivalent CatBoost parameter (`class_weights=[w0, w1]` or `auto_class_weights='Balanced'`) and justify the choice based on the measured imbalance, not a guess.
- Use `eval_set` with the spatial GroupKFold validation fold and `early_stopping_rounds` to prevent overfitting; report `AUC`, `F1`, `precision`, `recall` per fold (accuracy alone is not adequate given likely imbalance — justify in comments why accuracy is reported, if at all, only as a secondary metric).

### 5. Stage 2 — count regressor (CatBoostRegressor), trained only on hotspot-positive rows

- Train only on rows from Stage 1's positive class (`violation_count > 0`) — i.e., conditional count regression, which is the defining property of a hurdle model.
- Loss function: `Tweedie:variance_power=X` where `X` is strictly between 1 and 2 (CatBoost's required range for this parameter — confirm this constraint in your code/comments, e.g. try `1.5` as a documented reasonable default for right-skewed insurance/event-count style data, then justify or tune from there) — this is CatBoost's correctly-named loss function string, verified directly against CatBoost's own documentation and tutorials. Do not invent a different loss string.
- Same categorical-feature handling as Stage 1 (native `cat_features`, no manual encoding).
- Same spatial GroupKFold validation strategy, consistent fold assignment with Stage 1 (i.e. use the same fold split object/seed so Stage 1 and Stage 2 results are comparable across the same spatial folds).
- Report `MAE`, `RMSE`, and `Poisson deviance` or similar count-appropriate metric per fold; do not rely on R² alone, which is a poor fit metric for heavily skewed count data.

### 6. Combine into final hotspot intensity score

`hotspot_intensity_score = P(hotspot | Stage 1) × E[count | hotspot, Stage 2]`

This is the expected violation count per cell-window, properly accounting for both "will this happen at all" and "how bad is it if it does." Produce a final ranked table of H3 cells (aggregate the per-window score appropriately, e.g. mean or sum across time windows within the evaluation period — justify the choice) for the enforcement-prioritization deliverable.

### 7. Interpretability — SHAP

Run CatBoost's native SHAP support (`model.get_feature_importance(pool, type='ShapValues')` or via the `shap` library's `TreeExplainer`, either is acceptable — pick one and justify) on both Stage 1 and Stage 2 models. Produce:
- Global feature importance ranking for each stage.
- At least one summary visualization (e.g. SHAP summary/beeswarm plot) for each stage.
This is required because the problem statement explicitly asks to "quantify impact" and "enable targeted enforcement" — judges will expect the model to explain *why* a cell is flagged, not just *that* it is flagged.

### 8. Optional sensitivity check (clearly separated from the primary pipeline, must not contaminate it)

If time permits, as a secondary/appendix analysis only: check whether restricting the training data to `validation_status == 'approved'` tickets only (i.e., tickets confirmed legitimate after review) changes the hotspot ranking meaningfully versus using all tickets. This tests whether unreviewed/rejected tickets are adding noise. This must be run as a completely separate, clearly labeled experiment — never merge `validation_status` into the primary feature set, and never let this experiment's row filtering silently become the default pipeline behavior.

## Things to verify before considering the pipeline complete (explicit checklist — go through each one and state pass/fail with the actual evidence, not an assumption)

1. Confirm 0 duplicate rows and 0 duplicate IDs on the actual loaded file (matches stated EDA).
2. Confirm `latitude`/`longitude` ranges are consistent with Bengaluru bounds and 0 out-of-bounds coordinates (matches stated EDA).
3. Confirm the rolling-window features are strictly backward-looking (no look-ahead) by spot-checking a few rows manually against raw data.
4. Confirm `police_station_freq` (or any frequency-style feature retained) is recomputed per-training-fold, not globally, before this pipeline is considered leakage-free.
5. Confirm the H3 cell to police_station mapping assumption (used in aggregation) with an actual crosstab/groupby — report the percentage of H3 cells that map to a single dominant police_station vs. cells that span multiple stations, and explicitly note any cells that don't fit the assumption cleanly.
6. Confirm the actual positive/zero class balance at the aggregated cell-window grain (printed number, not assumed).
7. Confirm GroupKFold produces folds with reasonably balanced total row counts (not wildly skewed by a few huge H3 cells dominating one fold) — print fold sizes.
8. Confirm the temporal holdout slice excludes or explicitly handles the partial/anomalous final month of data (April 2024 cutoff at day 8) rather than silently treating it as a full month.
9. Confirm Stage 2 is trained only on Stage 1's positive subset, not the full dataset.
10. Confirm no column in the final Stage 1 / Stage 2 feature sets appears in the "columns to drop" table above — do a final `assert` in code that the dropped-column list and the feature-list are disjoint.
11. Confirm CatBoost categorical features are passed as actual categorical dtype or via explicit `cat_features` indices/names to `Pool`/`fit`/`CatBoostClassifier`/`CatBoostRegressor` — not accidentally label-encoded or one-hot encoded anywhere upstream in the pipeline (grep the code for any `LabelEncoder`, `OneHotEncoder`, `pd.get_dummies`, or manual `.map()` target-encoding calls applied to the categorical columns listed above, and remove/flag any found).
12. Report final per-fold and holdout metrics in a single clear summary table at the end of the pipeline run, plus the SHAP outputs from requirement 7.

## Deliverable format

Provide:
1. Complete, runnable, well-commented Python pipeline code (pandas, h3, catboost, sklearn, shap) implementing every step above in order: load → drop columns (with justification comments per the table) → feature engineering (with leakage fixes per the "already-completed feature engineering" section) → aggregation to cell-window grain → spatial GroupKFold + temporal holdout split → Stage 1 CatBoostClassifier with native categoricals → Stage 2 CatBoostRegressor (Tweedie) on positive subset → combined score → SHAP for both stages → final ranked hotspot table → the verification checklist above with printed evidence for each item.
2. A short written summary (separate from code) explaining each major decision point (time-window granularity chosen, Tweedie variance_power chosen, number of folds, any column where the drop/keep decision required runtime investigation rather than being fixed in advance) and the evidence/reasoning behind it, written so it can be dropped directly into a hackathon submission writeup.

Do not silently change any of the above decisions (target definition, model family, validation strategy, loss functions) without first stating the reason in writing. If something in the actual loaded dataset contradicts an assumption made here (e.g. a column's null pattern differs from what's documented above, or H3-to-station mapping is messier than expected), surface it explicitly rather than quietly adapting around it.
