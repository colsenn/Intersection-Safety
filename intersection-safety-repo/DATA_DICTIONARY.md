# Data dictionary

## `data/raw/Crash_Data_v12_original.csv` (998 records) and `data/derived/Crash_Data_v12_merged.csv` (981 intersections)

One row per intersection. Columns used by the analysis:

| Column | Meaning |
|---|---|
| `ID` | intersection identifier (`Int.001` to `Int.998`; merged sites keep the ID of the record with more crashes) |
| `Latitude`, `Longitude` | WGS84 coordinates |
| `NAME_INTERSECTION`, `PRIMARY_RD`, `SECONDARY_RD` | street names |
| `CRASH_COUNT` | 2024 intersection crashes (TIMS); summed across merged records |
| `TRAFFIC_COUNT`, `TC_YR`, `IMPUTATION_METHOD` | annual average daily traffic, its year, and how it was obtained |
| `POPULATION` | census tract population (2020) |
| `SPEED_LIMIT` | intersection speed limit (maximum of the two legs); `SPEED_LIMIT_PRIMARY/SECONDARY`, `SPEED_SOURCE*` give the legs and whether posted or statutory |
| `SPEED_TRANSITION` | `yes` if the legs, or adjoining posted segments, have different limits |
| `ZONE_TYPE` (R, C, I, O), `ZONE_TYPE_NAME`, `ZONE_CODE`, `ZONE_DESCRIPTION`, `ZONE_MATCH` | zoning at the site (blank = outside the zoning layer); `ZONE_MATCH` says whether inside a polygon or nearest within 80 m |
| `ZONE_TRANSITION` | `yes` if two or more zoning types lie within 80 m |
| `images_processed`, `images_with_detection`, `total_detections`, `unique_classes`, `classes_present` | Street View summary (4 headings per record) |
| `n_<class>` | number of detected boxes of a sign/marking class (38 classes, e.g. `n_crosswalk`, `n_stopSignBack`, `n_oneWay`); merged sites use the larger of the two records |
| `headings_<class>` | number of headings where the class appeared (not used in the analysis) |
| `TIME`, `RATE_TRAF`, `RATE_POP`, `CRASH_INDEX_RAW`, `CRASH_INDEX`, `CLUSTER`, `CLUSTER2` | legacy columns from an earlier analysis; not used |

## `data/raw/detections.csv`

One row per detected object (blank class = image with no detection): `identifier` (intersection ID), `heading` (0, 90, 180, 270), `image` (file name), `class_id`, `class_name`, `confidence`, `x1,y1,x2,y2` (box in pixels, 640 by 640 images).

## `data/raw/zone_types_80m.csv`

`ID`, `zone_types_80m` (letters of the zoning types found within 80 m, e.g. `CR`), `n_zone_types_80m`.

## `data/raw/intersection_coordinates.csv`

`latitude`, `longitude`, `identifier`: input to the Street View downloader.

## `results/scored_intersections.csv` (981 rows)

All columns of the merged table plus: `zone_types_80m`, `n_zone_types_80m`, `y` (dangerous = 2 or more crashes), `zoned` (inside the zoning layer), `raw` (raw points), `score` (Risk Score 0 to 100), `tier` (Low, Moderate, High; `Provisional` for unzoned sites), `addr` and `addr_pct` (points from modifiable factors, raw and per 100), `mod_factors` (modifiable factors present), `recs` (suggested response classes), `drivers` (top three contributing factors).

## `results/Intersection_Safety_Score_and_Priority.xlsx`

Sheets: *Read Me*, *Scoring Key*, *Priority Ranking* (zoned sites; editable weights in B2:D2), *All Intersections*, *Model Evidence*.

## Other results files

`model_comparison.csv` (test metrics by model), `cascade_metrics.csv`, `tuned_hyperparameters.json`, `eb_danger_labels.csv` (SPF fit and PSI per site), `permutation_importance.csv`, `group_shuffle_auc_drop.csv`, `score_odds_ratios.csv`, `score_cv_auc.json`, `score_key.json` (points), `merge_log.json` (merged records), `figure1_zone_transition.png`.
