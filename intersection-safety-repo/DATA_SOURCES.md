# Data sources and terms

Confirm each source's current terms before redistributing anything. Items marked [confirm] need a check by the authors.

| Data | Source | What is in this repository | Notes |
|---|---|---|---|
| Crash counts, 2024 | Transportation Injury Mapping System (TIMS), UC Berkeley SafeTREC, https://tims.berkeley.edu | intersection-level counts only (`CRASH_COUNT`) | no individual crash records, no personal information; [confirm] TIMS terms of use |
| Traffic volume (AADT) | City of Sacramento traffic counts (2024, else 2023 to 2020) with imputation (`IMPUTATION_METHOD`) | one value per intersection | used only to build the label |
| Posted speed limits | City of Sacramento posted speed limit table; California Vehicle Code defaults (25 mph; 15 mph alleys) | resulting `SPEED_LIMIT*` fields | [confirm] source URL |
| Zoning | City of Sacramento zoning polygons (open data portal, https://data.cityofsacramento.org) [confirm dataset URL] | resulting zone fields and `zone_types_80m.csv`; polygons not included | needed only for `01_zone_types_80m.py` |
| Population | 2020 Census PL 94-171 (California) tract totals; tract found with the U.S. Census Bureau Geocoder, https://geocoding.geo.census.gov | `POPULATION` per intersection | public domain |
| Street View imagery | Google Street View Static API | **no images**; per-image detection boxes (`data/raw/detections.csv`) | [confirm] that sharing derived detections is consistent with Google's terms; if not, remove that file and keep only the intersection-level counts in `Crash_Data_v12_original.csv` (the confidence features in step 03 will then need regeneration by the authors) |
| Sign detector | Ultralytics YOLO11m, trained on 38 roadway classes | no weights | Ultralytics code and weights are AGPL-3.0 licensed |
| Current city policy context | City of Sacramento Vision Zero Action Plan (final draft 2027) | none | cited in the manuscript, references [11] to [16] |

Intersection locations are public street intersections; the data contain no personal, patient, or Veteran information.
