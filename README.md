# Intersection safety: risk score and priority ranking (Sacramento case study)

Code and derived data for the manuscript *"A Transparent Risk Score and Priority Ranking for Urban
Intersection Safety Using Street-View Sign Detection, Land-Use Transitions, and Crash History: A
Sacramento Case Study"* (manuscript in preparation).

**Archived release:** DOI [to be assigned by Zenodo] · **Repository:** [repository URL] · **License:** MIT (code); see `DATA_SOURCES.md` for data terms.

## What this does

For 981 Sacramento-area intersections (998 source records; 17 duplicate pairs merged) the code:

1. builds an Empirical Bayes "dangerous intersection" label (observed crashes above the safety performance
   function prediction, which here equals 2 or more crashes in 2024);
2. trains and compares five classifiers, ensembles, and a two-stage screening cascade using Street View sign
   detections, population, speed limit, zoning, and **zone transition** (zoning types within 80 m);
3. builds a six-factor points **risk score** (0 to 100) with tiers;
4. identifies potentially modifiable factors and computes a **priority index** for city planners.

Headline results (see the manuscript for details and limits): held-out test AUC 0.71 to 0.75 and F1 0.50 to
0.55 (50 dangerous test sites); among the 765 sites inside the city zoning layer, cross-validated AUC about
0.63 for the points score. Zone transition has a clear crude gradient but a small adjusted effect
(odds ratio 1.09 per added zone type, 95% CI 0.82 to 1.45). The score is a screening aid, not a safety certification.

## Repository layout

```
run_all.sh               reproduces everything from data/raw (about 1 minute)
requirements.txt         pinned versions (Python 3.10)
src/
  01_zone_types_80m.py   optional: zoning types within 80 m (needs the zoning GeoJSON, not included)
  02_merge_duplicates.py merges duplicate intersection records -> work/
  03_prediction_models.py  EB label, tuned classifiers, ensembles, cascade (run twice, see run_all.sh)
  04_permutation_importance.py  permutation importance and grouped shuffles
  05_score_and_priority.py      risk score, tiers, modifiable factors, priority ranking, workbook
  06_figure1.py          Figure 1
  prep/                  archival data-preparation scripts (see below)
data/
  raw/                   inputs used by the pipeline (see DATA_DICTIONARY.md)
  derived/               merged analysis table (output of step 02, included for convenience)
results/                 outputs reported in the manuscript
DATA_DICTIONARY.md  DATA_SOURCES.md  CITATION.cff  LICENSE
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash run_all.sh                                          # or run the steps in src/ in order
```

`run_all.sh` writes to `work/` (temporary) and `results/`. Model, score, and importance outputs were checked to match the numbers in the
manuscript on the pinned versions; other library versions may give slightly different tuned models.
Options: `python3 src/02_merge_duplicates.py --crash-rule max` runs the sensitivity analysis that takes the larger
instead of the sum of crash counts for merged sites.

The score workbook contains Excel formulas (rank and index). Open it in Excel or LibreOffice to recalculate;
the priority weights (cells B2:D2 of the *Priority Ranking* sheet) can be changed there.

## What is not included, and why

| Item | Reason | How to get it |
|---|---|---|
| Street View images (3,992) | Google terms restrict redistribution | `src/prep/id_gsv_api_downloader.py` with your own API key |
| YOLO11m weights (`best.pt`, 38 classes) | size; the Ultralytics YOLO license (AGPL-3.0) applies | train or request from the authors [to be completed] |
| City zoning polygons (GeoJSON) | large; redistributed by the City | City of Sacramento open data (see `DATA_SOURCES.md`) |
| Individual crash records | only intersection-level counts are used | TIMS |

**API keys.** The Street View downloader reads `GOOGLE_STREET_VIEW_API_KEY` from the environment and refuses to
run without it. Never commit a key.

## Archival scripts (`src/prep/`)

These produced the analysis table (speed limits, zoning, transitions, census population, sign detection and
aggregation) in the original project folder. They are included for transparency; they assume that folder layout
and the external files listed above, and were not re-run for this release. The analysis pipeline above starts from
their outputs in `data/raw/`.

## Limitations

One crash year; modest accuracy; associations, not causes; sign detector not independently validated; duplicate
records were merged by a name-and-distance rule; the 216 sites outside the city zoning layer are excluded from the
ranking. See the manuscript's Limitations section.

## Citation and contact

Please cite the archived release (see `CITATION.cff`). Contact: [corresponding author, email].
