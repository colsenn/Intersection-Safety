#!/usr/bin/env bash
# Reproduce the analysis from the files in data/raw/.  About a minute on a laptop.
set -euo pipefail
PY="${PYTHON:-python3}"
cd "$(dirname "$0")"
export ISP_WORKDIR="$PWD/work"
mkdir -p results

# 1. Merge duplicate intersection records -> work/
"$PY" src/02_merge_duplicates.py
# 2. Prediction models (Empirical Bayes label): tune, ensembles, then the two-stage cascade
"$PY" src/03_prediction_models.py --label eb --retune-all --base-trials 30
"$PY" src/03_prediction_models.py --label eb --cascade
# 3. Permutation importance and grouped shuffles
"$PY" src/04_permutation_importance.py
# 4. Risk score, tiers, modifiable-risk factors, priority ranking (workbook + CSV)
"$PY" src/05_score_and_priority.py
# 5. Figure 1
"$PY" src/06_figure1.py

cp work/ensemble_comparison_eb.csv       results/model_comparison.csv
cp work/two_stage_metrics_eb.csv         results/cascade_metrics.csv
cp work/tuned_base_params_eb.json        results/tuned_hyperparameters.json
cp work/eb_danger_labels.csv             results/eb_danger_labels.csv
cp work/zone_transition_importance.csv   results/permutation_importance.csv
cp work/zone_transition_group_drop.csv   results/group_shuffle_auc_drop.csv
cp work/merge_log.json                   results/merge_log.json
echo "Done. See results/."
