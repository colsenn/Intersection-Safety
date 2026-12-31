# -*- coding: utf-8 -*-
"""Rank ZONE_TRANSITION vs population and sign features on the EB models."""

import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__import__("os").environ.get("ISP_WORKDIR", REPO / "work"))
TREE_NAMES = ("xgboost", "random_forest", "extra_trees")
MODEL_NAMES = ("xgboost", "random_forest", "extra_trees", "hist_gb", "logreg")


def native_importance(name, model, features):
    if name == "logreg":
        coef = np.abs(model.named_steps["clf"].coef_.ravel())
        coef = coef / coef.sum() if coef.sum() else coef
        return pd.Series(coef, index=features)
    booster = getattr(model, "feature_importances_", None)
    if booster is None:
        return None
    vals = np.asarray(booster, dtype=float)
    total = vals.sum()
    if total:
        vals = vals / total
    return pd.Series(vals, index=features)


def main():
    ns = runpy.run_path(str(REPO / "src" / "03_prediction_models.py"))
    ns["split_data"].__globals__["USE_TABULAR_FEATURES"] = False
    df = ns["apply_danger_label"](ns["load_combined_df"](), label="eb")
    features, X_tr, X_val, X_test, y_tr, y_val, y_test = ns["split_data"](df)
    # Match --label eb: AADT is SPF-only, not a model feature.
    keep = [c for c in features if c != "aadt"]
    if len(keep) != len(features):
        features = keep
        X_tr, X_val, X_test = X_tr[features], X_val[features], X_test[features]
    X_fit = pd.concat([X_tr, X_val])
    y_fit = pd.concat([y_tr, y_val])
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    spw = (neg / pos) if pos else 1.0

    tuned = json.loads((SCRIPT_DIR / "tuned_base_params_eb.json").read_text())
    models = {}
    native_cols = {}
    perm_cols = {}
    for name in MODEL_NAMES:
        model = ns["build_model"](name, tuned[name]["params"], spw)
        model.fit(X_fit, y_fit)
        models[name] = model
        nat = native_importance(name, model, features)
        if nat is not None:
            native_cols[name] = nat
        perm = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="roc_auc",
            n_repeats=30,
            random_state=42,
            n_jobs=1,
        )
        perm_cols[name] = pd.Series(perm.importances_mean, index=features)

    native = pd.DataFrame(native_cols)
    native["mean_native"] = native.mean(axis=1)
    perm = pd.DataFrame(perm_cols)
    perm["mean_perm_auc"] = perm.mean(axis=1)
    out = pd.concat([native, perm], axis=1).sort_values("mean_perm_auc", ascending=False)
    out.index.name = "feature"
    out = out.reset_index()
    out["rank_perm"] = out["mean_perm_auc"].rank(ascending=False, method="min").astype(int)
    if "mean_native" in out:
        out["rank_native"] = out["mean_native"].rank(ascending=False, method="min").astype(int)

    visual = [c for c in ns["VISUAL_FEATURES"] if c in features]
    groups = {
        "zone_transition": ["zone_transition"],
        "speed_transition": ["speed_transition"],
        "population": ["population"],
        "speed_limit": ["speed_limit"],
        "zone_type": [c for c in features if c.startswith("zone_") and c != "zone_transition"],
        "all_signs": visual,
        "avg_confidence": ["avg_confidence"] if "avg_confidence" in features else [],
        "total_detections": ["total_detections"] if "total_detections" in features else [],
    }

    drop_rows = []
    rf = models["random_forest"]
    full_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    rng = np.random.default_rng(42)
    for group, cols in groups.items():
        if not cols:
            continue
        shuffled = X_test.copy()
        for col in cols:
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
        drop_auc = roc_auc_score(y_test, rf.predict_proba(shuffled)[:, 1])
        drop_rows.append(
            {
                "group": group,
                "n_features": len(cols),
                "full_test_auc": full_auc,
                "shuffled_test_auc": drop_auc,
                "delta_auc": full_auc - drop_auc,
            }
        )
    drops = pd.DataFrame(drop_rows).sort_values("delta_auc", ascending=False)

    imp_path = SCRIPT_DIR / "zone_transition_importance.csv"
    drop_path = SCRIPT_DIR / "zone_transition_group_drop.csv"
    out.to_csv(imp_path, index=False)
    drops.to_csv(drop_path, index=False)

    zt = out.loc[out["feature"] == "zone_transition"].iloc[0]
    pop = out.loc[out["feature"] == "population"].iloc[0]
    print(f"Features: {len(features)}  test n={len(X_test)}")
    print("\n=== Permutation importance (mean Δ test AUC across 5 models) ===")
    show = out[
        ["feature", "rank_perm", "mean_perm_auc", "rank_native", "mean_native"]
    ].head(15)
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        f"\nZONE_TRANSITION  perm rank {int(zt['rank_perm'])}/{len(out)}  "
        f"mean ΔAUC={zt['mean_perm_auc']:.4f}  native rank {int(zt['rank_native'])}"
    )
    print(
        f"population       perm rank {int(pop['rank_perm'])}/{len(out)}  "
        f"mean ΔAUC={pop['mean_perm_auc']:.4f}  native rank {int(pop['rank_native'])}"
    )
    print(f"\nZONE_TRANSITION / population perm ratio: {zt['mean_perm_auc'] / pop['mean_perm_auc']:.2f}")
    print("\n=== Group shuffle (random forest test AUC) ===")
    print(drops.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWrote {imp_path}")
    print(f"Wrote {drop_path}")


if __name__ == "__main__":
    main()
