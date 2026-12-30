import ctypes
import os
from pathlib import Path


def _load_libomp():
    """XGBoost on macOS needs OpenMP. Homebrew is not required if vendor/libomp exists."""
    root = Path(__file__).resolve().parent
    dylib = root / "vendor" / "libomp" / "23.1.0" / "lib" / "libomp.dylib"
    if dylib.is_file():
        ctypes.CDLL(str(dylib))


_load_libomp()

import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

try:
    import xgboost as xgb

    HAS_XGBOOST = True
except Exception as exc:
    HAS_XGBOOST = False
    XGBOOST_IMPORT_ERROR = exc
    from sklearn.ensemble import GradientBoostingClassifier


# Folder holding "Crash Data v12.csv" and detections/ (inputs) and receiving outputs.
# Set ISP_WORKDIR (run_all.sh sets it to ./work); default is the script folder.
SCRIPT_DIR = Path(os.environ.get("ISP_WORKDIR", Path(__file__).resolve().parent))

VISUAL_FEATURES = [
    "stop_count",
    "yield_count",
    "crosswalk_count",
    "pedestrian_crossing_count",
    "signal_count",
    "bike_lane_count",
    "speed_limit_count",
    "one_way_count",
    "merge_count",
    "turn_sign_count",
    "total_detections",
    "avg_confidence",
    "max_confidence",
    "safety_infrastructure_score",
    "has_stop_or_signal",
    "has_pedestrian_infrastructure",
    "detection_variance",
    "detection_coverage",
]
# AADT only; kept off for MEV/EB labels unless --allow-volume.
TABULAR_FEATURES = ["aadt"]
CONTEXT_FEATURES = ["population", "speed_limit", "speed_transition", "zone_transition"]
USE_TABULAR_FEATURES = True
USE_CONTEXT_FEATURES = True
ZONE_DUMMY_SKIP = {"zone_transition"}


def _fill_nearest_col(df, col, lat="Latitude", lon="Longitude"):
    """Copy col from the nearest intersection that already has a value."""
    from sklearn.neighbors import NearestNeighbors

    known = df.loc[df[col].notna(), [lat, lon, col]]
    missing = df.index[df[col].isna()]
    if known.empty or len(missing) == 0:
        return df
    nn = NearestNeighbors(n_neighbors=1)
    nn.fit(known[[lat, lon]])
    _, idx = nn.kneighbors(df.loc[missing, [lat, lon]])
    df.loc[missing, col] = known.iloc[idx.ravel()][col].to_numpy()
    return df


def load_combined_df():
    """Load crash + sign counts and add the hybrid-model columns."""
    combined_df = pd.read_csv(SCRIPT_DIR / "Crash Data v12.csv")
    detections = pd.read_csv(SCRIPT_DIR / "detections" / "detections.csv")
    hits = detections[detections["class_name"].notna() & (detections["class_name"] != "")]

    if len(hits):
        conf = (
            hits.groupby("identifier")["confidence"]
            .agg(avg_confidence="mean", max_confidence="max")
            .reset_index()
            .rename(columns={"identifier": "ID"})
        )
        variance = (
            hits.groupby(["identifier", "heading"])
            .size()
            .groupby("identifier")
            .var()
            .rename("detection_variance")
            .reset_index()
            .rename(columns={"identifier": "ID"})
        )
        combined_df = combined_df.merge(conf, on="ID", how="left")
        combined_df = combined_df.merge(variance, on="ID", how="left")
    else:
        combined_df["avg_confidence"] = 0
        combined_df["max_confidence"] = 0
        combined_df["detection_variance"] = 0

    combined_df["stop_count"] = combined_df["n_stop"] + combined_df["n_stopSignBack"] + combined_df["n_stopAhead"]
    combined_df["yield_count"] = combined_df["n_yield"] + combined_df["n_yieldAhead"]
    combined_df["crosswalk_count"] = combined_df["n_crosswalk"]
    combined_df["pedestrian_crossing_count"] = (
        combined_df["n_pedestrianCrossing"] + combined_df["n_SchoolCrossing"]
    )
    combined_df["signal_count"] = combined_df["n_signalAhead"] + combined_df["n_NoTurnonRed"]
    combined_df["bike_lane_count"] = combined_df["n_bikeLane"] + combined_df["n_bikeLaneSign"]
    combined_df["speed_limit_count"] = combined_df["n_speedLimit"] + combined_df["n_schoolSpeedLimit25"]
    combined_df["one_way_count"] = combined_df["n_oneWay"]
    combined_df["merge_count"] = combined_df["n_merge"] + combined_df["n_MergeLane"]
    combined_df["turn_sign_count"] = combined_df["n_turnSigns"] + combined_df["n_noUTurn"] + combined_df["n_noRightTurn"]

    combined_df["has_stop_or_signal"] = (
        (combined_df["stop_count"] + combined_df["signal_count"]) > 0
    ).astype(int)
    combined_df["has_pedestrian_infrastructure"] = (
        (
            combined_df["crosswalk_count"]
            + combined_df["pedestrian_crossing_count"]
            + combined_df["n_NoPedestrianCrossing"]
        )
        > 0
    ).astype(int)
    combined_df["safety_infrastructure_score"] = (
        combined_df["stop_count"]
        + combined_df["signal_count"]
        + combined_df["crosswalk_count"]
        + combined_df["pedestrian_crossing_count"]
        + combined_df["yield_count"]
    )
    combined_df["detection_coverage"] = combined_df["images_with_detection"] / combined_df[
        "images_processed"
    ].replace(0, pd.NA)

    combined_df["aadt"] = combined_df["TRAFFIC_COUNT"]
    combined_df["population"] = combined_df["POPULATION"]
    combined_df = _fill_nearest_col(combined_df, "population")
    combined_df = _fill_nearest_col(combined_df, "ZONE_TYPE")
    combined_df["speed_limit"] = combined_df["SPEED_LIMIT"]
    combined_df["speed_transition"] = (
        combined_df["SPEED_TRANSITION"].astype(str).str.lower().eq("yes").astype(int)
    )
    combined_df["zone_transition"] = (
        combined_df["ZONE_TRANSITION"].astype(str).str.lower().eq("yes").astype(int)
    )
    zone = combined_df["ZONE_TYPE"].fillna("missing")
    zone_dummies = pd.get_dummies(zone, prefix="zone", dtype=int)
    combined_df = pd.concat([combined_df, zone_dummies], axis=1)
    combined_df["is_dangerous"] = (combined_df["CRASH_COUNT"] >= 2).astype(int)
    return combined_df


def assign_within_band_danger(df, quantile=0.80, n_bands=3):
    """Danger = top crash-index quantile within low/mid/high AADT bands."""
    out = df.copy()
    out["traffic_band"] = pd.qcut(
        out["TRAFFIC_COUNT"],
        n_bands,
        labels=["low", "mid", "high"],
        duplicates="drop",
    )
    out["is_dangerous_band"] = 0
    cutoffs = {}
    for band, group in out.groupby("traffic_band", observed=True):
        cutoff = group["CRASH_INDEX"].quantile(quantile)
        cutoffs[str(band)] = float(cutoff)
        out.loc[group.index, "is_dangerous_band"] = (group["CRASH_INDEX"] >= cutoff).astype(int)
    return out, cutoffs


# TIME is empty in this extract; TC_YR = AADT * 365, so exposure is one year.
# A constant study length does not change MEV ranks or the top-20% label.
MEV_STUDY_YEARS = 1.0


def assign_mev_danger(df, quantile=0.80, years=MEV_STUDY_YEARS):
    """Danger = top quantile of crashes per million entering vehicles per year.

    R = (C * 1,000,000) / (AADT * 365 * Y)
    FHWA / MoDOT / TxDOT intersection crash rate. Y is constant here, so ranks
    match CRASH_COUNT / TRAFFIC_COUNT, but the units are industry-standard MEV.
    """
    n_before = len(df)
    out = df.dropna(subset=["TRAFFIC_COUNT"]).copy()
    out["mev"] = (
        out["CRASH_COUNT"] * 1_000_000
        / (out["TRAFFIC_COUNT"] * 365.0 * years)
    )
    cutoff = out["mev"].quantile(quantile)
    out["is_dangerous"] = (out["mev"] >= cutoff).astype(int)
    print(
        "Danger label: top 20% of crashes per million entering vehicles per year "
        f"(R = C * 1e6 / (AADT * 365 * {years:g}); "
        f"dropped {n_before - len(out)} sites with no traffic count)"
    )
    print(f"Cutoff: MEV >= {cutoff:.4f} crashes / million entering vehicles / year")
    print(f"Positives: {int(out['is_dangerous'].sum())}/{len(out)}")
    print(
        out.groupby("is_dangerous")
        .agg(
            n=("ID", "size"),
            mean_crashes=("CRASH_COUNT", "mean"),
            mean_aadt=("TRAFFIC_COUNT", "mean"),
            mean_mev=("mev", "mean"),
        )
        .to_string()
    )
    print()
    return out


def _fit_spf_log_aadt(aadt, crashes):
    """Negative binomial SPF: μ = exp(α + β ln AADT). Falls back to Poisson if NB fails."""
    from scipy.optimize import minimize
    from scipy.special import gammaln
    from sklearn.linear_model import PoissonRegressor

    loga = np.log(np.asarray(aadt, dtype=float))
    y = np.asarray(crashes, dtype=float)
    pois = PoissonRegressor(alpha=0.0, max_iter=2000)
    pois.fit(loga.reshape(-1, 1), y)
    a0, b0 = float(pois.intercept_), float(pois.coef_[0])
    mu0 = np.exp(a0 + b0 * loga)
    k_mom = float(np.mean(((y - mu0) ** 2 - mu0) / np.maximum(mu0 ** 2, 1e-8)))

    def nll(theta):
        a, b, logk = theta
        k = np.exp(logk)
        mu = np.exp(np.clip(a + b * loga, -20, 20))
        r = 1.0 / k
        ll = (
            gammaln(y + r)
            - gammaln(r)
            - gammaln(y + 1)
            + r * np.log(r / (r + mu))
            + y * np.log(mu / (r + mu))
        )
        return -np.sum(ll)

    res = minimize(
        nll,
        np.array([a0, b0, np.log(max(k_mom, 1e-3))]),
        method="L-BFGS-B",
        bounds=[(None, None), (None, None), (np.log(1e-4), np.log(10.0))],
    )
    if res.success and np.isfinite(res.fun):
        a, b, logk = res.x
        return float(a), float(b), float(np.exp(logk)), True
    return a0, b0, max(k_mom, 0.0), False


def assign_eb_danger(df):
    """Danger = HSM excess expected crashes (PSI) > 0.

    Fit SPF μ = exp(α + β ln AADT), then
      w = 1 / (1 + k μ)
      N_eb = w μ + (1-w) N_obs
      PSI = N_eb - μ
    Sites with PSI > 0 have more crashes than expected given volume.
    """
    n_before = len(df)
    out = df.dropna(subset=["TRAFFIC_COUNT"]).copy()
    a, b, k, nb_ok = _fit_spf_log_aadt(out["TRAFFIC_COUNT"], out["CRASH_COUNT"])
    loga = np.log(out["TRAFFIC_COUNT"].astype(float))
    out["n_spf"] = np.exp(a + b * loga)
    out["eb_weight"] = 1.0 / (1.0 + k * out["n_spf"])
    out["n_eb"] = out["eb_weight"] * out["n_spf"] + (1.0 - out["eb_weight"]) * out[
        "CRASH_COUNT"
    ]
    out["psi"] = out["n_eb"] - out["n_spf"]
    # PSI > 0 iff observed > predicted; use that cutoff so k→0 does not wipe the label.
    out["is_dangerous"] = (out["CRASH_COUNT"] > out["n_spf"]).astype(int)
    print(
        "Danger label: Empirical Bayes excess expected crashes > 0 "
        "(HSM PSI; dropped "
        f"{n_before - len(out)} sites with no traffic count)"
    )
    print(
        f"SPF: N_spf = exp({a:.4f} + {b:.4f} ln AADT)  "
        f"overdispersion k={k:.4f}  "
        f"({'negative binomial' if nb_ok else 'Poisson moment k'})"
    )
    if k < 0.05:
        print(
            "Note: crashes are under-dispersed vs Poisson in this extract, so k is "
            "near 0, EB shrinks hard toward the SPF, and PSI > 0 matches "
            "CRASH_COUNT > N_spf."
        )
    print(f"Positives: {int(out['is_dangerous'].sum())}/{len(out)}")
    print(
        out.groupby("is_dangerous")
        .agg(
            n=("ID", "size"),
            mean_crashes=("CRASH_COUNT", "mean"),
            mean_aadt=("TRAFFIC_COUNT", "mean"),
            mean_spf=("n_spf", "mean"),
            mean_eb=("n_eb", "mean"),
            mean_psi=("psi", "mean"),
        )
        .to_string()
    )
    print()
    label_path = SCRIPT_DIR / "eb_danger_labels.csv"
    out[
        [
            "ID",
            "NAME_INTERSECTION",
            "CRASH_COUNT",
            "TRAFFIC_COUNT",
            "n_spf",
            "eb_weight",
            "n_eb",
            "psi",
            "is_dangerous",
        ]
    ].to_csv(label_path, index=False)
    print(f"Wrote {label_path}\n")
    return out


def apply_danger_label(combined_df, label="crash_count"):
    """Set is_dangerous from crash counts, MEV, EB PSI, or within-band crash index."""
    if label == "traffic_band":
        combined_df, cutoffs = assign_within_band_danger(combined_df)
        combined_df["is_dangerous"] = combined_df["is_dangerous_band"].astype(int)
        print("Danger label: top 20% CRASH_INDEX within AADT band")
        print(f"Positives: {int(combined_df['is_dangerous'].sum())}/{len(combined_df)}")
        for band, cutoff in cutoffs.items():
            print(f"  {band}: CRASH_INDEX >= {cutoff:.4f}")
        print(
            combined_df.groupby("traffic_band", observed=True)
            .agg(
                n=("ID", "size"),
                n_dangerous=("is_dangerous", "sum"),
                mean_aadt=("TRAFFIC_COUNT", "mean"),
            )
            .to_string()
        )
        print()
        return combined_df
    if label in ("mev", "crash_rate"):
        return assign_mev_danger(combined_df)
    if label == "eb":
        return assign_eb_danger(combined_df)
    combined_df["is_dangerous"] = (combined_df["CRASH_COUNT"] >= 2).astype(int)
    print(
        "Danger label: CRASH_COUNT >= 2  "
        f"({int(combined_df['is_dangerous'].sum())}/{len(combined_df)})\n"
    )
    return combined_df


def make_focal_objective(gamma=2.0, alpha=0.25, eps=1e-3):
    """Focal loss on logistic margins. F1 is not differentiable; this down-weights easy examples."""

    def objective(y_true, pred):
        y = np.asarray(y_true).astype(np.float64)
        pred = np.asarray(pred).astype(np.float64)

        def focal(z):
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))
            pt = np.where(y == 1, p, 1.0 - p)
            at = np.where(y == 1, alpha, 1.0 - alpha)
            return -at * np.power(1.0 - pt, gamma) * np.log(np.clip(pt, 1e-8, 1.0))

        f = focal(pred)
        fp = focal(pred + eps)
        fm = focal(pred - eps)
        grad = (fp - fm) / (2.0 * eps)
        hess = (fp - 2.0 * f + fm) / (eps ** 2)
        hess = np.maximum(hess, 1e-6)
        return grad, hess

    return objective


def f1_dangerous_eval(y_true, y_pred):
    """XGBoost custom metric: F1 for the dangerous (positive) class at 0.5."""
    if y_pred.min() < 0 or y_pred.max() > 1:
        y_pred = 1.0 / (1.0 + np.exp(-y_pred))
    pred = (y_pred >= 0.5).astype(int)
    return f1_score(y_true, pred, pos_label=1, zero_division=0)


def best_f1_threshold(y_true, y_prob):
    """Choose the probability cutoff that maximizes dangerous-class F1."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    best_t, best_f1 = 0.5, -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = (y_prob >= threshold).astype(int)
        score = f1_score(y_true, pred, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1, best_t = score, float(threshold)
    return best_t, best_f1


def dangerous_metrics(y_true, y_pred, y_prob=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "f1_dangerous": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision_dangerous": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_dangerous": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_prob is not None:
        out["auc"] = roc_auc_score(y_true, y_prob)
    else:
        out["auc"] = np.nan
    return out


def fit_xgb(X_tr, y_tr, X_val, y_val, scale_pos_weight, objective, eval_metric):
    kwargs = dict(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=1,
        early_stopping_rounds=30,
        eval_metric=eval_metric,
    )
    if callable(objective):
        model = xgb.XGBClassifier(objective=objective, **kwargs)
    else:
        model = xgb.XGBClassifier(
            objective=objective,
            scale_pos_weight=scale_pos_weight,
            **kwargs,
        )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    return model


def predict_scores(model, X, hinge=False):
    if hinge:
        pred = model.predict(X)
        # Hinge has no calibrated probability; use 0/1 as the score.
        return pred, pred.astype(float)
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return pred, proba


def zone_dummy_columns(combined_df):
    return [
        c
        for c in combined_df.columns
        if c.startswith("zone_") and c not in ZONE_DUMMY_SKIP
    ]


def context_feature_names(combined_df):
    return [c for c in CONTEXT_FEATURES if c in combined_df.columns] + zone_dummy_columns(
        combined_df
    )


def split_data(combined_df):
    feats = list(VISUAL_FEATURES)
    if USE_CONTEXT_FEATURES:
        feats.extend(context_feature_names(combined_df))
    if USE_TABULAR_FEATURES:
        feats.extend(TABULAR_FEATURES)
    all_features = [f for f in feats if f in combined_df.columns]
    X = combined_df[all_features].fillna(0)
    y = combined_df["is_dangerous"]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=42
    )
    return all_features, X_tr, X_val, X_test, y_tr, y_val, y_test


def run_loss_experiments(combined_df):
    all_features, X_tr, X_val, X_test, y_tr, y_val, y_test = split_data(combined_df)
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    spw = (neg / pos) if pos else 1.0

    print(f"Using {len(all_features)} features")
    print(f"Train {len(X_tr)} | val {len(X_val)} | test {len(X_test)}")
    print(f"Dangerous in train: {pos}/{len(y_tr)}  scale_pos_weight={spw:.2f}")
    print(
        "F1 is not a differentiable XGBoost loss; models train with logistic/hinge/focal, "
        "then we pick the probability cutoff that maximizes dangerous-class F1 on val.\n"
    )

    if not HAS_XGBOOST:
        raise SystemExit(f"XGBoost is required for this experiment: {XGBOOST_IMPORT_ERROR}")

    experiments = [
        {
            "name": "logistic_logloss",
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "scale_pos_weight": 1.0,
            "hinge": False,
        },
        {
            "name": "logistic_logloss_weighted",
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "scale_pos_weight": spw,
            "hinge": False,
        },
        {
            "name": "logistic_aucpr_weighted",
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "scale_pos_weight": spw,
            "hinge": False,
        },
        {
            "name": "logistic_error_weighted",
            "objective": "binary:logistic",
            "eval_metric": "error",
            "scale_pos_weight": spw,
            "hinge": False,
        },
        {
            "name": "hinge_weighted",
            "objective": "binary:hinge",
            "eval_metric": "error",
            "scale_pos_weight": spw,
            "hinge": True,
        },
        {
            "name": "focal_gamma2",
            "objective": make_focal_objective(gamma=2.0, alpha=0.25),
            "eval_metric": "logloss",
            "scale_pos_weight": 1.0,
            "hinge": False,
        },
        {
            "name": "focal_gamma2_alpha_pos",
            "objective": make_focal_objective(gamma=2.0, alpha=min(0.75, pos / max(len(y_tr), 1))),
            "eval_metric": "logloss",
            "scale_pos_weight": 1.0,
            "hinge": False,
        },
    ]

    rows = []
    best = None
    for spec in experiments:
        print(f"--- {spec['name']} ---")
        model = fit_xgb(
            X_tr,
            y_tr,
            X_val,
            y_val,
            spec["scale_pos_weight"],
            spec["objective"],
            spec["eval_metric"],
        )
        _, val_scores = predict_scores(model, X_val, hinge=spec["hinge"])
        test_pred_05, test_scores = predict_scores(model, X_test, hinge=spec["hinge"])

        if spec["hinge"]:
            threshold = 0.5
            test_pred = test_pred_05
            val_f1 = f1_score(y_val, (val_scores >= 0.5).astype(int), pos_label=1, zero_division=0)
        else:
            threshold, val_f1 = best_f1_threshold(y_val, val_scores)
            test_pred = (test_scores >= threshold).astype(int)

        m_05 = dangerous_metrics(y_test, test_pred_05, test_scores)
        m_f1 = dangerous_metrics(y_test, test_pred, test_scores)
        row = {
            "experiment": spec["name"],
            "train_eval": spec["eval_metric"] if isinstance(spec["eval_metric"], str) else "custom",
            "val_f1_dangerous": val_f1,
            "threshold": threshold,
            "test_f1_dangerous_at_0.5": m_05["f1_dangerous"],
            "test_f1_dangerous_tuned": m_f1["f1_dangerous"],
            "test_precision_dangerous": m_f1["precision_dangerous"],
            "test_recall_dangerous": m_f1["recall_dangerous"],
            "test_f1_macro": m_f1["f1_macro"],
            "test_auc": m_f1["auc"],
        }
        rows.append(row)
        print(
            f"  val F1(dangerous)={val_f1:.3f}  threshold={threshold:.2f}  "
            f"test F1@0.5={m_05['f1_dangerous']:.3f}  test F1 tuned={m_f1['f1_dangerous']:.3f}  "
            f"P={m_f1['precision_dangerous']:.3f} R={m_f1['recall_dangerous']:.3f}  AUC={m_f1['auc']:.3f}"
        )
        if best is None or row["test_f1_dangerous_tuned"] > best["row"]["test_f1_dangerous_tuned"]:
            best = {"row": row, "model": model, "threshold": threshold, "hinge": spec["hinge"]}

    results = pd.DataFrame(rows).sort_values("test_f1_dangerous_tuned", ascending=False)
    out_path = SCRIPT_DIR / "loss_function_comparison.csv"
    results.to_csv(out_path, index=False)

    print("\n=== COMPARISON (sorted by test F1 for dangerous intersections) ===")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nWrote {out_path}")

    winner = results.iloc[0]
    print(f"\nBest on test F1(dangerous): {winner['experiment']} (F1={winner['test_f1_dangerous_tuned']:.3f})")
    y_pred = (
        best["model"].predict(X_test)
        if best["hinge"]
        else (best["model"].predict_proba(X_test)[:, 1] >= best["threshold"]).astype(int)
    )
    print("\n=== BEST MODEL TEST REPORT ===")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Dangerous"]))
    return results, best["model"]


def run_bayesian_search(combined_df, n_trials=50):
    import optuna
    from optuna.samplers import TPESampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if not HAS_XGBOOST:
        raise SystemExit(f"XGBoost is required for this experiment: {XGBOOST_IMPORT_ERROR}")

    all_features, X_tr, X_val, X_test, y_tr, y_val, y_test = split_data(combined_df)
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    default_spw = (neg / pos) if pos else 1.0

    print(f"Bayesian search (TPE): {n_trials} trials")
    print(f"Using {len(all_features)} features")
    print(f"Train {len(X_tr)} | val {len(X_val)} | test {len(X_test)}")
    print(f"Objective: dangerous-class F1 on val (threshold tuned each trial)\n")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, max(10.0, default_spw * 1.5)),
        }
        model = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
            early_stopping_rounds=30,
            **params,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        proba = model.predict_proba(X_val)[:, 1]
        _, val_f1 = best_f1_threshold(y_val, proba)
        trial.set_user_attr("best_iteration", int(getattr(model, "best_iteration", params["n_estimators"])))
        return val_f1

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42, multivariate=True),
        study_name="xgb_dangerous_f1",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    trials_df = study.trials_dataframe()
    trials_path = SCRIPT_DIR / "bayesian_search_trials.csv"
    trials_df.to_csv(trials_path, index=False)

    best_params = dict(study.best_params)
    print("=== BEST VAL TRIAL ===")
    print(f"val F1(dangerous)={study.best_value:.4f}")
    for key, value in best_params.items():
        print(f"  {key}: {value}")

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
        early_stopping_rounds=30,
        **best_params,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    val_proba = model.predict_proba(X_val)[:, 1]
    threshold, val_f1 = best_f1_threshold(y_val, val_proba)
    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred_05 = (test_proba >= 0.5).astype(int)
    test_pred = (test_proba >= threshold).astype(int)
    m_05 = dangerous_metrics(y_test, test_pred_05, test_proba)
    m_f1 = dangerous_metrics(y_test, test_pred, test_proba)

    params_path = SCRIPT_DIR / "bayesian_best_params.csv"
    pd.DataFrame(
        [
            {
                **best_params,
                "val_f1_dangerous": val_f1,
                "threshold": threshold,
                "test_f1_dangerous_at_0.5": m_05["f1_dangerous"],
                "test_f1_dangerous_tuned": m_f1["f1_dangerous"],
                "test_precision_dangerous": m_f1["precision_dangerous"],
                "test_recall_dangerous": m_f1["recall_dangerous"],
                "test_auc": m_f1["auc"],
            }
        ]
    ).to_csv(params_path, index=False)

    print(f"\nTuned threshold from val: {threshold:.2f}")
    print(
        f"Test F1@0.5={m_05['f1_dangerous']:.3f}  "
        f"test F1 tuned={m_f1['f1_dangerous']:.3f}  "
        f"P={m_f1['precision_dangerous']:.3f} R={m_f1['recall_dangerous']:.3f}  "
        f"AUC={m_f1['auc']:.3f}"
    )
    print("\n=== TUNED MODEL TEST REPORT ===")
    print(classification_report(y_test, test_pred, target_names=["Safe", "Dangerous"]))
    print(f"Wrote {trials_path}")
    print(f"Wrote {params_path}")
    return study, model


TUNED_PARAMS_PATH = SCRIPT_DIR / "tuned_base_params.json"


def json_ready(params):
    out = {}
    for key, value in params.items():
        if isinstance(value, (np.floating, float)):
            out[key] = float(value)
        elif isinstance(value, (np.integer, int)):
            out[key] = int(value)
        else:
            out[key] = value
    return out


def build_model(name, params, scale_pos_weight):
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    params = dict(params)
    if name == "xgboost":
        params.setdefault("scale_pos_weight", scale_pos_weight)
        params["n_estimators"] = int(params["n_estimators"])
        params["max_depth"] = int(params["max_depth"])
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
            **params,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    if name == "hist_gb":
        return HistGradientBoostingClassifier(
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            max_iter=int(params["max_iter"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params.get("l2_regularization", 0.0)),
            class_weight="balanced",
            random_state=42,
        )
    if name == "logreg":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=float(params["C"]),
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=42,
                    ),
                ),
            ]
        )
    if name == "svm":
        svm_kwargs = {
            "C": float(params["C"]),
            "kernel": params.get("kernel", "rbf"),
            "class_weight": "balanced",
            "probability": True,
            "random_state": 42,
        }
        if svm_kwargs["kernel"] == "rbf":
            svm_kwargs["gamma"] = params.get("gamma", "scale")
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", SVC(**svm_kwargs)),
            ]
        )
    raise ValueError(name)


def suggest_params(trial, name, scale_pos_weight):
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 400),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight", 1.0, max(10.0, scale_pos_weight * 1.5)
            ),
        }
    if name in ("random_forest", "extra_trees"):
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }
    if name == "hist_gb":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 80, 300),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 40),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        }
    if name == "logreg":
        return {"C": trial.suggest_float("C", 1e-3, 20.0, log=True)}
    if name == "svm":
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])
        params = {
            "C": trial.suggest_float("C", 1e-2, 20.0, log=True),
            "kernel": kernel,
        }
        if kernel == "rbf":
            params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto"])
        return params
    raise ValueError(name)


def default_base_names():
    names = ["random_forest", "extra_trees", "hist_gb", "logreg"]
    if HAS_XGBOOST:
        names = ["xgboost"] + names
    return names


def tune_base_models(X_tr, y_tr, X_val, y_val, scale_pos_weight, n_trials, names=None, existing=None):
    import optuna
    from optuna.samplers import TPESampler

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    names = names or default_base_names()
    store = dict(existing or {})
    print(f"Bayesian-tuning {len(names)} base models ({n_trials} trials each)\n")
    for name in names:

        def objective(trial, model_name=name):
            params = suggest_params(trial, model_name, scale_pos_weight)
            model = build_model(model_name, params, scale_pos_weight)
            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_val)[:, 1]
            _, val_f1 = best_f1_threshold(y_val, proba)
            return val_f1

        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=42),
            study_name=f"tune_{name}",
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        store[name] = {
            "params": json_ready(study.best_params),
            "val_f1_dangerous": float(study.best_value),
        }
        print(f"  {name:16s}  val F1={study.best_value:.3f}  {store[name]['params']}")

    TUNED_PARAMS_PATH.write_text(json.dumps(store, indent=2))
    print(f"Wrote {TUNED_PARAMS_PATH}\n")
    return store


def make_base_models(scale_pos_weight, tuned):
    models = {}
    allowed = set(default_base_names())
    for name, payload in tuned.items():
        if name not in allowed:
            continue
        if name == "xgboost" and not HAS_XGBOOST:
            continue
        models[name] = build_model(name, payload["params"], scale_pos_weight)
    return models


def score_row(name, y_val, val_scores, y_test, test_scores):
    threshold, val_f1 = best_f1_threshold(y_val, val_scores)
    test_pred_05 = (np.asarray(test_scores) >= 0.5).astype(int)
    test_pred = (np.asarray(test_scores) >= threshold).astype(int)
    m_05 = dangerous_metrics(y_test, test_pred_05, test_scores)
    m_f1 = dangerous_metrics(y_test, test_pred, test_scores)
    return {
        "model": name,
        "val_f1_dangerous": val_f1,
        "threshold": threshold,
        "test_f1_dangerous_at_0.5": m_05["f1_dangerous"],
        "test_f1_dangerous_tuned": m_f1["f1_dangerous"],
        "test_precision_dangerous": m_f1["precision_dangerous"],
        "test_recall_dangerous": m_f1["recall_dangerous"],
        "test_auc": m_f1["auc"],
    }, test_pred


def run_ensemble_experiments(combined_df, n_trials=30, skip_tune=False, retune_all=False, out_suffix=""):
    from sklearn.ensemble import StackingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    all_features, X_tr, X_val, X_test, y_tr, y_val, y_test = split_data(combined_df)
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    spw = (neg / pos) if pos else 1.0

    print(f"Using {len(all_features)} features")
    print(f"Train {len(X_tr)} | val {len(X_val)} | test {len(X_test)}")
    print("Tuned base models + voting / weighted voting / stacking\n")

    needed = default_base_names()
    tuned = json.loads(TUNED_PARAMS_PATH.read_text()) if TUNED_PARAMS_PATH.is_file() else {}
    missing = [name for name in needed if name not in tuned]
    if retune_all:
        tuned = tune_base_models(X_tr, y_tr, X_val, y_val, spw, n_trials)
    elif missing:
        print(f"Tuning missing models: {', '.join(missing)}")
        tuned = tune_base_models(
            X_tr, y_tr, X_val, y_val, spw, n_trials, names=missing, existing=tuned
        )
    else:
        print(f"Loaded tuned params from {TUNED_PARAMS_PATH}\n")

    bases = make_base_models(spw, tuned)
    val_probas = {}
    test_probas = {}
    rows = []
    reports = {}

    for name, model in bases.items():
        model.fit(X_tr, y_tr)
        val_probas[name] = model.predict_proba(X_val)[:, 1]
        test_probas[name] = model.predict_proba(X_test)[:, 1]
        row, pred = score_row(f"base:{name}", y_val, val_probas[name], y_test, test_probas[name])
        rows.append(row)
        reports[row["model"]] = pred
        print(
            f"{row['model']:22s}  val F1={row['val_f1_dangerous']:.3f}  "
            f"test F1 tuned={row['test_f1_dangerous_tuned']:.3f}  "
            f"P={row['test_precision_dangerous']:.3f} R={row['test_recall_dangerous']:.3f}"
        )

    names = list(val_probas)
    val_mat = np.column_stack([val_probas[n] for n in names])
    test_mat = np.column_stack([test_probas[n] for n in names])
    val_f1s = np.array(
        [best_f1_threshold(y_val, val_probas[n])[1] for n in names],
        dtype=float,
    )
    weights = np.clip(val_f1s, 1e-6, None)
    weights = weights / weights.sum()

    hard_val = (val_mat >= 0.5).astype(int).mean(axis=1)
    hard_test = (test_mat >= 0.5).astype(int).mean(axis=1)
    w_hard_val = ((val_mat >= 0.5).astype(float) * weights).sum(axis=1)
    w_hard_test = ((test_mat >= 0.5).astype(float) * weights).sum(axis=1)
    soft_val = val_mat.mean(axis=1)
    soft_test = test_mat.mean(axis=1)
    w_soft_val = (val_mat * weights).sum(axis=1)
    w_soft_test = (test_mat * weights).sum(axis=1)
    rank_val = np.mean(pd.DataFrame(val_mat).rank(axis=0, pct=True).to_numpy(), axis=1)
    rank_test = np.mean(pd.DataFrame(test_mat).rank(axis=0, pct=True).to_numpy(), axis=1)

    blends = {
        "vote:majority": (hard_val, hard_test),
        "vote:weighted_hard": (w_hard_val, w_hard_test),
        "vote:soft_mean": (soft_val, soft_test),
        "vote:weighted_soft": (w_soft_val, w_soft_test),
        "vote:rank_average": (rank_val, rank_test),
    }
    for name, (v_scores, t_scores) in blends.items():
        row, pred = score_row(name, y_val, v_scores, y_test, t_scores)
        rows.append(row)
        reports[row["model"]] = pred
        print(
            f"{row['model']:22s}  val F1={row['val_f1_dangerous']:.3f}  "
            f"test F1 tuned={row['test_f1_dangerous_tuned']:.3f}"
        )

    stack_logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    stack_logreg.fit(val_mat, y_val)
    row, pred = score_row(
        "stack:blend_logreg",
        y_val,
        stack_logreg.predict_proba(val_mat)[:, 1],
        y_test,
        stack_logreg.predict_proba(test_mat)[:, 1],
    )
    rows.append(row)
    reports[row["model"]] = pred
    print(f"{row['model']:22s}  val F1={row['val_f1_dangerous']:.3f}  test F1 tuned={row['test_f1_dangerous_tuned']:.3f}")

    if HAS_XGBOOST:
        stack_xgb = xgb.XGBClassifier(
            n_estimators=80,
            max_depth=2,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=1.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1,
        )
        stack_xgb.fit(val_mat, y_val)
        row, pred = score_row(
            "stack:blend_xgb",
            y_val,
            stack_xgb.predict_proba(val_mat)[:, 1],
            y_test,
            stack_xgb.predict_proba(test_mat)[:, 1],
        )
        rows.append(row)
        reports[row["model"]] = pred
        print(f"{row['model']:22s}  val F1={row['val_f1_dangerous']:.3f}  test F1 tuned={row['test_f1_dangerous_tuned']:.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stacking_tr = StackingClassifier(
        estimators=[(n, m) for n, m in make_base_models(spw, tuned).items()],
        final_estimator=Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        cv=cv,
        stack_method="predict_proba",
        n_jobs=1,
    )
    stacking_tr.fit(X_tr, y_tr)
    row, pred = score_row(
        "stack:cv5_logreg",
        y_val,
        stacking_tr.predict_proba(X_val)[:, 1],
        y_test,
        stacking_tr.predict_proba(X_test)[:, 1],
    )
    rows.append(row)
    reports[row["model"]] = pred
    print(f"{row['model']:22s}  val F1={row['val_f1_dangerous']:.3f}  test F1 tuned={row['test_f1_dangerous_tuned']:.3f}")

    results = pd.DataFrame(rows).sort_values("test_f1_dangerous_tuned", ascending=False)
    out_path = SCRIPT_DIR / f"ensemble_comparison{out_suffix}.csv"
    results.to_csv(out_path, index=False)
    print("\n=== ENSEMBLE COMPARISON (test F1 for dangerous intersections) ===")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    winner = results.iloc[0]["model"]
    print(f"\nBest: {winner}")
    print("\n=== BEST ENSEMBLE TEST REPORT ===")
    print(classification_report(y_test, reports[winner], target_names=["Safe", "Dangerous"]))
    print(f"Wrote {out_path}")
    print("Soft-vote weights from val F1@0.5:")
    for name, weight in zip(names, weights):
        print(f"  {name}: {weight:.3f}")
    return results


def _proba_matrix(probas, names):
    return np.column_stack([probas[n] for n in names])


def _cascade_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n_flagged": int(y_pred.sum()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "specificity": (tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def _highest_threshold_for_recall(y, scores, min_recall=1.0):
    """Largest cutoff that still keeps recall >= min_recall (fewest screens)."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y == 1]
    if len(pos) == 0:
        return 1.0, True
    # Include the weakest true positive when using scores >= t.
    t_full_recall = float(pos.min())
    grid = np.unique(np.concatenate([[0.0], scores, [1.0]]))
    best_t, ok = 0.0, False
    for t in grid:
        rec = recall_score(y, scores >= t, pos_label=1, zero_division=0)
        if rec + 1e-12 >= min_recall and t >= best_t:
            best_t, ok = float(t), True
    if ok:
        return best_t, True
    return t_full_recall, False


def _lowest_threshold_for_precision(y, scores, min_precision=1.0):
    """Smallest cutoff with precision >= min_precision (keep as many true positives as possible)."""
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    grid = np.unique(np.concatenate([scores, [0.0, 1.0 + 1e-9]]))
    best = None
    for t in grid:
        pred = scores >= t
        if pred.sum() == 0:
            continue
        prec = precision_score(y, pred, pos_label=1, zero_division=0)
        rec = recall_score(y, pred, pos_label=1, zero_division=0)
        if prec + 1e-12 >= min_precision:
            if best is None or rec > best[1] or (rec == best[1] and t < best[0]):
                best = (float(t), rec, prec)
    if best:
        return best[0], True, best[2], best[1]
    # No cutoff hits the precision target: take the highest precision, then highest recall.
    fallback = None
    for t in grid:
        pred = scores >= t
        if pred.sum() == 0:
            prec, rec = 1.0, 0.0
        else:
            prec = precision_score(y, pred, pos_label=1, zero_division=0)
            rec = recall_score(y, pred, pos_label=1, zero_division=0)
        key = (prec, rec, -t)
        if fallback is None or key > fallback[0]:
            fallback = (key, float(t), prec, rec)
    return fallback[1], False, fallback[2], fallback[3]


def _percentiles(reference, values):
    """Fraction of train scores that are <= this score (per-model ranking)."""
    ref = np.sort(np.asarray(reference, dtype=float))
    x = np.asarray(values, dtype=float)
    return np.searchsorted(ref, x, side="right") / max(len(ref), 1)


def _to_percentiles(train_mat, mat):
    cols = [_percentiles(train_mat[:, i], mat[:, i]) for i in range(mat.shape[1])]
    return np.column_stack(cols)


def run_two_stage_cascade(combined_df, stage1_recall=0.90, stage2_recall=0.90, out_suffix=""):
    """Screen at ~90% recall, then confirm while keeping ~90% of isolated dangerous sites."""
    from sklearn.linear_model import LogisticRegression

    all_features, X_tr, X_val, X_test, y_tr, y_val, y_test = split_data(combined_df)
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    spw = (neg / pos) if pos else 1.0
    names = default_base_names()
    if not TUNED_PARAMS_PATH.is_file():
        raise SystemExit("tuned_base_params.json is missing. Run the ensemble with --retune-all first.")
    tuned = json.loads(TUNED_PARAMS_PATH.read_text())
    missing = [n for n in names if n not in tuned]
    if missing:
        raise SystemExit(f"Missing tuned params for {missing}. Run with --retune-all first.")

    models = make_base_models(spw, tuned)
    val_probas, test_probas, train_probas = {}, {}, {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        train_probas[name] = model.predict_proba(X_tr)[:, 1]
        val_probas[name] = model.predict_proba(X_val)[:, 1]
        test_probas[name] = model.predict_proba(X_test)[:, 1]

    names = [n for n in names if n in models]
    val_mat = _proba_matrix(val_probas, names)
    test_mat = _proba_matrix(test_probas, names)
    train_mat = _proba_matrix(train_probas, names)
    train_pct = _to_percentiles(train_mat, train_mat)
    val_pct = _to_percentiles(train_mat, val_mat)
    test_pct = _to_percentiles(train_mat, test_mat)

    screen_candidates = {
        "max of five percentiles": (val_pct.max(axis=1), test_pct.max(axis=1), train_pct.max(axis=1)),
        "mean of five percentiles": (val_pct.mean(axis=1), test_pct.mean(axis=1), train_pct.mean(axis=1)),
    }
    for i, name in enumerate(names):
        screen_candidates[f"{name} percentile"] = (val_pct[:, i], test_pct[:, i], train_pct[:, i])

    best_screen = None
    for rule, (sv, ste, strn) in screen_candidates.items():
        t, ok = _highest_threshold_for_recall(y_val, sv, min_recall=stage1_recall)
        pred = (sv >= t).astype(int)
        metrics = _cascade_metrics(y_val, pred)
        if metrics["recall"] + 1e-12 < stage1_recall:
            continue
        key = (-metrics["n_flagged"], metrics["specificity"], metrics["precision"])
        if best_screen is None or key > best_screen[0]:
            best_screen = (key, rule, t, ok, sv, ste, strn, metrics)
    if best_screen is None:
        raise SystemExit(f"No stage-1 score reached val recall {stage1_recall:.0%}.")
    _, screen_rule, t1, recall_ok, screen_val, screen_test, screen_train, _ = best_screen
    val_s1 = (screen_val >= t1).astype(int)
    test_s1 = (screen_test >= t1).astype(int)
    m1_val = _cascade_metrics(y_val, val_s1)
    m1_test = _cascade_metrics(y_test, test_s1)

    train_iso = screen_train >= t1
    val_iso = screen_val >= t1
    test_iso = screen_test >= t1

    confirm_options = {
        "min of five percentiles": (
            train_pct.min(axis=1),
            val_pct.min(axis=1),
            test_pct.min(axis=1),
        ),
        "mean of five percentiles": (
            train_pct.mean(axis=1),
            val_pct.mean(axis=1),
            test_pct.mean(axis=1),
        ),
    }
    if train_iso.sum() >= 2 and np.unique(np.asarray(y_tr)[train_iso]).size == 2:
        blend = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        blend.fit(train_pct[train_iso], np.asarray(y_tr)[train_iso])
        tr = np.zeros(len(y_tr))
        va = np.zeros(len(y_val))
        te = np.zeros(len(y_test))
        tr[train_iso] = blend.predict_proba(train_pct[train_iso])[:, 1]
        va[val_iso] = blend.predict_proba(val_pct[val_iso])[:, 1]
        te[test_iso] = blend.predict_proba(test_pct[test_iso])[:, 1]
        confirm_options["logreg blend of five percentiles"] = (tr, va, te)

    y_val_np = np.asarray(y_val)
    best_confirm = None
    for rule, (ctr, cva, cte) in confirm_options.items():
        t, ok = _highest_threshold_for_recall(
            y_val_np[val_iso], cva[val_iso], min_recall=stage2_recall
        )
        pred_iso = (cva[val_iso] >= t).astype(int)
        pred_full = np.zeros(len(y_val), dtype=int)
        pred_full[val_iso] = pred_iso
        metrics = _cascade_metrics(y_val, pred_full)
        rec_iso = recall_score(y_val_np[val_iso], pred_iso, pos_label=1, zero_division=0)
        if rec_iso + 1e-12 < stage2_recall:
            continue
        # High specificity: fewest remaining false positives, then highest precision.
        key = (-metrics["fp"], metrics["specificity"], metrics["precision"])
        if best_confirm is None or key > best_confirm[0]:
            best_confirm = (key, rule, t, ok, ctr, cva, cte, rec_iso)
    if best_confirm is None:
        raise SystemExit(
            f"No stage-2 score kept {stage2_recall:.0%} of isolated val dangerous sites."
        )
    _, stage2_name, t2, prec_ok, confirm_train, confirm_val, confirm_test, val_rec_iso = best_confirm

    val_s2 = np.zeros(len(y_val), dtype=int)
    test_s2 = np.zeros(len(y_test), dtype=int)
    train_s2 = np.zeros(len(y_tr), dtype=int)
    val_s2[val_iso] = (confirm_val[val_iso] >= t2).astype(int)
    test_s2[test_iso] = (confirm_test[test_iso] >= t2).astype(int)
    train_s2[train_iso] = (confirm_train[train_iso] >= t2).astype(int)
    m2_val = _cascade_metrics(y_val, val_s2)
    m2_test = _cascade_metrics(y_test, test_s2)
    test_rec_iso = recall_score(
        np.asarray(y_test)[test_iso],
        test_s2[test_iso],
        pos_label=1,
        zero_division=0,
    ) if test_iso.any() else 0.0

    print("Two-stage cascade: same five models")
    print(f"  {', '.join(names)}")
    print(f"Train {len(X_tr)} | val {len(X_val)} | test {len(X_test)}")
    print(f"Stage 1 target: recall >= {stage1_recall:.0%} on val, fewest sites isolated")
    print(
        f"Stage 2 target: keep >= {stage2_recall:.0%} of isolated val dangerous sites, "
        "then maximize specificity\n"
    )
    print(f"Stage 1 = {screen_rule}")
    print(f"  threshold={t1:.4f}  val_recall_hit={recall_ok}")
    print(
        f"  val  flagged={m1_val['n_flagged']}/{len(y_val)}  "
        f"recall={m1_val['recall']:.3f}  spec={m1_val['specificity']:.3f}  "
        f"FP={m1_val['fp']}  FN={m1_val['fn']}"
    )
    print(
        f"  test flagged={m1_test['n_flagged']}/{len(y_test)}  "
        f"recall={m1_test['recall']:.3f}  spec={m1_test['specificity']:.3f}  "
        f"FP={m1_test['fp']}  FN={m1_test['fn']}"
    )
    print(f"\nStage 2 = {stage2_name}")
    print(
        f"  threshold={t2:.4f}  isolated_val_recall={val_rec_iso:.3f}  "
        f"isolated_test_recall={test_rec_iso:.3f}"
    )
    print(
        f"  val  kept={m2_val['n_flagged']}  recall={m2_val['recall']:.3f}  "
        f"precision={m2_val['precision']:.3f}  spec={m2_val['specificity']:.3f}  "
        f"FP={m2_val['fp']}  FN={m2_val['fn']}"
    )
    print(
        f"  test kept={m2_test['n_flagged']}  recall={m2_test['recall']:.3f}  "
        f"precision={m2_test['precision']:.3f}  spec={m2_test['specificity']:.3f}  "
        f"FP={m2_test['fp']}  FN={m2_test['fn']}"
    )
    print(
        f"\nOverall test: stage 1 caught {m1_test['tp']}/{int(np.asarray(y_test).sum())} "
        f"dangerous; stage 2 kept {m2_test['tp']} of those "
        f"({test_rec_iso:.0%} of the isolated dangerous test sites)."
    )

    print("\n=== STAGE 1 TEST (isolated pool) ===")
    print(classification_report(y_test, test_s1, target_names=["Safe", "Dangerous"], zero_division=0))
    print("=== STAGE 2 TEST (confirmed dangerous) ===")
    print(classification_report(y_test, test_s2, target_names=["Safe", "Dangerous"], zero_division=0))

    y_all = combined_df["is_dangerous"]
    idx = combined_df.index.to_numpy()
    i_tv, i_te, _, _ = train_test_split(
        idx, y_all, test_size=0.2, stratify=y_all, random_state=42
    )
    i_tr, i_va, _, _ = train_test_split(
        i_tv, y_all.loc[i_tv], test_size=0.25, stratify=y_all.loc[i_tv], random_state=42
    )
    rows = []
    for split, indices, mat, screen, s1, conf, s2, y in [
        ("train", i_tr, train_mat, screen_train, screen_train >= t1, confirm_train, train_s2, y_tr),
        ("val", i_va, val_mat, screen_val, val_s1.astype(bool), confirm_val, val_s2, y_val),
        ("test", i_te, test_mat, screen_test, test_s1.astype(bool), confirm_test, test_s2, y_test),
    ]:
        frame = combined_df.loc[indices, ["ID", "NAME_INTERSECTION", "CRASH_COUNT"]].copy()
        frame["split"] = split
        frame["is_dangerous"] = np.asarray(y)
        for i, name in enumerate(names):
            frame[f"proba_{name}"] = mat[:, i]
        frame["stage1_score"] = screen
        frame["stage1_isolated"] = np.asarray(s1).astype(int)
        frame["stage2_score"] = conf
        frame["stage2_confirmed"] = np.asarray(s2).astype(int)
        rows.append(frame)

    out = pd.concat(rows, ignore_index=True)
    pred_path = SCRIPT_DIR / f"two_stage_predictions{out_suffix}.csv"
    out.to_csv(pred_path, index=False)
    metrics = pd.DataFrame(
        [
            {"stage": "1_screen_val", "threshold": t1, **m1_val},
            {"stage": "1_screen_test", "threshold": t1, **m1_test},
            {"stage": "2_confirm_val", "threshold": t2, **m2_val},
            {"stage": "2_confirm_test", "threshold": t2, **m2_test},
        ]
    )
    metrics_path = SCRIPT_DIR / f"two_stage_metrics{out_suffix}.csv"
    metrics.to_csv(metrics_path, index=False)
    iso_path = SCRIPT_DIR / f"two_stage_isolated_test{out_suffix}.csv"
    out[(out["split"] == "test") & (out["stage1_isolated"] == 1)].to_csv(iso_path, index=False)
    conf_path = SCRIPT_DIR / f"two_stage_confirmed_test{out_suffix}.csv"
    out[(out["split"] == "test") & (out["stage2_confirmed"] == 1)].to_csv(conf_path, index=False)
    print(f"Wrote {pred_path}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {iso_path}")
    print(f"Wrote {conf_path}")
    return metrics

def compare_tuned_rf_vs_softvote(combined_df, rf_trials=50):
    """Tune a standalone random forest and compare it to a 5-model weighted soft vote (no SVM)."""
    all_features, X_tr, X_val, X_test, y_tr, y_val, y_test = split_data(combined_df)
    pos = int((y_tr == 1).sum())
    neg = int((y_tr == 0).sum())
    spw = (neg / pos) if pos else 1.0

    print(f"Using {len(all_features)} features")
    print(f"Train {len(X_tr)} | val {len(X_val)} | test {len(X_test)}")
    print("Standalone tuned RF vs weighted soft vote of 5 models (SVM excluded)\n")

    existing = json.loads(TUNED_PARAMS_PATH.read_text()) if TUNED_PARAMS_PATH.is_file() else {}
    rf_tune = tune_base_models(
        X_tr,
        y_tr,
        X_val,
        y_val,
        spw,
        rf_trials,
        names=["random_forest"],
        existing=existing,
    )
    rf_path = SCRIPT_DIR / "tuned_random_forest_standalone.json"
    rf_payload = {"random_forest": rf_tune["random_forest"]}
    rf_path.write_text(json.dumps(rf_payload, indent=2))
    print(f"Standalone RF params: {rf_path}\n")

    vote_names = default_base_names()
    tuned_for_vote = dict(existing)
    tuned_for_vote["random_forest"] = rf_tune["random_forest"]
    models = make_base_models(spw, tuned_for_vote)

    val_probas = {}
    test_probas = {}
    for name in vote_names:
        if name not in models:
            raise SystemExit(f"Missing tuned model {name}. Run ensemble tuning first for the other bases.")
        models[name].fit(X_tr, y_tr)
        val_probas[name] = models[name].predict_proba(X_val)[:, 1]
        test_probas[name] = models[name].predict_proba(X_test)[:, 1]

    rows = []
    reports = {}
    rf_row, rf_pred = score_row(
        "tuned_random_forest",
        y_val,
        val_probas["random_forest"],
        y_test,
        test_probas["random_forest"],
    )
    rows.append(rf_row)
    reports[rf_row["model"]] = rf_pred

    val_f1s = np.array(
        [best_f1_threshold(y_val, val_probas[n])[1] for n in vote_names],
        dtype=float,
    )
    weights = np.clip(val_f1s, 1e-6, None)
    weights = weights / weights.sum()
    val_mat = np.column_stack([val_probas[n] for n in vote_names])
    test_mat = np.column_stack([test_probas[n] for n in vote_names])
    w_soft_val = (val_mat * weights).sum(axis=1)
    w_soft_test = (test_mat * weights).sum(axis=1)
    vote_row, vote_pred = score_row(
        "weighted_soft_vote_5",
        y_val,
        w_soft_val,
        y_test,
        w_soft_test,
    )
    rows.append(vote_row)
    reports[vote_row["model"]] = vote_pred

    results = pd.DataFrame(rows).sort_values("test_f1_dangerous_tuned", ascending=False)
    out_path = SCRIPT_DIR / "rf_vs_softvote.csv"
    results.to_csv(out_path, index=False)

    print("Soft-vote weights (from val dangerous F1):")
    for name, weight, f1 in zip(vote_names, weights, val_f1s):
        print(f"  {name:16s}  weight={weight:.3f}  val F1={f1:.3f}")

    print("\n=== TUNED RF vs WEIGHTED SOFT VOTE ===")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    for label in ["tuned_random_forest", "weighted_soft_vote_5"]:
        print(f"\n=== {label} TEST REPORT ===")
        print(classification_report(y_test, reports[label], target_names=["Safe", "Dangerous"]))

    winner = results.iloc[0]["model"]
    rf_f1 = float(results.loc[results["model"] == "tuned_random_forest", "test_f1_dangerous_tuned"].iloc[0])
    vote_f1 = float(results.loc[results["model"] == "weighted_soft_vote_5", "test_f1_dangerous_tuned"].iloc[0])
    print(f"Winner on test dangerous F1: {winner}  (RF {rf_f1:.3f} vs vote {vote_f1:.3f})")
    print(f"Wrote {out_path}")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--losses", action="store_true", help="Run the loss-function comparison.")
    parser.add_argument("--tune", action="store_true", help="Run Bayesian search for XGBoost only.")
    parser.add_argument("--compare-rf", action="store_true", help="Compare a newly tuned RF to 5-model soft vote.")
    parser.add_argument("--trials", type=int, default=50, help="Trials for --tune / standalone RF (default 50).")
    parser.add_argument("--base-trials", type=int, default=30, help="Trials per base model before ensembling.")
    parser.add_argument("--retune-all", action="store_true", help="Retune every base model, not just missing ones.")
    parser.add_argument("--skip-tune", action="store_true", help="Reuse tuned_base_params.json (still tunes missing models).")
    parser.add_argument(
        "--cascade",
        action="store_true",
        help="High-recall screen with the five models, then high-specificity confirmation on isolated sites.",
    )
    parser.add_argument(
        "--stage1-recall",
        type=float,
        default=0.90,
        help="Stage 1 val recall target (default 0.90).",
    )
    parser.add_argument(
        "--stage2-recall",
        type=float,
        default=0.90,
        help="Stage 2 val recall target among isolated dangerous sites (default 0.90).",
    )
    parser.add_argument(
        "--label",
        choices=["crash_count", "traffic_band", "mev", "crash_rate", "eb"],
        default="crash_count",
        help=(
            "Danger label: CRASH_COUNT>=2, top 20%% CRASH_INDEX within AADT band, "
            "top 20%% MEV (mev; crash_rate is an alias), or Empirical Bayes "
            "excess expected crashes > 0 (eb)."
        ),
    )
    parser.add_argument(
        "--no-volume",
        action="store_true",
        help="Drop aadt and population; use visual/sign features only.",
    )
    parser.add_argument(
        "--allow-volume",
        action="store_true",
        help="Keep aadt/population even when the label is an MEV rate (leaky).",
    )
    args = parser.parse_args()

    USE_TABULAR_FEATURES = not args.no_volume
    if args.label in ("mev", "crash_rate", "eb") and not args.allow_volume:
        USE_TABULAR_FEATURES = False
    suffix = ""
    if args.label == "traffic_band" and not USE_TABULAR_FEATURES:
        suffix = "_traffic_band_signs"
    elif args.label == "traffic_band":
        suffix = "_traffic_band"
    elif args.label in ("mev", "crash_rate") and USE_TABULAR_FEATURES:
        suffix = "_mev_volume"
    elif args.label in ("mev", "crash_rate"):
        suffix = "_mev"
    elif args.label == "eb" and USE_TABULAR_FEATURES:
        suffix = "_eb_volume"
    elif args.label == "eb":
        suffix = "_eb"
    elif not USE_TABULAR_FEATURES:
        suffix = "_signs"
    if suffix:
        TUNED_PARAMS_PATH = SCRIPT_DIR / f"tuned_base_params{suffix}.json"

    parts = ["visual/signs"]
    if USE_CONTEXT_FEATURES:
        parts.append("population")
        parts.append("speed")
        parts.append("zone")
    if USE_TABULAR_FEATURES:
        parts.append("aadt")
    print("Features: " + " + ".join(parts))
    if args.label in ("mev", "crash_rate") and USE_TABULAR_FEATURES:
        print(
            "Warning: aadt is the MEV denominator. Volume features can leak the "
            "target. Omit --allow-volume for this label.\n"
        )
    elif args.label in ("mev", "crash_rate"):
        print("AADT is excluded so the MEV denominator cannot leak the label.\n")
    elif args.label == "eb" and USE_TABULAR_FEATURES:
        print(
            "Warning: aadt is an input to the EB SPF. Prefer omitting "
            "--allow-volume unless you want volume as a predictor of residual risk.\n"
        )
    elif args.label == "eb":
        print(
            "AADT is excluded from features (used only in the EB SPF). "
            "Population, speed limit, and zone type are included.\n"
        )

    combined_df = apply_danger_label(load_combined_df(), label=args.label)
    if args.losses:
        run_loss_experiments(combined_df)
    elif args.tune:
        run_bayesian_search(combined_df, n_trials=args.trials)
    elif args.compare_rf:
        compare_tuned_rf_vs_softvote(combined_df, rf_trials=args.trials)
    elif args.cascade:
        run_two_stage_cascade(
            combined_df,
            stage1_recall=args.stage1_recall,
            stage2_recall=args.stage2_recall,
            out_suffix=suffix,
        )
    else:
        run_ensemble_experiments(
            combined_df,
            n_trials=args.base_trials,
            skip_tune=args.skip_tune,
            retune_all=args.retune_all,
            out_suffix=suffix,
        )
