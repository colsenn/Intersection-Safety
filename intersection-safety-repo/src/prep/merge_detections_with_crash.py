# -*- coding: utf-8 -*-
"""Aggregate four Street View headings per intersection and merge with crash data."""

from pathlib import Path

import pandas as pd


CLASS_NAMES = [
    "addedLane",
    "curveLeft",
    "curveRight",
    "dip",
    "doNotEnter",
    "doNotPass",
    "intersection",
    "keepRight",
    "laneEnds",
    "merge",
    "noRightTurn",
    "pedestrianCrossing",
    "rightLaneMustTurn",
    "roundabout",
    "school",
    "schoolSpeedLimit25",
    "signalAhead",
    "slow",
    "stop",
    "stopAhead",
    "yield",
    "yieldAhead",
    "MergeLane",
    "NoPedestrianCrossing",
    "NoTurnonRed",
    "RailroadCrossing",
    "SchoolCrossing",
    "WrongWay",
    "bikeLane",
    "bikeLaneSign",
    "crosswalk",
    "noUTurn",
    "oneWay",
    "stopSignBack",
    "turnSigns",
    "rampSpeedAdvisory",
    "speedLimit",
    "zoneAhead",
]


def aggregate_detections(detections):
    hits = detections[detections["class_name"].notna() & (detections["class_name"] != "")].copy()
    hits["heading"] = hits["heading"].astype(str)

    all_ids = detections["identifier"].dropna().unique()
    rows = []
    for identifier, group in detections.groupby("identifier", dropna=True):
        id_hits = hits[hits["identifier"] == identifier]
        images = group["image"].nunique()
        images_with_det = id_hits["image"].nunique() if len(id_hits) else 0
        classes = sorted(id_hits["class_name"].unique()) if len(id_hits) else []
        row = {
            "ID": identifier,
            "images_processed": images,
            "images_with_detection": images_with_det,
            "total_detections": len(id_hits),
            "unique_classes": len(classes),
            "classes_present": "|".join(classes),
        }
        for name in CLASS_NAMES:
            class_hits = id_hits[id_hits["class_name"] == name]
            row[f"n_{name}"] = len(class_hits)
            row[f"headings_{name}"] = class_hits["heading"].nunique() if len(class_hits) else 0
        rows.append(row)

    aggregated = pd.DataFrame(rows)
    missing = [i for i in all_ids if i not in set(aggregated["ID"])]
    if missing:
        extra = []
        for identifier in missing:
            extra.append(
                {
                    "ID": identifier,
                    "images_processed": 0,
                    "images_with_detection": 0,
                    "total_detections": 0,
                    "unique_classes": 0,
                    "classes_present": "",
                    **{f"n_{name}": 0 for name in CLASS_NAMES},
                    **{f"headings_{name}": 0 for name in CLASS_NAMES},
                }
            )
        aggregated = pd.concat([aggregated, pd.DataFrame(extra)], ignore_index=True)
    return aggregated


def main():
    script_dir = Path(__file__).resolve().parent
    crash_path = script_dir / "Crash Data v11.csv"
    det_path = script_dir / "detections" / "detections.csv"
    out_path = script_dir / "intersection_crash_and_signs.csv"

    crash = pd.read_csv(crash_path)
    detections = pd.read_csv(det_path)
    signs = aggregate_detections(detections)

    merged = crash.merge(signs, on="ID", how="left")
    sign_cols = [c for c in signs.columns if c != "ID"]
    merged[sign_cols] = merged[sign_cols].fillna(0)
    if "classes_present" in merged.columns:
        merged["classes_present"] = merged["classes_present"].replace(0, "").fillna("")
        merged["classes_present"] = merged["classes_present"].astype(str).replace("0", "")

    int_cols = [
        "images_processed",
        "images_with_detection",
        "total_detections",
        "unique_classes",
    ] + [c for c in merged.columns if c.startswith("n_") or c.startswith("headings_")]
    for col in int_cols:
        if col in merged.columns:
            merged[col] = merged[col].astype(int)

    merged.to_csv(out_path, index=False)
    matched = merged["images_processed"].gt(0).sum()
    print(f"Crash intersections: {len(crash)}")
    print(f"Intersections with Street View detections joined: {matched}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
