#!/usr/bin/env python3
"""Merge duplicate intersection records and write the analysis folder `work/`.

Rule: two records are one intersection when they have the same two street names
(order ignored) and lie within 150 m of each other. For a merged site:
  crash count = sum; traffic count and population = mean; speed limit = max;
  speed/zone transition flags = 'yes' if either record has one; sign counts = max
  (so one sign seen from two nearby points is not counted twice); image counts = sum;
  zone types within 80 m = union. The kept record is the one with more crashes
  (ties: lower ID). Detections of the dropped record are re-labelled to the kept ID.
Use --crash-rule max to run the sensitivity analysis (larger count instead of sum).
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--max-dist-m", type=float, default=150)
ap.add_argument("--crash-rule", choices=["sum", "max"], default="sum")
ap.add_argument("--workdir", default=str(REPO / "work"))
a = ap.parse_args()
work = Path(a.workdir); (work / "detections").mkdir(parents=True, exist_ok=True)

raw = REPO / "data" / "raw"
d = pd.read_csv(raw / "Crash_Data_v12_original.csv")
zd = pd.read_csv(raw / "zone_types_80m.csv")
det = pd.read_csv(raw / "detections.csv")
base_cols = list(d.columns)
d = d.merge(zd, on="ID", how="left")
d["k"] = d.apply(lambda r: "|".join(sorted([str(r.PRIMARY_RD).upper().strip(), str(r.SECONDARY_RD).upper().strip()])), axis=1)

def hav(x, y):
    R_ = 6371000
    p1, p2 = math.radians(x.Latitude), math.radians(y.Latitude)
    dp, dl = p2 - p1, math.radians(y.Longitude - x.Longitude)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R_ * math.asin(math.sqrt(h))

groups = []
for k, x in d.groupby("k"):
    idx = list(x.index)
    if len(idx) == 1:
        continue
    comp = {i: {i} for i in idx}
    for i in idx:
        for j in idx:
            if i < j and hav(d.loc[i], d.loc[j]) <= a.max_dist_m:
                u = comp[i] | comp[j]
                for t in u:
                    comp[t] = u
    seen = []
    for i in idx:
        c = tuple(sorted(comp[i]))
        if len(c) > 1 and c not in seen:
            seen.append(c)
    groups += seen

nmax = [c for c in d.columns if c.startswith("n_")] + ["unique_classes", "total_detections"]
remap, rows, drop, log = {}, [], set(), []
for g in groups:
    x = d.loc[list(g)]
    prim = x.sort_values(["CRASH_COUNT", "ID"], ascending=[False, True]).iloc[0]
    new = prim.copy()
    new["CRASH_COUNT"] = x.CRASH_COUNT.sum() if a.crash_rule == "sum" else x.CRASH_COUNT.max()
    for c in ["TRAFFIC_COUNT", "POPULATION"]:
        new[c] = x[c].mean()
    for c in nmax:
        new[c] = x[c].max()
    for c in ["images_processed", "images_with_detection"]:
        new[c] = x[c].sum()
    new["SPEED_LIMIT"] = x.SPEED_LIMIT.max()
    for c in ["SPEED_TRANSITION", "ZONE_TRANSITION"]:
        new[c] = "yes" if (x[c].astype(str).str.lower() == "yes").any() else "no"
    for c in ["ZONE_TYPE", "ZONE_TYPE_NAME", "ZONE_CODE", "ZONE_DESCRIPTION", "ZONE_MATCH"]:
        v = x[c].dropna()
        new[c] = v.iloc[0] if len(v) else np.nan
    types = set("".join(x.zone_types_80m.fillna("")))
    new["zone_types_80m"], new["n_zone_types_80m"] = "".join(sorted(types)), len(types)
    rows.append(new); drop |= set(g)
    for i in g:
        if d.loc[i, "ID"] != prim.ID:
            remap[d.loc[i, "ID"]] = prim.ID
    log.append(dict(kept=prim.ID, merged=[d.loc[i, "ID"] for i in g if d.loc[i, "ID"] != prim.ID],
                    name=prim.NAME_INTERSECTION, crashes=[int(d.loc[i, "CRASH_COUNT"]) for i in g],
                    merged_crashes=int(new["CRASH_COUNT"])))
m = pd.concat([d.drop(index=list(drop)), pd.DataFrame(rows)], ignore_index=True).sort_values("ID").reset_index(drop=True)
print(len(d), "records ->", len(m), "intersections;", int(m.CRASH_COUNT.ge(2).sum()), "dangerous (2+ crashes)")
m[base_cols].to_csv(work / "Crash Data v12.csv", index=False)
m[["ID", "zone_types_80m", "n_zone_types_80m"]].to_csv(work / "zone_detail_merged.csv", index=False)
det["identifier"] = det["identifier"].replace(remap)
det.to_csv(work / "detections" / "detections.csv", index=False)
json.dump(log, open(work / "merge_log.json", "w"), indent=1)
