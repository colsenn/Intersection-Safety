#!/usr/bin/env python3
"""Assign City of Sacramento zoning to crash intersections via spatial join."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from shapely import STRtree
from shapely.geometry import Point, shape
from shapely.ops import nearest_points

ROOT = Path(__file__).resolve().parent
CRASH_PATH = ROOT / "Crash Data v11.csv"
ZONING_PATH = ROOT / "Sacramento_Zoning.geojson"

# ~80 m search when the point sits in the street right-of-way
NEAR_M = 80.0
DEG_PER_M_LAT = 1.0 / 111_320.0

TYPE_LABEL = {
    "R": "Residential",
    "C": "Commercial",
    "I": "Industrial",
    "O": "Other",
    "A": "Agricultural",
    "T": "Transportation",
}

NEW_COLS = [
    "ZONE_TYPE",
    "ZONE_TYPE_NAME",
    "ZONE_CODE",
    "ZONE_DESCRIPTION",
    "ZONE_MATCH",
]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def dist_m(point: Point, geom) -> float:
    _, on_poly = nearest_points(point, geom)
    return haversine_m(point.y, point.x, on_poly.y, on_poly.x)


def load_zones(path: Path):
    with path.open(encoding="utf-8") as f:
        fc = json.load(f)
    geoms = []
    props = []
    for feat in fc["features"]:
        raw_geom = feat.get("geometry")
        if not raw_geom:
            continue
        geom = shape(raw_geom)
        if geom.is_empty:
            continue
        if not geom.is_valid:
            geom = geom.buffer(0)
        geoms.append(geom)
        props.append(feat.get("properties") or {})
    return geoms, props, STRtree(geoms)


def pick_zone(point: Point, geoms, props, tree: STRtree) -> dict:
    empty = {
        "ZONE_TYPE": "",
        "ZONE_TYPE_NAME": "",
        "ZONE_CODE": "",
        "ZONE_DESCRIPTION": "",
        "ZONE_MATCH": "outside_city",
    }
    hits = list(tree.query(point, predicate="intersects"))
    if hits:
        # On a boundary, prefer the smallest intersecting polygon (parcel vs huge overlay)
        best = min(hits, key=lambda i: geoms[i].area)
        return format_props(props[best], "contains")

    lon_m = 111_320.0 * math.cos(math.radians(point.y))
    buf = point.buffer(max(NEAR_M * DEG_PER_M_LAT, NEAR_M / lon_m))
    cand = list(tree.query(buf))
    if not cand:
        return empty
    scored = [(dist_m(point, geoms[i]), i) for i in cand]
    scored.sort()
    d, i = scored[0]
    if d > NEAR_M:
        return empty
    return format_props(props[i], f"nearest_{int(round(d))}m")


def format_props(p: dict, match: str) -> dict:
    ztype = (p.get("TYPE") or "").strip()
    return {
        "ZONE_TYPE": ztype,
        "ZONE_TYPE_NAME": TYPE_LABEL.get(ztype, ztype),
        "ZONE_CODE": (p.get("BASE_ZONE") or "").strip(),
        "ZONE_DESCRIPTION": (p.get("DESCRIPTION") or "").strip(),
        "ZONE_MATCH": match,
    }


def main() -> None:
    geoms, props, tree = load_zones(ZONING_PATH)
    print(f"Loaded {len(geoms)} zoning polygons")

    with CRASH_PATH.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    fields = [c for c in fields if c not in NEW_COLS] + NEW_COLS
    counts = Counter()
    type_counts = Counter()

    for row in rows:
        pt = Point(float(row["Longitude"]), float(row["Latitude"]))
        assigned = pick_zone(pt, geoms, props, tree)
        row.update(assigned)
        counts[assigned["ZONE_MATCH"].split("_")[0]] += 1
        type_counts[assigned["ZONE_TYPE"] or "(none)"] += 1

    with CRASH_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {CRASH_PATH.name}")
    print("Match method:")
    for k, v in counts.most_common():
        print(f"  {v:4d}  {k}")
    print("ZONE_TYPE:")
    for k, v in type_counts.most_common():
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main()
