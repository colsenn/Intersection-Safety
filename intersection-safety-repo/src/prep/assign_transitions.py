#!/usr/bin/env python3
"""Mark intersections that sit on a speed-limit or zoning-type change.

SPEED_TRANSITION is yes when the two streets have different limits, or when
posted sections of the same street meet at this cross street with different
limits (e.g. 35 mph to 25 mph).

ZONE_TRANSITION is yes when two or more zoning TYPE values (R/C/I/O/...)
are within the same 80 m search used to assign ZONE_TYPE (e.g. residential
to commercial).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from shapely.geometry import Point

from assign_statutory_speed_limits import (
    SPEED_PATH,
    build_speed_index,
    endpoint_matches_cross,
    segs_for_road,
)
from assign_zoning import NEAR_M, DEG_PER_M_LAT, dist_m, load_zones

ROOT = Path(__file__).resolve().parent
CRASH_PATH = ROOT / "Crash Data v12.csv"

NEW_COLS = ["SPEED_TRANSITION", "ZONE_TRANSITION"]


def yn(flag: bool) -> str:
    return "yes" if flag else "no"


def corridor_speed_change(road: str, cross: str, by_exact: dict, by_core: dict) -> bool:
    segs = segs_for_road(road, by_exact, by_core)
    hits = [
        s
        for s in segs
        if endpoint_matches_cross(s["end_a"] or "", cross)
        or endpoint_matches_cross(s["end_b"] or "", cross)
    ]
    return len({s["speed"] for s in hits}) >= 2


def speed_transition(row: dict, by_exact: dict, by_core: dict) -> bool:
    try:
        primary = int(float(row["SPEED_LIMIT_PRIMARY"]))
        secondary = int(float(row["SPEED_LIMIT_SECONDARY"]))
    except (TypeError, ValueError):
        primary = secondary = None
    if primary is not None and secondary is not None and primary != secondary:
        return True
    return corridor_speed_change(
        row["PRIMARY_RD"], row["SECONDARY_RD"], by_exact, by_core
    ) or corridor_speed_change(row["SECONDARY_RD"], row["PRIMARY_RD"], by_exact, by_core)


def nearby_zone_types(point: Point, geoms, props, tree) -> set[str]:
    lon_m = 111_320.0 * math.cos(math.radians(point.y))
    buf = point.buffer(max(NEAR_M * DEG_PER_M_LAT, NEAR_M / lon_m))
    types: set[str] = set()
    for i in tree.query(buf):
        ztype = (props[i].get("TYPE") or "").strip()
        if not ztype:
            continue
        if dist_m(point, geoms[i]) <= NEAR_M:
            types.add(ztype)
    return types


def main() -> None:
    with SPEED_PATH.open(newline="", encoding="utf-8-sig") as f:
        speeds = [
            r
            for r in csv.DictReader(f)
            if r.get("Speed_Source", "posted") == "posted"
            and "statutory default" not in (r.get("Section") or "").lower()
        ]
    by_exact, by_core = build_speed_index(speeds)
    geoms, props, tree = load_zones(ROOT / "Sacramento_Zoning.geojson")

    with CRASH_PATH.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    fields = [c for c in fields if c not in NEW_COLS]
    insert_at = fields.index("ZONE_MATCH") + 1 if "ZONE_MATCH" in fields else len(fields)
    fields = fields[:insert_at] + NEW_COLS + fields[insert_at:]

    n_speed = n_zone = 0
    for row in rows:
        pt = Point(float(row["Longitude"]), float(row["Latitude"]))
        speed_yes = speed_transition(row, by_exact, by_core)
        zone_yes = len(nearby_zone_types(pt, geoms, props, tree)) >= 2
        row["SPEED_TRANSITION"] = yn(speed_yes)
        row["ZONE_TRANSITION"] = yn(zone_yes)
        n_speed += speed_yes
        n_zone += zone_yes

    with CRASH_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {CRASH_PATH.name}")
    print(f"SPEED_TRANSITION yes: {n_speed}")
    print(f"ZONE_TRANSITION yes:  {n_zone}")
    print(f"both yes: {sum(1 for r in rows if r['SPEED_TRANSITION']=='yes' and r['ZONE_TRANSITION']=='yes')}")


if __name__ == "__main__":
    main()
