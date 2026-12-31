#!/usr/bin/env python3
"""Match posted stretches to intersections, then fill remaining speeds from CVC defaults."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CRASH_PATH = ROOT / "Crash Data v11.csv"
SPEED_PATH = ROOT / "Posted_Speed_Limits.csv"
SIGNS_PATH = ROOT / "intersection_crash_and_signs.csv"

ABBREV = {
    "STREET": "ST",
    "STR": "ST",
    "AVENUE": "AVE",
    "AV": "AVE",
    "BOULEVARD": "BLVD",
    "BL": "BLVD",
    "BLV": "BLVD",
    "DRIVE": "DR",
    "ROAD": "RD",
    "LANE": "LN",
    "PLACE": "PL",
    "COURT": "CT",
    "CIRCLE": "CIR",
    "HIGHWAY": "HWY",
    "HY": "HWY",
    "PARKWAY": "PKWY",
    "PKY": "PKWY",
    "FREEWAY": "FWY",
    "EXPRESSWAY": "EXPY",
    "EXPWY": "EXPY",
    "TERRACE": "TER",
    "TRAIL": "TRL",
    "WAY": "WAY",
    "WY": "WAY",
    "ALLEY": "ALY",
    "NORTH": "N",
    "SOUTH": "S",
    "EAST": "E",
    "WEST": "W",
}
TYPES = {
    "ST",
    "AVE",
    "BLVD",
    "DR",
    "RD",
    "LN",
    "PL",
    "CT",
    "CIR",
    "HWY",
    "PKWY",
    "FWY",
    "EXPY",
    "TER",
    "TRL",
    "WAY",
    "ALY",
}


def tokenize(s: str) -> str:
    s = (s or "").upper().strip()
    s = s.replace(".", " ")
    s = re.sub(r"['`]", "", s)
    s = re.sub(r"[/\\]", " ", s)
    s = re.sub(r"[-–—]", " ", s)
    s = re.sub(r"[^A-Z0-9 ]+", " ", s)
    toks = [ABBREV.get(t, t) for t in s.split() if t]
    if toks and toks[0] == "THE":
        toks = toks[1:]
    return " ".join(toks)


def core_name(norm: str) -> str:
    toks = norm.split()
    if len(toks) >= 2 and toks[-1] in TYPES:
        return " ".join(toks[:-1])
    return norm


def street_type(norm: str) -> str | None:
    toks = norm.split()
    if toks and toks[-1] in TYPES:
        return toks[-1]
    return None


def split_section(sec: str) -> tuple[str, str | None]:
    sec = (sec or "").strip()
    for sep in (" to ", " To ", " TO "):
        if sep in sec:
            a, b = sec.split(sep, 1)
            return a.strip(), b.strip()
    return sec.strip(), None


def names_compatible(a: str, b: str) -> bool:
    """Exact match, or same core when types agree / one side has no type."""
    na, nb = tokenize(a), tokenize(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ca, cb = core_name(na), core_name(nb)
    if ca != cb:
        return False
    ta, tb = street_type(na), street_type(nb)
    return ta is None or tb is None or ta == tb


def endpoint_matches_cross(end_raw: str, cross_raw: str) -> bool:
    end_n, cross_n = tokenize(end_raw), tokenize(cross_raw)
    if not end_n or not cross_n:
        return False
    if end_n == cross_n:
        return True
    end_c, cross_c = core_name(end_n), core_name(cross_n)
    if end_c == cross_c and end_c:
        ta, tb = street_type(end_n), street_type(cross_n)
        return ta is None or tb is None or ta == tb
    # "40th" vs "40TH ST"; "Freedom Park" vs "FREEDOM PARK DR"
    if end_c == cross_c:
        return True
    return False


def is_alley(road: str) -> bool:
    n = tokenize(road)
    return street_type(n) == "ALY" or n.endswith(" ALY") or " ALY" in n


def statutory_for_road(road: str) -> tuple[int, str]:
    if is_alley(road):
        return 15, "statutory_15"
    return 25, "statutory_25"


def load_school_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                n_school = int(float(row.get("n_schoolSpeedLimit25") or 0))
            except ValueError:
                n_school = 0
            if n_school > 0:
                ids.add(row["ID"])
    return ids


def build_speed_index(speeds: list[dict]) -> tuple[dict, dict]:
    by_exact: dict[str, list[dict]] = defaultdict(list)
    by_core: dict[str, list[dict]] = defaultdict(list)
    for r in speeds:
        ns = tokenize(r["Street"])
        rec = {**r, "norm": ns, "core": core_name(ns)}
        rec["speed"] = int(r["Posted_Speed_Limit"])
        a, b = split_section(r["Section"])
        rec["end_a"] = a
        rec["end_b"] = b
        by_exact[ns].append(rec)
        by_core[core_name(ns)].append(rec)
    return by_exact, by_core


def segs_for_road(road: str, by_exact: dict, by_core: dict) -> list[dict]:
    n = tokenize(road)
    if n in by_exact:
        return by_exact[n]
    c = core_name(n)
    hits = by_core.get(c, [])
    # keep only segments whose street type is compatible
    return [s for s in hits if names_compatible(road, s["Street"])]


def locate_leg(road: str, cross: str, by_exact: dict, by_core: dict) -> tuple[int | None, str]:
    segs = segs_for_road(road, by_exact, by_core)
    if not segs:
        return None, "unmatched"
    speeds = sorted({s["speed"] for s in segs})
    if len(speeds) == 1:
        return speeds[0], "posted"
    hits = [
        s
        for s in segs
        if endpoint_matches_cross(s["end_a"] or "", cross)
        or endpoint_matches_cross(s["end_b"] or "", cross)
    ]
    hit_speeds = sorted({s["speed"] for s in hits})
    if len(hit_speeds) == 1:
        return hit_speeds[0], "posted"
    return None, "unlocated"


def assign_intersection(row: dict, by_exact: dict, by_core: dict, school_ids: set[str]) -> dict:
    p_spd, p_src = locate_leg(row["PRIMARY_RD"], row["SECONDARY_RD"], by_exact, by_core)
    s_spd, s_src = locate_leg(row["SECONDARY_RD"], row["PRIMARY_RD"], by_exact, by_core)

    if p_spd is None:
        p_spd, p_src = statutory_for_road(row["PRIMARY_RD"])
    if s_spd is None:
        s_spd, s_src = statutory_for_road(row["SECONDARY_RD"])

    if row["ID"] in school_ids:
        # School 25 applies when posted school-zone signs were detected; do not
        # override a higher posted arterial, but raise a lower statutory/alley.
        if p_src.startswith("statutory"):
            p_spd, p_src = 25, "statutory_school_25"
        if s_src.startswith("statutory"):
            s_spd, s_src = 25, "statutory_school_25"

    speed = max(p_spd, s_spd)
    posted_srcs = {p_src, s_src}
    if posted_srcs <= {"posted"}:
        source = "posted" if p_spd == s_spd else "posted_max"
    elif "posted" in (p_src, s_src):
        source = "posted_max" if p_spd != s_spd else "posted"
        if p_src.startswith("statutory") or s_src.startswith("statutory"):
            source = "mixed_posted_statutory"
    elif "statutory_school_25" in (p_src, s_src):
        source = "statutory_school_25"
    elif 15 in (p_spd, s_spd) and speed == 15:
        source = "statutory_15"
    else:
        source = "statutory_25"

    return {
        "SPEED_LIMIT": speed,
        "SPEED_SOURCE": source,
        "SPEED_LIMIT_PRIMARY": p_spd,
        "SPEED_LIMIT_SECONDARY": s_spd,
        "SPEED_SOURCE_PRIMARY": p_src,
        "SPEED_SOURCE_SECONDARY": s_src,
    }


def main() -> None:
    with CRASH_PATH.open(newline="", encoding="utf-8-sig") as f:
        crash_reader = csv.DictReader(f)
        crash_fields = list(crash_reader.fieldnames or [])
        crashes = list(crash_reader)
    with SPEED_PATH.open(newline="", encoding="utf-8-sig") as f:
        speed_reader = csv.DictReader(f)
        speed_fields = list(speed_reader.fieldnames or [])
        speeds_raw = list(speed_reader)

    # Re-running should not stack duplicate statutory rows.
    speeds = [
        r
        for r in speeds_raw
        if r.get("Speed_Source", "posted") == "posted"
        and "statutory default" not in (r.get("Section") or "").lower()
    ]

    school_ids = load_school_ids(SIGNS_PATH)
    by_exact, by_core = build_speed_index(speeds)

    extra_speed_cols = ["Speed_Source"]
    speed_fields = [c for c in speed_fields if c != "Speed_Source"] + extra_speed_cols
    for r in speeds:
        r["Speed_Source"] = "posted"

    existing_streets = {tokenize(r["Street"]) for r in speeds}
    existing_cores_typed = {(core_name(tokenize(r["Street"])), street_type(tokenize(r["Street"]))) for r in speeds}

    crash_roads = []
    seen = set()
    for row in crashes:
        for col in ("PRIMARY_RD", "SECONDARY_RD"):
            raw = row[col]
            key = tokenize(raw)
            if key and key not in seen:
                seen.add(key)
                crash_roads.append(raw)

    max_fid = max(int(r["FID"]) for r in speeds)
    added = 0
    for raw in crash_roads:
        n = tokenize(raw)
        if n in existing_streets:
            continue
        if (core_name(n), street_type(n)) in existing_cores_typed and street_type(n):
            continue
        mph, src = statutory_for_road(raw)
        max_fid += 1
        added += 1
        speeds.append(
            {
                "Street": raw,
                "Section": "Unposted; statutory default (CVC 22352)",
                "Posted_Speed_Limit": str(mph),
                "FID": str(max_fid),
                "Speed_Source": src,
            }
        )
        existing_streets.add(n)

    extra_crash = [
        "SPEED_LIMIT",
        "SPEED_SOURCE",
        "SPEED_LIMIT_PRIMARY",
        "SPEED_LIMIT_SECONDARY",
        "SPEED_SOURCE_PRIMARY",
        "SPEED_SOURCE_SECONDARY",
    ]
    crash_fields = [c for c in crash_fields if c not in extra_crash]
    out_crash_fields = crash_fields + extra_crash

    source_counts: dict[str, int] = defaultdict(int)
    for row in crashes:
        assigned = assign_intersection(row, by_exact, by_core, school_ids)
        row.update({k: str(v) for k, v in assigned.items()})
        source_counts[assigned["SPEED_SOURCE"]] += 1

    with SPEED_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=speed_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(speeds)

    with CRASH_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_crash_fields)
        w.writeheader()
        w.writerows(crashes)

    print(f"Posted_Speed_Limits.csv: {len(speeds) - added} posted + {added} statutory = {len(speeds)}")
    print(f"Crash Data v11.csv: {len(crashes)} intersections")
    print("SPEED_SOURCE counts:")
    for k, v in sorted(source_counts.items(), key=lambda x: -x[1]):
        print(f"  {v:4d}  {k}")
    print("SPEED_LIMIT value counts:")
    lim = defaultdict(int)
    for row in crashes:
        lim[row["SPEED_LIMIT"]] += 1
    for k, v in sorted(lim.items(), key=lambda x: int(x[0])):
        print(f"  {k} mph: {v}")


if __name__ == "__main__":
    main()
