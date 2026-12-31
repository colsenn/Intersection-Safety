#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fill missing POPULATION from 2020 Census tract counts via lat/lon → FIPS.

Local replacement for the Colab coords_to_fips.py + population_from_fips.py
pipeline. Only writes rows where POPULATION is already blank.

1. Census geocoder: coordinates → 11-digit tract FIPS (cached).
2. 2020 PL 94-171 California summary file: tract FIPS → P1 total population.
   The Census data API now requires a key, so this uses the bulk PL file instead.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CRASH_PATH = ROOT / "Crash Data v11.csv"
GEOCODE_CACHE = ROOT / "fips_geocode_cache.json"
POP_CACHE = ROOT / "tract_population_cache.json"

GEOCODER = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
CA_PL_ZIP = (
    "https://www2.census.gov/programs-surveys/decennial/2020/data/"
    "01-Redistricting_File--PL_94-171/California/ca2020.pl.zip"
)
HEADERS = {"User-Agent": "IntersectionSafetyProject/1.0 (student research)"}
# Existing RATE_POP values are CRASH_COUNT * 10_000 / POPULATION.
RATE_POP_SCALE = 10_000


def _load_json(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    return {}


def _save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True))


def coord_key(lat: float, lon: float) -> str:
    return f"{float(lat):.6f},{float(lon):.6f}"


def fips_from_coordinates(lat: float, lon: float, timeout: int = 30) -> str | None:
    params = {
        "x": lon,
        "y": lat,
        "benchmark": "Public_AR_Current",
        "vintage": "Current_Current",
        "format": "json",
    }
    response = requests.get(GEOCODER, params=params, timeout=timeout, headers=HEADERS)
    response.raise_for_status()
    data = response.json()
    geos = (data.get("result") or {}).get("geographies") or {}
    states = geos.get("States") or []
    counties = geos.get("Counties") or []
    tracts = geos.get("Census Tracts") or []
    if not (states and counties and tracts):
        return None
    return f"{states[0]['STATE']}{counties[0]['COUNTY']}{tracts[0]['TRACT']}"


def load_ca_2020_tract_populations() -> dict[str, int]:
    """P1 total population for California census tracts from the 2020 PL file."""
    existing = {
        k: int(v)
        for k, v in _load_json(POP_CACHE).items()
        if v is not None and len(k) == 11
    }
    if len(existing) > 1000:
        print(f"Loaded {len(existing)} cached California tract populations")
        return existing

    print("Downloading California 2020 PL 94-171 tract populations...")
    response = requests.get(CA_PL_ZIP, timeout=300, headers=HEADERS)
    response.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(response.content))
    geo_lines = zf.read("cageo2020.pl").decode("latin-1").splitlines()
    p1_lines = zf.read("ca000012020.pl").decode("latin-1").splitlines()
    pop_by_logrec = {}
    for line in p1_lines:
        parts = line.split("|")
        pop_by_logrec[parts[4]] = int(parts[5])
    pops = {}
    for line in geo_lines:
        parts = line.split("|")
        if parts[2] != "140":
            continue
        geoid = parts[9]
        if len(geoid) == 11:
            pops[geoid] = pop_by_logrec[parts[7]]
    _save_json(POP_CACHE, pops)
    print(f"Cached {len(pops)} California tract populations")
    return pops


def with_retries(fn, retries: int = 5):
    last = None
    for attempt in range(retries):
        try:
            return fn()
        except requests.HTTPError as exc:
            last = exc
            status = exc.response.status_code if exc.response is not None else None
            wait = 20 if status == 429 else 2 ** attempt
            print(f"  API {status or 'error'}, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
        except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
            last = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(last)


def fill_missing_population(crash_path: Path, delay: float, dry_run: bool) -> None:
    crash = pd.read_csv(crash_path)
    missing = crash["POPULATION"].isna() & crash["Latitude"].notna() & crash["Longitude"].notna()
    targets = crash.loc[missing, ["ID", "Latitude", "Longitude", "CRASH_COUNT"]].copy()
    print(f"Rows missing POPULATION with coordinates: {len(targets)}")
    if targets.empty:
        return

    geocode_cache = _load_json(GEOCODE_CACHE)
    tract_pops = load_ca_2020_tract_populations()

    unique_coords = targets[["Latitude", "Longitude"]].drop_duplicates()
    print(f"Unique coordinates to geocode: {len(unique_coords)}")

    coord_to_fips: dict[str, str | None] = {}
    for i, row in enumerate(unique_coords.itertuples(index=False), start=1):
        key = coord_key(row.Latitude, row.Longitude)
        if key in geocode_cache:
            coord_to_fips[key] = geocode_cache[key]
            continue
        fips = with_retries(lambda: fips_from_coordinates(row.Latitude, row.Longitude))
        geocode_cache[key] = fips
        coord_to_fips[key] = fips
        if i % 10 == 0 or i == len(unique_coords):
            print(f"  geocoded {i}/{len(unique_coords)}", flush=True)
            _save_json(GEOCODE_CACHE, geocode_cache)
        time.sleep(delay)

    _save_json(GEOCODE_CACHE, geocode_cache)

    needed_fips = sorted({f for f in coord_to_fips.values() if f})
    print(f"Unique tracts: {len(needed_fips)}  (2020 Census PL P1 total)")
    missing_tracts = [f for f in needed_fips if f not in tract_pops]
    if missing_tracts:
        print(f"  {len(missing_tracts)} tracts not in the CA 2020 PL file")

    filled = 0
    failed = []
    for idx, row in crash.loc[missing].iterrows():
        key = coord_key(row["Latitude"], row["Longitude"])
        fips = coord_to_fips.get(key) or geocode_cache.get(key)
        pop = tract_pops.get(fips) if fips else None
        if not fips or pop is None:
            failed.append(row["ID"])
            continue
        crash.at[idx, "POPULATION"] = float(pop)
        crashes = row["CRASH_COUNT"] if pd.notna(row["CRASH_COUNT"]) else 0
        crash.at[idx, "RATE_POP"] = (crashes * RATE_POP_SCALE / pop) if pop else 0.0
        filled += 1

    print(f"Filled POPULATION for {filled} rows")
    if failed:
        print(f"No tract population for {len(failed)} IDs: {failed[:12]}{'...' if len(failed) > 12 else ''}")

    if dry_run:
        print("Dry run: Crash Data v11.csv not written")
        return
    crash.to_csv(crash_path, index=False)
    print(f"Wrote {crash_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Fill missing POPULATION from Census tract counts (lat/lon → FIPS)."
    )
    parser.add_argument("--crash", type=Path, default=CRASH_PATH)
    parser.add_argument("--delay", type=float, default=0.2, help="Seconds between geocoder calls.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    fill_missing_population(args.crash, delay=args.delay, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
