#!/usr/bin/env python3
"""List the zoning types within 80 m of each intersection (used for zone transition).

Optional step. It needs the City of Sacramento zoning polygons (GeoJSON), which are not
redistributed here; see DATA_SOURCES.md. The result is already provided as
data/raw/zone_types_80m.csv, so you can skip this script.

Usage: python src/01_zone_types_80m.py path/to/Sacramento_Zoning.geojson
"""
import math, sys
from pathlib import Path
import pandas as pd
from shapely.geometry import Point

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "prep"))
from assign_zoning import load_zones, NEAR_M, DEG_PER_M_LAT, dist_m  # noqa: E402

geojson = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "external" / "Sacramento_Zoning.geojson"
geoms, props, tree = load_zones(geojson)
d = pd.read_csv(REPO / "data" / "raw" / "Crash_Data_v12_original.csv")
out = []
for _, r in d.iterrows():
    p = Point(r.Longitude, r.Latitude)
    lon_m = 111320 * math.cos(math.radians(p.y))
    buf = p.buffer(max(NEAR_M * DEG_PER_M_LAT, NEAR_M / lon_m))
    types = {}
    for i in tree.query(buf):
        t = (props[i].get("TYPE") or "").strip()
        if not t:
            continue
        dm = 0 if geoms[i].intersects(p) else dist_m(p, geoms[i])
        if dm <= NEAR_M:
            types[t] = min(types.get(t, 1e9), dm)
    out.append(dict(ID=r.ID, zone_types_80m="".join(sorted(types)), n_zone_types_80m=len(types)))
pd.DataFrame(out).to_csv(REPO / "data" / "raw" / "zone_types_80m.csv", index=False)
print("wrote data/raw/zone_types_80m.csv")
