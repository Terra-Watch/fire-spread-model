"""The data the live job cannot read from a public service, cut to Karnataka and Tamil Nadu, as one archive: state boundaries, population, OpenStreetMap roads, rivers and places,
and the named-places table. The forest mask is not in it: the job converts the dashboard's forecast-state copy, which is the same array (checked 2026-12-20).
Run once on the machine that holds the raw data, then upload both files to the release the workflow reads: .venv/bin/python scripts/67_live_static.py --out DIR"""
import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from firespread import config, job  # noqa: E402

W, S, E, N = job.BBOX[0] - 0.3, job.BBOX[1] - 0.3, job.BBOX[2] + 0.3, job.BBOX[3] + 0.3


def inside(coords) -> bool:
    """Does any point of a GeoJSON coordinate array lie in the box?"""
    if isinstance(coords[0], (int, float)):
        return W <= coords[0] <= E and S <= coords[1] <= N
    return any(inside(c) for c in coords)


def crop(src: Path, dst: Path, keys: tuple) -> None:
    with open(src, encoding="utf8") as f, open(dst, "w", encoding="utf8") as o:
        for line in f:
            row = line.lstrip("\x1e").strip()
            if row and any(k in row for k in keys) and inside(json.loads(row)["geometry"]["coordinates"]):
                o.write(row + "\n")


ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
out = Path(a.out); stage = out / "stage"; raw = stage / "datasets" / "inputs_raw"; (raw / "worldpop").mkdir(parents=True, exist_ok=True)
shutil.copy(config.ADM1, raw / config.ADM1.name)
shutil.copy(config.RAW / "worldpop" / "ind_ppp_2020_1km_Aggregated.tif", raw / "worldpop")
crop(ROOT / "data/osm_lines.geojsonseq", stage / "osm_lines.geojsonseq", ('"highway"', '"waterway"'))
crop(ROOT / "data/places.geojsonseq", stage / "places.geojsonseq", ('"place"', '"amenity"'))
shutil.copy(ROOT.parent / "wildfire-ignition-forecasting/results/named_places.parquet", stage / "named_places.parquet")
archive = out / "live-static.tar.gz"
with tarfile.open(archive, "w:gz") as t:
    for p in sorted(stage.iterdir()):
        t.add(p, arcname=p.name)
(out / "live-static.tar.gz.sha256").write_text(hashlib.sha256(archive.read_bytes()).hexdigest() + "  live-static.tar.gz\n")
print(archive, round(archive.stat().st_size / 1e6), "MB")
