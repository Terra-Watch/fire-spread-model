"""One live spread outlook run for the active fires of Karnataka and Tamil Nadu (firespread/job.py).
Run: .venv/bin/python scripts/68_live_outlook.py --state STATE_DIR --static STATIC_DIR --models MODEL_DIR --out OUT_DIR [--post] [--now ISO]
STATE_DIR: the dashboard's forecast-state (detections.parquet, quality/hide.json). STATIC_DIR: named_places.parquet (optional), osm_lines.geojsonseq, places.geojsonseq.
Environment: FIRMS_MAP_KEY (without it only the store's detections are used), SPREAD_INGEST_URL and SPREAD_INGEST_TOKEN (with --post), FS_DATASETS and FS_WORLDCOVER (config.py).
--now replays a past moment with that day's archived weather and never posts."""
import argparse
import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from firespread import config, job, live, live_image as LI  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--static", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--now"); ap.add_argument("--post", action="store_true"); ap.add_argument("--max-fires", type=int, default=20); ap.add_argument("--fire-timeout", type=int, default=600)
a = ap.parse_args()
if a.now and a.post:
    sys.exit("a replayed moment is not posted as live")
now = pd.Timestamp(a.now, tz="UTC") if a.now else pd.Timestamp.now(tz="UTC")
state, static = Path(a.state), Path(a.static)
store = pd.read_parquet(state / "detections.parquet")
nrt = pd.DataFrame({"latitude": [], "longitude": [], "t": pd.Series([], dtype="datetime64[ns, UTC]"), "frp": []})
key = os.environ.get("FIRMS_MAP_KEY")
if key and not a.now:
    nrt = live.fetch_firms_nrt(key, days=3, bbox=job.BBOX)
newest = pd.to_datetime(store.date).max()
if not a.now and not key and newest < (now - pd.Timedelta(days=2)).tz_localize(None):
    sys.exit(f"the detection store ends {newest.date()} and there is no FIRMS key: a run now could miss burning fires")
det = job.merge_detections(store, nrt, json.load(open(state / "quality/hide.json"))["hide"], now)
body, files = job.run(det, now, job.state_of(config.ADM1), LI.load_models(a.models), Path(a.out),
                      {"lines": static / "osm_lines.geojsonseq", "places": static / "places.geojsonseq", "named": static / "named_places.parquet"},
                      a.max_fires, a.fire_timeout, "hist" if a.now else "fcst")
print(body["run"], len(body["fires"]), "fires,", len(body["skipped"]), "skipped")
if body["skipped"] and not body["fires"]:
    sys.exit("every fire failed: nothing posted, so the page does not read as 'no active fire'")
if a.post:
    with httpx.Client(timeout=120) as c:
        job.post(body, files, os.environ["SPREAD_INGEST_URL"], os.environ["SPREAD_INGEST_TOKEN"], c)
    print("posted")
