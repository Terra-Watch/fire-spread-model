"""Score fires with the gated U-Net and write a run folder for the dashboard. One outlook per fire ("the next one to two days"): the 24 h and the 48 h models
rank the cells almost identically and their difference carries no timing information (docs/results.md, "One outlook, not two horizons"), so their rankings are averaged
(mean of the seeds of each, then the mean of the two ranks). Files, all under the horizon key 48: events.json, <event>_48h.geojson (bands), <event>_burned_48h.geojson
(what burned within 48 h, archived fires), <event>_pixels.geojson (start footprint), <event>_places_48h.geojson and <event>_roads_48h.geojson (what the bands run over),
<event>_overlay.json (the ranking as a heat picture and a hillshade picture with their corner coordinates). skill.json is written from the measured numbers.
Replay mode: fires are 2025 test fires of the data set. Live scoring needs the 46 layers built from live feeds (see docs/dashboard-plan.md).
Run: .venv/bin/python scripts/62_outlook_run.py --release RELEASE_DIR --models MODEL_DIR --cases CASES_CSV --out website/backend/runtime_data/fire_spread [--n 10]"""
import argparse, glob, importlib.util, json, sys, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd, torch
from pyproj import Transformer
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.argv, argv = sys.argv[:1], sys.argv[1:]
spec = importlib.util.spec_from_file_location("tr", ROOT / "scripts" / "61_train.py"); tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
from firespread import affected as AF, grid as G, imgmodels, outlook as O
ap = argparse.ArgumentParser(); ap.add_argument("--release", required=True); ap.add_argument("--models", required=True); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=10); ap.add_argument("--only", default="", help="comma-separated case ids to score instead of the default pick"); ap.add_argument("--since", default="2025-04-08"); ap.add_argument("--places", default=str(ROOT / "data/places.geojsonseq")); ap.add_argument("--roads", default=str(ROOT / "data/osm_lines.geojsonseq")); a = ap.parse_args(argv)
cases = pd.read_csv(a.cases); cases["t"] = pd.to_datetime(cases.t0, utc=True, format="ISO8601")
pick = cases[(cases.study_split == "test") & (cases.t >= a.since) & (cases.n_start >= 9) & (cases.truth_n_24 >= 40) & (cases.truth_n_48 >= 40)].sort_values("n_start", ascending=False)
pick = pick.groupby("state").head(3).head(a.n).sort_values("t")
if a.only: pick = cases[cases.case.isin(a.only.split(","))].sort_values("t")      # chosen examples (docs/23): the case ids are looked up in the data, not filtered
at = pick.t.max()
run = "replay-outlook-" + at.strftime("%Y%m%dT%H%M"); out = Path(a.out) / run; out.mkdir(parents=True, exist_ok=True)
dirs = [f"{a.release}/part_p{i}" for i in range(6)]; fires = {}
NAMED_FILE = ROOT.parent / "wildfire-ignition-forecasting/results/named_places.parquet"; NAMED = pd.read_parquet(NAMED_FILE) if NAMED_FILE.exists() else None
def grid_of(r): return G.Grid(int(r.epsg), float(r.grid_x0) + int(r.crop_c0) * float(r.res), float(r.grid_y0) - int(r.crop_r0) * float(r.res), float(r.res), 192, 192)
def box_of(g):
    ll = Transformer.from_crs(g.epsg, 4326, always_xy=True).transform; xs = [g.x0, g.x0 + 192 * g.res]; ys = [g.y0, g.y0 - 192 * g.res]
    pts = [ll(x, y) for x in xs for y in ys]; return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
grids = [grid_of(r) for _, r in pick.iterrows()]; boxes = [box_of(g) for g in grids]
print("reading places and roads ...", flush=True); PL, RD, SRC = [], [], []
for bx in boxes:
    try: p_, r_ = AF.fetch_overpass(bx, ROOT / "data/overpass_cache"); SRC.append("OpenStreetMap, current (Overpass)")
    except Exception as ex: print("Overpass failed, using the local extract:", repr(ex)[:80]); p_ = r_ = None; SRC.append("OpenStreetMap, January 2021 extract")
    PL.append(p_); RD.append(r_)
if any(x is None for x in PL):
    lp, lr = AF.read_places(Path(a.places), boxes), AF.read_roads(Path(a.roads), boxes); PL = [x if x is not None else lp[i] for i, x in enumerate(PL)]; RD = [x if x is not None else lr[i] for i, x in enumerate(RD)]
H, BANDS = O.H, O.BANDS
D = {h: tr.Data(dirs, h) for h in (24, 48)}; MODELS = {}
for h in (24, 48):
    ckpts = [torch.load(p, weights_only=False, map_location="cpu") for p in sorted(glob.glob(f"{a.models}/fsn_{h}_s*.pt"))]; assert ckpts, f"no {h} h models"
    ms = []
    for ck in ckpts:
        m_ = imgmodels.make("firesensenet", len(ck["sp_names"]), len(ck["sc_names"]), pretrained=False); m_.load_state_dict(ck["model"]); m_.eval(); ms.append(m_)
    D[h].sp_names, D[h].sc_names = ckpts[0]["sp_names"], ckpts[0]["sc_names"]; MODELS[h] = (ckpts, ms)
def score_of(h, i):
    cks, ms = MODELS[h]; d = D[h]; out = []
    for ck, mod in zip(cks, ms):
        d.mu, d.sd, d.smu, d.ssd = ck["mu"], ck["sd"], ck["smu"], ck["ssd"]; x, s, _, _, _ = d.get(i)
        with torch.no_grad(): out.append(torch.sigmoid(mod(torch.from_numpy(x)[None], torch.from_numpy(s)[None]))[0].numpy())
    return np.mean(out, axis=0)
data = D[48]; n_models = sum(len(v[1]) for v in MODELS.values()); sc_all = json.load(open(dirs[0] + "/names.json"))["scalars"]
for k, (_, r) in enumerate(pick.iterrows()):
    i = int(data.meta.index[data.meta.case == r.case][0]); raw = data.raw(i); sp = data.sp_names; y, cand = raw[2], raw[3]
    m = cand > 0; idx = np.flatnonzero(m.ravel()); both = rankdata(-score_of(24, i).ravel()[idx]) + rankdata(-score_of(48, i).ravel()[idx])      # mean of the two ranks (1 = most likely)
    rank = np.empty(len(idx)); rank[np.argsort(both, kind="stable")] = np.arange(len(idx)) / len(idx)
    rank_map = np.ones(m.shape).ravel(); rank_map[idx] = rank; rank_map = rank_map.reshape(m.shape)
    g = grids[k]; ev = f"replay-{r.case.replace('_', '-')}"; seed = raw[0][sp.index("seed")] > 0
    full = dict(zip(json.load(open(dirs[0] + "/names.json"))["spatial"], data.X[int(data.meta.part.iloc[i])][int(data.meta.row.iloc[i])].astype(np.float32)))   # every layer, by name
    band, parts, files = O.fire_files(ev, run, "replay", rank_map, full, g, seed, PL[k], RD[k], float(r.lat), float(r.lon), NAMED)
    burned = O.polys_to_geojson(y > 0, g, {"band": 0, "burned": True, "event": ev, "horizon_h": H}); files[f"{ev}_burned_{H}h.geojson"] = O.fc([burned] if burned else [])
    for f in files[f"{ev}_pixels.geojson"]["features"]: f["properties"]["detections"] = int(r.n_start)
    for name, body in files.items(): json.dump(body, open(out / name, "w"))
    frp = float(np.expm1(float(data.S[int(data.meta.part.iloc[i])][int(data.meta.row.iloc[i])][sc_all.index("frp_sum_log")])))
    fires[ev] = {"place": parts["place"], "event": ev, "case": r.case, "state": r.state, "lat": float(r.lat), "lon": float(r.lon), "n_detections": int(r.n_start), "first_detection": str(r.t), "last_detection": str(r.t), "frp_sum": round(frp, 1), "overlay_file": f"{ev}_overlay.json",
                 "horizons": {str(H): {"file": f"{ev}_{H}h.geojson", "burned_file": f"{ev}_burned_{H}h.geojson", "places_file": f"{ev}_places_{H}h.geojson", "roads_file": f"{ev}_roads_{H}h.geojson", "cells_scored": int(m.sum()), "weather_source": str(r.weather_source),
                                       "bands": parts["bands"], "summary": parts["summary"], "affected": {**parts["affected"], "models": n_models}}}}
    print(ev, n_models, "models", flush=True)
CHK_FILE = ROOT / "data/65_outlook_check.csv"; CHK = pd.read_csv(CHK_FILE) if CHK_FILE.exists() else None
if CHK is not None:
    for ev, f in fires.items():
        r = CHK[CHK.case == f["case"]]
        if len(r):
            r = r.iloc[0]; km2 = (r.res_m / 1000) ** 2
            f["check"] = {"burned_km2": round(float(r.burned_cells * km2), 1), "top_band_km2": round(float(r.model_b1_cells * km2), 1), "top_band_capture": round(float(r.model_b1_capture), 2), "top_band_precision": round(float(r.model_b1_precision), 2),
                          "nearest_capture": round(float(r.nearest_b1_capture), 2), "three_bands_km2": round(float(r.model_b3_cells * km2), 1), "three_bands_capture": round(float(r.model_b3_capture), 2)}
json.dump({"run": run, "mode": "replay", "at": str(at), "model_tag": f"gated-unet-{n_models}models", "outlook": "next 1 to 2 days", "issued": dt.datetime.now(dt.timezone.utc).isoformat(), "fires": list(fires.values()),
           "note": "A ranking of the cells within 8 km of the fire for the next one to two days, not a probability and not a timing. Wind is not used. Archived fires from 2025, scored as they would have been at the time. Places and roads from OpenStreetMap (fetched when the run was made; the January 2021 extract where the service was busy); population from WorldPop 2019-2020."}, open(out / "events.json", "w"), indent=1)
json.dump({**O.SKILL,
           **({"check": {"fires": int(len(CHK)), "burned_km2_median": round(float((CHK.burned_cells * (CHK.res_m / 1000) ** 2).median()), 1), "top_band_km2_median": round(float((CHK.model_b1_cells * (CHK.res_m / 1000) ** 2).median()), 1),
                         "top_band_capture_median": round(float(CHK.model_b1_capture.median()), 2), "nearest_capture_median": round(float(CHK.nearest_b1_capture.median()), 2), "share_capture_80": round(float((CHK.model_b1_capture >= 0.8).mean()), 2),
                         "share_capture_under_30": round(float((CHK.model_b1_capture < 0.3).mean()), 2), "share_better_than_nearest": round(float((CHK.model_b1_capture > CHK.nearest_b1_capture).mean()), 2),
                         "three_bands_km2_median": round(float((CHK.model_b3_cells * (CHK.res_m / 1000) ** 2).median()), 1), "three_bands_capture_median": round(float(CHK.model_b3_capture.median()), 2)}} if CHK is not None else {})}, open(out / "skill.json", "w"), indent=1)
print(run, len(fires), "fires")
