"""Does the live path give the model what the data set gave it? Rebuilds released Karnataka and Tamil Nadu test fires with firespread.live_image and compares
inputs, cell ranking and top band with the stored arrays. A check of the plumbing on test fires, not an evaluation: nothing is tuned on it and no result file is replaced.
Run: .venv/bin/python scripts/66_live_parity.py --out WORK_DIR [--n 20] [--burn-lag 0] [--models DIR]      (network: Open-Meteo, Planetary Computer)"""
import argparse
import importlib.util
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from firespread import ancillary, config, grid as G, live_image as LI  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=20); ap.add_argument("--burn-lag", type=int, default=0)
ap.add_argument("--models", default=str(ROOT.parent / "paper_fire_spread/results/models")); ap.add_argument("--release", default=str(ROOT / "release/fire_spread_dataset")); a = ap.parse_args()
spec = importlib.util.spec_from_file_location("v2", ROOT / "scripts" / "55_reexport_detection_layers.py"); v2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v2)
rel = Path(a.release); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
plain = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
cs = pd.read_csv(rel / "cases.csv")
cs = cs[cs.state.map(plain).isin(["Karnataka", "Tamil Nadu"]) & (cs.study_split == "test")].sort_values("case")
cs = cs.iloc[:: max(1, len(cs) // a.n)].head(a.n)                  # spread over the season, fixed by the case ids
hide = json.load(open(v2.V4 / "audit/false_detections/classifier_report_v2.json"))["thresholds_from_2019_2023"]["hide_keeps_98pct_of_confirmed"]
look = pd.read_parquet(v2.LOOKUP).set_index("k").p
models = LI.load_models(a.models)
osm = ROOT / "data/osm_lines.geojsonseq"
grids = [G.make_grid(r.lat, r.lon) for r in cs.itertuples()]
print("reading roads and rivers ...", flush=True)
lines = ancillary.load_lines(osm, set().union(*map(ancillary.tiles_of, grids)))
dets, rows = {}, []
for r in cs.itertuples():
    t0 = pd.Timestamp(r.t0)
    if t0.year not in dets:
        dets[t0.year] = v2.year_dets(t0.year, look, hide)
    det = dets[t0.year]
    fire = det[(det.event == r.event) & (det.epoch <= int(r.case.rsplit("_", 1)[1]))].reset_index(drop=True)
    part = rel / str(r.part)
    names = json.load(open(part / "names.json")); i = int(r.index_in_part)
    X = np.load(part / "spatial.npy", mmap_mode="r")[i].astype(np.float32)
    ref = {"spatial": dict(zip(names["spatial"], X)), "scalars": {h: dict(zip(names["scalars"], np.load(part / f"scalars_{h}.npy")[i])) for h in (24, 48)},
           "cand": np.load(part / "shared.npz")["cand"][i] > 0}
    try:
        new = LI.build(fire, det[det.clean], t0, out / r.case, lines, weather_kind="hist", burn_lag_days=a.burn_lag)
    except Exception as e:
        print(r.case, "FAILED", repr(e)[:200], flush=True); rows.append({"case": r.case, "error": repr(e)[:200]}); continue
    row = {"case": r.case, "degraded": ",".join(new["degraded"])}
    for k, v in ref["spatial"].items():
        u, w = new["spatial"][k].astype(np.float16).astype(np.float32), v
        both = np.isfinite(u) & np.isfinite(w)
        scale = float(np.nanstd(w)) if np.isfinite(w).any() else 0.0
        diff = float(np.abs(u - w)[both].mean() / max(scale, 1e-3)) if both.any() else 0.0
        row["layer_" + k] = round(diff + float((np.isfinite(u) != np.isfinite(w)).mean()), 4)      # mean absolute difference in units of the layer's spread, plus the share where only one side has a value
    for h in (24, 48):
        for k, v in ref["scalars"][h].items():
            row[f"scalar{h}_{k}"] = round(float(abs(new["scalars"][h][k] - v)), 4)
    same_cells = ref["cand"]
    a_, b_ = LI.rank_map(ref, models), LI.rank_map({**new, "cand": same_cells}, models)           # same asked cells, so only the inputs differ
    row["rank_corr"] = float(np.corrcoef(a_[same_cells], b_[same_cells])[0, 1])
    top_a, top_b = a_ < LI.BANDS[0], b_ < LI.BANDS[0]
    row["top_band_overlap"] = float((top_a & top_b).sum() / max((top_a | top_b).sum(), 1))
    row["cand_overlap"] = float((new["cand"] & same_cells).sum() / max((new["cand"] | same_cells).sum(), 1))
    rows.append(row)
    print(r.case, {k: round(row[k], 3) for k in ("rank_corr", "top_band_overlap", "cand_overlap")}, row["degraded"], flush=True)
    pd.DataFrame(rows).to_csv(out / "parity.csv", index=False)
df = pd.DataFrame(rows)
df.to_csv(out / "parity.csv", index=False)
ok = df.dropna(subset=["rank_corr"])
print("\ncases", len(ok), "of", len(df), "| burn lag days", a.burn_lag)
for k in ("rank_corr", "top_band_overlap", "cand_overlap"):
    print(f"{k}: median {ok[k].median():.3f}  min {ok[k].min():.3f}")
worst = ok.filter(like="layer_").median().sort_values(ascending=False)
print("layers that differ most (median):", worst[worst > 0.02].round(3).to_dict())
