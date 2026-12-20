"""The gated U-Net on a fire that is burning now: the same case directory and the same feature code as the data set, then the six checkpoints.
`fire` is the fire's own detections (latitude, longitude, t, frp, event), unfiltered as in training; `history` is the quality-passing forest detections of the year before t0
(same columns, this fire's event label included), which training used for the fire-history layers and the activity counts (scripts/55)."""
import glob
import importlib.util
import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import cases, config, dataset, grid as G, imgmodels, live, outlook

BANDS = outlook.BANDS[outlook.H]
CROP = dataset.CROP


def _script(name):
    spec = importlib.util.spec_from_file_location(name, config.ROOT / "scripts" / f"{name}.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def window(seed_mask):
    """Top-left of the 192 x 192 crop around the start footprint, as scripts/54 cuts it."""
    r, c = np.argwhere(seed_mask).mean(axis=0)
    return tuple(int(np.clip(round(x) - CROP // 2, 0, n - CROP)) for x, n in ((r, seed_mask.shape[0]), (c, seed_mask.shape[1])))


def build(fire: pd.DataFrame, history: pd.DataFrame, t0: pd.Timestamp, out: Path, lines: list, weather_kind: str = "fcst", burn_lag_days: int = 0) -> dict:
    """Write the case directory in `out` and return the model inputs, cropped: {"spatial": {name: array}, "scalars": {24: {name: value}, 48: ...}, "cand", "grid", "weather_source", "degraded"}.
    `burn_lag_days` hides the newest burned-area months, to measure what the product's publication delay costs (0 = whatever is published)."""
    live.make_bundle(fire, t0, 48, out, lines, weather_kind=weather_kind)
    meta, env = json.load(open(out / "meta.json")), np.load(out / "env.npz")
    g = dataset.c_grid(env)
    degraded = []
    s2m, gap, bh = _script("57_fill_gaps"), None, _script("53_burn_history")
    with httpx.Client(timeout=90) as client:
        try:                                                 # no clear scene (monsoon) or a failed read: the model gets s2_valid = 0, as in the training cases without a scene
            r = s2m.retry(lambda: s2m.s2_fetch(client, g, t0.tz_localize(None)))
            if np.isfinite(r["nir"]).any():
                np.savez_compressed(out / "s2.npz", **r)
            else:
                degraded.append("sentinel2")
        except Exception as e:
            print("sentinel2", e, flush=True); degraded.append("sentinel2")
        gap = pd.Timedelta(days=burn_lag_days)
        h = s2m.retry(lambda: bh.history(g, t0 - gap, client))  # burn history is the most important input group: a failure here stops the fire, it is not scored without it
        h["days_since"] = np.where(h["days_since"] + burn_lag_days <= 365, h["days_since"] + burn_lag_days, np.nan).astype(np.float32)
        np.savez_compressed(out / "burnhist.npz", **h)
    ant = pd.Series(json.load(open(out / "ant.json")))
    wx = pd.read_csv(out / "weather.csv")
    recent = history[(history.t >= t0 - pd.Timedelta(hours=72)) & (history.t < t0)][["latitude", "longitude", "t", "event"]]
    scalars, case = {}, None
    for H in (24, 48):
        case = cases.load_case(out, source=weather_kind, gap_override=H); case.extra["recent"] = recent
        gust = float(wx[(wx.source == case.weather_source) & wx.hours_from_t0.between(0, H)].wind_gusts_10m.max())
        scalars[H] = dict(zip(dataset.SCALARS, dataset.scalar_row(case, ant, fire, meta, H, gust)))
    layers = dataset.spatial_layers(case, out, ant, history, meta, fire)
    r0, c0 = window(case.seed_mask); sl = (slice(r0, r0 + CROP), slice(c0, c0 + CROP))
    spatial = {k: v[sl] for k, v in layers.items()}
    # training asked about cells MODIS maps (land), 0.5 to 8 km from the start, not burned earlier this calendar year
    burned_this_year = spatial["burn_days_since"] < t0.dayofyear
    cand = (case.dist_cells[sl] >= live.START_ZONE_CELLS) & (case.dist_cells[sl] <= cases.CANDIDATE_CELLS) & (spatial["water"] <= 0.5) & ~burned_this_year
    return {"spatial": spatial, "scalars": scalars, "cand": cand, "weather_source": case.weather_source, "degraded": degraded,
            "grid": G.Grid(g.epsg, g.x0 + c0 * g.res, g.y0 - r0 * g.res, g.res, CROP, CROP)}


def load_models(model_dir) -> dict:
    """{horizon: [(checkpoint, network)]} for the fsn_<h>_s*.pt files in `model_dir`."""
    import torch
    out = {}
    for h in (24, 48):
        ms = []
        for p in sorted(glob.glob(f"{model_dir}/fsn_{h}_s*.pt")):
            ck = torch.load(p, weights_only=False, map_location="cpu")
            net = imgmodels.make("firesensenet", len(ck["sp_names"]), len(ck["sc_names"]), pretrained=False); net.load_state_dict(ck["model"]); net.eval()
            ms.append((ck, net))
        if not ms:
            raise FileNotFoundError(f"no {h} h checkpoint in {model_dir}")
        out[h] = ms
    return out


def rank_map(inputs: dict, models: dict) -> np.ndarray:
    """Rank of every asked cell as a share (0 = most likely), NaN elsewhere: the mean over seeds per horizon, then the mean of the two horizons' ranks (scripts/62)."""
    import torch
    cand = inputs["cand"]
    idx = np.flatnonzero(cand.ravel())
    total = np.zeros(len(idx))
    for h, ms in models.items():
        probs = []
        for ck, net in ms:                                   # normalised as scripts/61_train.Data.get does it
            x = np.stack([inputs["spatial"][k] for k in ck["sp_names"]]).astype(np.float16).astype(np.float32)   # float16: the data set's storage
            x = np.nan_to_num((x - ck["mu"][:, None, None]) / ck["sd"][:, None, None], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            s = ((np.array([inputs["scalars"][h][k] for k in ck["sc_names"]], np.float32) - ck["smu"]) / ck["ssd"]).astype(np.float32)
            with torch.no_grad():
                probs.append(torch.sigmoid(net(torch.from_numpy(x)[None], torch.from_numpy(s)[None]))[0].numpy())
        total += rankdata(-np.mean(probs, axis=0).ravel()[idx])
    rank = np.full(cand.size, np.nan)
    rank[idx[np.argsort(total, kind="stable")]] = np.arange(len(idx)) / len(idx)
    return rank.reshape(cand.shape)

