"""The files of one fire in an outlook run folder, shared by the archived writer (scripts/62) and the live job (scripts/68). Layers are passed by name (not by position
in a model's input array). Keys and file names are read by the dashboard's routers/fire_spread.py (docs/architecture/INTEGRATION_MAP.md I8)."""
import base64
import io

import numpy as np
from PIL import Image
from pyproj import Transformer
from rasterio.features import shapes
from scipy.ndimage import gaussian_filter
from shapely.geometry import mapping, shape
from shapely.ops import transform, unary_union

from . import affected as AF

PREVALENCE = {24: 0.0218, 48: 0.0293}      # share of the cells asked about that burned, mean over the data set (docs/dataset.md): the top band holds about as many cells as usually burn at that horizon
BANDS = {h: (p, 3 * p, 7 * p) for h, p in PREVALENCE.items()}      # cumulative shares: top band = 1x, next = up to 3x, last = up to 7x the usual burned share
H = 48                                     # the one outlook is stored under the 48 h key (truth = burned within 48 h)
SKILL = {"source": "gated U-Net, the 24 h and 48 h models averaged (three seeds each), 250 test fires (2025), cells within 8 km of the fire, scored against what burned within 48 h; reference: ranking cells by distance to the fire",
         "horizons": {"48": {"model_iou": 0.248, "baseline_iou": 0.123, "model_direction_auc": 0.812, "baseline_direction_auc": 0.599, "cases": 250}}}


def fc(feats):
    return {"type": "FeatureCollection", "features": feats}


def polys_to_geojson(mask, g, props):
    if not mask.any(): return None
    to_ll = Transformer.from_crs(g.epsg, 4326, always_xy=True).transform
    ps = [shape(s) for s, v in shapes(mask.astype(np.uint8), mask=mask, transform=g.transform) if v == 1]
    return {"type": "Feature", "geometry": mapping(transform(to_ll, unary_union(ps).simplify(60.0))), "properties": props}
fc = lambda feats: {"type": "FeatureCollection", "features": feats}
H = 48                                        # the one outlook is stored under the 48 h key (truth = burned within 48 h)
FIRE = np.array([[255, 242, 58], [255, 184, 28], [255, 122, 18], [224, 54, 15], [179, 18, 28]], float)      # most likely (bright) to possible (deep red); the dashboard's --tw-wi-fire-1..5 tokens
TINT = {"tree": (47, 125, 67, 0.22), "crop": (201, 154, 58, 0.16), "built": (184, 184, 200, 0.20), "water": (58, 134, 200, 0.30)}      # --tw-wi-tint-*: land cover under the shading
def picture_url(rgba, scale=4, quality=82):
    """A small WebP data URL (the dashboard draws it as a map image; the JSON API carries it, so no separate image route or token is needed)."""
    im = Image.fromarray(rgba, "RGBA").resize((rgba.shape[1] * scale, rgba.shape[0] * scale), Image.BILINEAR); b = io.BytesIO(); im.save(b, "WEBP", quality=quality, method=6)
    return "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode()
def heat_picture(rank, shown):
    """The ranking as a picture: the top cells bright yellow, falling through orange to deep red at the edge of what is shown, then nothing. A rank, not a probability."""
    t = np.clip(rank / shown, 0, 1); x = t * (len(FIRE) - 1); i = np.minimum(x.astype(int), len(FIRE) - 2); f = (x - i)[..., None]
    rgb = FIRE[i] * (1 - f) + FIRE[i + 1] * f; a = np.where(rank < shown, 0.95 - 0.55 * t, 0.0)
    a = gaussian_filter(a, 0.7); out = np.zeros(rank.shape + (4,), np.uint8); out[..., :3] = rgb.astype(np.uint8); out[..., 3] = (np.clip(a, 0, 1) * 255).astype(np.uint8); return out
def terrain_picture(elev, cover, res, az=315.0, alt=45.0, z=3.0):
    """Hillshade (Horn, light from the north-west) over a faint land-cover tint, as in the earlier dark terrain view. Transparent where the ground is flat and untinted."""
    e = np.where(np.isfinite(elev), elev, np.nanmean(elev) if np.isfinite(elev).any() else 0.0); gy, gx = np.gradient(e, res)      # gy: southward (rows grow south)
    nx, ny = -gx * z, gy * z; inv = 1 / np.sqrt(nx * nx + ny * ny + 1); a_, h_ = np.radians(az), np.radians(alt)
    shade = np.clip((nx * np.sin(a_) * np.cos(h_) + ny * np.cos(a_) * np.cos(h_) + np.sin(h_)) * inv, 0, 1); d = (shade - np.sin(h_)) * 2.2
    sa = np.minimum(0.85, np.abs(d)); sc = np.where(d[..., None] >= 0, 255.0, 0.0) * np.ones(3)
    tint = np.zeros(e.shape + (3,)); ta = np.zeros(e.shape)
    for k_, (r_, g_, b_, al) in TINT.items():
        m_ = (cover[k_] > 0.5) & (ta == 0); tint[m_] = (r_, g_, b_); ta[m_] = al
    a = sa + ta * (1 - sa); rgb = (sc * sa[..., None] + tint * (ta * (1 - sa))[..., None]) / np.maximum(a, 1e-6)[..., None]
    h_, w_ = e.shape; yy, xx = np.mgrid[0:h_, 0:w_]; edge = np.minimum.reduce([yy, xx, h_ - 1 - yy, w_ - 1 - xx]) / (0.12 * min(h_, w_)); edge = np.clip(edge, 0, 1); edge = edge * edge * (3 - 2 * edge)      # fade to nothing at the border, so the picture has no hard square edge on the map
    a = a * edge
    out = np.zeros(e.shape + (4,), np.uint8); out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8); out[..., 3] = (a * 255).astype(np.uint8); return out
def quad_of(g):
    ll = Transformer.from_crs(g.epsg, 4326, always_xy=True).transform; x1, y1 = g.x0 + 192 * g.res, g.y0 - 192 * g.res
    return [list(map(float, ll(x, y))) for x, y in ((g.x0, g.y0), (x1, g.y0), (x1, y1), (g.x0, y1))]      # top-left, top-right, bottom-right, bottom-left


def fire_files(ev: str, run: str, mode: str, rank: np.ndarray, layers: dict, grid, seed: np.ndarray, places: list, roads: list, lat: float, lon: float, named=None):
    """(bands, record parts, {file name: GeoJSON or JSON}) for one fire. `rank` is each asked cell's rank share (0 = most likely), 1 elsewhere; `layers` maps layer name to a 2D array;
    `named` is the forecast work's named-places table (optional)."""
    band = np.select([rank < BANDS[H][0], rank < BANDS[H][1], rank < BANDS[H][2]], [3, 2, 1], 0).astype(np.int8)
    files = {}
    feats = [f for b in (1, 2, 3) if (f := polys_to_geojson(band == b, grid, {"band": b, "event": ev, "horizon_h": H, "run": run, "mode": mode}))]
    files[f"{ev}_{H}h.geojson"] = fc(feats)
    cover_layers = {k: layers[k] for k in ("tree", "crop", "built", "water")}
    files[f"{ev}_overlay.json"] = {"coordinates": quad_of(grid), "heat": picture_url(heat_picture(rank, BANDS[H][2])), "terrain": picture_url(terrain_picture(layers["elev"], cover_layers, float(grid.res)), scale=2),
                                   "note": "heat: rank of the cells asked about, brightest = most likely, shown down to the edge of the lowest band; not a probability"}
    tr_, tc_ = np.nonzero(band == 3); rr, cc = np.nonzero(seed); top = band == 3
    dy, dx = -(tr_.mean() - rr.mean()), tc_.mean() - cc.mean(); deg = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    cover = {k: float(layers[k][top | (band == 2)].mean()) for k in ("tree", "shrub", "grass", "crop")}
    up = float((layers["slope_along"][top] > 0).mean())
    summ = {"bearing_deg": round(float(deg)), "bearing": AF.COMPASS[int(((deg + 22.5) % 360) // 45)], "cover": max(cover, key=cover.get), "cover_share": round(max(cover.values()), 2), "uphill_share": round(up, 2), "slope_deg": round(float(layers["slope"][top].mean()), 1)}
    af = AF.affected(band, {k: layers[k] for k in ("pop", "tree", "shrub", "grass", "crop", "built", "water")}, grid, places, roads, seed)
    near = [p for p in af["places"] if p["kind"] in ("village", "town")]
    pl = [p for p in af["places"] if p["band"] > 0 or p["distance_km"] <= 3][:60]
    if named is not None:      # the named-places table of the forecast work adds villages the OpenStreetMap extract of the run lacks (distance and direction from the fire's start, not in a band)
        have = {p["name"] for p in pl}; kx = np.cos(np.radians(lat)); near_ = named[(abs(named.lat - lat) < 0.06) & (abs(named.lon - lon) < 0.06 / kx)]
        for q in near_.itertuples():
            d = float(np.hypot((q.lat - lat) * 111.32, (q.lon - lon) * 111.32 * kx))
            if d <= 6 and q.name not in have and q.kind in ("village", "town", "hamlet"):
                b = (np.degrees(np.arctan2((q.lon - lon) * kx, q.lat - lat)) + 360) % 360; pl.append({"name": q.name, "kind": q.kind, "lat": float(q.lat), "lon": float(q.lon), "band": 0, "distance_km": round(d, 1), "bearing": AF.COMPASS[int(((b + 22.5) % 360) // 45)]}); have.add(q.name)
        pl.sort(key=lambda p: (p["band"] == 0, p["distance_km"])); pl = pl[:60]
    files[f"{ev}_places_{H}h.geojson"] = fc([{"type": "Feature", "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]}, "properties": {k: p[k] for k in ("name", "kind", "band", "distance_km", "bearing")}} for p in pl])
    rd = [d for d in af["roads"] if d["band"] > 0]
    files[f"{ev}_roads_{H}h.geojson"] = fc([{"type": "Feature", "geometry": {"type": "LineString", "coordinates": d["coords"]}, "properties": {"name": d["name"], "highway": d["highway"], "band": d["band"]}} for d in rd])
    foot = polys_to_geojson(seed, grid, {"footprint": True, "event": ev, "detections": None})
    files[f"{ev}_pixels.geojson"] = fc([foot] if foot else [])
    nearest = min(pl, key=lambda q: q["distance_km"]) if pl else None
    parts = {"place": ({k: nearest[k] for k in ("name", "kind", "distance_km", "bearing")} if nearest else None), "summary": summ,
             "affected": {**af["summary"], "nearest_settlement": near[0] if near else None, "roads_in_bands": len(rd), "road_names": sorted({d["name"] for d in rd if d["name"]})[:8]},
             "bands": {str(b): int((band == b).sum()) for b in (3, 2, 1)}}
    return band, parts, files
