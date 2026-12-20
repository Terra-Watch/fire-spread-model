"""The live outlook job: which fires are burning in Karnataka and Tamil Nadu, one outlook run for them, and the post to the dashboard.
Detections: the dashboard's scored detection store (detections.parquet of its forecast-state release, every detection since 2019) plus the newest FIRMS near-real-time rows,
which are not scored yet and so count as passing, as unscored detections did in training (scripts/55)."""
import datetime as dt
import json
import signal
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from . import affected as AF, ancillary, config, events, grid as G, outlook as O, weather
from .forest import ForestMask

STATES = ("Karnataka", "Tamil Nadu")
BBOX = (74.0, 8.0, 80.5, 18.6)          # west, south, east, north around the two states, for the FIRMS request
RECENT_H, MIN_DET, MAX_FLAGGED = 36.0, 3, 0.30     # admitted like a training case: at least 3 passing detections, at most 30 % flagged
NOTE = ("A ranking of the cells within 8 km of the fire for the next one to two days, not a probability and not a timing. Wind is not used. "
        "The satellite burned-area map is about two and a half months behind, so recently burned ground may not be known. For a person to check before acting.")

plain = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def merge_detections(store: pd.DataFrame, nrt: pd.DataFrame, hide: float, now: pd.Timestamp) -> pd.DataFrame:
    """The year before `now` as forest detections (latitude, longitude, t, frp, clean, event). A detection in both keeps the store's row, which is scored."""
    hhmm = store.acq_time.fillna(800).astype(int)          # a few older rows carry no time: taken as the midday pass (08:00 UTC)
    a = pd.DataFrame({"latitude": store.latitude, "longitude": store.longitude, "frp": store.frp, "forest": store.bnd333 >= config.MIN_FOREST_SHARE, "p": store.p_scar,
                      "t": pd.to_datetime(store.date).dt.tz_localize("UTC") + pd.to_timedelta(hhmm // 100, unit="h") + pd.to_timedelta(hhmm % 100, unit="m")})
    b = nrt[["latitude", "longitude", "t", "frp"]].assign(p=np.nan)
    b["forest"] = ForestMask().share(b.latitude.values, b.longitude.values) >= config.MIN_FOREST_SHARE if len(b) else False
    d = pd.concat([a, b], ignore_index=True)
    d = d[(d.t > now - pd.Timedelta(days=366)) & (d.t <= now) & d.latitude.between(BBOX[1] - 0.5, BBOX[3] + 0.5) & d.longitude.between(BBOX[0] - 0.5, BBOX[2] + 0.5)]
    key = d.latitude.round(4).astype(str) + "_" + d.longitude.round(4).astype(str) + "_" + d.t.astype(str)
    d = d[~key.duplicated() & d.forest].reset_index(drop=True)
    d["clean"] = d.p.isna() | (d.p >= hide)
    d["event"] = events.link_events(d)
    # named after the fire's first detection, so the same fire keeps its name in the next run
    first = d.sort_values(["t", "latitude", "longitude"]).groupby("event").head(1)
    d["event"] = d.event.map({r.event: f"live-{r.t:%Y%m%dT%H%M}-{r.latitude * 1000:.0f}-{r.longitude * 1000:.0f}" for r in first.itertuples()})
    return d.drop(columns=["p", "forest"])


def state_of(adm1: Path):
    """A function (lat, lon) -> "Karnataka" | "Tamil Nadu" | None from the state boundaries."""
    from shapely.geometry import Point, shape
    from shapely.prepared import prep
    polys = [(name, prep(shape(f["geometry"]))) for f in json.load(open(adm1))["features"] if (name := plain(f["properties"]["shapeName"])) in STATES]
    return lambda lat, lon: next((n for n, p in polys if p.contains(Point(lon, lat))), None)


def pick_fires(det: pd.DataFrame, now: pd.Timestamp, where, max_fires: int) -> list[tuple[str, str, pd.DataFrame]]:
    """(event, state, detections) of the fires still active in the two states, biggest first."""
    out = []
    for ev, g in det.groupby("event"):
        if g.t.max() < now - pd.Timedelta(hours=RECENT_H) or g.clean.sum() < MIN_DET or (~g.clean).sum() > MAX_FLAGGED * len(g):
            continue
        state = where(float(g.latitude.mean()), float(g.longitude.mean()))
        if state:
            out.append((ev, state, g.reset_index(drop=True)))
    return sorted(out, key=lambda x: -len(x[2]))[:max_fires]     # max_fires None: all of them


class TooSlow(BaseException):
    """Not an Exception: the retry loops and fallbacks below must not swallow the time limit."""


def _alarm(*_):
    raise TooSlow("time limit for one fire")


def places_and_roads(grid, lat, lon, places_file: Path, roads_file: Path, cache: Path):
    box = G.make_grid(lat, lon).bounds_lonlat()
    try:
        return AF.fetch_overpass(box, cache)
    except Exception as e:
        print("Overpass failed, using the local extract:", repr(e)[:80], flush=True)
        return AF.read_places(places_file, [box])[0], AF.read_roads(roads_file, [box])[0]


def run(det: pd.DataFrame, now: pd.Timestamp, where, models: dict, out: Path, static: dict, max_fires: int = 20, fire_timeout: int = 600, weather_kind: str = "fcst") -> tuple[dict, dict]:
    """Write the run folder and return (events body, {event: {file name: content}}). `static` holds the paths "lines" (roads and rivers), "places", "named" (may be missing).
    One fire that fails is listed in `skipped`, the others go ahead."""
    from . import live_image as LI                     # needs torch, which the unit tests and CI do not
    rid = "live-outlook-" + now.strftime("%Y%m%dT%H%M"); d = out / rid; d.mkdir(parents=True, exist_ok=True)
    weather.CACHE = out / "weather_cache" / rid          # the cache has no freshness: a live run must not reuse an earlier run's forecast
    active = pick_fires(det, now, where, None); chosen = active[:max_fires]
    named = pd.read_parquet(static["named"]) if Path(static["named"]).exists() else None
    lines = ancillary.load_lines(static["lines"], set().union(*(ancillary.tiles_of(G.make_grid(g.latitude.mean(), g.longitude.mean())) for _, _, g in chosen))) if chosen else []
    fires, files, skipped = [], {}, []
    signal.signal(signal.SIGALRM, _alarm)
    for ev, state, g in chosen:
        try:
            signal.alarm(fire_timeout)
            t0, lat, lon = g.t.max(), float(g.latitude.mean()), float(g.longitude.mean())
            inp = LI.build(g[["latitude", "longitude", "t", "frp", "event"]], det[det.clean], t0, d / "work" / ev, lines, weather_kind=weather_kind)
            rank = LI.rank_map(inp, models)
            pl, rd = places_and_roads(inp["grid"], lat, lon, static["places"], static["lines"], out / "overpass_cache")
            _, parts, f = O.fire_files(ev, rid, "live", np.nan_to_num(rank, nan=1.0), inp["spatial"], inp["grid"], inp["spatial"]["seed"] > 0, pl, rd, lat, lon, named)
            for feat in f[f"{ev}_pixels.geojson"]["features"]:
                feat["properties"]["detections"] = len(g)
            files[ev] = f
            fires.append({"place": parts["place"], "event": ev, "state": state, "lat": lat, "lon": lon, "n_detections": int(len(g)), "first_detection": str(g.t.min()), "last_detection": str(t0),
                          "frp_sum": round(float(g.frp.sum()), 1), "overlay_file": f"{ev}_overlay.json", "degraded": inp["degraded"],
                          "horizons": {str(O.H): {"file": f"{ev}_{O.H}h.geojson", "places_file": f"{ev}_places_{O.H}h.geojson", "roads_file": f"{ev}_roads_{O.H}h.geojson", "cells_scored": int(inp["cand"].sum()),
                                                 "weather_source": inp["weather_source"], "bands": parts["bands"], "summary": parts["summary"], "affected": {**parts["affected"], "models": sum(map(len, models.values()))}}}})
            for name, body in f.items():
                json.dump(body, open(d / name, "w"))
            print(ev, state, len(g), "detections", flush=True)
        except (Exception, TooSlow) as e:
            print(ev, "SKIPPED", repr(e)[:200], flush=True); skipped.append({"event": ev, "reason": type(e).__name__})
        finally:
            signal.alarm(0)
    done = {f["event"] for f in fires}
    unranked = [{"lat": float(g.latitude.mean()), "lon": float(g.longitude.mean())} for ev, _, g in active if ev not in done]
    body = {"run": rid, "mode": "live", "at": str(now), "model_tag": f"gated-unet-{sum(map(len, models.values()))}models", "outlook": "next 1 to 2 days",
            "issued": dt.datetime.now(dt.timezone.utc).isoformat(), "fires": fires, "skipped": skipped, "not_ranked": len(unranked), "unranked": unranked, "note": NOTE, "skill": O.SKILL}
    json.dump(body, open(d / "events.json", "w"), indent=1)
    return body, files


def post(body: dict, files: dict, url: str, token: str, client) -> None:
    """Each fire's files first, the run's events last: the dashboard serves a run only once its events are there.
    A fire whose files cannot be posted is left out and counted as not ranked; the others still go."""
    head = {"X-Ingest-Token": token}
    lost = set()
    for ev, f in files.items():
        try:
            client.post(f"{url}/{body['run']}/files", json=f, headers=head).raise_for_status()
        except Exception as e:
            print(ev, "NOT POSTED", repr(e)[:200], flush=True); lost.add(ev)
    if files and len(lost) == len(files):
        raise RuntimeError("no fire could be posted: the run is not sent, so the page does not read as 'no active fire'")
    unranked = body.get("unranked", []) + [{"lat": f["lat"], "lon": f["lon"]} for f in body["fires"] if f["event"] in lost]
    body = {**body, "fires": [f for f in body["fires"] if f["event"] not in lost], "unranked": unranked, "not_ranked": len(unranked),
            "skipped": body.get("skipped", []) + [{"event": ev, "reason": "upload"} for ev in sorted(lost)]}
    client.post(url, json=body, headers=head).raise_for_status()
