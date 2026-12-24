"""Figures of the README, drawn from result files; no model is run.
Reads data/65_outlook_check.csv here and, from the TerraWatch workspace, the four archived fires of the dashboard (../website), the result tables (../paper_fire_spread/results) and the released fires (../release).
Run: python3 docs/readme/make_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; WS = REPO.parent; RES = WS / "paper_fire_spread/results"
RUN = WS / "website/backend/app/fire_spread_data/replay-outlook-20250304T1941"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": .5})
BAND = {1: "#F6E3A1", 2: "#EFA04B", 3: "#B3282D"}; RED, GREY, BLUE = "#A61C28", "#7C8790", "#2E6FB7"


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.08, facecolor="white"); plt.close(fig)


def shape(geometry, lat0, lon0, **kw):
    """A GeoJSON shape in kilometres east and north of the fire."""
    polys = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]; v, c = [], []
    for ring in (r for p in polys for r in p):
        a = np.array(ring, float)[:, :2]; v.append((a - [lon0, lat0]) * [111.32 * np.cos(np.radians(lat0)), 110.57]); c += [MPath.MOVETO] + [MPath.LINETO] * (len(a) - 2) + [MPath.CLOSEPOLY]
    return PathPatch(MPath(np.concatenate(v), c), **kw)


def fires():
    """The four archived fires of the dashboard: the ranking made at detection, and what burned within 48 hours."""
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.7)); fig.subplots_adjust(wspace=.05); check = pd.read_csv(REPO / "data/65_outlook_check.csv").set_index("case")
    for ax, f in zip(axs, json.loads((RUN / "events.json").read_text())["fires"]):
        at = (f["lat"], f["lon"]); load = lambda s: json.loads((RUN / f"{f['event']}_{s}.geojson").read_text())["features"]
        for g in sorted(load("48h"), key=lambda g: g["properties"]["band"]): ax.add_patch(shape(g["geometry"], *at, fc=BAND[g["properties"]["band"]], ec="none"))
        for g in load("burned_48h"): ax.add_patch(shape(g["geometry"], *at, fc="none", ec="black", lw=.9, hatch="////"))
        for g in load("pixels"): ax.add_patch(shape(g["geometry"], *at, fc="black", ec="none"))
        r = check.loc[f["case"]]; km2 = r.burned_cells * (r.res_m / 1000) ** 2
        ax.set_title(f"{f['state'].replace('ā', 'a')}, {(pd.Timestamp(f['first_detection']) + pd.Timedelta('5h30min')).strftime('%-d %B %Y')}", fontsize=10); ax.set_xlim(-5, 5); ax.set_ylim(-5, 5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set(visible=True, color="#C9CED2")
        ax.text(.5, -.03, f"the red band held {100 * r.model_b1_capture:.0f}% of\nthe {km2:.1f} km² that burned", transform=ax.transAxes, ha="center", va="top", fontsize=8.5)
    axs[0].plot([-4.6, -2.6], [-4.55] * 2, c="black", lw=2); axs[0].text(-3.6, -4.35, "2 km", ha="center", fontsize=8)
    fig.legend(handles=[Patch(fc=BAND[3], label="most likely"), Patch(fc=BAND[2], label="likely"), Patch(fc=BAND[1], label="possible"), Patch(fc="black", label="detected by VIIRS"), Patch(fc="white", ec="black", hatch="////", label="burned within 48 h")], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, -.11))
    save(fig, "four_fires")


def every_fire():
    """One dot per 2025 test fire: burned area inside the top band, for the model and for a ring of the same size round the fire."""
    d = pd.read_csv(REPO / "data/65_outlook_check.csv"); m, n = 100 * d.model_b1_capture, 100 * d.nearest_b1_capture; assert len(d) == 244
    fig, ax = plt.subplots(figsize=(4.6, 4.4)); size = 8 + 9 * np.sqrt(d.burned_cells * (d.res_m / 1000) ** 2)
    ax.scatter(n, m, s=size, c=np.where(m > n, RED, np.where(m < n, BLUE, GREY)), alpha=.55, lw=.3, ec="white", clip_on=False, zorder=3); ax.plot([0, 100], [0, 100], c=GREY, lw=.8, ls="--")
    ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal", xlabel="Burned area caught by the nearest cells (%)", ylabel="Burned area caught by the model's top band (%)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", c=c, label=f"{t}: {k.sum()} fires") for c, t, k in ((RED, "model better", m > n), (BLUE, "nearest better", m < n), (GREY, "equal", m == n))], frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=1, fontsize=8.5)
    print("mean and median", m.mean(), m.median(), n.mean(), n.median(), "under 30%", (m < 30).mean()); save(fig, "every_fire")


def models():
    r = pd.read_csv(RES / "runs.csv"); t = pd.read_csv(RES / "boosted_trees/comparison.csv"); s = pd.read_csv(RES / "start_day/forest_first.csv")
    rows = []
    for label, stem in MODELS:
        g = r[r.run.str.fullmatch(stem + r"_s\d")]; assert len(g) == 3, (stem, len(g)); rows.append((label, g.test_dir_auc, g.blind_dir_auc))
    tree = lambda k: t[(t.inputs == "full") & (t.set == k) & (t.measure == "dir_auc")].iloc[0]; ff = lambda k: s[(s.set == k) & (s.measure == "dir_auc")].iloc[0]
    rows.append(("Boosted trees", [tree("test").trees], [tree("blind").trees])); rows.append(("Nearest forest first", [ff("test").forest_first], [ff("blind").forest_first])); rows.append(("Nearest cells first", [ff("test").nearest], [ff("blind").nearest]))
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for i, (label, a, b) in enumerate(rows):
        print(label, round(np.mean(a), 3), round(np.mean(b), 3))
        for v, off, c in ((a, -.15, RED), (b, .15, BLUE)):
            v = np.asarray(v); ax.plot(v.mean(), i + off, "o", c=c, ms=6.5)
            if len(v) > 1: ax.plot(v, [i + off] * len(v), "|", c=c, ms=7, alpha=.6)
    ax.set_yticks(range(len(rows)), [x[0] for x in rows]); ax.invert_yaxis(); ax.set_xlim(.5, .86); ax.tick_params(axis="y", length=0); ax.set_xlabel("Direction AUC (0.5 is guessing); thin marks are the three training runs")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", c=RED, label="2025 fires"), Line2D([], [], marker="o", ls="", c=BLUE, label="fires in three unseen states")], frameon=False, loc="lower right"); save(fig, "models")


def layers():
    """Eight of the 48 layers the released dataset holds for one fire."""
    case = json.loads((RUN / "events.json").read_text())["fires"][0]["case"]; D = WS / "release/forest_fire_spread_india/dataset"; c = pd.read_csv(D / "cases.csv", low_memory=False)
    row = c[c.case == case].iloc[0]; part, pos = row["part"], int(row["index_in_part"]); names = json.loads((D / str(part) / "names.json").read_text())["spatial"]; x = np.load(D / str(part) / "spatial.npy", mmap_mode="r")[pos]
    show = [("seed", "Detected fire", "Reds"), ("tree", "Tree cover", "Greens"), ("shrub", "Shrub", "YlGn"), ("elev", "Elevation", "copper"), ("slope", "Slope", "cividis"), ("s2_nbr", "Sentinel-2 burn ratio", "RdYlGn"), ("road_dist", "Distance to a road", "bone"), ("fire_hist_365", "Fires in the past year", "OrRd")]
    fig, axs = plt.subplots(2, 4, figsize=(10, 5.2)); fig.subplots_adjust(wspace=.04, hspace=.16)
    for ax, (k, t, cm) in zip(axs.flat, show): a = np.asarray(x[names.index(k)], float); ax.imshow(a, cmap=cm, vmin=np.nanpercentile(a, 1), vmax=max(np.nanpercentile(a, 99), np.nanpercentile(a, 1) + 1e-6)); ax.set_title(t, fontsize=9.5); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "layers")


MODELS = [("Gated U-Net (used)", "fsn_48"), ("U-Net, ResNet-50", "unet_48"), ("U-Net, ResNet-18", "b_unet18_48"), ("Convolutional autoencoder", "b_cnnae_48"), ("SegFormer", "b_segformer_48")]
if __name__ == "__main__":
    import sys
    for f in (fires, every_fire, models, layers) if len(sys.argv) < 2 else [globals()[a] for a in sys.argv[1:]]: f()
