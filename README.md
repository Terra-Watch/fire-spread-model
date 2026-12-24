![TerraWatch. A fire is burning. Where does it go next? The outlook for a fire near Bommaganahalli with the outline of what burned](docs/readme/banner.jpg)

**A satellite has just seen a fire. Which ground around it should a crew check first?** This repository ranks the cells within 8 km by how likely they are to burn in the next one to two days, and then checks the ranking against what burned in 244 real fires.

[Results](docs/results.md) · [Data card](docs/dataset.md) · [Zenodo record](https://doi.org/10.5281/zenodo.25594857) · [How the fires were chosen](docs/sampling-protocol.md) · [Notebooks](notebooks/) · [Run it](#run) · [See it in the app](https://terra-watch-tawny.vercel.app)

<table>
<tr>
<td width="25%" valign="top"><h3>66% vs 52%</h3>of the burn caught by the top band, against the same area of nearest ground</td>
<td width="25%" valign="top"><h3>171 of 244</h3>fires where the model beat nearest ground; it lost in 45 and tied in 28</td>
<td width="25%" valign="top"><h3>0.80</h3>direction AUC, both in 2025 and in three states it had never seen</td>
<td width="25%" valign="top"><h3>1 in 5</h3>fires where the top band held less than 30% of the burn</td>
</tr>
</table>

## Four fires, one of them a miss

![Four fires of 2025 with the three bands of the outlook and the area that burned](docs/readme/four_fires.png)

*Four fires of 2025, each 10 km across. Three were picked because the ranking matched well and one, in Odisha, because it did not. White ground near the start is left out of the ranking: it is within 0.5 km of the fire or had burned earlier in the year.*

## Every test fire, not just the good ones

<img src="docs/readme/every_fire.png" alt="Each 2025 test fire as a dot: burned area caught by the model's top band against the nearest cells" width="620">

*All 244 test fires of 2025 with at least ten burned cells. Larger dots are larger burns.*

The obvious rule is to check the nearest ground first. The top band covers about 6.8 km² and held on average 66% of what burned. The same area of nearest ground held 52%, and nearest forest first held 54%. Read the dots as well as the averages:

- In 171 fires the model caught more, in 45 the nearest ground did, and 28 were equal.
- In one fire out of five the band held less than 30% of the burn, often because the burn was larger than the band.
- Only about a fifth of the band burned (median 19%). It is a place to start looking.

### Is it only learning distance?

![Direction AUC of six models and two simple rules, on 2025 fires and in three unseen states](docs/readme/models.png)

Near cells burn more often, so a model could score well by learning distance alone. Direction AUC prevents that by comparing burned and unburned cells at the same distance from the fire.

| Burning within 48 hours | 2025 (250 fires) | Unseen states (205 fires) |
|---|---|---|
| Gated U-Net, used in the app | 0.799 | 0.796 |
| Gated U-Net without maps of earlier burns | 0.753 | 0.740 |
| Boosted trees | 0.710 | 0.714 |
| Nearest forest first | 0.641 | 0.638 |
| Nearest cells first | 0.599 | 0.589 |

The gated U-Net was chosen on the validation year. In the unseen states a larger U-Net did better, so the choice of network is not settled. The row without earlier burns matters most for daily use, because those maps arrive about two and a half months late.

## What the model sees

![Eight of the input layers for the Karnataka fire](docs/readme/layers.png)

*Eight of the layers for the Karnataka fire above, each 19.2 km across.*

A fire is a stack of 46 layers on a grid of 192 by 192 cells of 100 m, and 31 numbers for its size, the season and the weather. The released files hold two more layers and seven more numbers, which the models do not use.

| Group | Layers | Source |
|---|---|---|
| The fire | Footprint, strength, age of the detections, distance, other fires in 72 hours | VIIRS 375 m (NASA FIRMS) |
| Land | Tree, shrub, grass, crop, buildings, water and bare ground; forest share; distance to ground that cannot burn | ESA WorldCover, forest boundaries |
| Terrain | Height, slope, position on the slope | Copernicus DEM |
| Vegetation | Greenness and its change; Sentinel-2 infrared bands | MODIS, Sentinel-2 |
| People | Distance to roads and rivers, population | OpenStreetMap, WorldPop |
| History | Earlier burns, detections in the past 90 and 365 days | MODIS, VIIRS |

[Notebook 01](notebooks/01_raw_to_inputs.ipynb) builds these layers for one fire, and [notebook 02](notebooks/02_inputs_across_fires.ipynb) compares them across fires.

The network is a U-Net with four scales. A small side network turns the 31 numbers into signals that strengthen or weaken what the map layers say at each scale, separately for every position (`src/firespread/imgmodels.py`). In testing this gate brought no measurable gain over a plain U-Net of the same kind.

## The fires

The dataset has 2,930 cases from 2,499 fires in 25 states, January 2019 to April 2025. A case starts at one satellite look, and the truth is the MODIS map of burned area. Cases are split by squares of one degree, so neighbouring fires never fall on both sides: 1,900 for training (888 of them for the 48-hour models), 223 for validation, 250 for testing, 205 in three unseen states and 352 elsewhere.

These fires were chosen partly by what happened next: they grew by the next look and left a mapped burn. A crew cannot know that in advance, and nothing here says how the outlook does on fires that die out.

## Limits

- The outlook says where, never when, and it is a ranking without probabilities.
- The truth has pixels of 500 m and dates a burn only to the day. Skill in finer detail cannot be shown.
- Burns nearby that are not connected to the fire count as unburned.
- Wind is not used. The weather after the start came from archived forecasts; without it the score barely changes.
- The models need at least three detections and were tested only on fires that kept growing.

## Run

The scripts use their own environment in `.venv/` (numpy, pandas, scipy, rasterio, pyproj, shapely, numba, httpx, torch, pytest).

```bash
make check     # compile every file
make test      # unit tests
```

<details>
<summary>Order of work, from raw detections to cases</summary>

1. `02_events.py` builds fire events, observation epochs and forecast cases from the VIIRS files (about 7 minutes for 2019 to 2025).
2. `03_pilot.py` picks the pilot cases and freezes the dev/test split by 1 × 1 degree block.
3. `04_environment.py` writes one bundle per case: terrain, land cover, forest share, the start footprint, the truth in grid cells and hourly weather. Idempotent.
4. `05_qa.py` checks the bundles and writes `data/QA.md`.
5. `06_evaluate.py` runs the physical engine and the baselines and compares them. Dev cases may be used to tune; test cases only to report.
6. `54_export_dataset.py` to `60_boundary_audit.py` export and audit the released data set; `61_train.py` trains the image models.

Inputs are read in place from `terrawatch-datasets/` (FIRMS files, the forest mask, WorldCover tiles). The DEM is read per case from the public Copernicus bucket and weather from Open-Meteo.

</details>

<details>
<summary>Making the outlook the dashboard shows</summary>

The served outlook averages six gated U-Nets (three seeds on each of the two label horizons, which rank cells almost identically) into one ranking, cut into three bands within 8 km of the fire.

```bash
# every test fire against what burned -> data/65_outlook_check.csv
.venv/bin/python scripts/65_outlook_check.py --release release/fire_spread_dataset --models ../paper_fire_spread/results/models

# the chosen example fires -> a run folder for the dashboard
.venv/bin/python scripts/62_outlook_run.py --release release/fire_spread_dataset --models ../paper_fire_spread/results/models \
    --cases release/fire_spread_dataset/cases.csv --out ../website/backend/runtime_data/fire_spread --only CASE_ID,CASE_ID,...
```

`62` writes `events.json`, the bands, the burned area, places and roads, and `skill.json`. Copy the folder to `website/backend/app/fire_spread_data/` to ship it.

</details>

## Live outlook

`.github/workflows/live-outlook.yml` scores the active fires of Karnataka and Tamil Nadu twice a day and posts the result to the app. It is set for 10:30 and 22:30 UTC; GitHub usually starts it hours later. It runs `scripts/68_live_outlook.py` with inputs prepared by `67_live_static.py`; `66_live_parity.py` compares live inputs with the dataset. The job has run since 21 December 2026. No fire has qualified yet, so it has never scored a real one.

<details>
<summary><b>Layout of the repository</b></summary>

| Path | Content |
|---|---|
| `src/firespread/` | The library: config, viirs, forest, events, grid, rasters, weather, moisture, engine, cases, scoring, rank, imgmodels, live and more |
| `scripts/` | Numbered stages `02` to `68`, run in order: events, pilot, environment, evaluation, learned models, dataset export and audit, training, outlook, live job. `scripts/cloud/` holds the cloud jobs |
| `tests/` | Unit tests: events, grid, weather, scoring, engine, dataset, live |
| `notebooks/` | The two explanatory notebooks, executed |
| `docs/readme/` | The figures of this page and the script that draws them |
| `docs/` | `dataset.md`, `results.md`, `sampling-protocol.md`, `dashboard-plan.md`, `live-image-scoring-plan.md` and the other plans |
| `data/`, `release/` | Everything the scripts make (not tracked) |

</details>

## Cite

The data have their own record: *Spread of forest fires in India: 2,930 cases with map layers, burned-area labels, model scores and code*, Zenodo, 2026, [10.5281/zenodo.25594857](https://doi.org/10.5281/zenodo.25594857). On 24 December 2026 it held the code, the data dictionary and the audit; the map layers, labels, scores and saved models were not in it yet. For the code, use [`CITATION.cff`](CITATION.cff).

Code is MIT licensed. Part of [TerraWatch](https://github.com/Terra-Watch).
