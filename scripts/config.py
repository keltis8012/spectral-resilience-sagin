# -*- coding: utf-8 -*-
"""config.py -- single source of truth for the RESS-v3 "PROFILE" experiment pipeline.

Every number reported in the manuscript is produced from this configuration by
run_core.py and written to 02_experiments/outputs/core/.  Nothing is typed by
hand: script -> CSV/JSON -> text.

Conventions fixed here
----------------------
* TLE source: the 19 constellation snapshots shipped with the project
  (datasets/hf_tle); a copy is mirrored into 08_data/tle for the submission
  package, and PROFILE_TLE_DIR overrides the location.
* Research epoch: 2026-08-10 06:00:00 UTC (fixed, so every reported value is
  time-invariant).
* Link (ISL) distance thresholds: two regimes.
    - "paper": nominal inter-satellite link ranges, one per constellation (the
      values used by the earlier pipeline, kept verbatim).
    - "calib": per-constellation minimal distance at which the giant component
      covers >= 99% of the nodes at the research epoch.  This is a
      topology-comparability device, not a hardware claim; it is recorded as
      such in the manuscript.
* Node caps for the survey: the four mega-constellations are represented by a
  deterministic prefix of their TLE snapshot (starlink 150, oneweb/kuiper/
  hulianwang/qianfan 120); every other constellation is taken in full.  The
  resulting cohort spans 4-150 nodes and is the cohort quoted for the
  19-constellation tables.  The 1584-node 53-degree Starlink shell is a
  separate production-scale instance (see STARLINK_SHELL).
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

# --------------------------------------------------------------------- paths
# The repository is self-locating: every path below derives from the directory
# holding this file, so a clone runs wherever it is unpacked.  Two environment
# variables override the defaults when the data live elsewhere:
#   PROFILE_ROOT     repository root (default: the parent directory of scripts/)
#   PROFILE_TLE_DIR  directory holding the .tle snapshots
#                                    (default: <root>/datasets/hf_tle)
_HERE = Path(__file__).resolve().parent

PROJECT_ROOT = Path(
    os.environ.get("PROFILE_ROOT")
    or os.environ.get("PROFILE_PROJECT_ROOT")
    or _HERE.parent
).resolve()

EXP_DIR = PROJECT_ROOT
SCRIPTS_DIR = EXP_DIR / "scripts"
OUT_DIR = EXP_DIR / "outputs" / "core"
DATA_DIR = OUT_DIR / "data"
CSV_DIR = OUT_DIR / "csv"
FIG_DIR = EXP_DIR / "figures_core"
RESULTS_DIR = EXP_DIR / "results"
SNAPSHOT_DIR = PROJECT_ROOT / "datasets"


def _resolve_tle_dir() -> Path:
    env = os.environ.get("PROFILE_TLE_DIR")
    if env:
        return Path(env)
    for cand in (SNAPSHOT_DIR / "hf_tle", SNAPSHOT_DIR / "tle", PROJECT_ROOT / "tle"):
        if cand.exists():
            return cand
    return SNAPSHOT_DIR / "hf_tle"


TLE_DIR = _resolve_tle_dir()

# --------------------------------------------------------------- fixed epoch
RESEARCH_EPOCH = dt.datetime(2026, 8, 10, 6, 0, 0, tzinfo=dt.timezone.utc)
EPOCH_STR = "2026-08-10T06:00:00Z"

# ------------------------------------------------------------ run parameters
SEED = 20261117
NPROC = int(os.environ.get("PROFILE_NPROC", min(14, os.cpu_count() or 4)))

# ---------------------------------------------------------- link thresholds
# Nominal ISL ranges (km) per constellation -- the "paper" regime.
LINK_KM_PAPER = {
    "beidou": 6000, "eutelsat": 8000, "galileo": 8000, "globalstar": 4000,
    "glonass": 6000, "gps": 7000, "hulianwang": 2000, "intelsat": 8000,
    "iridium": 4200, "kuiper": 1500, "oneweb": 2500, "orbcomm": 2000,
    "planet": 3000, "qianfan": 2000, "sbas": 10000, "ses": 5000,
    "spire": 3000, "starlink": 1500, "telesat": 2000,
}
# Minimal thresholds achieving GCC/N >= 0.99 at the research epoch -- the
# "calib" regime (the exact value is re-derived per run and stored in the
# dataset manifest; this table only documents the expected order of magnitude).
LINK_KM_CALIB = {
    "beidou": 20700, "eutelsat": 48000, "galileo": 22400, "globalstar": 5800,
    "glonass": 19500, "gps": 16800, "hulianwang": 3200, "intelsat": 44400,
    "iridium": 4200, "kuiper": 2500, "oneweb": 3625, "orbcomm": 6900,
    "planet": 4200, "qianfan": 2700, "sbas": 39500, "ses": 30500,
    "spire": 3900, "starlink": 2800, "telesat": 60000,
}
# deterministic prefix caps for the large snapshots (survey cohort)
SAMPLE_LIMIT = {"starlink": 150, "oneweb": 120, "kuiper": 120,
                "hulianwang": 120, "qianfan": 120}

# The CALIB table targets GCC/N >= 0.99, not strict connectivity.  Oneweb is
# retained at its published threshold (GCC/N = 0.9917, one isolated satellite):
# the Phi-B profile is normalised by the graph's own giant component, so it is
# well defined.  The four-node telesat instance is repaired to strict
# connectivity because its published 60000 km threshold leaves a residual
# component (a comparability device only; the graph is degenerate at N=4).
CALIB_REPAIR_TO_CONNECTED = ("telesat",)

CONSTELLATIONS = tuple(sorted(LINK_KM_PAPER))
REGIMES = ("paper", "calib")

# ------------------------------------------------ production-scale instances
STARLINK_SHELL = {
    "name": "starlink_1584",
    "source": "starlink.tle",
    "inc_lo": 52.0,          # 53-degree Phase-1 shell
    "inc_hi": 55.0,
    "n_target": 1584,
    "link_km": 1500.0,
}
IRIDIUM_MAIN = {"source": "iridium.tle", "n": 24, "link_km": 4200.0}
IRIDIUM_FULL = {"source": "iridium.tle", "n": 80, "link_km": 4200.0}

# ----------------------------------------------------------- time experiment
TIME_EPOCHS = 96                     # one orbital period, uniformly sampled
STARLINK_TIME_EPOCHS = 12            # production-scale scan (runtime bound)

# ---------------------------------------------------- three-layer SAGIN data
# 80 Iridium satellites (ISL 4200 km) + aerial relay grid + ground stations in
# two theatres ~4400 km apart.  Relay counts 6 / 12 / 24 give N = 98 / 104 / 116.
SAGIN = {
    "space_source": "iridium.tle",
    "space_n": 80,
    "space_link_km": 4200.0,
    "ground_n": 12,
    "theatres_lon": (20.0, 60.0),    # theatre centre longitudes (deg)
    "theatre_dlon": 0.9,
    "lat0": 10.0,
    "dlat": 0.533,
    "uav_grid": (2, 3),              # 2 x 3 UAVs per theatre
    "uav_alt_km": 20.0,
    "inset": 0.10,                   # ground-station inset inside theatre box (deg)
    "s2u_km": 2500.0,                # satellite-UAV link range
    "u2v_nearest": 3,                # ground station attaches to 3 nearest UAVs
    "relay_counts": (6, 12, 24),
}

# ------------------------------------------------------- reproducibility tag
PIPELINE_VERSION = "1.0.0"
