# -*- coding: utf-8 -*-
"""sagin.py -- three-layer space-air-ground network instances (data only).

Architecture (identical for the three instances, only the relay count changes):

* space  : 80 Iridium satellites at the fixed research epoch, ISL range 4200 km
           (the same snapshot and range as the Iridium-80 survey instance);
* air    : 2 x 3, 2 x 3 or 2 x 6 relay grid per theatre at 20 km altitude,
           satellite-to-UAV links up to 2500 km;
* ground : 6 stations per theatre (12 total), each attached to its 3 nearest
           UAVs -> N = 98 / 104 / 116 for 6 / 12 / 24 relays.

The two theatres are ~4400 km apart, which is what makes the space layer
load-bearing for inter-theatre traffic (a single-theatre instance is
air-self-sufficient, a documented artefact of the earlier design).  This module
exports the topology, the geometry and the layer labels; service-level
quantities (link capacities, demand vectors, threat scenarios) belong to the
application experiments and are not produced here.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import config  # noqa: E402
import tle_graph  # noqa: E402

R_EARTH_KM = 6371.0
LAYER_CODES = {"space": 0, "air": 1, "ground": 2}
LAYER_NAMES = {v: k for k, v in LAYER_CODES.items()}


def geo(lat_deg, lon_deg, h_km):
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    r = R_EARTH_KM + h_km
    return np.array([r * np.cos(lat) * np.cos(lon),
                     r * np.cos(lat) * np.sin(lon),
                     r * np.sin(lat)])


def _per_theatre_grid(n_relays):
    """Relay grid per theatre: a fixed 3-column layout, rows = per/3.

    6 relays -> 1 x 3, 12 -> 2 x 3, 24 -> 4 x 3, matching the application
    pipeline reconstruction (E = 430 / 440 / 463).
    """
    per = n_relays // 2
    return per // 3, 3


def build_air_positions(n_relays):
    cfg = config.SAGIN
    rows, cols = _per_theatre_grid(n_relays)
    lat0, dlat = cfg["lat0"], cfg["dlat"]
    dlon = cfg["theatre_dlon"]
    uav = []
    for lon0 in cfg["theatres_lon"]:
        for i in range(rows):
            for j in range(cols):
                uav.append(geo(lat0 + i * dlat, lon0 + j * dlon, cfg["uav_alt_km"]))
    return np.array(uav)


def build_ground_positions(seed=0):
    cfg = config.SAGIN
    rng = np.random.default_rng(seed)
    n_per = cfg["ground_n"] // 2
    inset = cfg["inset"]
    gnd = []
    for lon0 in cfg["theatres_lon"]:
        for _ in range(n_per):
            la = rng.uniform(cfg["lat0"] + inset, cfg["lat0"] + cfg["dlat"] - inset)
            lo = rng.uniform(lon0 + inset, lon0 + 2.0 * cfg["theatre_dlon"] - inset)
            gnd.append(geo(la, lo, 0.0))
    return np.array(gnd)


def build_instance(n_relays, ground_seed=0, space_n=None):
    """Assemble one three-layer instance.  Returns dict with topology + meta."""
    cfg = config.SAGIN
    space_n = cfg["space_n"] if space_n is None else space_n
    sats = tle_graph.load_tle(tle_graph.tle_path("iridium"), limit=space_n)
    pos_s, names, _ok = tle_graph.load_positions(sats)
    pos_a = build_air_positions(n_relays)
    pos_g = build_ground_positions(ground_seed)
    ns, na, ng = len(pos_s), len(pos_a), len(pos_g)
    pos = np.vstack([pos_s, pos_a, pos_g])
    n = ns + na + ng
    layers = np.array([LAYER_CODES["space"]] * ns + [LAYER_CODES["air"]] * na
                      + [LAYER_CODES["ground"]] * ng, dtype=np.int8)
    edges = []
    # space-space
    from scipy.spatial.distance import cdist
    d_ss = cdist(pos_s, pos_s)
    ii, jj = np.where(np.triu(d_ss <= cfg["space_link_km"], 1))
    edges.extend(zip(ii.tolist(), jj.tolist()))
    # space-air
    d_sa = cdist(pos_s, pos_a)
    si, ai = np.where(d_sa <= cfg["s2u_km"])
    edges.extend(zip((si + 0).tolist(), (ai + ns).tolist()))
    # air-ground: each station to its n nearest relays
    d_ag = cdist(pos_a, pos_g)
    k_near = min(cfg["u2v_nearest"], na)
    for g in range(ng):
        for a in np.argsort(d_ag[:, g])[:k_near]:
            edges.append((int(a + ns), int(g + ns + na)))
    edges = np.array(sorted(set(map(tuple, edges))), dtype=np.int32)
    return dict(
        n=n, edges=edges, pos=pos.astype(np.float32), layers=layers,
        pos_space=pos_s, pos_air=pos_a, pos_ground=pos_g,
        n_space=ns, n_air=na, n_ground=ng, n_relays=n_relays,
        meta=dict(space_source=cfg["space_source"], space_n=ns,
                  space_link_km=cfg["space_link_km"], s2u_km=cfg["s2u_km"],
                  u2v_nearest=int(k_near), ground_seed=ground_seed,
                  epoch=config.EPOCH_STR))


def build_all():
    """The three published instances (6 / 12 / 24 relays)."""
    return [build_instance(k) for k in config.SAGIN["relay_counts"]]
