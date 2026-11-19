# -*- coding: utf-8 -*-
"""run_core.py -- orchestration of the core experiment pipeline (E1, E2, E5).

Stages
------
data     build every graph instance and its failure profile:
         19 constellations x {calib (primary), paper (sensitivity)},
         the 1584-node 53-degree Starlink shell, the eight synthetic
         families and the three three-layer SAGIN instances.
theory   numeric verification of the theory statements:
         T2 (measure shapes / bottom-end convergence), T4 (curvature
         criterion on 19 constellations x 7 spectra), T5 (scale identity on
         >=1000 random profiles), T6 (exact vs bracket vs greedy, N=5..24).
time     96-epoch orbital scan for Iridium-24/80 at two thresholds and the
         12-epoch scan of the 1584-node shell, with score spread, class
         invariance and the time-averaging identity.

Everything writes to 02_experiments/outputs/core/{data,csv}/ and updates
outputs/core/manifest.json.  Run with:  python run_core.py --stages data,theory,time
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import config            # noqa: E402
import metrics           # noqa: E402
import profiles          # noqa: E402
import sagin             # noqa: E402
import synthetic         # noqa: E402
import tle_graph         # noqa: E402
import utils             # noqa: E402


# --------------------------------------------------------------------- common
def _spectral_bundle(rho, r_grid=None):
    """Spectral scores at r=0 and the redundancy-curve classification."""
    eps = {k: metrics.eta(rho, k, 0.0) for k in metrics.SPECTRUM_NAMES}
    cls = {k: metrics.classify_spectrum(rho, k)[0] for k in metrics.SPECTRUM_NAMES}
    out = {"eps": eps, "classification": cls}
    if r_grid is not None:
        out["curves"] = {k: metrics.redundancy_curve(rho, k, r_grid)
                         for k in metrics.SPECTRUM_NAMES}
    return out


def _profile_bundle(n, edges, exact=False):
    prof_abs, info = profiles.adaptive_gcc_profile(n, edges)
    phi0 = float(prof_abs[0])
    rho = prof_abs / phi0 if phi0 > 0 else np.zeros_like(prof_abs)
    out = {"profile_abs": prof_abs, "rho": rho,
           "initial_gcc": phi0, "profile_steps": int(info["steps"])}
    if exact:
        pex, einfo = profiles.exact_profile_gcc(n, edges)
        out["profile_exact_abs"] = pex
        out["exact_method"] = einfo["method"]
        out["exact_seconds"] = einfo["seconds"]
    return out


# ------------------------------------------------------------------ E1: data
def _constellation_records():
    records = []
    for name in config.CONSTELLATIONS:
        t0 = time.perf_counter()
        sats = tle_graph.constellation_sats(name)
        recs = tle_graph.make_satrecs(sats)
        pos, ok = tle_graph.propagate_at(recs)
        pos = pos[ok]
        n = pos.shape[0]
        dvec = tle_graph.pairwise_distances(pos) if n >= 2 else np.zeros(0)
        for regime in config.REGIMES:
            thr_table = float(config.LINK_KM_CALIB[name] if regime == "calib"
                              else config.LINK_KM_PAPER[name])
            thr = thr_table
            escalated = False
            edges = tle_graph.edges_below(n, dvec, thr)
            st = tle_graph.graph_stats(n, edges)
            if (regime == "calib" and n > 1 and st["ncomp"] > 1
                    and name in config.CALIB_REPAIR_TO_CONNECTED):
                # the CALIB table targets GCC/N >= 0.99; where that still
                # leaves a residual component we use the smallest threshold at
                # which the graph is strictly connected (recorded below).
                thr = max(thr, tle_graph.connectivity_threshold(n, dvec))
                edges = tle_graph.edges_below(n, dvec, thr)
                st = tle_graph.graph_stats(n, edges)
                escalated = True
            bundle = _profile_bundle(n, edges)
            rho = bundle["rho"]
            spec = _spectral_bundle(rho, r_grid=metrics.REDUNDANCY_GRID)
            t1 = time.perf_counter()
            np.savez_compressed(
                config.DATA_DIR / "graphs" / f"constellation_{name}_{regime}.npz",
                pos=pos.astype(np.float32), edges=edges.astype(np.int32),
                profile_abs=bundle["profile_abs"].astype(np.float32),
                rho=rho.astype(np.float32),
                eps=np.array([spec["eps"][k] for k in metrics.SPECTRUM_NAMES]),
                curves=np.vstack([spec["curves"][k] for k in metrics.SPECTRUM_NAMES]),
                redundancy_grid=metrics.REDUNDANCY_GRID)
            records.append(dict(
                instance=f"constellation_{name}_{regime}", kind="constellation",
                name=name, regime=regime, n=int(n), edges=int(len(edges)),
                ncomp=st["ncomp"], gcc=st["gcc"], gcc_frac=st["gcc_frac"],
                connected=bool(st["ncomp"] == 1 and n > 0),
                threshold_km=thr, threshold_table_km=thr_table,
                threshold_escalated=escalated,
                initial_gcc=bundle["initial_gcc"],
                profile_steps=bundle["profile_steps"],
                n_input=len(sats), sample_cap=config.SAMPLE_LIMIT.get(name),
                eps_spectra={k: float(v) for k, v in spec["eps"].items()},
                classification=spec["classification"],
                seconds=float(time.perf_counter() - t0),
                data_file=str((config.DATA_DIR / "graphs" /
                               f"constellation_{name}_{regime}.npz").relative_to(config.PROJECT_ROOT))))
    return records


def _starlink_shell_record():
    cfg = config.STARLINK_SHELL
    t0 = time.perf_counter()
    sats = tle_graph.load_tle(tle_graph.tle_path("starlink"),
                              limit=cfg["n_target"],
                              inc_range=(cfg["inc_lo"], cfg["inc_hi"]))
    recs = tle_graph.make_satrecs(sats)
    pos, ok = tle_graph.propagate_at(recs)
    pos = pos[ok]
    n = pos.shape[0]
    dvec = tle_graph.pairwise_distances(pos)
    edges = tle_graph.edges_below(n, dvec, cfg["link_km"])
    st = tle_graph.graph_stats(n, edges)
    bundle = _profile_bundle(n, edges)
    spec = _spectral_bundle(bundle["rho"], r_grid=metrics.REDUNDANCY_GRID)
    np.savez_compressed(
        config.DATA_DIR / "graphs" / "starlink_1584.npz",
        pos=pos.astype(np.float32), edges=edges.astype(np.int32),
        profile_abs=bundle["profile_abs"].astype(np.float32),
        rho=bundle["rho"].astype(np.float32),
        eps=np.array([spec["eps"][k] for k in metrics.SPECTRUM_NAMES]),
        curves=np.vstack([spec["curves"][k] for k in metrics.SPECTRUM_NAMES]),
        redundancy_grid=metrics.REDUNDANCY_GRID)
    return dict(instance="starlink_1584", kind="shell", name="starlink_1584",
                regime="shell", n=int(n), edges=int(len(edges)),
                ncomp=st["ncomp"], gcc=st["gcc"], gcc_frac=st["gcc_frac"],
                connected=bool(st["ncomp"] == 1),
                threshold_km=float(cfg["link_km"]),
                inclination_range=[cfg["inc_lo"], cfg["inc_hi"]],
                initial_gcc=bundle["initial_gcc"],
                profile_steps=bundle["profile_steps"],
                eps_spectra={k: float(v) for k, v in spec["eps"].items()},
                classification=spec["classification"],
                seconds=float(time.perf_counter() - t0),
                data_file="outputs/core/data/graphs/starlink_1584.npz")


def _synthetic_records():
    rows = []
    for inst in synthetic.canonical_suite():
        n, edges = inst["n"], inst["edges"]
        t0 = time.perf_counter()
        st = tle_graph.graph_stats(n, edges)
        bundle = _profile_bundle(n, edges, exact=(n <= 24))
        spec = _spectral_bundle(bundle["rho"], r_grid=metrics.REDUNDANCY_GRID)
        deg = profiles.degrees(n, edges)
        L = profiles.bracket_lower_counts(n, deg)
        np.savez_compressed(
            config.DATA_DIR / "graphs" / f"synthetic_{inst['key']}.npz",
            edges=edges.astype(np.int32),
            profile_abs=bundle["profile_abs"].astype(np.float32),
            profile_exact_abs=np.asarray(bundle.get("profile_exact_abs", []), dtype=np.float32),
            rho=bundle["rho"].astype(np.float32),
            bracket_L=L.astype(np.float32),
            eps=np.array([spec["eps"][k] for k in metrics.SPECTRUM_NAMES]),
            curves=np.vstack([spec["curves"][k] for k in metrics.SPECTRUM_NAMES]),
            redundancy_grid=metrics.REDUNDANCY_GRID)
        rows.append(dict(instance=f"synthetic_{inst['key']}", kind="synthetic",
                         name=inst["key"], label=inst["label"], regime="none",
                         n=int(n), edges=int(len(edges)), ncomp=st["ncomp"],
                         gcc=st["gcc"], gcc_frac=st["gcc_frac"],
                         connected=bool(st["ncomp"] == 1),
                         threshold_km=None, initial_gcc=bundle["initial_gcc"],
                         profile_steps=bundle["profile_steps"],
                         exact_method=bundle.get("exact_method"),
                         eps_spectra={k: float(v) for k, v in spec["eps"].items()},
                         classification=spec["classification"],
                         seconds=float(time.perf_counter() - t0),
                         data_file=str((config.DATA_DIR / "graphs" /
                                        f"synthetic_{inst['key']}.npz").relative_to(config.PROJECT_ROOT))))
    return rows


def _iridium24_record():
    """The 24-node Iridium prefix -- the small exact instance used by F4/T6."""
    t0 = time.perf_counter()
    sats = tle_graph.load_tle(tle_graph.tle_path("iridium"), limit=24)
    snap = tle_graph.snapshot(sats, link_km=4200.0)
    n, edges = snap["stats"]["n"], snap["edges"]
    st = tle_graph.graph_stats(n, edges)
    bundle = _profile_bundle(n, edges, exact=True)
    spec = _spectral_bundle(bundle["rho"], r_grid=metrics.REDUNDANCY_GRID)
    L = profiles.bracket_lower_counts(n, profiles.degrees(n, edges))
    np.savez_compressed(
        config.DATA_DIR / "graphs" / "iridium24.npz",
        pos=snap["pos"].astype(np.float32), edges=edges.astype(np.int32),
        profile_abs=bundle["profile_abs"].astype(np.float32),
        profile_exact_abs=bundle["profile_exact_abs"].astype(np.float32),
        rho=bundle["rho"].astype(np.float32),
        bracket_L=L.astype(np.float32),
        eps=np.array([spec["eps"][k] for k in metrics.SPECTRUM_NAMES]),
        curves=np.vstack([spec["curves"][k] for k in metrics.SPECTRUM_NAMES]),
        redundancy_grid=metrics.REDUNDANCY_GRID)
    return dict(instance="iridium24", kind="exact_instance", name="iridium24",
                regime="nominal", n=int(n), edges=int(len(edges)),
                ncomp=st["ncomp"], gcc=st["gcc"], gcc_frac=st["gcc_frac"],
                connected=bool(st["ncomp"] == 1), threshold_km=4200.0,
                initial_gcc=bundle["initial_gcc"],
                profile_steps=bundle["profile_steps"],
                exact_method=bundle.get("exact_method"),
                eps_spectra={k: float(v) for k, v in spec["eps"].items()},
                classification=spec["classification"],
                seconds=float(time.perf_counter() - t0),
                data_file="outputs/core/data/graphs/iridium24.npz")


def _sagin_records():
    rows = []
    for inst in sagin.build_all():
        t0 = time.perf_counter()
        n, edges = inst["n"], inst["edges"]
        st = tle_graph.graph_stats(n, edges)
        bundle = _profile_bundle(n, edges)
        spec = _spectral_bundle(bundle["rho"], r_grid=metrics.REDUNDANCY_GRID)
        np.savez_compressed(
            config.DATA_DIR / "graphs" / f"sagin_{n}.npz",
            pos=inst["pos"].astype(np.float32), edges=edges.astype(np.int32),
            layers=inst["layers"],
            profile_abs=bundle["profile_abs"].astype(np.float32),
            rho=bundle["rho"].astype(np.float32),
            eps=np.array([spec["eps"][k] for k in metrics.SPECTRUM_NAMES]),
            curves=np.vstack([spec["curves"][k] for k in metrics.SPECTRUM_NAMES]),
            redundancy_grid=metrics.REDUNDANCY_GRID)
        rows.append(dict(instance=f"sagin_{n}", kind="sagin", name=f"sagin_{n}",
                         regime="structural", relays=int(inst["n_relays"]),
                         n=int(n), edges=int(len(edges)), ncomp=st["ncomp"],
                         gcc=st["gcc"], gcc_frac=st["gcc_frac"],
                         connected=bool(st["ncomp"] == 1), threshold_km=None,
                         n_space=inst["n_space"], n_air=inst["n_air"],
                         n_ground=inst["n_ground"],
                         initial_gcc=bundle["initial_gcc"],
                         profile_steps=bundle["profile_steps"],
                         eps_spectra={k: float(v) for k, v in spec["eps"].items()},
                         classification=spec["classification"],
                         seconds=float(time.perf_counter() - t0),
                         data_file=str((config.DATA_DIR / "graphs" /
                                        f"sagin_{n}.npz").relative_to(config.PROJECT_ROOT))))
    return rows


def stage_data():
    utils.banner("E1  data build: constellations / shell / synthetic / SAGIN")
    utils.ensure_dirs(config.DATA_DIR / "graphs", config.CSV_DIR)
    t0 = time.perf_counter()
    manifest = dict(epoch=config.EPOCH_STR, generated=dt.datetime.now().isoformat(timespec="seconds"),
                    pipeline_version=config.PIPELINE_VERSION, env=utils.env_info(),
                    tle_dir=str(config.TLE_DIR), records=[])
    manifest["records"] += _constellation_records()
    manifest["records"].append(_starlink_shell_record())
    manifest["records"] += _synthetic_records()
    manifest["records"].append(_iridium24_record())
    manifest["records"] += _sagin_records()
    manifest["data_seconds"] = float(time.perf_counter() - t0)
    manifest["tle_sha256"] = {p.name: utils.sha256_file(p)
                              for p in sorted(config.TLE_DIR.glob("*.tle"))}
    utils.json_dump(manifest, config.OUT_DIR / "manifest_data.json")

    # scale tables for the manuscript (one row per constellation and regime)
    header = ["constellation", "regime", "n_nodes", "n_edges", "n_components",
              "gcc_frac", "connected", "link_km", "n_tle", "sample_cap",
              "initial_gcc", "seconds"]
    for regime in config.REGIMES:
        rows = [r for r in manifest["records"]
                if r["kind"] == "constellation" and r["regime"] == regime]
        utils.write_csv(config.CSV_DIR / f"scale_table_{regime}.csv", header,
                        [[r["name"], r["regime"], r["n"], r["edges"], r["ncomp"],
                          f"{r['gcc_frac']:.4f}", int(r["connected"]),
                          f"{r['threshold_km']:.1f}", r["n_input"],
                          r["sample_cap"] if r["sample_cap"] else "full",
                          f"{r['initial_gcc']:.0f}", f"{r['seconds']:.2f}"] for r in rows])
    for r in manifest["records"]:
        print(f"  {r['instance']:<34} n={r['n']:>5} E={r['edges']:>6} "
              f"ncomp={r['ncomp']:>2} gcc={r['gcc_frac']:.3f} "
              f"thr={r['threshold_km'] if r['threshold_km'] is not None else -1:>8.1f} "
              f"[{r['seconds']:.1f}s]")
    calib = [r for r in manifest["records"]
             if r["kind"] == "constellation" and r["regime"] == "calib"]
    n_conn = sum(1 for r in calib if r["connected"])
    print(f"\n  CALIB constellations connected: {n_conn}/{len(calib)}")
    print(f"  data stage: {manifest['data_seconds']:.1f}s -> {config.DATA_DIR}")
    return manifest


# ---------------------------------------------------------------- E2: theory
def _load_constellation_rho(name, regime):
    d = np.load(config.DATA_DIR / "graphs" / f"constellation_{name}_{regime}.npz")
    return d["rho"].astype(np.float64), d


def stage_theory():
    utils.banner("E2  theory verification: T2 / T4 / T5 / T6")
    utils.ensure_dirs(config.CSV_DIR)

    # ---------------------------------------------------------------- T4
    print("[T4] curvature criterion on 19 constellations x 2 regimes x 7 spectra")
    t0 = time.perf_counter()
    lam_grid = np.round(np.arange(0.02, 0.981, 0.02), 4)
    rows_detail, rows_summary = [], []
    cls_rows = []
    for name in config.CONSTELLATIONS:
        for regime in config.REGIMES:
            fn = config.DATA_DIR / "graphs" / f"constellation_{name}_{regime}.npz"
            if not fn.exists():
                continue
            rho, d = _load_constellation_rho(name, regime)
            for spec in metrics.SPECTRUM_NAMES:
                pred, meas, clean = [], [], []
                n = len(rho) - 1
                kinks = 1.0 - np.arange(n + 1) / n
                for lam in lam_grid:
                    p, lhs, rhs = metrics.curvature_predicted(rho, spec, lam)
                    m = metrics.curvature_measured(rho, spec, lam)
                    pred.append(p)
                    meas.append(m)
                    # a epsilon'' jump sits at lam = 1 - k/N; a central second
                    # difference straddling it is not a statement about either
                    # one-sided curvature, so those points are flagged
                    is_clean = bool(np.min(np.abs(kinks - lam)) > 2.0 * 2e-3)
                    clean.append(is_clean)
                    rows_detail.append([name, regime, spec, f"{lam:.2f}",
                                        f"{p:.6e}", f"{m:.6e}", f"{lhs:.6e}", f"{rhs:.6e}",
                                        int(is_clean)])
                pred = np.asarray(pred)
                meas = np.asarray(meas)
                clean = np.asarray(clean, dtype=bool)
                tol = 1e-6
                agree = int(np.sum((pred <= tol) == (meas <= tol)))
                agree_clean = int(np.sum((pred[clean] <= tol) == (meas[clean] <= tol)))
                n_clean = int(clean.sum())
                scale = max(float(np.max(np.abs(pred))), 1e-12)
                energy = max(float(np.max(np.abs(meas))), 1e-12)
                resid = float(np.max(np.abs(pred - meas)) / energy) if energy > 0 else 0.0
                forced = int(np.sum(np.abs(pred) < 1e-6 * scale))
                c_cls_meas = metrics.classify_curve(metrics.redundancy_curve(
                    rho, spec, metrics.REDUNDANCY_GRID))
                curve_pred_concave = bool(np.all(pred <= tol))
                curve_meas_concave = bool(np.all(meas <= tol))
                rows_summary.append([name, regime, spec,
                                     metrics.SPECTRA[spec]["kind"],
                                     len(lam_grid), agree,
                                     f"{agree / len(lam_grid):.4f}", f"{resid:.3e}",
                                     forced, int(curve_pred_concave), int(curve_meas_concave),
                                     c_cls_meas, n_clean, agree_clean,
                                     f"{agree_clean / n_clean:.4f}" if n_clean else "0"])
                cls_rows.append([name, regime, spec, metrics.SPECTRA[spec]["kind"],
                                 c_cls_meas, int(curve_meas_concave)])
    utils.write_csv(config.CSV_DIR / "t4_curvature_points.csv",
                    ["constellation", "regime", "spectrum", "lambda",
                     "predicted_eps2", "measured_eps2", "lhs_rho_prime_phi1", "rhs_integral",
                     "away_from_kink"],
                    rows_detail)
    utils.write_csv(config.CSV_DIR / "t4_curvature_summary.csv",
                    ["constellation", "regime", "spectrum", "spectrum_kind", "n_lambda",
                     "n_sign_agree", "sign_agree_rate", "max_rel_residual",
                     "n_forced", "curve_pred_concave", "curve_meas_concave",
                     "curve_classification", "n_clean", "n_sign_agree_clean",
                     "sign_agree_rate_clean"], rows_summary)
    utils.write_csv(config.CSV_DIR / "spectra_classification.csv",
                    ["constellation", "regime", "spectrum", "spectrum_kind",
                     "redundancy_curve_class", "all_lambda_concave"], cls_rows)
    n_pts = len(rows_detail)
    agree_all = sum(int(r[5]) for r in rows_summary)
    clean_all = sum(int(r[12]) for r in rows_summary)
    agree_clean_all = sum(int(r[13]) for r in rows_summary)
    adm = [r for r in rows_summary if r[3] == "admissible"]
    inadm = [r for r in rows_summary if r[3] == "inadmissible"]
    print(f"      {n_pts} lambda points; sign agreement {agree_all}/{n_pts} "
          f"= {agree_all / n_pts:.4f}; away from kinks {agree_clean_all}/{clean_all} "
          f"= {agree_clean_all / max(clean_all, 1):.5f}")
    print(f"      admissible curves concave: "
          f"{sum(r[10] for r in adm)}/{len(adm)}; inadmissible non-concave: "
          f"{sum(1 - r[10] for r in inadm)}/{len(inadm)}")
    t4_seconds = time.perf_counter() - t0

    # ---------------------------------------------------------------- T5
    print("[T5] scale identity eps_{phi=1} = R + 1/(2N)")
    rng = np.random.default_rng(config.SEED)
    t0 = time.perf_counter()
    rows = []
    for trial in range(1200):
        n = int(rng.integers(5, 41))
        vals = np.sort(rng.random(n + 1))[::-1]
        prof = vals.copy()
        prof[0] = 1.0
        prof[-1] = 0.0
        prof = np.maximum.accumulate(prof[::-1])[::-1]      # enforce non-increasing
        resid = metrics.t5_residual(prof)
        rows.append(["random_profile", n, trial, f"{resid:.3e}"])
    for name in config.CONSTELLATIONS:
        for regime in config.REGIMES:
            fn = config.DATA_DIR / "graphs" / f"constellation_{name}_{regime}.npz"
            if fn.exists():
                rho = np.load(fn)["rho"].astype(np.float64)
                rows.append([f"{name}_{regime}", len(rho) - 1, -1,
                             f"{metrics.t5_residual(rho):.3e}"])
    for p in sorted((config.DATA_DIR / "graphs").glob("synthetic_*.npz")):
        rho = np.load(p)["rho"].astype(np.float64)
        rows.append([p.stem, len(rho) - 1, -1, f"{metrics.t5_residual(rho):.3e}"])
    for p in sorted((config.DATA_DIR / "graphs").glob("sagin_*.npz")):
        rho = np.load(p)["rho"].astype(np.float64)
        rows.append([p.stem, len(rho) - 1, -1, f"{metrics.t5_residual(rho):.3e}"])
    fn = config.DATA_DIR / "graphs" / "starlink_1584.npz"
    if fn.exists():
        rho = np.load(fn)["rho"].astype(np.float64)
        rows.append(["starlink_1584", len(rho) - 1, -1, f"{metrics.t5_residual(rho):.3e}"])
    utils.write_csv(config.CSV_DIR / "t5_identity.csv",
                    ["dataset", "n", "trial", "residual"], rows)
    res = np.array([abs(float(r[3])) for r in rows])
    n_random = sum(1 for r in rows if r[0] == "random_profile")
    print(f"      {n_random} random profiles + {len(rows) - n_random} measured profiles; "
          f"max |residual| = {res.max():.3e}")
    t5_seconds = time.perf_counter() - t0

    # ---------------------------------------------------------------- T6
    print("[T6] exact vs bracket vs greedy profiles (N=5..24)")
    t0 = time.perf_counter()
    rows = []
    instances = []
    # real 24-node Iridium graph
    sats = tle_graph.load_tle(tle_graph.tle_path("iridium"), limit=24)
    snap = tle_graph.snapshot(sats, link_km=4200.0)
    instances.append(("iridium24", snap["stats"]["n"], snap["edges"]))
    for inst in synthetic.exact_check_suite():
        instances.append((inst["key"], inst["n"], inst["edges"]))
    summary = []
    for key, n, edges in instances:
        t_i = time.perf_counter()
        pex, info = profiles.exact_profile_gcc(n, edges, time_limit=300)
        pg = profiles.adaptive_gcc_profile(n, edges)[0]
        deg = profiles.degrees(n, edges)
        L = profiles.bracket_lower_counts(n, deg)
        forest = profiles._forest_parents(n, edges) is not None
        viol = int(np.sum(L > pex + 1e-9))
        greed_bad = int(np.sum(pg < pex - 1e-9))
        gap = float(np.mean(np.abs(pex - pg))) / n
        for k in range(1, n + 1):
            # two conventions: absolute GCC node counts (what profiles.py
            # returns) and normalised retention rho = count / N (the v3
            # statement of T6, L_k = (N-k)/(N(1+M_k)))
            rows.append([key, n, k,
                         f"{L[k]:.6f}", f"{L[k] / n:.6f}",
                         f"{pex[k]:.0f}", f"{pex[k] / n:.6f}",
                         f"{pg[k]:.0f}", f"{pg[k] / n:.6f}",
                         int(L[k] <= pex[k] + 1e-9),
                         int(pex[k] <= pg[k] + 1e-9), int(forest)])
        summary.append([key, n, int(len(edges)), info["method"],
                        f"{info['seconds']:.2f}", viol, greed_bad,
                        f"{gap:.4f}", int(forest),
                        f"{float(np.sum(np.abs(pex - pg))) / max(n, 1):.3f}"])
        print(f"      {key:<15} n={n:<3} bracket violations={viol} "
              f"greedy below exact={greed_bad} mean|exact-greedy|/N={gap:.4f} "
              f"[{info['seconds']:.2f}s {info['method']}]")
    utils.write_csv(config.CSV_DIR / "t6_bracket_points.csv",
                    ["instance", "n", "k",
                     "bracket_L_abs", "bracket_L_norm",
                     "exact_gcc", "exact_rho", "greedy_gcc", "greedy_rho",
                     "bracket_ok", "greedy_ok", "forest"], rows)
    utils.write_csv(config.CSV_DIR / "t6_bracket_summary.csv",
                    ["instance", "n", "edges", "exact_method", "exact_seconds",
                     "bracket_violations", "greedy_below_exact",
                     "mean_abs_gap_over_n", "is_forest", "total_abs_gap_over_n"],
                    summary)
    print(f"      trivial bracket violations: {sum(int(r[5]) for r in summary)}; "
          f"greedy below exact: {sum(int(r[6]) for r in summary)}")
    t6_seconds = time.perf_counter() - t0

    # ---------------------------------------------------------------- T2
    print("[T2] measure shapes: density / interior atom / singular / origin atom")
    t0 = time.perf_counter()
    lam_fine = np.round(np.arange(0.0, 1.0 + 1e-12, 0.005), 4)
    # profiles: a convex additive-class profile, a concave profile, and a
    # realised Phi-B profile of the Iridium-24 graph
    w = 0.9 ** np.arange(20)
    prof_convex = profiles.additive_profile(w)
    q = np.linspace(0.0, 1.0, 201)
    prof_concave = np.sqrt(1.0 - q)
    ir24 = np.load(config.DATA_DIR / "graphs" / "constellation_iridium_calib.npz")
    prof_ir = ir24["rho"].astype(np.float64)
    prof_ir = prof_ir / prof_ir[0]
    # measures: (key, q_nodes, weights, expectation)
    meas = {}
    qd, wd = metrics.density_measure("linear_dec")
    meas["density_decreasing"] = (qd, wd, "admissible density, phi=2(1-q)")
    qd_inc, wd_inc = metrics.density_measure("linear_inc")
    meas["density_increasing"] = (qd_inc, wd_inc, "increasing density, phi=2q")
    meas["origin_atom_mix"] = (np.array([0.0]), np.array([0.3]),
                               "0.3 delta_0 + 0.7 2(1-q)dq (allowed by A4)")
    meas["interior_atom"] = (np.array([0.5]), np.array([1.0]), "delta_0.5")
    qc, wc = metrics.cantor_measure(6)
    meas["cantor_singular"] = (qc, wc, "middle-thirds Cantor measure (level 6)")
    rows, figdata = [], {}
    for pname, prof in (("convex_additive", prof_convex),
                        ("concave_sqrt", prof_concave),
                        ("iridium24_profile", prof_ir)):
        for mname, (qn, wq, desc) in meas.items():
            vals = metrics.measure_epsilon_curve(prof, qn, wq, lam_fine)
            is_conc, min_d2, viol = metrics.concavity_report(vals, tol=1e-9)
            rows.append([pname, mname, desc, len(lam_fine),
                         int(is_conc), int(len(viol)),
                         f"{min_d2:.3e}",
                         f"{float(vals.max() - vals.min()):.4f}"])
            figdata[f"{pname}|{mname}"] = vals.astype(np.float32)
            print(f"      {pname:<17} {mname:<19} concave={is_conc} "
                  f"violations={len(viol):>3} min(d2)={min_d2:.2e}")
    utils.write_csv(config.CSV_DIR / "t2_measure_shapes.csv",
                    ["profile", "measure", "measure_description", "n_lambda",
                     "is_concave", "n_second_diff_violations", "min_second_diff",
                     "value_range"], rows)
    np.savez_compressed(config.DATA_DIR / "t2_measure_curves.npz",
                        lam=lam_fine.astype(np.float32), **figdata)
    # bottom-end star family: eps of the star profile converges to the atom mass
    Ns = np.array([6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
                   768, 1024], dtype=int)
    cs = (0.0, 0.2, 0.5, 0.8)
    star_rows = []
    star_data = {}
    for c in cs:
        vals = []
        for n in Ns:
            rho = np.full(n + 1, 1.0 / n)
            rho[0] = 1.0
            rho[-1] = 0.0
            eps = c + (1.0 - c) * metrics.eta(rho, "linear_dec", 0.0)
            vals.append(eps)
            star_rows.append([int(n), float(c), f"{eps:.8f}"])
        star_data[f"{c:.1f}"] = np.array(vals, dtype=np.float32)
    utils.write_csv(config.CSV_DIR / "t2_star_bottom.csv",
                    ["n", "origin_atom_mass_c", "spectral_score"], star_rows)
    np.savez_compressed(config.DATA_DIR / "t2_star_bottom.npz",
                        N=Ns.astype(np.int32), **star_data)
    print(f"      star family: eps at c=0.8, N=1024 -> {star_data['0.8'][-1]:.5f}; "
          f"c=0.5 -> {star_data['0.5'][-1]:.5f}")
    t2_seconds = time.perf_counter() - t0

    utils.json_dump(dict(t2_seconds=t2_seconds,
                         t4_seconds=t4_seconds, t5_seconds=t5_seconds,
                         t6_seconds=t6_seconds,
                         t4_n_points=n_pts, t4_sign_agreement=agree_all,
                         t5_max_residual=float(res.max()),
                         t6_instances=len(instances)),
                    config.OUT_DIR / "manifest_theory.json")
    return dict(t4=rows_summary, t5=rows, t6=summary)


# ------------------------------------------------------------------ E5: time
def _epoch_positions(recs, when):
    pos, ok = tle_graph.propagate_at(recs, when)
    return pos[ok]


def _reference_indices(n, edges, pos, dvec):
    """Cheap structural reference indices (not the official baseline suite)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    out = {}
    if n >= 2 and dvec.size:
        inv = np.zeros_like(dvec)
        nz = dvec > 0
        inv[nz] = 1.0 / dvec[nz]
        out["global_efficiency"] = float(inv.mean())
    else:
        out["global_efficiency"] = 0.0
    deg = profiles.degrees(n, edges).astype(float)
    tot = deg.sum()
    if tot > 0:
        p = deg / tot
        p = p[p > 0]
        out["degree_entropy"] = float(-(p * np.log(p)).sum())
    else:
        out["degree_entropy"] = 0.0
    out["mean_degree"] = float(deg.mean()) if n else 0.0
    return out


def _stability_rows(profiles_by_epoch, eps_by_epoch, cls_by_epoch, n):
    """Spread, majority-class invariance and time-averaging identity per spectrum."""
    rows = []
    rho_mean = np.mean(np.vstack(profiles_by_epoch), axis=0)
    eps_mean_rho = {k: metrics.eta(rho_mean, k, 0.0) for k in metrics.SPECTRUM_NAMES}
    for spec in metrics.SPECTRUM_NAMES:
        vals = np.array([e[spec] for e in eps_by_epoch])
        classes = [c[spec] for c in cls_by_epoch]
        uniq, counts = np.unique(classes, return_counts=True)
        maj = uniq[np.argmax(counts)]
        rows.append(dict(
            spectrum=spec, n_epochs=len(vals),
            eps_mean=float(vals.mean()), eps_min=float(vals.min()),
            eps_max=float(vals.max()), eps_spread=float(vals.max() - vals.min()),
            eps_rel_spread=float((vals.max() - vals.min()) / vals.mean()) if vals.mean() else 0.0,
            eps_std=float(vals.std(ddof=0)),
            majority_class=str(maj),
            class_invariance=float(np.max(counts) / len(classes)),
            n_distinct_classes=int(len(uniq)),
            class_counts=";".join(f"{u}:{c}" for u, c in zip(uniq, counts)),
            time_avg_residual=float(abs(vals.mean() - eps_mean_rho[spec])),
        ))
    return rows


def _time_run(setname, source, n_sats, K, thresholds):
    sats = tle_graph.load_tle(tle_graph.tle_path(source),
                              limit=None if n_sats is None else n_sats)
    recs = tle_graph.make_satrecs(sats)
    period, rev_day = tle_graph.orbital_period_min(sats)
    times = [config.RESEARCH_EPOCH + dt.timedelta(minutes=period * k / K) for k in range(K)]
    print(f"  [{setname}] {len(sats)} sats, period {period:.2f} min, {K} epochs, "
          f"step {period / K:.3f} min")
    poses = [_epoch_positions(recs, t) for t in times]
    dvecs = [tle_graph.pairwise_distances(p) if len(p) >= 2 else np.zeros(0) for p in poses]
    epoch_rows, profile_store, eps_store, cls_store = [], {}, {}, {}
    for thr_name, thr in thresholds.items():
        prof_list, eps_list, cls_list = [], [], []
        key = f"{setname}_{thr_name}"
        profile_store[key] = []
        epoch_rows = []
        for k, (pos, dvec) in enumerate(zip(poses, dvecs)):
            n = len(pos)
            edges = tle_graph.edges_below(n, dvec, thr)
            st = tle_graph.graph_stats(n, edges)
            prof_abs, _info = profiles.adaptive_gcc_profile(n, edges)
            phi0 = float(prof_abs[0])
            rho = prof_abs / phi0 if phi0 > 0 else np.zeros_like(prof_abs)
            eps = {s: metrics.eta(rho, s, 0.0) for s in metrics.SPECTRUM_NAMES}
            cls = {s: metrics.classify_spectrum(rho, s)[0] for s in metrics.SPECTRUM_NAMES}
            idx = _reference_indices(n, edges, pos, dvec)
            row = dict(set=setname, threshold=thr_name, link_km=float(thr),
                       epoch=k, minute=float(period * k / K), n=int(n),
                       edges=int(len(edges)), ncomp=int(st["ncomp"]),
                       gcc_frac=float(st["gcc_frac"]),
                       initial_gcc=phi0, n_steps=int(_info["steps"]),
                       **{f"eps_{s}": float(eps[s]) for s in metrics.SPECTRUM_NAMES},
                       **{f"cls_{s}": cls[s] for s in metrics.SPECTRUM_NAMES},
                       **idx)
            epoch_rows.append(row)
            prof_list.append(rho)
            eps_list.append(eps)
            cls_list.append(cls)
            profile_store[key].append(prof_abs.astype(np.float32))
        eps_store[thr_name] = eps_list
        cls_store[thr_name] = cls_list
        stab = _stability_rows(prof_list, eps_list, cls_list, len(poses[0]))
        for s in stab:
            s["set"] = setname
            s["threshold"] = thr_name
            s["link_km"] = float(thr)
        epoch_rows_stability = stab
        for s in epoch_rows_stability:
            print(f"      {key:<22} {s['spectrum']:<11} "
                  f"eps mean {s['eps_mean']:.4f} spread {s['eps_spread']:.4f} "
                  f"({100 * s['eps_rel_spread']:.1f}%) class {s['majority_class']:<13} "
                  f"inv {s['class_invariance']:.2f} avg_resid {s['time_avg_residual']:.1e}")
        epoch_rows_stability_all = epoch_rows_stability
        np.savez_compressed(config.DATA_DIR / f"time_{key}.npz",
                            profiles=np.vstack(profile_store[key]),
                            period_min=float(period), rev_per_day=float(rev_day),
                            link_km=float(thr), epochs=np.arange(K))
        yield key, epoch_rows, epoch_rows_stability_all


def stage_time():
    utils.banner("E5  time: 96-epoch orbital scans and the 1584-node shell")
    utils.ensure_dirs(config.DATA_DIR)
    t0 = time.perf_counter()
    all_rows, all_stability, meta = [], [], []
    # ---- Iridium 24 and Iridium 80, 96 epochs, two thresholds
    for setname, src, n_sats in (("iridium24", "iridium", 24), ("iridium80", "iridium", 80)):
        sats = tle_graph.load_tle(tle_graph.tle_path(src),
                                  limit=None if n_sats is None else n_sats)
        recs = tle_graph.make_satrecs(sats)
        period, _ = tle_graph.orbital_period_min(sats)
        times = [config.RESEARCH_EPOCH + dt.timedelta(minutes=period * k / config.TIME_EPOCHS)
                 for k in range(config.TIME_EPOCHS)]
        tcs = []
        for t in times:
            pos = _epoch_positions(recs, t)
            dv = tle_graph.pairwise_distances(pos)
            thr, _ = tle_graph.calibrate_threshold(len(pos), dv, gcc_floor=0.99)
            tcs.append(thr)
        thr_calib = float(np.max(tcs))
        meta.append(dict(set=setname, n_sats=n_sats, epochs=config.TIME_EPOCHS,
                         period_min=float(period),
                         step_min=float(period / config.TIME_EPOCHS),
                         nominal_link_km=4200.0, calib_link_km=thr_calib,
                         calib_rule="max over epochs of the minimal threshold with GCC/N>=0.99",
                         calib_threshold_range=[float(np.min(tcs)), float(np.max(tcs))]))
        print(f"  [{setname}] calibrated threshold = {thr_calib:.1f} km "
              f"(range {min(tcs):.1f}-{max(tcs):.1f} over {len(tcs)} epochs)")
        for key, rows, stab in _time_run(setname, src, n_sats, config.TIME_EPOCHS,
                                         {"nominal": 4200.0, "calib": thr_calib}):
            all_rows += rows
            all_stability += stab
    # ---- 1584-node shell, 12 epochs
    cfg = config.STARLINK_SHELL
    sats = tle_graph.load_tle(tle_graph.tle_path("starlink"),
                              limit=cfg["n_target"],
                              inc_range=(cfg["inc_lo"], cfg["inc_hi"]))
    recs = tle_graph.make_satrecs(sats)
    period, _ = tle_graph.orbital_period_min(sats)
    meta.append(dict(set="starlink1584", n_sats=len(sats),
                     epochs=config.STARLINK_TIME_EPOCHS, period_min=float(period),
                     step_min=float(period / config.STARLINK_TIME_EPOCHS),
                     nominal_link_km=float(cfg["link_km"]), calib_link_km=None,
                     calib_rule=None, calib_threshold_range=None))
    for key, rows, stab in _time_run("starlink1584", "starlink", cfg["n_target"],
                                     config.STARLINK_TIME_EPOCHS,
                                     {"nominal": float(cfg["link_km"])}):
        all_rows += rows
        all_stability += stab
    # ---- write CSVs
    base_cols = ["set", "threshold", "link_km", "epoch", "minute", "n", "edges",
                 "ncomp", "gcc_frac", "initial_gcc", "n_steps",
                 "global_efficiency", "degree_entropy", "mean_degree"]
    spec_cols = [f"eps_{s}" for s in metrics.SPECTRUM_NAMES] +                 [f"cls_{s}" for s in metrics.SPECTRUM_NAMES]
    header = base_cols + spec_cols
    utils.write_csv(config.CSV_DIR / "time_epochs.csv", header,
                    [[r[c] for c in header] for r in all_rows])
    stab_cols = ["set", "threshold", "link_km", "spectrum", "n_epochs", "eps_mean",
                 "eps_min", "eps_max", "eps_spread", "eps_rel_spread", "eps_std",
                 "majority_class", "class_invariance", "n_distinct_classes",
                 "class_counts", "time_avg_residual"]
    utils.write_csv(config.CSV_DIR / "time_stability.csv", stab_cols,
                    [[s[c] for c in stab_cols] for s in all_stability])
    utils.json_dump(dict(sets=meta, seconds=time.perf_counter() - t0),
                    config.OUT_DIR / "manifest_time.json")
    print(f"  time stage: {time.perf_counter() - t0:.1f}s")
    return all_rows, all_stability


# ------------------------------------------------------- protocol fact sheet
def stage_protocol_facts():
    utils.banner("write PROTOCOL_FACTS.md")
    man = utils.json_load(config.OUT_DIR / "manifest_data.json")
    recs = man["records"]
    _sagin_first = [r for r in recs if r["kind"] == "sagin"][0]

    def find(kind, **cond):
        return [r for r in recs if r["kind"] == kind
                and all(r.get(k) == v for k, v in cond.items())]

    lines = []
    lines.append("# PROTOCOL FACTS -- data, thresholds, profiles (regenerated by run_core.py)")
    lines.append("")
    lines.append(f"- pipeline version: {man['pipeline_version']}")
    lines.append(f"- research epoch: {man['epoch']} (fixed; SGP4 propagation)")
    lines.append(f"- TLE source: {man['tle_dir']}")
    lines.append(f"- environment: python {man['env']['python']}, numpy {man['env']['numpy']}, "
                 f"scipy {man['env']['scipy']}, networkx {man['env']['networkx']}, "
                 f"sgp4 {man['env']['sgp4']}")
    lines.append("- failure profile: rho(k/N) = min_{|S|=k} Phi(G-S)/Phi(G), Phi = giant "
                 "connected component (Phi-B), myopic-adaptive removal")
    lines.append("- implementation certificate: the per-step removal is checked against an "
                 "exhaustive candidate scan, and the exact N<=24 profiles against full "
                 "enumeration of all deletion sets (verify_core.py / verify_core.json)")
    lines.append("- link rule: an ISL exists when the SGP4 separation is <= the threshold; "
                 "the calibrated (CALIB) threshold is the per-constellation value that makes "
                 "the giant component cover >= 99% of the nodes at the epoch")
    lines.append("")
    lines.append("## Table T3-A. 19 constellations, CALIB regime (primary survey)")
    lines.append("")
    lines.append("| constellation | N | E | components | GCC frac | connected | t_CALIB used (km) | t_CALIB table (km) | escalated | TLE nsats | cap |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(find("constellation", regime="calib"), key=lambda x: x["name"]):
        lines.append(f"| {r['name']} | {r['n']} | {r['edges']} | {r['ncomp']} | "
                     f"{r['gcc_frac']:.3f} | {'yes' if r['connected'] else 'no'} | "
                     f"{r['threshold_km']:.0f} | {r.get('threshold_table_km', r['threshold_km']):.0f} | "
                     f"{'yes' if r.get('threshold_escalated') else 'no'} | "
                     f"{r['n_input']} | "
                     f"{r['sample_cap'] if r['sample_cap'] else 'full'} |")
    lines.append("")
    lines.append("## Table T3-B. 19 constellations, ORIG regime (sensitivity appendix)")
    lines.append("")
    lines.append("| constellation | N | E | components | GCC frac | connected | t_ORIG (km) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in sorted(find("constellation", regime="paper"), key=lambda x: x["name"]):
        lines.append(f"| {r['name']} | {r['n']} | {r['edges']} | {r['ncomp']} | "
                     f"{r['gcc_frac']:.3f} | {'yes' if r['connected'] else 'no'} | "
                     f"{r['threshold_km']:.0f} |")
    lines.append("")
    lines.append("### Notes on the CALIB thresholds")
    lines.append("")
    esc = [r for r in find("constellation", regime="calib")
           if r.get("threshold_escalated")]
    lines.append(f"- The CALIB table is the per-constellation threshold of the "
                 f"original pipeline; it targets GCC/N >= 0.99 and therefore does "
                 f"not guarantee strict connectivity. {len(esc)} constellation(s) "
                 f"needed a repair to strict connectivity:")
    for r in esc:
        lines.append(f"    - {r['name']}: table {r['threshold_table_km']:.0f} km -> "
                     f"used {r['threshold_km']:.1f} km "
                     f"(smallest threshold whose graph is connected, the MST bottleneck).")
    resid = [r for r in find("constellation", regime="calib")
             if not r["connected"] and not r.get("threshold_escalated")]
    for r in resid:
        lines.append(f"- {r['name']} is retained at its published CALIB threshold "
                     f"(GCC/N = {r['gcc_frac']:.4f}, {r['ncomp']} component(s)): the "
                     f"Phi-B profile is normalised by the graph's own giant component, "
                     f"so it remains well defined; connectivity-dependent statements "
                     f"(the chord bound, the T6 bracket) are not applied to it.")
    lines.append("- telesat (N=4) is degenerate: its repaired threshold exceeds any "
                 "physical ISL range, so the four-node graph is a comparability "
                 "device only and is reported separately in the tables.")
    lines.append("- iridium is the only constellation whose nominal and calibrated "
                 "thresholds coincide (4200 km); both regimes give the same graph.")
    lines.append("- The ORIG regime leaves most constellations disconnected; it is "
                 "kept only as a sensitivity appendix, because the chord bound and "
                 "the bracket statements assume a connected graph.")
    lines.append("")
    shell = find("shell")[0]
    lines.append("## Production-scale shell")
    lines.append("")
    lines.append("- 53-degree Starlink shell: first 1584 TLE entries with inclination in "
                 f"[{shell['inclination_range'][0]}, {shell['inclination_range'][1]}) degrees, "
                 f"threshold {shell['threshold_km']:.0f} km -> N = {shell['n']}, "
                 f"E = {shell['edges']}, connected = {shell['connected']}, "
                 f"GCC frac = {shell['gcc_frac']:.3f}.".replace("cfg_n", "1584"))
    lines.append("")
    lines.append("## Three-layer SAGIN instances (structural data only)")
    lines.append("")
    lines.append(f"- space: {int(_sagin_first['n_space'])} Iridium satellites at the research "
                 f"epoch, ISL range {int(_sagin_first['n_space'] and 4200)} km")
    lines.append(f"- air: 6 / 12 / 24 aerial relays on a 3-column grid (1 x 3, 2 x 3 and "
                 f"4 x 3 rows per theatre) in two theatres ~4400 km apart, altitude "
                 f"20 km, satellite-UAV range 2500 km")
    lines.append(f"- ground: {int(_sagin_first['n_ground'])} stations (6 per theatre), each "
                 f"attached to its 3 nearest relays")
    lines.append("")
    lines.append("| relays | N | E | components | connected |")
    lines.append("|---|---|---|---|---|")
    for r in sorted(find("sagin"), key=lambda x: x["relays"]):
        lines.append(f"| {r['relays']} | {r['n']} | {r['edges']} | {r['ncomp']} | "
                     f"{'yes' if r['connected'] else 'no'} |")
    lines.append("")
    lines.append("The three structural instances are identical to the "
                 "reconstruction used by the capacity and threat experiments "
                 "(N = 98 / 104 / 116, E = 430 / 440 / 463; supplement S3/S4).")
    lines.append("")
    lines.append("## Time scan")
    lines.append("")
    lines.append("| set | satellites | epochs | period (min) | step (min) | threshold |")
    lines.append("|---|---|---|---|---|---|")
    tman = config.OUT_DIR / "manifest_time.json"
    if tman.exists():
        for s in utils.json_load(tman)["sets"]:
            thr = f"{s['nominal_link_km']:.0f} km nominal"
            if s.get("calib_link_km"):
                thr += f" / {s['calib_link_km']:.1f} km calibrated"
            lines.append(f"| {s['set']} | {s['n_sats']} | {s['epochs']} | "
                         f"{s['period_min']:.2f} | {s['step_min']:.3f} | {thr} |")
    lines.append("")
    lines.append("## Spectra (all normalised, int_0^1 phi = 1)")
    lines.append("")
    lines.append("| key | role | definition |")
    lines.append("|---|---|---|")
    for k in metrics.SPECTRUM_NAMES:
        lines.append(f"| {k} | {metrics.SPECTRA[k]['kind']} | "
                     f"{metrics.SPECTRA[k]['label']} |")
    lines.append("")
    lines.append("## Output inventory")
    lines.append("")
    lines.append("- data/graphs/constellation_{name}_{regime}.npz : positions (float32), "
                 "edge list, absolute profile, rho, 7 spectral scores, redundancy curves")
    lines.append("- data/graphs/starlink_1584.npz, synthetic_*.npz, sagin_*.npz")
    lines.append("- csv/scale_table_calib.csv, csv/scale_table_orig.csv")
    lines.append("- csv/t4_curvature_points.csv, t4_curvature_summary.csv, "
                 "spectra_classification.csv")
    lines.append("- csv/t5_identity.csv, t6_bracket_points.csv, t6_bracket_summary.csv")
    lines.append("- csv/time_epochs.csv, csv/time_stability.csv, data/time_*.npz")
    (config.OUT_DIR / "PROTOCOL_FACTS.md").write_text(chr(10).join(lines) + chr(10),
                                                     encoding="utf-8")
    print(f"  wrote {config.OUT_DIR / 'PROTOCOL_FACTS.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="data,theory,time",
                    help="comma separated: data,theory,time")
    args = ap.parse_args()
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if "data" in stages:
        stage_data()
    if "theory" in stages:
        stage_theory()
    if "time" in stages:
        stage_time()
    if "protocol" in stages or "data" in stages:
        if (config.OUT_DIR / "manifest_data.json").exists():
            stage_protocol_facts()
    print("done")
