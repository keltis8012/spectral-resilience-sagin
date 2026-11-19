# -*- coding: utf-8 -*-
"""metrics.py -- admissible spectra, redundancy curves and curvature criteria.

The spectral score of a normalised failure profile rho is

    eps_phi(rho) = int_0^1 rho(q) phi(q) dq,        int_0^1 phi = 1,

and the standby-redundancy curve is eps_phi(R_r rho) with
(R_r rho)(q) = 1 for q < r and = rho(q - r) for q >= r.

Seven spectra are used throughout the paper: four admissible (non-negative,
non-increasing, normalised) and three inadmissible (increasing).  All seven are
normalised so that the range axiom A1(ii) is testable on the same footing.

Numerical conventions
---------------------
* Profiles are piecewise linear on the grid q = k/N; integrals over a segment
  use 16-point Gauss-Legendre quadrature, which is exact to machine precision
  for the smooth spectra and to ~1e-9 for the square-root spectrum.
* The T4 criterion is evaluated in closed form for a piecewise-linear profile:
      eps''(lam) = rho'(1-lam) phi(1) - int_0^{1-lam} rho'(s) phi'(s+lam) ds,
  and the integral is evaluated exactly as
      sum_e rho'_e [phi(b_e+lam) - phi(a_e+lam)].
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

_EXP3 = math.exp(3.0)


# ------------------------------------------------------------------ spectra
def phi_uniform(q):
    return np.ones_like(np.asarray(q, dtype=float))


def phi_linear_dec(q):
    return 2.0 * (1.0 - np.asarray(q, dtype=float))


def phi_quad_dec(q):
    return 3.0 * (1.0 - np.asarray(q, dtype=float)) ** 2


def phi_sqrt_dec(q):
    return 1.5 * np.sqrt(np.clip(1.0 - np.asarray(q, dtype=float), 0.0, None))


def phi_linear_inc(q):
    return 2.0 * np.asarray(q, dtype=float)


def phi_quad_inc(q):
    return 3.0 * np.asarray(q, dtype=float) ** 2


def phi_exp_inc(q):
    return (3.0 / (_EXP3 - 1.0)) * np.exp(3.0 * np.asarray(q, dtype=float))


def int_phi(phi_name, q):
    """Closed-form antiderivative of the spectrum phi, evaluated at q in [0,1]."""
    q = np.asarray(q, dtype=float)
    if phi_name == "uniform":
        return q
    if phi_name == "linear_dec":
        return 2.0 * q - q ** 2
    if phi_name == "quad_dec":
        return 3.0 * q - 3.0 * q ** 2 + q ** 3
    if phi_name == "sqrt_dec":
        return 1.0 - (1.0 - q) ** 1.5
    if phi_name == "linear_inc":
        return q ** 2
    if phi_name == "quad_inc":
        return q ** 3
    if phi_name == "exp_inc":
        return (np.exp(3.0 * q) - 1.0) / (_EXP3 - 1.0)
    raise KeyError(phi_name)


SPECTRA = {
    "uniform": dict(phi=phi_uniform, kind="admissible",
                    label="uniform, phi=1", short="unif"),
    "linear_dec": dict(phi=phi_linear_dec, kind="admissible",
                       label="linear decreasing, phi=2(1-q)", short="lin-"),
    "quad_dec": dict(phi=phi_quad_dec, kind="admissible",
                     label="convex decreasing, phi=3(1-q)^2", short="quad-"),
    "sqrt_dec": dict(phi=phi_sqrt_dec, kind="admissible",
                     label="concave decreasing, phi=1.5 sqrt(1-q)", short="sqrt-"),
    "linear_inc": dict(phi=phi_linear_inc, kind="inadmissible",
                       label="linear increasing, phi=2q", short="lin+"),
    "quad_inc": dict(phi=phi_quad_inc, kind="inadmissible",
                     label="convex increasing, phi=3q^2", short="quad+"),
    "exp_inc": dict(phi=phi_exp_inc, kind="inadmissible",
                    label="exponential increasing, phi=3e^{3q}/(e^3-1)", short="exp+"),
}
SPECTRUM_NAMES = tuple(SPECTRA)
ADMISSIBLE = tuple(k for k, v in SPECTRA.items() if v["kind"] == "admissible")
INADMISSIBLE = tuple(k for k, v in SPECTRA.items() if v["kind"] == "inadmissible")

# 16-point Gauss-Legendre nodes/weights on [-1, 1]
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(16)

# numpy >= 2.0 renamed trapz to trapezoid; keep one entry point
_trapz = getattr(np, "trapezoid", None) or np.trapz


def phi_values(phi_name, q):
    return SPECTRA[phi_name]["phi"](np.asarray(q, dtype=float))


# -------------------------------------------------------- redundancy curves
def eta(profile, phi_name, r=0.0):
    """eps_phi(R_r rho) for a normalised piecewise-linear profile.

    profile[i] = rho(i/N), i = 0..N.  The shifted-profile integral is exact
    for piecewise-linear rho (the quadrature is exact for the spectra whose
    integrands are polynomial on each segment; the square-root spectrum is
    smooth away from its endpoint and is integrated per segment).
    """
    prof = np.asarray(profile, dtype=float)
    N = prof.size - 1
    r = float(r)
    val = float(int_phi(phi_name, r))                 # int_0^r phi(q) dq
    rest = 1.0 - r
    if rest <= 0:
        return val
    knots = np.arange(N + 1) / N
    seg_lo = knots[:-1]
    active = seg_lo < rest - 1e-15
    if not np.any(active):
        return val
    a = seg_lo[active]
    b = np.minimum(knots[1:][active], rest)
    slope = (prof[1:][active] - prof[:-1][active]) * N
    if phi_name == "sqrt_dec":
        # exact per-segment integration: with u = rest - s,
        # rho(s) = A + B u and phi = 1.5 sqrt(u), so the integrand is a
        # combination of u^{1/2} and u^{3/2} (closed form, no singularity error)
        u1 = rest - b
        u2 = rest - a
        A = prof[:-1][active] + slope * (rest - a)
        B = -slope
        val += float(np.sum(A * (u2 ** 1.5 - u1 ** 1.5)
                            + 0.6 * B * (u2 ** 2.5 - u1 ** 2.5)))
    else:
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        s = mid[:, None] + half[:, None] * _GAUSS_X[None, :]
        rho_s = prof[:-1][active][:, None] + slope[:, None] * (s - a[:, None])
        f = phi_values(phi_name, s + r)
        val += float(np.sum(half[:, None] * _GAUSS_W[None, :] * rho_s * f))
    return val


def redundancy_curve(profile, phi_name, r_grid):
    return np.array([eta(profile, phi_name, r) for r in np.asarray(r_grid)])


def eta_trapz(profile, phi_name="uniform"):
    """Trapezoidal spectral score on the profile grid (the T5 convention)."""
    prof = np.asarray(profile, dtype=float)
    N = prof.size - 1
    q = np.arange(N + 1) / N
    return float(_trapz(prof * phi_values(phi_name, q), dx=1.0 / N))


def schneider_R(profile):
    """R(rho) = (1/N) sum_{k=1..N} rho(k/N)  (Schneider-type mean retention)."""
    return float(np.mean(np.asarray(profile, dtype=float)[1:]))


def t5_residual(profile):
    """eps_{phi=1}(rho) - [R + 1/(2N)] under the trapezoidal convention."""
    prof = np.asarray(profile, dtype=float)
    N = prof.size - 1
    return float(eta_trapz(prof, "uniform") - (schneider_R(prof) + 1.0 / (2.0 * N)))


# ------------------------------------------------------ curvature (theorem 4)
def curvature_predicted(profile, phi_name, lam):
    """Closed-form eps''(lam) for a piecewise-linear profile (T4 identity)."""
    prof = np.asarray(profile, dtype=float)
    N = prof.size - 1
    lam = float(lam)
    d = (prof[1:] - prof[:-1]) * N                    # rho' on each segment
    knots = np.arange(N + 1) / N
    s_end = 1.0 - lam
    # rho'(1-lam)
    if s_end >= 1.0 - 1e-15:
        slope_end = d[-1]
    else:
        idx = min(int(s_end * N), N - 1)
        slope_end = d[idx]
    lhs = slope_end * phi_values(phi_name, 1.0)
    # int_0^{1-lam} rho'(s) phi'(s+lam) ds = sum_e rho'_e [phi(b_e+lam)-phi(a_e+lam)]
    a = knots[:-1]
    b = knots[1:]
    active = a < s_end - 1e-15
    if not np.any(active):
        rhs = 0.0
    else:
        bb = np.minimum(b[active] + lam, 1.0)
        rhs = float(np.sum(d[active] * (phi_values(phi_name, bb) - phi_values(phi_name, a[active] + lam))))
    return lhs - rhs, lhs, rhs


def curvature_measured(profile, phi_name, lam, h=2e-3):
    """Second difference of eps_phi(R_lam rho) in lam (central, step h)."""
    lam = float(lam)
    return float((eta(profile, phi_name, lam + h) - 2.0 * eta(profile, phi_name, lam)
                  + eta(profile, phi_name, lam - h)) / (h * h))


def curvature_table(profile, phi_name, lam_grid, h=2e-3):
    """Predicted vs measured curvature on a lambda grid."""
    rows = []
    for lam in np.asarray(lam_grid, dtype=float):
        pred, lhs, rhs = curvature_predicted(profile, phi_name, lam)
        meas = curvature_measured(profile, phi_name, lam, h=h)
        rows.append(dict(lam=float(lam), predicted=pred, measured=meas,
                         lhs=lhs, rhs=rhs))
    return rows


# ------------------------------------------------------------ classification
def classify_curve(vals, tol=1e-9):
    """Concave / convex / linear / non-monotone from a sampled curve."""
    gains = np.diff(np.asarray(vals, dtype=float))
    if gains.size < 3:
        return "short"
    is_concave = bool(np.all(gains[:-1] >= gains[1:] - tol))
    is_convex = bool(np.all(gains[:-1] <= gains[1:] + tol))
    if is_concave and not is_convex:
        return "concave"
    if is_convex and not is_concave:
        return "convex"
    if is_concave and is_convex:
        return "linear"
    return "non-monotone"


REDUNDANCY_GRID = np.round(np.arange(0.0, 1.0 + 1e-12, 0.01), 4)
REDUNDANCY_GRID_HALF = np.round(np.arange(0.0, 0.5 + 1e-12, 0.01), 4)


def classify_spectrum(profile, phi_name, r_grid=REDUNDANCY_GRID, tol=1e-9):
    vals = redundancy_curve(profile, phi_name, r_grid)
    return classify_curve(vals, tol=tol), vals


# ------------------------------------------------------------ measure tools
def rho_shifted_values(profile, q, r):
    """(R_r rho)(q) for scalar or array q."""
    prof = np.asarray(profile, dtype=float)
    N = prof.size - 1
    knots = np.arange(N + 1) / N
    q = np.asarray(q, dtype=float)
    out = np.interp(q - r, knots, prof, left=1.0, right=0.0)
    out = np.where(q < r, 1.0, out)
    return out


def measure_epsilon_curve(profile, q_nodes, weights, lam_grid):
    """eps(lam) = int (R_lam rho) dmu for a discrete measure sum w_i delta_{q_i}."""
    q_nodes = np.asarray(q_nodes, dtype=float)
    weights = np.asarray(weights, dtype=float)
    out = []
    for lam in np.asarray(lam_grid, dtype=float):
        out.append(float(np.sum(weights * rho_shifted_values(profile, q_nodes, lam))))
    return np.array(out)


def cantor_measure(level=6):
    """Middle-thirds Cantor measure, level-th approximation (3^level atoms)."""
    nodes = np.array([0.5])
    for _ in range(level):
        nodes = np.concatenate([nodes / 3.0, (2.0 + nodes) / 3.0])
    nodes = np.sort(nodes)
    w = np.ones_like(nodes) / nodes.size
    return nodes, w


def density_measure(phi_name, n_atoms=4000):
    """Discrete approximation of the absolutely continuous measure phi(q)dq."""
    edges = np.linspace(0.0, 1.0, n_atoms + 1)
    q = 0.5 * (edges[:-1] + edges[1:])
    w = phi_values(phi_name, q)
    w = w / w.sum()
    return q, w


def concavity_report(vals, tol=1e-9):
    """Return (is_concave, min second difference, list of violating indices)."""
    v = np.asarray(vals, dtype=float)
    gains = np.diff(v)
    d2 = np.diff(gains)
    viol = np.where(d2 > tol)[0]
    return bool(viol.size == 0), float(d2.min()) if d2.size else 0.0, viol
