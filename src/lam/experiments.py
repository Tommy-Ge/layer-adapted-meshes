"""Experiments. Each function returns a JSON-serialisable dict; scripts/run_all.py stores them."""

from __future__ import annotations

import numpy as np

from .fd import P1, P2, Problem, nodal_error, solve
from .meshes import MESHES, equidistribute, uniform

# eps = 2^-2, ..., 2^-30 (the usual "eps-uniform" sweep of Farrell, Hegarty, Miller,
# O'Riordan & Shishkin, Robust Computational Techniques for Boundary Layers, 2000).
EPS_EXP = list(range(2, 31))
EPS = [2.0 ** -k for k in EPS_EXP]
PROBLEMS = {"P1": P1, "P2": P2}


def _Ns(lo: int, hi: int) -> list[int]:
    return [2**k for k in range(lo, hi + 1)]


def error_grid(p: Problem, mesh: str, sigma: float, scheme: str, Ns, eps_list=EPS, **mesh_kw):
    """errors[i][j] = nodal error for eps_list[i], Ns[j]."""
    gen = MESHES[mesh]
    return [[nodal_error(gen(N, eps=e, beta=p.beta, sigma=sigma, **mesh_kw), e, p, scheme) for N in Ns]
            for e in eps_list]


def _summary(err, Ns, eps_list=EPS):
    err = np.asarray(err)
    E = err.max(axis=0)
    worst = [eps_list[i] for i in np.argmax(err, axis=0)]
    # Some analyses (e.g. for the Bakhvalov-Shishkin mesh) assume eps <= N^-1; record that max too.
    mask = np.array([[e <= 1.0 / N for N in Ns] for e in eps_list])
    Er = np.where(mask, err, 0.0).max(axis=0)
    return {"E_N": E.tolist(), "worst_eps": worst, "rates": rates(E, Ns),
            "E_N_eps_le_1_over_N": Er.tolist(), "rates_eps_le_1_over_N": rates(Er, Ns)}


def rates(E, Ns) -> dict:
    """Classical rate log2(E^N/E^2N), and the rate measured against N^-1 ln N and N^-2 ln^2 N."""
    E, N = np.asarray(E), np.asarray(Ns, dtype=float)
    r = np.log(E[:-1] / E[1:]) / np.log(N[1:] / N[:-1])
    # E ~ (ln N / N)^p  =>  p = ln(E^N/E^2N) / ln( (ln N/N) / (ln 2N / 2N) )
    lnr = np.log((np.log(N[:-1]) / N[:-1]) / (np.log(N[1:]) / N[1:]))
    r_log = np.log(E[:-1] / E[1:]) / lnr
    return {"p": r.tolist(), "p_lnN": r_log.tolist()}


# ---------------------------------------------------------------------------------------
# E1: upwind on four meshes (the main experiment)
# ---------------------------------------------------------------------------------------
UPWIND_CONFIGS = [
    ("uniform", 1.0),
    ("Shishkin", 1.0),
    ("Bakhvalov-Shishkin", 1.0),
    ("Bakhvalov", 1.0),
    ("Bakhvalov", 2.0),
]


def upwind_tables(lo: int = 6, hi: int = 16, problems=("P1", "P2")) -> dict:
    Ns = _Ns(lo, hi)
    out = {"Ns": Ns, "eps": EPS, "scheme": "upwind", "results": {}}
    for pn in problems:
        p = PROBLEMS[pn]
        for mesh, sigma in UPWIND_CONFIGS:
            err = error_grid(p, mesh, sigma, "upwind", Ns)
            out["results"][f"{pn}|{mesh}|{sigma:g}"] = {"err": err, **_summary(err, Ns)}
    return out


# ---------------------------------------------------------------------------------------
# E2: error as a function of eps for fixed N (where does the uniform mesh fail?)
# ---------------------------------------------------------------------------------------
def error_vs_eps(N: int = 1024, k_hi: int = 30) -> dict:
    eps_list = list(np.logspace(0, -k_hi * np.log10(2), 4 * k_hi + 1)[1:])  # dense sweep
    out = {"N": N, "eps": eps_list, "results": {}}
    for mesh, sigma in UPWIND_CONFIGS:
        gen = MESHES[mesh]
        out["results"][f"{mesh}|{sigma:g}"] = [
            nodal_error(gen(N, eps=e, sigma=sigma), e, P1, "upwind") for e in eps_list]
    return out


# ---------------------------------------------------------------------------------------
# E3: sensitivity to the mesh parameter sigma (upwind, P1)
# ---------------------------------------------------------------------------------------
def sigma_sweep(lo: int = 6, hi: int = 16, sigmas=(1.0, 1.5, 2.0, 3.0)) -> dict:
    Ns = _Ns(lo, hi)
    out = {"Ns": Ns, "sigmas": list(sigmas), "results": {}}
    for mesh in ("Shishkin", "Bakhvalov-Shishkin", "Bakhvalov"):
        for s in sigmas:
            err = error_grid(P1, mesh, s, "upwind", Ns)
            out["results"][f"{mesh}|{s:g}"] = _summary(err, Ns)
    return out


# ---------------------------------------------------------------------------------------
# E4: central differences (formally 2nd order) with sigma = 2
# ---------------------------------------------------------------------------------------
def central_tables(lo: int = 6, hi: int = 14, sigma: float = 2.0) -> dict:
    Ns = _Ns(lo, hi)
    out = {"Ns": Ns, "eps": EPS, "sigma": sigma, "scheme": "central", "results": {}}
    for pn, p in PROBLEMS.items():
        for mesh in MESHES:
            err = error_grid(p, mesh, sigma, "central", Ns)
            out["results"][f"{pn}|{mesh}|{sigma:g}"] = {"err": err, **_summary(err, Ns)}
    return out


# ---------------------------------------------------------------------------------------
# E5: an adaptive mesh with no a priori information: equidistribute arc length of U^N
# ---------------------------------------------------------------------------------------
def arclength_mesh(N: int, eps: float, p: Problem, scheme: str = "upwind",
                   tol: float = 1.05, damp: float = 0.5, maxit: int = 200):
    """De Boor iteration: solve, equidistribute M = sqrt(1 + (D^- U)^2), repeat until
    max_i h_i M_i <= tol * (1/N) sum_i h_i M_i. Uses neither eps nor beta to build the mesh.

    damp: x <- (1 - damp) * x_equidistributed + damp * x. Without damping (damp = 0) the
    iteration can fall into a 2-cycle and never reach tol = 1.05 (seen for P2)."""
    x = uniform(N)
    for it in range(maxit):
        u = solve(x, eps, p, scheme)
        h = np.diff(x)
        M = np.sqrt(1.0 + (np.diff(u) / h) ** 2)
        ratio = float((h * M).max() / ((h * M).sum() / N))
        if ratio <= tol:
            return x, it, ratio
        x = (1.0 - damp) * equidistribute(x, M) + damp * x
    return x, maxit, ratio


def adaptive_tables(lo: int = 6, hi: int = 14, eps_step: int = 1) -> dict:
    Ns = _Ns(lo, hi)
    eps_list = EPS[::eps_step]
    out = {"Ns": Ns, "eps": eps_list, "results": {}}
    for pn, p in PROBLEMS.items():
        err, iters = [], []
        for e in eps_list:
            row, it_row = [], []
            for N in Ns:
                x, it, _ = arclength_mesh(N, e, p)
                row.append(nodal_error(x, e, p, "upwind"))
                it_row.append(it)
            err.append(row)
            iters.append(it_row)
        out["results"][pn] = {"err": err, "iters": iters, **_summary(err, Ns, eps_list),
                              "max_iters": np.max(iters, axis=0).tolist()}
    return out
