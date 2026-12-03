"""Meshes on [0, 1] for a problem whose boundary layer sits at x = 1.

Every generator returns a strictly increasing array x_0 = 0 < ... < x_N = 1.
The layer-adapted meshes are first built for a layer at x = 0 (the usual
textbook form, e.g. Linss, *Layer-Adapted Meshes for Reaction-Convection-
Diffusion Problems*, LNM 1985, 2010) and then mirrored, x -> 1 - x.

Parameters shared by the layer-adapted meshes
---------------------------------------------
eps   : the perturbation parameter in  -eps u'' + b u' + c u = f.
beta  : a lower bound b(x) >= beta > 0; the layer decays like exp(-beta(1-x)/eps).
sigma : the "order" parameter. The mesh resolves the layer down to the size
        exp(-sigma * ...) ~ N^{-sigma}; take sigma >= the formal order of the scheme.
q     : the fraction of mesh intervals put inside the layer (default 1/2).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def _mirror(x0: np.ndarray) -> np.ndarray:
    """Turn a mesh graded towards x = 0 into one graded towards x = 1."""
    return (1.0 - x0)[::-1].copy()


def _check_N(N: int, even: bool = False) -> None:
    if N < 2 or (even and N % 2):
        raise ValueError(f"N must be >= 2{' and even' if even else ''}, got {N}")


def uniform(N: int, **_) -> np.ndarray:
    _check_N(N)
    return np.linspace(0.0, 1.0, N + 1)


def shishkin_tau(N: int, eps: float, beta: float = 1.0, sigma: float = 1.0, q: float = 0.5) -> float:
    """Transition point (measured from the layer) of the Shishkin mesh."""
    return min(q, sigma * eps / beta * np.log(N))


def shishkin(N: int, eps: float, beta: float = 1.0, sigma: float = 1.0, q: float = 0.5) -> np.ndarray:
    """Piecewise-uniform Shishkin mesh: qN intervals in [1 - tau, 1], the rest in [0, 1 - tau]."""
    _check_N(N, even=True)
    tau = shishkin_tau(N, eps, beta, sigma, q)
    m = int(round(q * N))
    fine = np.linspace(0.0, tau, m + 1)  # layer part, graded towards 0 before mirroring
    coarse = np.linspace(tau, 1.0, N - m + 1)[1:]
    return _mirror(np.concatenate([fine, coarse]))


def bakhvalov_alpha(eps: float, beta: float = 1.0, sigma: float = 1.0, q: float = 0.5) -> float | None:
    """Tangent point alpha of the Bakhvalov mesh-generating function.

    chi(t) = -(sigma eps / beta) ln(1 - t/q) on [0, alpha], continued by its tangent
    line on [alpha, 1]; alpha solves chi(alpha) + chi'(alpha)(1 - alpha) = 1.
    Returns None when sigma*eps >= q*beta (eps is not small and no layer
    refinement is needed; the caller should use a uniform mesh).
    """
    a = sigma * eps / beta
    if a >= q:
        return None

    def g(t: float) -> float:
        return -a * np.log1p(-t / q) + a / (q - t) * (1.0 - t) - 1.0

    # g(0) = a/q - 1 < 0, g -> +inf as t -> q, and g is increasing.
    hi = q * (1.0 - 1e-15)
    return brentq(g, 0.0, hi, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=500)


def bakhvalov(N: int, eps: float, beta: float = 1.0, sigma: float = 1.0, q: float = 0.5) -> np.ndarray:
    """Bakhvalov mesh x_i = phi(i/N) (mirrored), phi = chi on [0, alpha], tangent line after."""
    _check_N(N)
    alpha = bakhvalov_alpha(eps, beta, sigma, q)
    if alpha is None:
        return uniform(N)
    a = sigma * eps / beta
    t = np.arange(N + 1) / N
    chi_a = -a * np.log1p(-alpha / q)
    dchi_a = a / (q - alpha)
    x0 = np.where(t <= alpha, -a * np.log1p(-np.minimum(t, alpha) / q), chi_a + dchi_a * (t - alpha))
    x0[0], x0[-1] = 0.0, 1.0
    return _mirror(x0)


def bakhvalov_shishkin(N: int, eps: float, beta: float = 1.0, sigma: float = 1.0, q: float = 0.5) -> np.ndarray:
    """Bakhvalov-Shishkin mesh (Linss): same transition point as Shishkin, but the
    layer part is graded by  x = -(sigma eps/beta) ln(1 - (1 - 1/N) t/q),  t in [0, q]."""
    _check_N(N, even=True)
    tau = shishkin_tau(N, eps, beta, sigma, q)
    m = int(round(q * N))
    if tau >= q:  # eps not small: fall back to uniform, as for the Shishkin mesh
        return uniform(N)
    a = sigma * eps / beta
    t = np.arange(m + 1) / N
    fine = -a * np.log1p(-(1.0 - 1.0 / N) * t / q)
    fine[-1] = tau
    coarse = np.linspace(tau, 1.0, N - m + 1)[1:]
    return _mirror(np.concatenate([fine, coarse]))


def equidistribute(x: np.ndarray, cell_monitor: np.ndarray, N: int | None = None) -> np.ndarray:
    """De Boor's algorithm: new mesh that equidistributes a piecewise-constant monitor.

    cell_monitor[i] > 0 is the monitor value on (x[i], x[i+1]). The new nodes y_j
    satisfy  int_{y_{j-1}}^{y_j} M = (1/N) int_0^1 M  exactly for that monitor.
    """
    N = len(x) - 1 if N is None else N
    h = np.diff(x)
    cum = np.concatenate([[0.0], np.cumsum(cell_monitor * h)])
    y = np.interp(np.linspace(0.0, cum[-1], N + 1), cum, x)
    y[0], y[-1] = 0.0, 1.0
    return y


MESHES = {
    "uniform": uniform,
    "Shishkin": shishkin,
    "Bakhvalov-Shishkin": bakhvalov_shishkin,
    "Bakhvalov": bakhvalov,
}
