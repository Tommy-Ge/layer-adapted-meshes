"""Finite differences for  -eps u'' + b(x) u' + c(x) u = f  on (0, 1),  u(0) = g0, u(1) = g1.

Assumes b(x) >= beta > 0 and c(x) >= 0, so the layer is at x = 1.

Schemes on an arbitrary mesh 0 = x_0 < ... < x_N = 1 with h_i = x_i - x_{i-1}:

  D2 u_i = 2/(h_i + h_{i+1}) * [ (u_{i+1} - u_i)/h_{i+1} - (u_i - u_{i-1})/h_i ]
  upwind  : b u'  ~  b_i (u_i - u_{i-1}) / h_i              (b > 0, backward)
  central : b u'  ~  b_i (u_{i+1} - u_{i-1}) / (h_i + h_{i+1})

The upwind matrix is an M-matrix on every mesh, so the scheme is stable
uniformly in eps. The central one is not (it oscillates when b h > 2 eps).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import solve_banded

Fn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Problem:
    name: str
    b: Fn
    c: Fn
    f: Fn
    beta: float  # lower bound for b
    g0: float = 0.0
    g1: float = 0.0
    exact: Callable[[np.ndarray, float], np.ndarray] | None = None  # exact(x, eps)


def assemble(x: np.ndarray, eps: float, p: Problem, scheme: str = "upwind"):
    """Tridiagonal system (banded form ab, rhs) for the interior unknowns u_1..u_{N-1}."""
    h = np.diff(x)
    hl, hr = h[:-1], h[1:]  # h_i, h_{i+1} for interior node i
    xi = x[1:-1]
    bi, ci, fi = p.b(xi) * np.ones_like(xi), p.c(xi) * np.ones_like(xi), p.f(xi) * np.ones_like(xi)
    hbar = 0.5 * (hl + hr)

    lower = -eps / (hl * hbar)  # coefficient of u_{i-1}
    upper = -eps / (hr * hbar)  # coefficient of u_{i+1}
    diag = eps / (hl * hbar) + eps / (hr * hbar) + ci
    if scheme == "upwind":
        lower = lower - bi / hl
        diag = diag + bi / hl
    elif scheme == "central":
        lower = lower - bi / (hl + hr)
        upper = upper + bi / (hl + hr)
    else:
        raise ValueError(f"unknown scheme {scheme!r}")

    rhs = fi.astype(float).copy()
    rhs[0] -= lower[0] * p.g0
    rhs[-1] -= upper[-1] * p.g1

    n = len(xi)
    ab = np.zeros((3, n))
    ab[0, 1:] = upper[:-1]
    ab[1, :] = diag
    ab[2, :-1] = lower[1:]
    return ab, rhs


def solve(x: np.ndarray, eps: float, p: Problem, scheme: str = "upwind") -> np.ndarray:
    """Nodal values U_0..U_N of the discrete solution."""
    ab, rhs = assemble(x, eps, p, scheme)
    u = np.empty(len(x))
    u[0], u[-1] = p.g0, p.g1
    u[1:-1] = solve_banded((1, 1), ab, rhs)
    return u


def bisect(x: np.ndarray) -> np.ndarray:
    """Insert the midpoint of every interval (mesh used by the double-mesh principle)."""
    y = np.empty(2 * len(x) - 1)
    y[0::2] = x
    y[1::2] = 0.5 * (x[:-1] + x[1:])
    return y


def nodal_error(x: np.ndarray, eps: float, p: Problem, scheme: str = "upwind") -> float:
    """max_i |u(x_i) - U_i| if the exact solution is known, else the double-mesh estimate
    max_i |U^N_i - U^{2N}_{2i}| with U^{2N} computed on the bisected mesh."""
    u = solve(x, eps, p, scheme)
    if p.exact is not None:
        return float(np.max(np.abs(u - p.exact(x, eps))))
    u2 = solve(bisect(x), eps, p, scheme)
    return float(np.max(np.abs(u - u2[0::2])))


# --------------------------------------------------------------------------------------
# Test problems
# --------------------------------------------------------------------------------------

def _layer(x: np.ndarray, eps: float) -> np.ndarray:
    """z = (e^{-(1-x)/eps} - e^{-1/eps}) / (1 - e^{-1/eps}):  -eps z'' + z' = 0, z(0)=0, z(1)=1."""
    e1 = np.exp(-1.0 / eps)
    return (np.exp(-(1.0 - x) / eps) - e1) / (1.0 - e1)


def _p1_exact(x: np.ndarray, eps: float) -> np.ndarray:
    # smooth part s = (e^x - 1)/(1 - eps) solves -eps s'' + s' = e^x, s(0) = 0
    return (np.exp(x) - 1.0 - (np.e - 1.0) * _layer(x, eps)) / (1.0 - eps)


P1 = Problem(
    name="P1: -eps u'' + u' = e^x (exact solution, eps < 1)",
    b=lambda x: np.ones_like(x),
    c=lambda x: np.zeros_like(x),
    f=lambda x: np.exp(x),
    beta=1.0,
    exact=_p1_exact,
)

P2 = Problem(
    name="P2: -eps u'' + (1+x) u' + u = e^x (double-mesh error)",
    b=lambda x: 1.0 + x,
    c=lambda x: np.ones_like(x),
    f=lambda x: np.exp(x),
    beta=1.0,
)
