import numpy as np
import pytest

from lam import P1, P2, bakhvalov, bakhvalov_shishkin, bisect, nodal_error, shishkin, solve, uniform
from lam.experiments import arclength_mesh
from lam.fd import Problem
from lam.meshes import bakhvalov_alpha, equidistribute, shishkin_tau

EPS_SMALL = [1e-2, 1e-4, 1e-8]


@pytest.mark.parametrize("gen", [uniform, shishkin, bakhvalov_shishkin, bakhvalov])
@pytest.mark.parametrize("eps", [0.5, 1e-3, 1e-12])
def test_meshes_are_valid(gen, eps):
    x = gen(64, eps=eps)
    assert len(x) == 65 and x[0] == 0.0 and x[-1] == 1.0
    assert np.all(np.diff(x) > 0)


def test_shishkin_structure():
    N, eps = 64, 1e-6
    x = shishkin(N, eps)
    tau = shishkin_tau(N, eps)
    assert x[N // 2] == pytest.approx(1 - tau)
    h = np.diff(x)
    assert np.allclose(h[N // 2:], tau / (N // 2))
    assert np.allclose(h[: N // 2], (1 - tau) / (N // 2))


def test_bakhvalov_tangent_condition():
    eps, sigma, q = 1e-4, 1.0, 0.5
    a = sigma * eps
    alpha = bakhvalov_alpha(eps, sigma=sigma, q=q)
    chi = -a * np.log(1 - alpha / q)
    dchi = a / (q - alpha)
    assert chi + dchi * (1 - alpha) == pytest.approx(1.0, abs=1e-10)
    # the mesh is C^1-graded: smallest step at the layer, coarse steps far away
    h = np.diff(bakhvalov(256, eps))
    assert h[-1] < eps and h[0] > 1e-3


def test_bakhvalov_is_uniform_for_large_eps():
    assert np.allclose(bakhvalov(32, eps=0.7), uniform(32))


def test_bakhvalov_shishkin_transition():
    N, eps = 128, 1e-5
    x = bakhvalov_shishkin(N, eps)
    assert 1 - x[N // 2] == pytest.approx(eps * np.log(N))


def test_exact_solution_satisfies_bcs_and_ode():
    for eps in [0.1, 1e-3]:
        assert P1.exact(np.array([0.0, 1.0]), eps) == pytest.approx([0.0, 0.0], abs=1e-14)
        x = np.linspace(0.2, 0.8, 7)
        h = 1e-4 * eps ** 0  # smooth region: finite-difference check of the ODE
        u = lambda s: P1.exact(s, eps)  # noqa: E731
        res = -eps * (u(x + h) - 2 * u(x) + u(x - h)) / h**2 + (u(x + h) - u(x - h)) / (2 * h) - np.exp(x)
        assert np.max(np.abs(res)) < 1e-5


def test_upwind_reproduces_linear_and_constant_data():
    # u = x is not exact here, but for b = 1, c = 0, f = 1 and BCs (0, 1) the exact
    # solution is u = x, which both difference quotients reproduce exactly on any mesh.
    p = Problem("lin", b=lambda x: np.ones_like(x), c=lambda x: np.zeros_like(x),
                f=lambda x: np.ones_like(x), beta=1.0, g0=0.0, g1=1.0)
    x = bakhvalov(50, eps=1e-3)
    for scheme in ("upwind", "central"):
        assert np.allclose(solve(x, 1e-3, p, scheme), x, atol=1e-12)


def test_upwind_first_order_for_large_eps():
    e = [nodal_error(uniform(N), 0.5, P1) for N in (64, 128, 256)]
    assert np.log2(e[0] / e[1]) == pytest.approx(1.0, abs=0.1)


def test_central_second_order_for_large_eps():
    e = [nodal_error(uniform(N), 0.5, P1, "central") for N in (64, 128, 256)]
    assert np.log2(e[1] / e[2]) == pytest.approx(2.0, abs=0.1)


def test_uniform_mesh_is_not_eps_uniform():
    # Worst case over eps (around eps ~ h) does not decrease with N.
    eps_list = np.logspace(-1, -6, 41)
    E = [max(nodal_error(uniform(N), e, P1) for e in eps_list) for N in (64, 256, 1024)]
    assert min(E) > 0.1


@pytest.mark.parametrize("gen", [shishkin, bakhvalov])
def test_layer_adapted_meshes_converge_uniformly(gen):
    for eps in EPS_SMALL:
        e = [nodal_error(gen(N, eps=eps, sigma=2), eps, P1) for N in (256, 1024)]
        assert e[1] < e[0] / 2.5


def test_double_mesh_matches_true_error_order():
    eps, N = 1e-6, 256
    x = bakhvalov(N, eps, sigma=2)
    true = nodal_error(x, eps, P1)
    u = solve(x, eps, P1)
    u2 = solve(bisect(x), eps, P1)
    dm = np.max(np.abs(u - u2[0::2]))
    assert 0.3 < dm / true < 1.0  # first order: estimate ~ half the true error


def test_equidistribute_exact_for_constant_monitor():
    x = bakhvalov(40, eps=1e-3)
    y = equidistribute(x, np.ones(40))
    assert np.allclose(y, uniform(40))


def test_arclength_mesh_resolves_layer_without_eps():
    eps = 1e-8
    x, it, ratio = arclength_mesh(256, eps, P2)
    assert ratio <= 1.05 and it < 100
    assert np.diff(x)[-1] < 1e-6  # the layer is found
    assert nodal_error(x, eps, P2) < 0.05
