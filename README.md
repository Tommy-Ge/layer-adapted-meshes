# layer-adapted-meshes: finite differences for singularly perturbed convection–diffusion

A small, fully reproducible study of the model problem

$$-\varepsilon u'' + b(x)\,u' + c(x)\,u = f \ \text{ on } (0,1),\qquad u(0)=u(1)=0,\qquad b\ge\beta>0,\ c\ge 0,$$

whose solution has an exponential boundary layer of width $O(\varepsilon)$ at $x=1$. I solve it with upwind and central finite differences on a uniform mesh, a Shishkin mesh, a Bakhvalov–Shishkin mesh, a Bakhvalov mesh, and an adaptive mesh built by de Boor's equidistribution algorithm. Then I measure **ε-uniform** convergence in the sense of Farrell, Hegarty, Miller, O'Riordan & Shishkin:

$$E^N=\max_{\varepsilon\in\{2^{-2},\dots,2^{-30}\}}\ \max_i |u(x_i)-U^N_i|,\qquad p^N=\log_2(E^N/E^{2N}).$$

Everything runs on a laptop CPU in about 5 seconds (`make all`). N goes up to 65 536 and ε down to 2⁻³⁰ ≈ 10⁻⁹.

## Main results

| Claim | Verdict | Evidence |
|---|---|---|
| The uniform mesh is not ε-uniform | ✅ With upwind, E^N = 0.34 for every N from 64 to 65 536, and p^N = 0.00. The worst ε is always ε ≈ 1/(2N). With central differences the scheme oscillates, and E^N reaches 10⁵ | E1, E2, E4, Fig 1–3 |
| Shishkin + upwind is almost first order uniformly in ε, O(N⁻¹ ln N) | ✅ p^N rises slowly from 0.81 to 0.91. Measured against N⁻¹ln N the rate is **1.00 ± 0.01** for N ≥ 1024 on both problems | E1, Fig 2 |
| Bakhvalov + upwind is first order, O(N⁻¹), without the ln N | ✅ for σ ≥ 1.5: p^N = 1.00 and E^N is 2.8× smaller than Shishkin at N = 65 536 (P1, σ = 2). ⚠️ At the borderline σ = 1 with b ≡ β, P1 shows the same N⁻¹ ln N behaviour as Shishkin over the whole tested range | E1, E3, Fig 2, 4 |
| Central differences on layer-adapted meshes: Shishkin O(N⁻² ln² N), Bakhvalov O(N⁻²) (σ = 2) | ✅ For Shishkin, p^N ≈ 1.6 to 1.8, which is **2.00** against N⁻¹ln N. For Bakhvalov, p^N = 2.00. At N = 16 384 the Bakhvalov error is 6.0 × 10⁻⁹ (P2) | E4, Fig 5 |
| An a posteriori mesh (arc-length equidistribution of U^N) is ε-uniform without knowing ε or β | ✅ The error is ε-uniform with rate ≈ N⁻¹ ln N in this range, and the mesh grading matches the Bakhvalov mesh (Fig 6) | E5 |

Things that did **not** go the way the textbook summary suggests. I report them as observed:

1. **"Bakhvalov is better than Shishkin" depends on σ.** On P1, where b ≡ β = 1 so the layer is exactly as steep as the mesh assumes, the Bakhvalov mesh with σ = 1 has a *larger* error than Shishkin σ = 1 at every N ≤ 65 536 (2.8e-4 vs 1.1e-4). Its rate measured against N⁻¹ln N is 1.01. With σ = 1.5, 2 or 3 the N⁻¹ rate appears immediately. On P2, where b(1) = 2 > β, σ = 1 already gives a clean N⁻¹. So σ = 1 seems to be a borderline case for upwinding on the Bakhvalov mesh.
2. **The Bakhvalov–Shishkin mesh needs ε ≲ N⁻¹.** Its last layer interval has length ≈ σε ln 3/β, *independent of N*. When ε is moderately small but ε ≫ 1/N (e.g. ε = 2⁻⁶, N = 16 384), that one interval limits the accuracy and E^N stalls (dashed lines in Fig 2 and 5). This is consistent with the standing assumption ε ≤ N⁻¹ in the analysis of that mesh. If the maximum is taken only over ε ≤ 1/N, it behaves as predicted: O(N⁻¹) with upwind on P2, and O(N⁻²) with central differences.
3. **Nodal error on a uniform mesh is small for ε ≪ h.** For ε = 2⁻³⁰ the uniform upwind nodal error is 9e-5 at N = 65 536, because the whole layer falls between the last two nodes. The failure is concentrated at ε ≈ h (Fig 3). That is exactly why ε-uniform statements need the maximum over ε. Between the nodes, the piecewise-linear interpolant still misses the layer completely.
4. **De Boor's iteration needs damping.** Undamped equidistribution can fall into a 2-cycle on P2 and never reach the stopping ratio 1.05 (100 iterations). With the damping x ← ½(x + x_new) it always stops, after at most 59 solves.

## Problems and schemes

* **P1**: −εu″ + u′ = eˣ. Its exact solution is $u=\big(e^x-1-(e-1)\,\frac{e^{-(1-x)/\varepsilon}-e^{-1/\varepsilon}}{1-e^{-1/\varepsilon}}\big)/(1-\varepsilon)$.
* **P2**: −εu″ + (1+x)u′ + u = eˣ, which has variable coefficients and no closed form. Its error is estimated with the **double-mesh principle** $\max_i|U^N_i-U^{2N}_{2i}|$, where U^{2N} is computed on the bisected mesh.
* **Upwind**: $-\varepsilon D^+D^-U_i + b_i D^-U_i + c_iU_i = f_i$ on non-uniform meshes. This gives an M-matrix on every mesh, so the scheme is stable uniformly in ε.
* **Central**: $b_i (U_{i+1}-U_{i-1})/(h_i+h_{i+1})$. This is not an M-matrix when $b h > 2\varepsilon$.

## Meshes ([`src/lam/meshes.py`](src/lam/meshes.py))

All meshes put qN = N/2 intervals in the layer.

| Mesh | Layer part (distance s = 1 − x from the layer) |
|---|---|
| Shishkin | uniform on [0, τ], with τ = min(½, σ ε/β · ln N) |
| Bakhvalov–Shishkin | s = −(σε/β) ln(1 − 2(1 − N⁻¹) t), t ∈ [0, ½], with the same τ |
| Bakhvalov | s = χ(t) = −(σε/β) ln(1 − t/q) up to the tangent point α, followed by the tangent line through (1, 1). α solves χ(α) + χ′(α)(1 − α) = 1 (Brent's method) |
| arc-length adaptive | de Boor equidistribution of $M=\sqrt{1+(D^-U)^2}$ from the current discrete solution. It uses no ε and no β |

![meshes](figures/fig0_meshes.png)

The Bakhvalov mesh equidistributes the monitor $\max\{1,\ K\varepsilon^{-1}e^{-\beta(1-x)/(\sigma\varepsilon)}\}$. The arc-length mesh finds almost the same grading from U^N alone (Fig 6, right). This is the 1D picture behind generating layer-adapted meshes from a **mesh PDE / equidistribution principle** (R. Hill & N. Madden, *Generating layer-adapted meshes using mesh partial differential equations*, NMTMA 14(3), 2021, 559–588). In 2D that approach can produce Bakhvalov-type meshes that are not tensor products.

## Figures

**Fig 1.** Solutions for ε = 10⁻³, N = 32. Central differences on a uniform mesh oscillate. Upwind on a uniform mesh is stable but smears the layer into one cell. Both layer-adapted meshes resolve the layer.
![solutions](figures/fig1_solutions.png)

**Fig 2.** The main result: the ε-uniform error E^N against N for upwind differences.
![upwind](figures/fig2_upwind_uniform_error.png)

**Fig 3.** Error against ε at N = 1024. The uniform mesh fails near ε ≈ 1/N. The layer-adapted meshes are flat in ε.
![eps](figures/fig3_error_vs_eps.png)

**Fig 4.** Sensitivity to the mesh parameter σ (P1, upwind).
![sigma](figures/fig4_sigma_sweep.png)

**Fig 5.** Central differences with σ = 2. Shishkin is ≈ N⁻² ln² N and Bakhvalov is N⁻². For the Bakhvalov–Shishkin mesh, the solid line is the max over all ε and the dashed line the max over ε ≤ 1/N.
![central](figures/fig5_central.png)

**Fig 6.** The adaptive mesh compared with the a priori meshes.
![adaptive](figures/fig6_adaptive.png)

All full tables are in [`results/tables.md`](results/tables.md), and the raw data is in `results/*.json`.

## Selected numbers (E^N, upwind)

| Mesh | P1, N = 1024 | P1, N = 65 536 | last p^N | p^N vs N⁻¹ ln N | P2, N = 65 536 |
|---|---|---|---|---|---|
| uniform | 3.40e-01 | 3.40e-01 | 0.00 | 0.00 | 7.64e-02 |
| Shishkin, σ = 1 | 4.30e-03 | 1.07e-04 | 0.91 | 1.00 | 5.35e-05 |
| Bakhvalov–Shishkin, σ = 1 (ε ≤ 1/N) | 1.12e-02 | 2.77e-04 | 0.91 | 1.00 | 1.31e-05 |
| Bakhvalov, σ = 1 | 1.17e-02 | 2.83e-04 | 0.91 | 1.01 | 1.31e-05 |
| Bakhvalov, σ = 2 | 2.45e-03 | 3.84e-05 | 1.00 | 1.10 | 1.48e-05 |

## Reproduce

```bash
make setup   # uv venv (Python 3.12) + editable install
make all     # pytest (26 tests) -> scripts/run_all.py -> scripts/report.py
```

Code layout: [`src/lam/meshes.py`](src/lam/meshes.py) builds the meshes. [`src/lam/fd.py`](src/lam/fd.py) holds the schemes, the tridiagonal solve, the test problems and the double-mesh estimate. [`src/lam/experiments.py`](src/lam/experiments.py) runs E1–E5, and [`scripts/report.py`](scripts/report.py) makes the figures and tables.

## References

* T. Linß, *Layer-Adapted Meshes for Reaction-Convection-Diffusion Problems*, LNM 1985, Springer, 2010.
* P. A. Farrell, A. F. Hegarty, J. J. H. Miller, E. O'Riordan, G. I. Shishkin, *Robust Computational Techniques for Boundary Layers*, Chapman & Hall/CRC, 2000.
* H.-G. Roos, M. Stynes, L. Tobiska, *Robust Numerical Methods for Singularly Perturbed Differential Equations*, 2nd ed., Springer, 2008.
* R. Hill, N. Madden, *Generating layer-adapted meshes using mesh partial differential equations*, Numer. Math. Theor. Meth. Appl. 14(3), 2021, 559–588.
