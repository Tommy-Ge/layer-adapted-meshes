"""Make figures/*.png and results/tables.md from results/*.json.  Usage: python scripts/report.py"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lam import P1, P2, MESHES, solve  # noqa: E402
from lam.experiments import arclength_mesh, rates  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"

INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
# Fixed categorical order (one hue per mesh, never re-assigned between figures).
COLOR = {
    "uniform": "#257de0",
    "Shishkin": "#f47230",
    "Bakhvalov-Shishkin": "#00b894",
    "Bakhvalov": "#6a4ce2",
    "Bakhvalov σ=2": "#ee7fac",
    "arc-length adaptive": "#008a17",
    "uniform, central": "#ec4647",
}
MARK = {"uniform": "o", "Shishkin": "s", "Bakhvalov-Shishkin": "^", "Bakhvalov": "D",
        "Bakhvalov σ=2": "v", "arc-length adaptive": "P"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 5, "savefig.dpi": 160, "savefig.bbox": "tight",
})


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


def label(mesh, sigma):
    if mesh == "Bakhvalov" and float(sigma) == 2:
        return "Bakhvalov σ=2"
    return mesh


def ref_lines(ax, Ns, E_anchor, kinds):
    N = np.asarray(Ns, float)
    for kind, ls in kinds:
        if kind == "1/N":
            y, t = 1 / N, "$N^{-1}$"
        elif kind == "lnN/N":
            y, t = np.log(N) / N, "$N^{-1}\\ln N$"
        elif kind == "1/N2":
            y, t = 1 / N**2, "$N^{-2}$"
        else:
            y, t = (np.log(N) / N) ** 2, "$N^{-2}\\ln^2 N$"
        y = y / y[0] * E_anchor
        ax.plot(N, y, ls=ls, color=INK2, lw=1, zorder=1)
        ax.annotate(t, (N[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                    color=INK2, fontsize=8, va="center")


# ---------------------------------------------------------------------------------------
def fig_meshes():
    N, eps = 64, 1e-6
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    t = np.arange(N + 1) / N
    for mesh, sigma in [("uniform", 1), ("Shishkin", 1), ("Bakhvalov-Shishkin", 1), ("Bakhvalov", 1)]:
        x = MESHES[mesh](N, eps=eps, sigma=sigma)
        d = np.maximum(1 - x, 1e-12)
        ax.semilogy(t[:-1], d[:-1], marker=MARK[mesh], ms=3.5, color=COLOR[mesh], label=mesh)
    ax.axhline(eps, color=INK2, lw=1, ls=":")
    ax.annotate("ε", (0.0, eps), xytext=(2, 3), textcoords="offset points", color=INK2)
    ax.set_xlabel("$i/N$")
    ax.set_ylabel("distance to the layer  $1-x_i$")
    ax.set_title(f"Mesh-generating functions, N = {N}, ε = 1e-6", color=INK, fontsize=10)
    ax.legend(loc="center right", fontsize=8)
    fig.savefig(FIG / "fig0_meshes.png")
    plt.close(fig)


def fig_solutions():
    eps, N = 1e-3, 32
    xf = np.linspace(0, 1, 4001)
    xf = np.union1d(xf, 1 - np.geomspace(1e-7, 0.05, 2000))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6))
    cases = [("uniform", "central", "uniform, central", "--"),
             ("uniform", "upwind", "uniform, upwind", "-"),
             ("Shishkin", "upwind", "Shishkin, upwind", "-"),
             ("Bakhvalov", "upwind", "Bakhvalov, upwind", "-")]
    for ax, (lo, hi) in zip(axs, [(0, 1), (0.97, 1)]):
        ax.plot(xf, P1.exact(xf, eps), color=INK, lw=1.2, label="exact")
        for mesh, scheme, lab, ls in cases:
            x = MESHES[mesh](N, eps=eps)
            u = solve(x, eps, P1, scheme)
            c = COLOR["uniform, central"] if scheme == "central" else COLOR[mesh]
            ax.plot(x, u, ls=ls, marker=MARK[mesh], ms=4, color=c, lw=1.4, label=lab)
        ax.set_xlim(lo, hi)
        ax.set_xlabel("x")
    axs[0].set_ylim(-1.5, 3.5)
    axs[0].set_title(f"P1, ε = 1e-3, N = {N}", color=INK, fontsize=10)
    axs[1].set_title("zoom into the layer", color=INK, fontsize=10)
    axs[1].set_ylim(-1.5, 3.5)
    axs[0].legend(fontsize=8, loc="upper left")
    fig.savefig(FIG / "fig1_solutions.png")
    plt.close(fig)


def fig_upwind(d):
    Ns = d["Ns"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, pn in zip(axs, ["P1", "P2"]):
        for key, r in d["results"].items():
            p, mesh, sigma = key.split("|")
            if p != pn:
                continue
            lab = label(mesh, sigma)
            ax.loglog(Ns, r["E_N"], marker=MARK[lab], color=COLOR[lab], label=lab)
            if mesh == "Bakhvalov-Shishkin":
                ax.loglog(Ns, r["E_N_eps_le_1_over_N"], marker=MARK[lab], color=COLOR[lab], ls="--",
                          mfc="white", label=f"{lab}, ε ≤ 1/N only")
        anchor = d["results"][f"{pn}|Bakhvalov|2"]["E_N"][0]
        ref_lines(ax, Ns, anchor * 1.6, [("1/N", "--"), ("lnN/N", ":")])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N")
        ax.set_title(f"{pn}, upwind: $E^N=\\max_\\varepsilon\\|u-U^N\\|_\\infty$"
                     + (" (double mesh)" if pn == "P2" else ""), color=INK, fontsize=10)
    axs[0].set_ylabel("ε-uniform nodal error")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.savefig(FIG / "fig2_upwind_uniform_error.png")
    plt.close(fig)


def fig_error_vs_eps(d):
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    for key, errs in d["results"].items():
        mesh, sigma = key.split("|")
        lab = label(mesh, sigma)
        ax.loglog(d["eps"], errs, color=COLOR[lab], label=lab)
    ax.axvline(1 / d["N"], color=INK2, lw=1, ls=":")
    ax.annotate("ε = 1/N", (1 / d["N"], 3e-4), xytext=(4, 0), textcoords="offset points", color=INK2, fontsize=8)
    ax.set_xlabel("ε")
    ax.set_ylabel("$\\|u-U^N\\|_\\infty$ at the nodes")
    ax.set_title(f"P1, upwind, N = {d['N']}", color=INK, fontsize=10)
    ax.invert_xaxis()
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(FIG / "fig3_error_vs_eps.png")
    plt.close(fig)


def fig_sigma(d):
    Ns = d["Ns"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    shades = {1.0: "-", 1.5: "--", 2.0: "-.", 3.0: ":"}
    for ax, mesh in zip(axs, ["Shishkin", "Bakhvalov-Shishkin", "Bakhvalov"]):
        for s in d["sigmas"]:
            r = d["results"][f"{mesh}|{s:g}"]
            ax.loglog(Ns, r["E_N"], ls=shades[s], color=COLOR[mesh], label=f"σ = {s:g}")
        ax.set_xscale("log", base=2)
        ax.set_title(mesh, color=INK, fontsize=10)
        ax.set_xlabel("N")
        ax.legend(fontsize=8, loc="lower left")
    axs[0].set_ylabel("$E^N$ (P1, upwind)")
    fig.savefig(FIG / "fig4_sigma_sweep.png")
    plt.close(fig)


def fig_central(d):
    Ns = d["Ns"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, pn in zip(axs, ["P1", "P2"]):
        for mesh in ["Shishkin", "Bakhvalov-Shishkin", "Bakhvalov"]:
            r = d["results"][f"{pn}|{mesh}|2"]
            ax.loglog(Ns, r["E_N"], marker=MARK[mesh], color=COLOR[mesh], label=f"{mesh}, all ε")
            if mesh == "Bakhvalov-Shishkin":
                ax.loglog(Ns, r["E_N_eps_le_1_over_N"], marker=MARK[mesh], color=COLOR[mesh],
                          ls="--", mfc="white", label=f"{mesh}, ε ≤ 1/N")
        anchor = d["results"][f"{pn}|Bakhvalov|2"]["E_N"][0]
        ref_lines(ax, Ns, anchor * 3, [("1/N2", "--"), ("lnN/N2", ":")])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N")
        ax.set_title(f"{pn}, central differences, σ = 2", color=INK, fontsize=10)
    axs[0].set_ylabel("ε-uniform nodal error")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.savefig(FIG / "fig5_central.png")
    plt.close(fig)


def fig_adaptive(d, up):
    Ns = d["Ns"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axs[0]
    for pn, ls in [("P1", "-"), ("P2", "--")]:
        ax.loglog(Ns, d["results"][pn]["E_N"], ls=ls, marker=MARK["arc-length adaptive"],
                  color=COLOR["arc-length adaptive"], label=f"arc-length adaptive, {pn}")
        for mesh in ["Shishkin", "Bakhvalov"]:
            r = up["results"][f"{pn}|{mesh}|1"]
            n = len(Ns)
            ax.loglog(up["Ns"][:n], r["E_N"][:n], ls=ls, marker=MARK[mesh], color=COLOR[mesh],
                      label=f"{mesh} σ=1, {pn}")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N")
    ax.set_ylabel("ε-uniform nodal error (upwind)")
    ax.set_title("A posteriori mesh vs a priori meshes", color=INK, fontsize=10)
    ax.legend(fontsize=7, loc="lower left", ncol=1)

    ax = axs[1]
    N, eps = 64, 1e-6
    t = np.arange(N + 1) / N
    x, it, _ = arclength_mesh(N, eps, P1)
    for lab, xx in [("arc-length adaptive", x), ("Bakhvalov", MESHES["Bakhvalov"](N, eps=eps)),
                    ("Shishkin", MESHES["Shishkin"](N, eps=eps))]:
        ax.semilogy(t[:-1], (1 - xx)[:-1], marker=MARK[lab], ms=3.5, color=COLOR[lab], label=lab)
    ax.set_xlabel("$i/N$")
    ax.set_ylabel("$1-x_i$")
    ax.set_title(f"Meshes, N = {N}, ε = 1e-6 ({it} de Boor iterations)", color=INK, fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(FIG / "fig6_adaptive.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
def fmt(v):
    return f"{v:.2e}"


def fhmos_table(r, Ns, eps, show_k=(2, 6, 10, 14, 18, 22, 26, 30), cols=None):
    cols = cols or list(range(len(Ns)))
    head = "| ε \\ N | " + " | ".join(str(Ns[j]) for j in cols) + " |"
    lines = [head, "|" + "---|" * (len(cols) + 1)]
    if "err" in r:
        for i, e in enumerate(eps):
            k = round(-np.log2(e))
            if k in show_k:
                lines.append(f"| 2^-{k} | " + " | ".join(fmt(r["err"][i][j]) for j in cols) + " |")
    lines.append("| **E^N** | " + " | ".join(f"**{fmt(r['E_N'][j])}**" for j in cols) + " |")
    # rates between the displayed columns (so they stay correct when columns are skipped)
    rr = rates([r["E_N"][j] for j in cols], [Ns[j] for j in cols])
    p, pl = rr["p"], rr["p_lnN"]
    lines.append("| p^N | " + " | ".join(f"{p[j]:.2f}" if j < len(p) else "" for j in range(len(cols))) + " |")
    lines.append("| p^N vs N⁻¹lnN | " + " | ".join(f"{pl[j]:.2f}" if j < len(pl) else "" for j in range(len(cols))) + " |")
    return "\n".join(lines)


def tables(up, sw, ce, ad):
    out = ["# Tables (generated by scripts/report.py)\n",
           "Nodal maximum errors. Rows: selected ε = 2^-k (the maximum E^N is over all k = 2..30). ",
           "p^N = log(E^N / E^M) / log(M/N) between neighbouring columns. The last row measures the rate against N⁻¹ln N, so it tends to 1 ",
           "for an O(N⁻¹ ln N) method and exceeds 1 for an O(N⁻¹) method.\n"]
    Ns = up["Ns"]
    cols = list(range(0, len(Ns), 2))
    for pn in ["P1", "P2"]:
        out.append(f"\n## E1 upwind, {pn}\n")
        for key, r in up["results"].items():
            p, mesh, sigma = key.split("|")
            if p == pn:
                out.append(f"\n### {mesh}, σ = {sigma}\n")
                out.append(fhmos_table(r, Ns, up["eps"], cols=cols))
    out.append("\n\n## E3 σ sweep (P1, upwind): E^N and p^N\n")
    head = "| mesh | σ | " + " | ".join(f"E^{N}" for N in sw["Ns"][::2]) + " | p^N (last) |"
    out += [head, "|" + "---|" * (len(sw["Ns"][::2]) + 3)]
    for key, r in sw["results"].items():
        mesh, s = key.split("|")
        out.append(f"| {mesh} | {s} | " + " | ".join(fmt(v) for v in r["E_N"][::2]) + f" | {r['rates']['p'][-1]:.2f} |")
    for pn in ["P1", "P2"]:
        out.append(f"\n\n## E4 central differences, σ = 2, {pn}\n")
        for mesh in MESHES:
            r = ce["results"][f"{pn}|{mesh}|2"]
            out.append(f"\n### {mesh}\n")
            out.append(fhmos_table(r, ce["Ns"], ce["eps"]))
            if mesh == "Bakhvalov-Shishkin":
                out.append("\nRestricted to ε ≤ 1/N:\n")
                out.append(fhmos_table({"E_N": r["E_N_eps_le_1_over_N"]}, ce["Ns"], ce["eps"]))
    out.append("\n\n## E5 arc-length adaptive mesh, upwind\n")
    for pn in ["P1", "P2"]:
        r = ad["results"][pn]
        out.append(f"\n### {pn}\n")
        out.append(fhmos_table(r, ad["Ns"], ad["eps"]))
        out.append("\nmax de Boor iterations over ε: " + ", ".join(
            f"N={N}: {k}" for N, k in zip(ad["Ns"], r["max_iters"])))
    (RES / "tables.md").write_text("\n".join(out) + "\n")


def main():
    FIG.mkdir(exist_ok=True)
    up, ev, sw, ce, ad = (load(n) for n in
                          ["e1_upwind", "e2_error_vs_eps", "e3_sigma_sweep", "e4_central", "e5_adaptive"])
    fig_meshes()
    fig_solutions()
    fig_upwind(up)
    fig_error_vs_eps(ev)
    fig_sigma(sw)
    fig_central(ce)
    fig_adaptive(ad, up)
    tables(up, sw, ce, ad)
    print("wrote figures/ and results/tables.md")


if __name__ == "__main__":
    main()
