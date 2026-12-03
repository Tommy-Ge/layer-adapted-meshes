"""Run all experiments and write results/*.json.  Usage: python scripts/run_all.py [--quick]"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from lam import experiments as ex

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def dump(name: str, obj) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, for a smoke test")
    args = ap.parse_args()

    if args.quick:
        cfg = dict(e1=dict(hi=9), e2=dict(N=128), e3=dict(hi=9), e4=dict(hi=9), e5=dict(hi=8, eps_step=4))
    else:
        cfg = dict(e1={}, e2={}, e3={}, e4={}, e5={})

    t0 = time.time()
    steps = [
        ("e1_upwind", ex.upwind_tables, cfg["e1"]),
        ("e2_error_vs_eps", ex.error_vs_eps, cfg["e2"]),
        ("e3_sigma_sweep", ex.sigma_sweep, cfg["e3"]),
        ("e4_central", ex.central_tables, cfg["e4"]),
        ("e5_adaptive", ex.adaptive_tables, cfg["e5"]),
    ]
    for name, fn, kw in steps:
        t = time.time()
        dump(name, fn(**kw))
        print(f"{name}: {time.time() - t:.1f}s", flush=True)
    dump("meta", {"quick": args.quick, "python": platform.python_version(),
                  "machine": platform.machine(), "seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
