"""Run the inversion profile for one method over the molecule set.

Results go to results/<method>.json, which is updated after every molecule so
an interrupted run can be resumed (molecules already done are skipped).

Usage: python run_method.py <method> [--ids c000 c003 ...] [--threads 1]
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

RESULTS = Path(__file__).parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)

    import torch

    torch.set_num_threads(args.threads)
    from calculators import FF_METHODS, NEUTRAL_ONLY, WORK, get_calculator
    from inversion import inversion_profile

    import store

    entries = json.loads((WORK / "molecules.json").read_text())
    if args.ids:
        entries = [e for e in entries if e["id"] in args.ids]

    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"{args.method}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    shared_calc = None if args.method in FF_METHODS else get_calculator(args.method)
    t_all = time.time()
    for e in entries:
        if e["id"] in results and "error" not in results[e["id"]]:
            continue
        if args.method in NEUTRAL_ONLY and sum(e["charges"]) != 0:
            results[e["id"]] = {"unsupported": f"net charge {sum(e['charges']):+d}"}
            print(f"{args.method:>14} {e['id']} unsupported (charged)", flush=True)
            store.update(out_path, e["id"], results[e["id"]])
            continue
        t0 = time.time()
        try:
            calc = shared_calc or get_calculator(args.method, e["id"])
            r = inversion_profile(e["elements"], e["coords"], e["target"], e["neighbors"], calc, e["charges"])
            r["seconds"] = time.time() - t0
            print(
                f"{args.method:>14} {e['id']} {e['name'][:28]:28} barrier {r['barrier']:6.2f} "
                f"h_min {r['h_min']:+.3f} conv {r['all_converged']} steps {r['total_steps']:4d} {r['seconds']:6.1f}s",
                flush=True,
            )
        except Exception:  # noqa: BLE001
            r = {"error": traceback.format_exc(limit=2)}
            print(f"{args.method:>14} {e['id']} FAILED: {r['error'].splitlines()[-1]}", flush=True)
        results[e["id"]] = r
        store.update(out_path, e["id"], r)
    print(f"{args.method} done in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
