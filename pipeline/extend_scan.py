"""Extend each inversion scan past |h| = 0.5 A, out to EXT_H, on both sides.

Each side is walked outward from that side's saved unrestrained minimum
(warm-started point to point). If a new point is lower than the old minimum,
an unrestrained minimisation is run from it and the minimum/barrier updated.

Writes results/ext/<method>.json (separate from results/<method>.json, so it is
safe to run while run_method.py is still working). Resumable.

Usage: python extend_scan.py <method> [--threads 1]
"""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
EXT_H = [0.6, 0.7, 0.8, 0.95]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--set-aside", action="store_true", help="extend only the set-aside (excluded) molecules")
    ap.add_argument("--ids", nargs="*", help="extend exactly these molecules (overrides --set-aside)")
    args = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    import torch

    torch.set_num_threads(args.threads)
    from ase import Atoms

    from calculators import FF_METHODS, WORK, get_calculator
    from inversion import EV_TO_KCAL, _push_to, _relax, angle_sum, make_atoms

    import store

    entries = {e["id"]: e for e in json.loads((WORK / "molecules.json").read_text())}
    base = json.loads((HERE / "results" / f"{args.method}.json").read_text())
    out_path = HERE / "results" / "ext" / f"{args.method}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = json.loads(out_path.read_text()) if out_path.exists() else {}

    excl_path = WORK / "excluded.json"  # set aside (locality rule): not extended
    excluded = set(json.loads(excl_path.read_text())) if excl_path.exists() else set()
    shared = None if args.method in FF_METHODS else get_calculator(args.method)
    t_all = time.time()
    for mol_id, r in base.items():
        wanted = (mol_id in args.ids) if args.ids else ((mol_id in excluded) == args.set_aside)
        if not wanted or "error" in r or "unsupported" in r or (mol_id in ext and "error" not in ext[mol_id]):
            continue
        e = entries[mol_id]
        t0 = time.time()
        try:
            calc = shared or get_calculator(args.method, mol_id)
            n, nbrs = e["target"], e["neighbors"]
            atoms = make_atoms(e["elements"], e["coords"], e["charges"])
            # absolute energy of the old global minimum, recovered from a single-point
            probe = atoms.copy()
            probe.set_positions(np.asarray(r["min_pos"]))
            probe.calc = calc
            e_min_abs = probe.get_potential_energy() - min(0.0, min(r["scan_e"])) / EV_TO_KCAL
            sign_min = 1 if r["h_min"] >= 0 else -1
            points = []
            for sign, start_pos in ((sign_min, r["min_pos"]), (-sign_min, r["mirror_pos"])):
                prev = np.asarray(start_pos)
                for h in EXT_H:
                    start = atoms.copy()
                    start.set_positions(_push_to(prev, n, nbrs, sign * h))
                    res = _relax(start, calc, n, nbrs, h0=sign * h)
                    points.append(res)
                    prev = res["pos"]
            lowest = min(points, key=lambda p: p["energy"])
            new_min = None
            if lowest["energy"] < e_min_abs - 1e-5:
                start = atoms.copy()
                start.set_positions(lowest["pos"])
                new_min = _relax(start, calc, n, nbrs)
            e_ref = min(e_min_abs, new_min["energy"] if new_min else np.inf)
            shift = (e_min_abs - e_ref) * EV_TO_KCAL  # >0 if a deeper minimum was found
            out = {
                "ext_h": [p["h"] for p in points],
                "ext_e": [(p["energy"] - e_ref) * EV_TO_KCAL for p in points],
                "shift": shift,
                "converged": all(p["converged"] for p in points),
                "seconds": time.time() - t0,
            }
            if new_min is not None and shift > 1e-3:
                out.update(
                    min_pos=new_min["pos"].tolist(),
                    h_min=new_min["h"],
                    angle_sum_min=angle_sum(new_min["pos"], n, nbrs),
                )
            ext[mol_id] = out
            print(f"{args.method:>14} {mol_id} {e['name'][:28]:28} shift {shift:6.3f} {out['seconds']:6.1f}s", flush=True)
        except Exception:  # noqa: BLE001
            ext[mol_id] = {"error": traceback.format_exc(limit=2)}
            print(f"{args.method:>14} {mol_id} FAILED: {ext[mol_id]['error'].splitlines()[-1]}", flush=True)
        store.update(out_path, mol_id, ext[mol_id])
    print(f"{args.method} ext done in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
