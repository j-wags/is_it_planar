"""Check the planar (h = 0) point of each scan against a planar optimization started
from the molecule's own minimum (and from its mirror minimum).

The scan reaches h = 0 by warm-starting along the scan, and in flexible molecules it can
slide into a different conformer on the way, so E(planar) - E(min) then includes conformer
energy and the barrier is too high. Here the minimum geometry is pushed to h = 0 and relaxed
under the planarity restraint. If that is lower than the scan's planar energy, the barrier
should come down by that much (stored as `drop`, kcal/mol, >= 0).

Writes results/replanar/<method>.json (merged by build_db). Resumable; safe to run in parallel
on disjoint ids.

Usage: python replanar.py <method> [--ids ...]
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--ids", nargs="*")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(1)
    import store
    from calculators import FF_METHODS, WORK, get_calculator
    from inversion import EV_TO_KCAL, _push_to, _relax, make_atoms

    entries = {e["id"]: e for e in json.loads((WORK / "molecules.json").read_text())}
    base = json.loads((HERE / "results" / f"{args.method}.json").read_text())
    out_path = HERE / "results" / "replanar" / f"{args.method}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    shared = None if args.method in FF_METHODS else get_calculator(args.method)
    for mol_id, r in base.items():
        if (args.ids and mol_id not in args.ids) or "barrier" not in r or (mol_id in done and "error" not in done[mol_id]):
            continue
        e = entries[mol_id]
        t0 = time.time()
        try:
            calc = shared or get_calculator(args.method, mol_id)
            n, nbrs = e["target"], e["neighbors"]
            atoms = make_atoms(e["elements"], e["coords"], e["charges"])
            # absolute energies of the scan's planar point and global minimum (single points)
            sp = atoms.copy()
            sp.calc = calc
            sp.set_positions(np.asarray(r["planar_pos"]))
            e_planar = sp.get_potential_energy()
            best = None
            for key in ("min_pos", "mirror_pos"):
                start = atoms.copy()
                start.set_positions(_push_to(np.asarray(r[key]), n, nbrs, 0.0))
                res = _relax(start, calc, n, nbrs, h0=0.0)
                if best is None or res["energy"] < best["energy"]:
                    best = res
            drop = max(0.0, (e_planar - best["energy"]) * EV_TO_KCAL)
            out = {"drop": drop, "converged": best["converged"], "seconds": time.time() - t0}
            if drop > 1e-3:
                out["planar_pos"] = best["pos"].tolist()
            print(f"{args.method:>14} {mol_id} {e['name'][:28]:28} barrier {r['barrier']:7.2f} drop {drop:7.3f} {out['seconds']:6.1f}s", flush=True)
        except Exception:  # noqa: BLE001
            out = {"error": traceback.format_exc(limit=2)}
            print(f"{args.method:>14} {mol_id} FAILED: {out['error'].splitlines()[-1]}", flush=True)
        store.update(out_path, mol_id, out)


if __name__ == "__main__":
    main()
