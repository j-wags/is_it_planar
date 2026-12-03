"""Merge per-method results into the compact database the web page loads.

Reference answer = REF_METHOD's barrier (AIMNet2) for every molecule; a molecule
is included once the reference method has a result for it. "disputed" marks
molecules where the ML potentials that have finished disagree on planarity.

Usage: python build_db.py [--out ../web/data/molecules.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from calculators import FF_METHODS, ML_METHODS, REF_METHOD, SQM_METHODS, WORK

HERE = Path(__file__).parent
PLANAR_CUTOFF = 0.1  # kcal/mol
MAX_BYTES = 5_000_000  # only a sanity check now that this lives outside anything-goes


def kabsch_align(mobile, ref):
    mobile, ref = np.asarray(mobile), np.asarray(ref)
    mc, rc = mobile.mean(0), ref.mean(0)
    h = (mobile - mc).T @ (ref - rc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1, 1, d]) @ u.T
    return (rot @ (mobile - mc).T).T + rc


def pack(pos, center):
    return [int(round(x * 100)) for x in (np.asarray(pos) - center).ravel()]


def kekule_bonds(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    Chem.Kekulize(m, clearAromaticFlags=True)
    return [[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble())] for b in m.GetBonds()]


def improper(pos, n, nbrs):
    """Improper dihedral nbr0-N-nbr1-nbr2 (central atom second, SMIRNOFF style); 180 deg = planar."""
    p0, p1, p2, p3 = (np.asarray(pos[i]) for i in (nbrs[0], n, nbrs[1], nbrs[2]))
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    return float(np.degrees(np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w))))


def merge_ext(r, x):
    """Fold the extended scan (results/ext) into a method result."""
    if not x or "error" in x:
        return r
    r = dict(r)
    shift = x["shift"]
    pts = sorted(zip(r["scan_h"] + x["ext_h"], [e + shift for e in r["scan_e"]] + x["ext_e"]))
    r["scan_h"], r["scan_e"] = [p[0] for p in pts], [p[1] for p in pts]
    r["barrier"] = r["barrier"] + shift
    r["all_converged"] = r["all_converged"] and x["converged"]
    for k in ("min_pos", "h_min", "angle_sum_min"):
        if k in x:
            r[k] = x[k]
    return r


def merge_replanar(r, x):
    """Lower the planar point if a planar optimization started from the minimum's own
    conformer (results/replanar) found it lower than the scan did (see replanar.py)."""
    if not x or "drop" not in x or x["drop"] <= 1e-3:
        return r
    r = dict(r)
    r["barrier"] = max(0.0, r["barrier"] - x["drop"])
    i0 = min(range(len(r["scan_h"])), key=lambda i: abs(r["scan_h"][i]))
    r["scan_e"] = list(r["scan_e"])
    r["scan_e"][i0] = r["scan_e"][i0] - x["drop"]
    if "planar_pos" in x:  # kept for the reference method only (the game shows only its geometries)
        r["planar_pos"] = x["planar_pos"]
    return r


def method_summary(r, e):
    return {
        "b": round(r["barrier"], 2),
        "p": r["barrier"] < PLANAR_CUTOFF,
        "a": round(r["angle_sum_min"], 1),
        "im": round(improper(r["min_pos"], e["target"], e["neighbors"]), 1),
        "hm": round(r["h_min"], 3),
        "sh": [round(x, 3) for x in r["scan_h"]],
        "se": [round(x, 2) for x in r["scan_e"]],
        "c": r["all_converged"],
    }


PRACTICE_MAX_HEAVY = 7  # practice size class: at most this many heavy atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "web" / "data" / "molecules.json"))
    args = ap.parse_args()

    entries = json.loads((WORK / "molecules.json").read_text())
    # molecules that break the locality rule (work/excluded.json) are the "large" size class
    excl_path = WORK / "excluded.json"
    excluded = set(json.loads(excl_path.read_text())) if excl_path.exists() else set()

    from locality import far_atoms

    def size_class(e):
        if e["id"] in excluded or far_atoms(e["smiles"], e["target"]):
            return "large"
        heavy = sum(x != "H" for x in e["elements"])
        return "practice" if heavy <= PRACTICE_MAX_HEAVY else "intermediate"

    methods = ML_METHODS + SQM_METHODS + FF_METHODS
    results = {}
    for m in methods:
        p = HERE / "results" / f"{m}.json"
        results[m] = json.loads(p.read_text()) if p.exists() else {}
        px = HERE / "results" / "ext" / f"{m}.json"
        ext = json.loads(px.read_text()) if px.exists() else {}
        # unsupported (e.g. neutral-only method on a charged molecule) is treated like no result
        pr = HERE / "results" / "replanar" / f"{m}.json"
        rep = json.loads(pr.read_text()) if pr.exists() else {}
        results[m] = {
            k: merge_replanar(merge_ext(v, ext.get(k)), rep.get(k))
            for k, v in results[m].items()
            if "error" not in v and "unsupported" not in v
        }

    db, skipped = [], []
    for e in entries:
        got = {m: results[m][e["id"]] for m in methods if e["id"] in results[m]}
        if REF_METHOD not in got:
            skipped.append((e["id"], f"no {REF_METHOD} result yet"))
            continue
        ml = [m for m in ML_METHODS if m in got]
        ref_m = REF_METHOD
        ref = got[ref_m]
        ml_votes = {m: got[m]["barrier"] < PLANAR_CUTOFF for m in ml}

        ref_min = np.asarray(ref["min_pos"])
        center = ref_min.mean(0)
        planar = kabsch_align(ref["planar_pos"], ref_min)
        mirror = kabsch_align(ref["mirror_pos"], ref_min)
        start = kabsch_align(e["coords"], ref_min)
        frames = {"start": pack(start, center), "min": pack(ref_min, center), "planar": pack(planar, center), "mirror": pack(mirror, center)}
        ff_geoms = {m: pack(kabsch_align(got[m]["min_pos"], ref_min), center) for m in FF_METHODS if m in got}

        db.append(
            {
                "id": e["id"],
                "name": e["name"],
                "blurb": e["blurb"],
                "sit": e.get("situation", ""),
                "sz": size_class(e),
                "nst": e.get("n_stereo", ""),
                "src": e["source"],
                "smi": e["smiles"],
                "t": e["target"],
                "q": int(sum(e["charges"])),
                "el": e["elements"],
                "bo": kekule_bonds(e["smiles"]),
                "ref": {
                    "m": ref_m,
                    "b": round(ref["barrier"], 2),
                    "p": ref["barrier"] < PLANAR_CUTOFF,
                    "disputed": len(set(ml_votes.values())) > 1,
                },
                "res": {m: method_summary(got[m], e) for m in got},
                "nb": e["neighbors"],
                "xyz": frames,
                "ffxyz": ff_geoms,
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # share of the whole molecule set each method has finished (main scan; extension not counted)
    completed = {m: round(sum(1 for e in entries if e["id"] in results[m]) / len(entries), 4) for m in methods}
    payload = {
        "methods": {"ml": ML_METHODS, "ref": REF_METHOD, "sqm": SQM_METHODS, "ff": FF_METHODS},
        "planar_cutoff": PLANAR_CUTOFF,
        "n_total": len(entries),
        "completed": completed,
        "molecules": db,
    }
    text = json.dumps(payload, separators=(",", ":"))
    tmp = out.with_suffix(".json.tmp")  # atomic replace: a page reload never sees a half-written file
    tmp.write_text(text)
    tmp.replace(out)
    n_planar = sum(d["ref"]["p"] for d in db)
    print(f"{len(db)} molecules ({n_planar} planar, {sum(d['ref']['disputed'] for d in db)} disputed) -> {out}")
    print(f"size {len(text) / 1e3:.0f} kB ({len(text) / max(len(db), 1) / 1e3:.1f} kB/molecule)")
    for s in skipped:
        print("skipped", *s)
    if len(text) > MAX_BYTES:
        print(f"WARNING: over the {MAX_BYTES / 1e6:.0f} MB budget")


if __name__ == "__main__":
    main()
