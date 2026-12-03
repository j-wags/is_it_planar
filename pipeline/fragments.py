"""Small molecules with trivalent N in diverse chemical situations.

Two sources, pooled and then picked for diversity:
 1. fragments: every eligible N in MiniDrugBank, cut out with its local environment
    (FRAG_RADIUS bonds, plus its conjugated system and the substituent groups on it,
    plus any small ring it touches), broken single bonds capped with H;
 2. combinatorial N(R1)(R2)(R3) from substituents of varied electronic character,
    plus N-substituted small-ring amines.
Every candidate must pass the locality rule (locality.py) and is labelled with the
chemical situation of its N. Selection is round-robin over situations, MaxMin-diverse
(Morgan fingerprints) within each.

Also writes work/excluded.json: existing molecules that break the locality rule (set
aside: their results are kept, but they are not computed further or used in the game).

Usage: python fragments.py [--n 120] [--seed 11]
"""

import argparse
import json
import random
from collections import defaultdict
from itertools import combinations_with_replacement

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.SimDivFilters import rdSimDivPickers

from locality import far_atoms, local_atoms
from molecules import ALLOWED, WORK, build_entry, eligible_n, read_with_inferred_charges

FRAG_RADIUS = 3
MAX_HEAVY = 14

# ---- chemical situation of the target N (first match wins) ----
SITUATIONS = [
    ("N-nitroso / N-nitro", "[NX3:1][N]=O"),
    ("N-nitro", "[NX3:1][N+](=O)[O-]"),
    ("N-halo", "[NX3:1][F,Cl,Br,I]"),
    ("hydroxylamine / alkoxyamine", "[NX3:1][OX2]"),
    ("hydrazine / hydrazide", "[NX3:1][NX3]"),
    ("sulfonamide", "[NX3:1][SX4](=O)=O"),
    ("sulfinamide / sulfenamide", "[NX3:1][SX2,SX3]"),
    ("urea", "[NX3:1]C(=O)[NX3]"),
    ("carbamate", "[NX3:1]C(=O)[OX2]"),
    ("thioamide / thiourea", "[NX3:1]C=S"),
    ("amide", "[NX3:1]C=O"),
    ("amidine / guanidine", "[NX3:1]C=[NX2]"),
    ("cyanamide", "[NX3:1]C#N"),
    ("aromatic N (pyrrole-type)", "[nX3:1]"),
    ("N-heteroaryl amine", "[NX3:1]c:n"),
    ("aniline", "[NX3:1]c"),
    ("enamine / ynamine", "[NX3:1][CX3]=[CX3,CX2]"),
    ("ynamine", "[NX3:1]C#C"),
    ("aziridine / azetidine", "[NX3;r3,r4:1]"),
    ("N-CF3 / fluoroalkyl", "[NX3:1]C(F)"),
    ("alkyl amine", "[NX3:1]"),
]
SIT_PATTERNS = [(name, Chem.MolFromSmarts(s)) for name, s in SITUATIONS]


def situation(mol, n):
    for name, patt in SIT_PATTERNS:
        for match in mol.GetSubstructMatches(patt):
            if match[0] == n:
                return name
    return "other"


# ---- source 1: fragments of drug molecules ----
def fragment_around(mol, n, radius=FRAG_RADIUS):
    """Cut atom n out with its local environment; cap broken single bonds with H."""
    keep = local_atoms(mol, n, max_bonds=radius)
    ri = mol.GetRingInfo()
    changed = True
    while changed:
        changed = False
        for ring in ri.AtomRings():  # don't half-cut small rings the fragment touches
            if len(ring) <= 7 and keep & set(ring) and not set(ring) <= keep:
                keep |= set(ring)
                changed = True
        for b in mol.GetBonds():  # only single bonds may be cut
            a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (a in keep) != (c in keep) and b.GetBondType() != Chem.BondType.SINGLE:
                keep |= {a, c}
                changed = True
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(n).SetAtomMapNum(1)
    for a in mol.GetAtoms():
        if a.GetIdx() not in keep:
            continue
        cut = [nb.GetIdx() for nb in a.GetNeighbors() if nb.GetIdx() not in keep]
        if not cut:
            continue
        # H caps are fine on C/N/O and divalent S; a hypervalent or charged atom
        # (sulfone S, ammonium N, ...) gets a methyl cap so it stays a sane group
        if (a.GetSymbol() == "S" and a.GetDegree() > 2) or a.GetFormalCharge() != 0:
            for _ in cut:
                c = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(a.GetIdx(), c, Chem.BondType.SINGLE)
        else:
            rw.GetAtomWithIdx(a.GetIdx()).SetNumExplicitHs(a.GetTotalNumHs() + len(cut))
            rw.GetAtomWithIdx(a.GetIdx()).SetNoImplicit(True)
    for idx in sorted(set(range(mol.GetNumAtoms())) - keep, reverse=True):
        rw.RemoveAtom(idx)
    frag = rw.GetMol()
    Chem.SanitizeMol(frag)
    return Chem.MolFromSmiles(Chem.MolToSmiles(frag))


def drug_fragments():
    from openff.toolkit.utils import get_data_file_path

    out = []
    for mol in read_with_inferred_charges(get_data_file_path("molecules/MiniDrugBank.sdf")):
        if any(a.GetSymbol() not in ALLOWED for a in mol.GetAtoms()) or len(Chem.GetMolFrags(mol)) != 1:
            continue
        Chem.RemoveStereochemistry(mol)
        for a in mol.GetAtoms():
            if eligible_n(a):
                try:
                    f = fragment_around(mol, a.GetIdx())
                except Exception:  # noqa: BLE001
                    continue
                if f is not None:
                    out.append(("fragment", f))
    return out


# ---- source 2: combinatorial N(R1)(R2)(R3) ----
SUBSTITUENTS = {
    "H": "[H]", "methyl": "C", "ethyl": "CC", "isopropyl": "C(C)C", "tert-butyl": "C(C)(C)C",
    "vinyl": "C=C", "ethynyl": "C#C", "phenyl": "c1ccccc1", "2-pyridyl": "c1ccccn1",
    "4-nitrophenyl": "c1ccc(cc1)[N+](=O)[O-]", "4-methoxyphenyl": "c1ccc(OC)cc1",
    "formyl": "C=O", "acetyl": "C(C)=O", "methoxycarbonyl": "C(=O)OC", "carbamoyl": "C(N)=O",
    "thioacetyl": "C(C)=S", "mesyl": "S(C)(=O)=O", "methylthio": "SC", "methoxy": "OC",
    "hydroxy": "O", "fluoro": "F", "chloro": "Cl", "amino": "N", "nitroso": "N=O",
    "nitro": "[N+](=O)[O-]", "cyano": "C#N", "trifluoromethyl": "C(F)(F)F", "cyclopropyl": "C1CC1",
    "imidoyl": "C(C)=NC",
}
# substituents with unusual electronics; enumerated molecules carry at most one
EXOTIC = {"ethynyl", "thioacetyl", "methylthio", "methoxy", "hydroxy", "fluoro", "chloro", "amino",
          "nitroso", "nitro", "cyano", "trifluoromethyl", "imidoyl"}
# ring-closure digit 9 so it can't clash with a substituent's own ring (cyclopropyl uses 1)
RING_AMINES = {"aziridine": "C9CN9{}", "azetidine": "C9CN({})C9", "pyrrolidine": "C9CCN({})C9",
               "piperidine": "C9CCN({})CC9", "morpholine": "C9COCCN9{}"}


def combinatorial():
    out = []
    names = list(SUBSTITUENTS)
    for r1, r2, r3 in combinations_with_replacement(names, 3):
        if (r1, r2, r3).count("H") > 2 or sum(r in EXOTIC for r in (r1, r2, r3)) > 1:
            continue
        smi = "[N:1]" + "".join(f"({SUBSTITUENTS[r]})" for r in (r1, r2, r3))
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            out.append(("enumerated", Chem.MolFromSmiles(Chem.MolToSmiles(m))))
    for ring, tmpl in RING_AMINES.items():
        for r in names:
            sub = "" if r == "H" else SUBSTITUENTS[r]
            smi = tmpl.replace("N9{}", f"[N:1]9{('(' + sub + ')') if sub else ''}").replace("N({})", f"[N:1]({sub})" if sub else "[NH:1]")
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                out.append(("enumerated", Chem.MolFromSmiles(Chem.MolToSmiles(m))))
    return out


def target_of(mol):
    return next((a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 1), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    path = WORK / "molecules.json"
    entries = [e for e in json.loads(path.read_text()) if not e["id"].startswith("f")]
    excluded = sorted(e["id"] for e in entries if far_atoms(e["smiles"], e["target"]))
    (WORK / "excluded.json").write_text(json.dumps(excluded))
    have = {Chem.CanonSmiles(e["smiles"]) for e in entries}

    pool = {}
    for src, m in drug_fragments() + combinatorial():
        if m is None:
            continue
        n = target_of(m)
        if n is None or not eligible_n(m.GetAtomWithIdx(n)) or m.GetNumAtoms() > MAX_HEAVY:
            continue
        if abs(Chem.GetFormalCharge(m)) > 1 or any(a.GetSymbol() not in ALLOWED | {"H"} for a in m.GetAtoms()):
            continue
        plain = Chem.Mol(m)
        for a in plain.GetAtoms():
            a.SetAtomMapNum(0)
        key = Chem.MolToSmiles(plain)
        if key in have or key in pool:
            continue
        if set(range(m.GetNumAtoms())) - local_atoms(m, n):  # locality rule
            continue
        pool[key] = (src, m, n, situation(m, n))
    final = pool

    by_sit = defaultdict(list)
    for key, v in final.items():
        by_sit[v[3]].append(key)
    print(f"{len(final)} candidates in {len(by_sit)} situations:")
    for s in sorted(by_sit, key=lambda s: -len(by_sit[s])):
        n_frag = sum(final[k][0] == "fragment" for k in by_sit[s])
        print(f"  {s:30} {len(by_sit[s]):5d}  ({n_frag} from drug fragments)")

    # round-robin over situations, MaxMin-diverse within each
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    picker = rdSimDivPickers.MaxMinPicker()
    def diverse(keys):
        keys = sorted(keys)
        random.Random(args.seed).shuffle(keys)
        if len(keys) <= 2:
            return keys
        fps = [fpg.GetFingerprint(Chem.MolFromSmiles(k)) for k in keys]
        return [keys[i] for i in picker.LazyBitVectorPick(fps, len(fps), min(len(keys), args.n), seed=args.seed)]

    # within a situation, alternate drug fragments and enumerated molecules (each MaxMin-diverse)
    ordered = {}
    for s, keys in by_sit.items():
        frag = diverse([k for k in keys if final[k][0] == "fragment"])
        enum = diverse([k for k in keys if final[k][0] != "fragment"])
        mixed = []
        for i in range(max(len(frag), len(enum))):
            mixed += ([frag[i]] if i < len(frag) else []) + ([enum[i]] if i < len(enum) else [])
        ordered[s] = mixed
    chosen = []
    while len(chosen) < args.n and any(ordered.values()):
        for s in sorted(ordered):
            if ordered[s] and len(chosen) < args.n:
                chosen.append(ordered[s].pop(0))

    new = []
    for key in chosen:
        src, m, n, sit = final[key]
        e = build_entry(f"f{len(new):03d}", key, m, n, f"{sit} ({'fragment of a drug molecule' if src == 'fragment' else 'enumerated'})", src, args.seed)
        if e is not None:
            e["situation"] = sit
            new.append(e)
    path.write_text(json.dumps(entries + new))
    print(f"set aside {len(excluded)} existing molecules -> work/excluded.json")
    print(f"{len(entries)} existing + {len(new)} new small molecules -> {path}")
    from collections import Counter

    print(Counter(e["situation"] for e in new).most_common())


if __name__ == "__main__":
    main()
