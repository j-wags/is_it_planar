"""Build the molecule set for the quiz.

Writes work/molecules.json: one entry per (molecule, target N) with
 - smiles: canonical heavy-atom SMILES (RDKit.js draws this; atom i of the
   parsed SMILES == atom i of the 3D arrays)
 - target: index of the trivalent N
 - elements, bonds, coords (ETKDG start geometry, Hs appended after heavy atoms)

Usage: python molecules.py [--n-sampled 100] [--seed 7]
"""

import argparse
import json
import random
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

WORK = Path(__file__).parent / "work"
ALLOWED = {"H", "C", "N", "O", "F", "S", "Cl"}  # common to MACE-OFF, ANI-2x, AIMNet2

# (name, SMILES with the target N labelled by atom map number 1, blurb)
CURATED = [
    ("ammonia", "[NH3:1]", "The textbook umbrella flip."),
    ("methylamine", "C[NH2:1]", "Simple primary amine."),
    ("dimethylamine", "C[NH:1]C", "Secondary amine."),
    ("trimethylamine", "C[N:1](C)C", "Tertiary amine."),
    ("aziridine", "C1C[NH:1]1", "Three-membered ring: angle strain makes the planar TS costly."),
    ("N-methylaziridine", "C1C[N:1]1C", "Invertomers of N-substituted aziridines can be separable at low T."),
    ("N-acetylaziridine", "CC(=O)[N:1]1CC1", "An amide that cannot get planar cheaply."),
    ("azetidine", "C1C[NH:1]C1", "Four-membered ring amine."),
    ("pyrrolidine", "C1CC[NH:1]C1", "Five-membered ring amine."),
    ("N-methylpiperidine", "C[N:1]1CCCCC1", "Six-membered ring tertiary amine."),
    ("quinuclidine", "C1C[N:1]2CCC1CC2", "Bicyclic cage: the N is locked pyramidal."),
    ("7-azabicyclo[2.2.1]heptane", "C1CC2CCC1[NH:1]2", "Bicyclic amine with famously slow N inversion."),
    ("morpholine", "C1COCC[NH:1]1", "Common drug fragment."),
    ("piperazine", "C1C[NH:1]CC[NH]1", "Common drug fragment."),
    ("hydroxylamine", "[NH2:1]O", "Electronegative substituent on N."),
    ("N,N-dimethylhydroxylamine", "C[N:1](C)O", "Electronegative substituent on N."),
    ("N-methoxydimethylamine", "C[N:1](C)OC", "Alkoxyamines invert slowly."),
    ("N-chlorodimethylamine", "C[N:1](C)Cl", "Halogen on N raises the barrier."),
    ("fluoroamine", "[NH2:1]F", "Fluorine on N."),
    ("difluoroamine", "[NH:1](F)F", "Two fluorines on N."),
    ("nitrogen trifluoride", "F[N:1](F)F", "NF3: a very high inversion barrier."),
    ("hydrazine", "N[NH2:1]", "Lone-pair repulsion between adjacent Ns."),
    ("1,1-dimethylhydrazine", "C[N:1](C)N", "Substituted hydrazine."),
    ("formamide", "[NH2:1]C=O", "Amide resonance; famously almost (but maybe not quite) planar."),
    ("N-methylformamide", "C[NH:1]C=O", "Simple secondary amide."),
    ("N,N-dimethylformamide", "C[N:1](C)C=O", "DMF."),
    ("acetamide", "CC([NH2:1])=O", "Primary amide."),
    ("N-methylacetamide", "CC(=O)[NH:1]C", "The peptide-bond model."),
    ("N,N-dimethylacetamide", "CC(=O)[N:1](C)C", "Tertiary amide."),
    ("urea", "[NH2:1]C(N)=O", "Urea NH2 groups are known to be pyramidal in the gas phase."),
    ("tetramethylurea", "C[N:1](C)C(=O)N(C)C", "Sterically twisted urea."),
    ("methyl carbamate", "COC([NH2:1])=O", "Carbamate."),
    ("thioacetamide", "CC([NH2:1])=S", "Thioamides have stronger resonance than amides."),
    ("N-methylpyrrolidinone", "C[N:1]1CCCC1=O", "NMP, a cyclic amide."),
    ("acetanilide", "CC(=O)[NH:1]c1ccccc1", "Anilide."),
    ("benzamide", "[NH2:1]C(=O)c1ccccc1", "Aryl amide."),
    ("aniline", "[NH2:1]c1ccccc1", "Gas-phase aniline NH2 is slightly pyramidal."),
    ("N-methylaniline", "C[NH:1]c1ccccc1", "Secondary aniline."),
    ("N,N-dimethylaniline", "C[N:1](C)c1ccccc1", "Tertiary aniline."),
    ("4-nitroaniline", "[NH2:1]c1ccc(cc1)[N+](=O)[O-]", "Push-pull conjugation flattens the NH2."),
    ("2,6-dimethyl-N,N-dimethylaniline", "C[N:1](C)c1c(C)cccc1C", "Ortho methyls twist the NMe2 out of conjugation."),
    ("diphenylamine", "[NH:1](c1ccccc1)c1ccccc1", "Two aryl rings."),
    ("triphenylamine", "c1ccc(cc1)[N:1](c1ccccc1)c1ccccc1", "Propeller-shaped triarylamine."),
    ("2-aminopyrimidine", "[NH2:1]c1ncccn1", "Amino group on an electron-poor ring."),
    ("pyrrole", "c1cc[nH:1]c1", "The N lone pair is part of the aromatic sextet."),
    ("indole", "c1ccc2[nH:1]ccc2c1", "Aromatic NH."),
    ("imidazole", "c1c[nH:1]cn1", "Pyrrole-type N of imidazole."),
    ("N,N-dimethylvinylamine", "C[N:1](C)C=C", "Simple enamine."),
    ("cyanamide", "[NH2:1]C#N", "NH2 on a nitrile: known to be pyramidal."),
    ("dimethylcyanamide", "C[N:1](C)C#N", "Disubstituted cyanamide."),
    ("N-nitrosodimethylamine", "C[N:1](C)N=O", "Nitrosamine: strong N-N=O conjugation."),
    ("methanesulfonamide", "CS([NH2:1])(=O)=O", "Sulfonamide NH2."),
    ("N,N-dimethylmethanesulfonamide", "CS(=O)(=O)[N:1](C)C", "Tertiary sulfonamide."),
    ("N,N-dimethylmethanesulfenamide", "CS[N:1](C)C", "Sulfenamide (S-N single bond)."),
    ("N,N-dimethylacetamidine", "CN=C(C)[N:1](C)C", "Amidine amino N."),
    ("guanidine", "[NH2:1]C(N)=N", "Guanidine amino N."),
    ("trifluoromethylamine", "[NH2:1]C(F)(F)F", "CF3 group on N."),
    ("methyl N,N-dimethylcarbamate", "COC(=O)[N:1](C)C", "Tertiary carbamate."),
]


# Charged molecules whose target N is itself neutral and trivalent (appended with --add-charged)
CURATED_CHARGED = [
    ("4-aminobenzoate", "[NH2:1]c1ccc(cc1)C(=O)[O-]", "Aniline NH2 with a carboxylate at the para position."),
    ("4-aminophenolate", "[NH2:1]c1ccc([O-])cc1", "A strongly electron-donating phenolate opposite the NH2."),
    ("sulfanilate", "[NH2:1]c1ccc(cc1)S(=O)(=O)[O-]", "Aniline NH2 opposite a sulfonate."),
    ("protonated DMAP", "C[N:1](C)c1cc[nH+]cc1", "4-Dimethylaminopyridinium: push-pull conjugation into a cationic ring."),
    ("1,4-dimethylpiperazin-1-ium", "C[NH+]1CC[N:1](C)CC1", "Tertiary amine next to a protonated amine."),
    ("glycinamide (cation)", "[NH3+]CC([NH2:1])=O", "Amide NH2 near an ammonium."),
    ("aceturate", "CC(=O)[NH:1]CC(=O)[O-]", "N-acetylglycinate: an amide in an anion."),
]


def eligible_n(atom):
    """A neutral N with exactly three neighbours (counting Hs) and no double/triple bonds."""
    if atom.GetSymbol() != "N" or atom.GetFormalCharge() != 0:
        return False
    if atom.GetTotalDegree() != 3:
        return False
    return all(b.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.AROMATIC) for b in atom.GetBonds())


def build_entry(mol_id, name, mol, target_idx, blurb, source, seed):
    """Renumber so heavy atoms follow canonical SMILES order, add Hs, embed."""
    mol = Chem.Mol(mol)
    for a in mol.GetAtoms():
        a.SetAtomMapNum(0)
    mol.GetAtomWithIdx(target_idx).SetProp("target", "1")
    smi = Chem.MolToSmiles(mol)
    order = list(mol.GetProp("_smilesAtomOutputOrder").strip("[],").split(","))
    order = [int(i) for i in order if i != ""]
    mol = Chem.RenumberAtoms(mol, order)
    target = next(a.GetIdx() for a in mol.GetAtoms() if a.HasProp("target"))
    # sanity: reparsed SMILES must line up with our heavy-atom order
    check = Chem.MolFromSmiles(smi)
    if [a.GetSymbol() for a in check.GetAtoms()] != [a.GetSymbol() for a in mol.GetAtoms()]:
        return None  # e.g. explicit [H] kept for stereo; just skip

    molh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(molh, params) != 0:
        return None
    pos = molh.GetConformer().GetPositions()
    return {
        "id": mol_id,
        "name": name,
        "blurb": blurb,
        "source": source,
        "smiles": smi,
        "target": target,
        "elements": [a.GetSymbol() for a in molh.GetAtoms()],
        "charges": [a.GetFormalCharge() for a in molh.GetAtoms()],
        "bonds": [[b.GetBeginAtomIdx(), b.GetEndAtomIdx(), int(b.GetBondTypeAsDouble() * 2) / 2] for b in molh.GetBonds()],
        "neighbors": [n.GetIdx() for n in molh.GetAtomWithIdx(target).GetNeighbors()],
        "coords": [[round(x, 4) for x in p] for p in pos],
    }


def curated_entries(seed):
    out = []
    for i, (name, smi, blurb) in enumerate(CURATED):
        mol = Chem.MolFromSmiles(smi)
        target = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 1)
        assert eligible_n(mol.GetAtomWithIdx(target)), name
        e = build_entry(f"c{i:03d}", name, mol, target, blurb, "curated", seed)
        assert e is not None, name
        out.append(e)
    return out


def sampled_entries(n, seed, max_heavy=25):
    from openff.toolkit.utils import get_data_file_path

    supplier = Chem.SDMolSupplier(get_data_file_path("molecules/MiniDrugBank.sdf"), removeHs=True)
    rng = random.Random(seed)
    seen, pool = set(), []
    for mol in supplier:
        if mol is None:
            continue
        if mol.GetNumAtoms() > max_heavy or Chem.GetFormalCharge(mol) != 0:
            continue
        if any(a.GetSymbol() not in ALLOWED for a in mol.GetAtoms()):
            continue
        if len(Chem.GetMolFrags(mol)) != 1:
            continue
        smi = Chem.MolToSmiles(mol)
        if smi in seen:
            continue
        seen.add(smi)
        cands = [a.GetIdx() for a in mol.GetAtoms() if eligible_n(a)]
        if cands:
            pool.append((mol, cands, mol.GetProp("_Name") if mol.HasProp("_Name") else smi))
    rng.shuffle(pool)
    out = []
    for mol, cands, name in pool:
        if len(out) >= n:
            break
        e = build_entry(f"d{len(out):03d}", name, mol, rng.choice(cands), "", "MiniDrugBank", seed)
        if e is not None:
            out.append(e)
    return out


def read_with_inferred_charges(path):
    """MiniDrugBank's SDF has explicit Hs but no formal charges on ions, so RDKit rejects
    e.g. ammonium N as over-valent. Infer formal charges from valence, then sanitize."""
    for mol in Chem.SDMolSupplier(path, removeHs=False, sanitize=False):
        if mol is None:
            continue
        try:
            mol.UpdatePropertyCache(strict=False)
            for a in mol.GetAtoms():
                v = sum(b.GetBondTypeAsDouble() for b in a.GetBonds())
                if a.GetSymbol() == "N" and v == 4 and a.GetFormalCharge() == 0:
                    a.SetFormalCharge(1)
                elif a.GetSymbol() == "O" and v == 1 and a.GetFormalCharge() == 0 and a.GetDegree() == 1:
                    a.SetFormalCharge(-1)
            Chem.SanitizeMol(mol)
            yield Chem.RemoveHs(mol)
        except Exception:  # noqa: BLE001
            continue


ACID = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")


def deprotonate_acid(mol):
    """Carboxylic acid -> carboxylate (the form a drug-like acid takes at pH 7). None if no acid."""
    hits = mol.GetSubstructMatches(ACID)
    if not hits:
        return None
    rw = Chem.RWMol(mol)
    o = rw.GetAtomWithIdx(hits[0][2])
    o.SetFormalCharge(-1)
    o.SetNumExplicitHs(0)
    o.SetNoImplicit(True)
    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return Chem.MolFromSmiles(Chem.MolToSmiles(out))


def charged_entries(n, seed, existing_smiles, max_heavy=25):
    """Curated charged cases plus n charged MiniDrugBank molecules, ids q000..."""
    from openff.toolkit.utils import get_data_file_path

    out = []
    for name, smi, blurb in CURATED_CHARGED:
        mol = Chem.MolFromSmiles(smi)
        target = next(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomMapNum() == 1)
        assert eligible_n(mol.GetAtomWithIdx(target)), name
        e = build_entry(f"q{len(out):03d}", name, mol, target, blurb, "curated", seed)
        assert e is not None, name
        out.append(e)

    rng = random.Random(seed + 1)
    pool, seen = [], set(existing_smiles)
    for mol in read_with_inferred_charges(get_data_file_path("molecules/MiniDrugBank.sdf")):
        if mol.GetNumAtoms() > max_heavy:
            continue
        if Chem.GetFormalCharge(mol) == 0:
            mol = deprotonate_acid(mol)  # neutral acids enter as their carboxylate
            if mol is None:
                continue
        if abs(Chem.GetFormalCharge(mol)) != 1:  # multiply charged ions are unphysical in the gas phase
            continue
        if any(a.GetSymbol() not in ALLOWED for a in mol.GetAtoms()) or len(Chem.GetMolFrags(mol)) != 1:
            continue
        smi = Chem.MolToSmiles(mol)
        if smi in seen:
            continue
        seen.add(smi)
        cands = [a.GetIdx() for a in mol.GetAtoms() if eligible_n(a)]
        if cands:
            pool.append((mol, cands, mol.GetProp("_Name") if mol.HasProp("_Name") else smi))
    rng.shuffle(pool)
    n_curated = len(out)
    for mol, cands, name in pool:
        if len(out) - n_curated >= n:
            break
        e = build_entry(f"q{len(out):03d}", name, mol, rng.choice(cands), "", "MiniDrugBank", seed)
        if e is not None:
            out.append(e)
    print(f"charged pool: {len(pool)} candidates; using {len(out) - n_curated} + {n_curated} curated")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sampled", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--add-charged", type=int, metavar="N", help="append N charged drug-like molecules (+ curated charged) to the existing set")
    args = ap.parse_args()
    if args.add_charged is not None:
        path = WORK / "molecules.json"
        entries = json.loads(path.read_text())
        entries = [e for e in entries if not e["id"].startswith("q")]
        new = charged_entries(args.add_charged, args.seed, [e["smiles"] for e in entries])
        path.write_text(json.dumps(entries + new))
        print(f"{len(entries)} existing + {len(new)} charged -> {path}")
        return
    entries = curated_entries(args.seed) + sampled_entries(args.n_sampled, args.seed)
    WORK.mkdir(exist_ok=True)
    (WORK / "molecules.json").write_text(json.dumps(entries))
    print(f"{len(entries)} molecules -> {WORK / 'molecules.json'}")


if __name__ == "__main__":
    main()
