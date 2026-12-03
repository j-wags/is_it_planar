"""Medicinal-chemistry stereochemistry set (ids s###).

Real drugs and natural products whose trivalent N either IS held in one configuration
(by a cage or ring fusion) or is NOT (inverts quickly, or is planar),
with a short note on the medicine and on whether only one stereoisomer is active.

SMILES are PubChem isomeric SMILES (fetched 2026-12-03). The target index refers to
the atom order of that SMILES. Molecules that break the locality rule (locality.py)
are trimmed to a fragment around the target N when a sensible one exists: the shell
of atoms just outside the kept region becomes saturated terminal caps (an aryl C
becomes CH3), so every kept stereocenter keeps its neighbours and its configuration.
If no fragment passes the rule, the whole molecule is used (it then plays in the
game's "large" size class).

Usage: python medchem.py   # appends s### entries to work/molecules.json (replacing old s###)
"""

import json

from rdkit import Chem
from rdkit.Chem import AllChem  # noqa: F401  (embedding happens in build_entry)

from locality import far_atoms, local_atoms
from molecules import WORK, build_entry, eligible_n

SEED = 7

# (name, PubChem isomeric SMILES, target atom index, N-stereo class, blurb)
# N-stereo classes:
#   stereo-independent: N is a stable stereocenter in its own right (Tröger's base: its only stereocenters)
#   stereo-ring-fixed: N cannot invert, but its configuration is dictated by the surrounding ring
#                      carbons (cage / cis ring fusion), so it is not an independent stereocenter
#   locked-not-stereogenic: N geometry fixed by the cage, but it is not a stereocenter
#   inverting: pyramidal N that inverts rapidly at room temperature (not a usable stereocenter)
#   planar: amide / imide / carbamate / aromatic N, conjugated and (near-)planar
ENTRIES = [
    ("quinine", "COC1=CC2=C(C=CN=C2C=C1)[C@H]([C@@H]3C[C@@H]4CCN3C[C@@H]4C=C)O", 18, "stereo-ring-fixed",
     "Cinchona-bark antimalarial. The quinuclidine bridgehead N cannot invert, but its configuration is set by the "
     "cage carbons rather than being an independent stereocenter (the name (8S,9R)-quinine gives N1 no descriptor). "
     "Its diastereomer quinidine (8R,9S) is used mainly as a class Ia antiarrhythmic: here a change in stereochemistry "
     "changes which disease the molecule is used for."),
    ("quinidine", "COC1=CC2=C(C=CN=C2C=C1)[C@@H]([C@H]3C[C@@H]4CCN3C[C@@H]4C=C)O", 18, "stereo-ring-fixed",
     "Class Ia antiarrhythmic (sodium-channel blocker), also antimalarial. It is the (8R,9S) diastereomer of quinine. "
     "The quinuclidine bridgehead N cannot invert: the cage fixes its configuration, which follows from the cage carbons."),
    ("solifenacin (quinuclidine N)", "C1CN2CCC1[C@H](C2)OC(=O)N3CCC4=CC=CC=C4[C@@H]3C5=CC=CC=C5", 2, "locked-not-stereogenic",
     "M3-muscarinic antagonist for overactive bladder, sold as the single (1S,3'R) stereoisomer. "
     "The quinuclidine N is held pyramidal by the cage. With only one ring substituent (at C3) its three arms are "
     "not all different, so it is pyramidal but not itself a stereocenter."),
    ("solifenacin (carbamate N)", "C1CN2CCC1[C@H](C2)OC(=O)N3CCC4=CC=CC=C4[C@@H]3C5=CC=CC=C5", 11, "planar",
     "The same drug's other N: a carbamate N in the tetrahydroisoquinoline ring, next to the (1S) stereocenter. "
     "Conjugation with the C=O makes it (nearly) planar."),
    ("palonosetron (quinuclidine N)", "C1C[C@@H]2CN(C(=O)C3=CC=CC(=C23)C1)[C@@H]4CN5CCC4CC5", 16, "locked-not-stereogenic",
     "Second-generation 5-HT3 antagonist for chemotherapy-induced nausea, sold as the single (3aS,2S) stereoisomer. "
     "The quinuclidine N is caged and pyramidal."),
    ("palonosetron (lactam N)", "C1C[C@@H]2CN(C(=O)C3=CC=CC(=C23)C1)[C@@H]4CN5CCC4CC5", 4, "planar",
     "Palonosetron's amide N: an N-alkyl benzo-fused lactam, conjugated with the C=O and the arene."),
    ("cevimeline", "CC1O[C@]2(CN3CCC2CC3)CS1", 5, "locked-not-stereogenic",
     "Muscarinic M1/M3 agonist that stimulates saliva in Sjögren's syndrome; the drug is the cis diastereomer of the "
     "spiro-oxathiolane. The quinuclidine N is caged and pyramidal."),
    ("Tröger's base", "CC1=CC2=C(C=C1)N3CC4=C(C=CC(=C4)C)N(C2)C3", 7, "stereo-independent",
     "Not a drug: the textbook molecule whose only stereocenters are two N atoms. The methano bridge stops them "
     "inverting, and Prelog resolved its enantiomers in 1944. Tröger's-base analogues are studied as DNA binders and "
     "molecular tweezers."),
    ("strychnine", "C1CN2CC3=CCO[C@H]4CC(=O)N5[C@H]6[C@H]4[C@H]3C[C@H]2[C@@]61C7=CC=CC=C75", 2, "stereo-ring-fixed",
     "Glycine-receptor antagonist and notorious poison, once used as a stimulant. Its basic N sits in a rigid cage "
     "with six carbon stereocenters, so this N cannot invert; its configuration follows from the cage. The natural (−) "
     "enantiomer is the toxin."),
    ("methenamine", "C1N2CN3CN1CN(C2)C3", 1, "locked-not-stereogenic",
     "Urinary antiseptic (hexamethylenetetramine). It releases formaldehyde in acidic urine. All four N are "
     "cage bridgeheads, locked pyramidal, but the molecule is achiral (Td symmetry)."),
    ("benzylpenicillin (penicillin G)", "CC1([C@@H](N2[C@H](S1)[C@@H](C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C", 3, "stereo-ring-fixed",
     "The original penicillin. The β-lactam N is shared by the fused 4- and 5-membered rings, so it is pyramidal "
     "(Woodward's h), and its configuration is fixed by the cis ring fusion rather than being an independent stereocenter. "
     "That weakens amide resonance and makes the lactam reactive enough to acylate bacterial "
     "transpeptidases. Made by the mould as the single (2S,5R,6R) isomer; the cis-fused 5R,6R configuration is "
     "needed for activity."),
    ("cephalexin", "CC1=C(N2[C@@H]([C@@H](C2=O)NC(=O)[C@@H](C3=CC=CC=C3)N)SC1)C(=O)O", 3, "inverting",
     "Oral cephalosporin. Its β-lactam N is fused to a six-membered ring and conjugated with the ring C=C, so it is "
     "only shallowly pyramidal and flips easily, unlike penicillin's. The (6R,7R) ring fusion and the (R)-phenylglycine side chain are the active "
     "configuration."),
    ("clavulanic acid", "C1[C@@H]2N(C1=O)[C@H](/C(=C/CO)/O2)C(=O)O", 2, "stereo-ring-fixed",
     "β-Lactamase inhibitor given with amoxicillin (co-amoxiclav). The fused oxapenam β-lactam N is strongly "
     "pyramidal; its configuration is not independent but set by the natural (2R,5R) ring fusion."),
    ("escitalopram", "CN(C)CCC[C@@]1(C2=C(CO1)C=C(C=C2)C#N)C3=CC=C(C=C3)F", 1, "inverting",
     "SSRI antidepressant: the (S)-enantiomer of citalopram, which carries essentially all the serotonin-transporter "
     "inhibition. (R)-Citalopram is roughly 30× weaker. The dimethylamino N inverts freely and is not a stereocenter."),
    ("dexmethylphenidate", "COC(=O)[C@@H]([C@H]1CCCCN1)C2=CC=CC=C2", 10, "inverting",
     "ADHD stimulant (dopamine/noradrenaline reuptake inhibitor). It is the d-threo-(2R,2'R) enantiomer of "
     "methylphenidate, which carries most of the activity. The piperidine NH inverts rapidly."),
    ("esketamine", "CN[C@@]1(CCCCC1=O)C2=CC=CC=C2Cl", 1, "inverting",
     "(S)-Ketamine, an NMDA antagonist given as a nasal spray for treatment-resistant depression. It binds the NMDA "
     "receptor a few times more tightly than (R)-ketamine; racemic ketamine is the anaesthetic."),
    ("dextroamphetamine", "C[C@@H](CC1=CC=CC=C1)N", 9, "inverting",
     "(S)-Amphetamine, a CNS stimulant for ADHD and narcolepsy. It is several times more potent centrally than the "
     "(R)-enantiomer (levoamphetamine). The primary amine N inverts quickly."),
    ("levetiracetam", "CC[C@@H](C(=O)N)N1CCCC1=O", 6, "planar",
     "Antiepileptic that binds synaptic vesicle protein SV2A. The (S)-enantiomer is the drug; the (R)-enantiomer "
     "has far weaker SV2A affinity and little anticonvulsant activity. The lactam N is amide-planar."),
    ("captopril", "C[C@H](CS)C(=O)N1CCC[C@H]1C(=O)O", 6, "planar",
     "The first ACE inhibitor, designed from snake-venom peptides. The (S,S) isomer, with natural L-proline, is the "
     "active one; the other stereoisomers are much weaker. The proline amide N is planar."),
    ("nicotine", "CN1CCC[C@H]1C2=CN=CC=C2", 1, "inverting",
     "Tobacco alkaloid and nicotinic acetylcholine-receptor agonist, used in smoking-cessation products. Natural "
     "(S)-nicotine is several- to ~10-fold more potent than (R). The N-methylpyrrolidine N inverts rapidly."),
    ("(S)-propranolol", "CC(C)NC[C@@H](COC1=CC=CC2=CC=CC=C21)O", 3, "inverting",
     "Non-selective β-blocker. Nearly all the β-blockade comes from (S)-propranolol, about 100× more potent than "
     "(R), but the drug is sold as the racemate. The secondary amine N inverts freely."),
    ("thalidomide", "C1CC(=O)NC(=O)C1N2C(=O)C3=CC=CC=C3C2=O", 8, "planar",
     "Sedative turned teratogen, now used for multiple myeloma and leprosy. (R) is associated with sedation and (S) "
     "with teratogenicity (via cereblon). But the stereocenter racemizes in the body, so giving one enantiomer does "
     "not avoid the harm. The phthalimide N is planar."),
    ("levofloxacin (piperazine N-aryl)", "C[C@H]1COC2=C3N1C=C(C(=O)C3=CC(=C2N4CCN(CC4)C)F)C(=O)O", 15, "inverting",
     "Fluoroquinolone antibiotic: the (S)-enantiomer of ofloxacin, about 8–128× more active than (R). This target "
     "is the piperazine N bonded to the fluorinated quinolone ring, an aniline-type N between pyramidal and planar."),
    ("esomeprazole", "CC1=CN=C(C(=C1OC)C)C[S@](=O)C2=NC3=C(N2)C=C(C=C3)OC", 17, "planar",
     "Proton-pump inhibitor: the (S)-sulfoxide of omeprazole. Both enantiomers become the same active "
     "sulfenamide in acid, but (S) is cleared less by CYP2C19, giving higher, more consistent exposure. The "
     "stereocenter is the S, not the N: the benzimidazole NH is aromatic and planar."),
    ("clopidogrel", "COC(=O)[C@H](C1=CC=CC=C1Cl)N2CCC3=C(C2)C=CS3", 12, "inverting",
     "Antiplatelet prodrug (P2Y12, after CYP2C19 activation). Only the (S)-enantiomer has antiplatelet activity. "
     "The tetrahydrothienopyridine N is a tertiary amine that inverts freely."),
    ("rivastigmine", "CCN(C)C(=O)OC1=CC=CC(=C1)[C@H](C)N(C)C", 15, "inverting",
     "Cholinesterase inhibitor for Alzheimer's and Parkinson's dementia, sold as the (S)-enantiomer. The target is "
     "the dimethylamino N next to the stereocenter; it inverts freely."),
    ("tramadol", "CN(C)C[C@H]1CCCC[C@@]1(C2=CC(=CC=C2)OC)O", 1, "inverting",
     "Analgesic in which both enantiomers matter. (+)-Tramadol (and its O-desmethyl metabolite) is the μ-opioid "
     "agonist and serotonin-reuptake inhibitor; (−)-tramadol inhibits noradrenaline reuptake. The racemate works "
     "better than either alone. The dimethylamino N inverts."),
    ("fluoxetine", "CNCCC(C1=CC=CC=C1)OC2=CC=C(C=C2)C(F)(F)F", 1, "inverting",
     "SSRI antidepressant (Prozac), sold as the racemate. Here stereochemistry matters little: the two enantiomers "
     "are similarly potent serotonin-reuptake inhibitors. The N-methylamine inverts freely."),
    ("levobupivacaine", "CCCCN1CCCC[C@H]1C(=O)NC2=C(C=CC=C2C)C", 4, "inverting",
     "Long-acting local anaesthetic: (S)-bupivacaine, introduced because (R)-bupivacaine is more cardiotoxic, while "
     "the nerve block is similar. The N-butylpiperidine N inverts freely."),
    ("dextromethorphan", "CN1CC[C@@]23CCCC[C@@H]2[C@@H]1CC4=C3C=C(C=C4)OC", 1, "inverting",
     "Cough suppressant and NMDA antagonist, a classic case where the enantiomers do different things. Its mirror "
     "image, levomethorphan, is a potent opioid, while dextromethorphan has essentially no opioid analgesic effect. "
     "The N-methylpiperidine N in the rigid morphinan can still invert."),
    ("morphine", "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O", 1, "inverting",
     "The prototypical opioid analgesic, with five stereocenters. Only natural (−)-morphine binds μ-opioid receptors "
     "strongly; synthetic (+)-morphine is essentially inactive as an analgesic. The N-methyl inverts (equatorial is "
     "preferred)."),
    ("physostigmine", "C[C@@]12CCN([C@@H]1N(C3=C2C=C(C=C3)OC(=O)NC)C)C", 6, "inverting",
     "Calabar-bean alkaloid, a reversible cholinesterase inhibitor used as an antidote to anticholinergic "
     "poisoning. Natural (−)-physostigmine is a far stronger inhibitor than its (+) enantiomer. The target is the "
     "indoline N, an aniline-type N in a strained cis-fused ring system."),
    ("cocaine", "CN1[C@H]2CC[C@@H]1[C@H]([C@H](C2)OC(=O)C3=CC=CC=C3)C(=O)OC", 1, "inverting",
     "Local anaesthetic and dopamine-transporter blocker. Natural (−)-cocaine is far more potent at the transporter "
     "than synthetic (+)-cocaine. The tropane N-methyl flips between two invertomers, so the N is not a fixed "
     "stereocenter."),
    ("scopolamine", "CN1[C@@H]2CC(C[C@H]1[C@H]3[C@@H]2O3)OC(=O)[C@H](CO)C4=CC=CC=C4", 1, "inverting",
     "Muscarinic antagonist for motion sickness (patch). Natural (−)-hyoscine with (S)-tropic acid is far more "
     "potent than the (R)-tropate ester. The tropane N-methyl inverts, though the epoxide makes its two "
     "invertomers unequal."),
    ("levocetirizine", "C1CN(CCN1CCOCC(=O)O)[C@H](C2=CC=CC=C2)C3=CC=C(C=C3)Cl", 2, "inverting",
     "Non-sedating antihistamine: the (R)-enantiomer of cetirizine, which binds H1 receptors about 30× more tightly "
     "than (S). The target is the benzhydryl piperazine N, which inverts freely."),
    ("ethambutol", "CC[C@@H](CO)NCCN[C@@H](CC)CO", 5, "inverting",
     "First-line tuberculosis drug. The (S,S) isomer is several hundred times more active than (R,R); the meso "
     "form is in between. Its secondary amine N inverts freely."),
    ("lacosamide", "CC(=O)N[C@H](COC)C(=O)NCC1=CC=CC=C1", 10, "planar",
     "Antiepileptic that enhances slow inactivation of sodium channels. The (R)-enantiomer is the drug; (S) is much "
     "less active. The target is the benzylamide N, planar by amide conjugation."),
]


# fragments of these would lose the stereocenters the blurb is about: use the whole molecule
KEEP_WHOLE = {"escitalopram", "fluoxetine", "ethambutol"}


def stereocenters(mol):
    return {a.GetIdx() for a in mol.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED}


def trim(mol, n, radius):
    """Keep atoms within `radius` bonds of n (+ its conjugated system, whole small rings, and
    both ends of any non-single bond); each atom just outside becomes a saturated cap."""
    keep = local_atoms(mol, n, max_bonds=radius)
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    changed = True
    while changed:
        changed = False
        for ring in rings:
            if len(ring) <= 7 and keep & ring and not ring <= keep:
                keep |= ring
                changed = True
        for b in mol.GetBonds():
            a, c = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (a in keep) != (c in keep) and b.GetBondType() != Chem.BondType.SINGLE:
                keep |= {a, c}
                changed = True
        shell = {nb.GetIdx() for i in keep for nb in mol.GetAtomWithIdx(i).GetNeighbors()} - keep
        for s in shell:  # a cap bonded to two kept atoms would close a ring: keep it whole instead
            if sum(nb.GetIdx() in keep for nb in mol.GetAtomWithIdx(s).GetNeighbors()) > 1:
                keep.add(s)
                changed = True
    shell = {nb.GetIdx() for i in keep for nb in mol.GetAtomWithIdx(i).GetNeighbors()} - keep
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(n).SetIntProp("target", 1)
    for s in shell:
        a = rw.GetAtomWithIdx(s)
        if a.GetIsAromatic() or a.GetSymbol() not in ("C", "N", "O", "S"):
            a.SetAtomicNum(6)
        a.SetIsAromatic(False)
        a.SetFormalCharge(0)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for idx in sorted(set(range(mol.GetNumAtoms())) - keep - shell, reverse=True):
        rw.RemoveAtom(idx)
    frag = rw.GetMol()
    Chem.SanitizeMol(frag)
    Chem.AssignStereochemistry(frag, cleanIt=True, force=True)
    t = next(a.GetIdx() for a in frag.GetAtoms() if a.HasProp("target"))
    frag.GetAtomWithIdx(t).ClearProp("target")
    return frag, t


def prepare(name, smi, target):
    """Whole molecule if it passes the locality rule, else the largest passing fragment that keeps
    every stereocenter within 3 bonds of the target N; else the whole molecule."""
    mol = Chem.MolFromSmiles(smi)
    assert eligible_n(mol.GetAtomWithIdx(target)), name
    if not far_atoms(smi, target) or name in KEEP_WHOLE:
        return mol, target, False
    dist = Chem.GetDistanceMatrix(mol)
    near_stereo = {i for i in stereocenters(mol) if dist[target][i] <= 3}
    for radius in (4, 3, 2):
        try:
            frag, t = trim(mol, target, radius)
        except Exception:  # noqa: BLE001
            continue
        if set(range(frag.GetNumAtoms())) - local_atoms(frag, t):
            continue
        kept = sum(1 for a in frag.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED)
        if kept < len(near_stereo) or frag.GetNumAtoms() < 7:
            continue
        return frag, t, True
    return mol, target, False


def main():
    path = WORK / "molecules.json"
    entries = [e for e in json.loads(path.read_text()) if not e["id"].startswith("s")]
    new = []
    for i, (name, smi, target, nclass, blurb) in enumerate(ENTRIES):
        mol, t, is_frag = prepare(name, smi, target)
        shown = f"{name} (fragment)" if is_frag else name
        frag_note = " Shown as a fragment around this N (far parts trimmed, stereocenters near the N kept)." if is_frag else ""
        e = build_entry(f"s{i:03d}", shown, mol, t, f"{blurb}{frag_note}", "medchem", SEED)
        assert e is not None, name
        e["situation"] = "med-chem stereo"
        e["n_stereo"] = nclass
        e["parent_smiles"] = smi
        new.append(e)
        far = far_atoms(e["smiles"], e["target"])
        print(f"s{i:03d} {shown:38} {nclass:24} heavy={sum(x != 'H' for x in e['elements']):2d} far={len(far)} {e['smiles']}")
    path.write_text(json.dumps(entries + new))
    print(f"{len(new)} med-chem entries -> {path}")


if __name__ == "__main__":
    main()
