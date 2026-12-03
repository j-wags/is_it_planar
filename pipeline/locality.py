"""Which atoms are 'local' to the target nitrogen?

A heavy atom is local if it is within MAX_BONDS bonds of the target N, or if it
interacts electronically with the N: it belongs to the conjugated system that
contains the N (reached from the N through conjugated bonds, e.g. the ring of an
aniline, an amide C=O, an extended push-pull chain), or is within SUBSTITUENT_BONDS
bonds of that system (a substituent group on the conjugated ring, such as a para
sulfonate or methoxy). Hydrogens follow the
heavy atom they are bonded to.

Game molecules must have no non-local heavy atoms.
"""

from rdkit import Chem

MAX_BONDS = 5
SUBSTITUENT_BONDS = 2  # a group hanging off the conjugated system: e.g. para-SO3-, CO2-, OMe, NMe3+


def conjugated_system(mol, n):
    """Atoms reachable from atom n through conjugated bonds (n included)."""
    seen, stack = {n}, [n]
    while stack:
        a = stack.pop()
        for b in mol.GetAtomWithIdx(a).GetBonds():
            if not b.GetIsConjugated():
                continue
            o = b.GetOtherAtomIdx(a)
            if o not in seen:
                seen.add(o)
                stack.append(o)
    return seen


def local_atoms(mol, n, max_bonds=MAX_BONDS):
    """Heavy-atom indices that are local to atom n (mol without explicit Hs)."""
    dist = Chem.GetDistanceMatrix(mol)
    near = {i for i in range(mol.GetNumAtoms()) if dist[n][i] <= max_bonds}
    conj = conjugated_system(mol, n)
    if len(conj) > 1:  # the N is actually conjugated with something: keep whole substituent groups
        conj = {i for i in range(mol.GetNumAtoms()) if min(dist[c][i] for c in conj) <= SUBSTITUENT_BONDS}
    return near | conj


def far_atoms(smiles, target, max_bonds=MAX_BONDS):
    """Heavy atoms of the molecule that violate the locality rule."""
    mol = Chem.MolFromSmiles(smiles)
    return sorted(set(range(mol.GetNumAtoms())) - local_atoms(mol, target, max_bonds))
