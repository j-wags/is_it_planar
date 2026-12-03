"""ASE calculators for every method in the comparison.

ML / semi-empirical methods are created once per process. Force fields are
OpenMM Systems that parameterize_ffs.py serialized ahead of time, so workers never
import the OpenFF toolkit or NAGL.
"""

from pathlib import Path

import os

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

WORK = Path(__file__).parent / "work"

ML_METHODS = ["mace-off", "mace-off-medium", "aimnet2", "ani-2x"]
# the single method whose barrier defines the reference answer for every molecule
REF_METHOD = "aimnet2"
SQM_METHODS = ["gfn2-xtb"]
# label -> force field file (unconstrained OpenFF variants so X-H bonds can relax)
FORCE_FIELDS = {
    "parsley-1.3": "openff_unconstrained-1.3.0.offxml",
    "sage-2.0": "openff_unconstrained-2.0.0.offxml",
    "sage-2.2": "openff_unconstrained-2.2.1.offxml",
    "sage-2.3": "openff_unconstrained-2.3.0.offxml",
    # unreleased release candidate: set OPENFF_DEV_FF to the .offxml path in an
    # openff-forcefields checkout (not included here); otherwise it is looked up by name
    "openff-3.0-rc1": os.environ.get("OPENFF_DEV_FF", "openff_unconstrained-3.0.0-rc1.offxml"),
    "gaff2": "gaff-2.11",
}
# MMFF94 runs through RDKit directly (its own bond-charge-increment charges, not AM1-BCC)
FF_METHODS = list(FORCE_FIELDS) + ["mmff94"]
# methods with no total-charge input: charged molecules are recorded as unsupported
NEUTRAL_ONLY = {"mace-off", "mace-off-medium", "ani-2x"}


def ml_calculator(method):
    if method == "mace-off":
        from mace.calculators import mace_off

        return mace_off(model="small", default_dtype="float64", device="cpu")
    if method == "mace-off-medium":
        from mace.calculators import mace_off

        return mace_off(model="medium", default_dtype="float64", device="cpu")
    if method == "ani-2x":
        import torchani

        return torchani.models.ANI2x(periodic_table_index=True).double().ase()
    if method == "aimnet2":
        from aimnet.calculators import AIMNet2ASE

        return AIMNet2ASE("aimnet2", charge=0, mult=1)
    if method == "gfn2-xtb":
        from tblite.ase import TBLite

        return TBLite(method="GFN2-xTB", verbosity=0)
    raise ValueError(method)


class OpenMMCalculator(Calculator):
    """Energy/forces from a serialized OpenMM System (kJ/mol, nm -> eV, A)."""

    implemented_properties = ["energy", "forces"]
    KJ_TO_EV = 0.010364269656262174

    def __init__(self, system_xml):
        super().__init__()
        import openmm

        system = openmm.XmlSerializer.deserialize(Path(system_xml).read_text())
        integ = openmm.VerletIntegrator(0.001)
        platform = openmm.Platform.getPlatformByName("Reference")
        self.context = openmm.Context(system, integ, platform)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.context.setPositions(atoms.get_positions() * 0.1)
        st = self.context.getState(getEnergy=True, getForces=True)
        e = st.getPotentialEnergy()._value
        f = np.asarray(st.getForces(asNumpy=True)._value)
        self.results["energy"] = e * self.KJ_TO_EV
        self.results["forces"] = f * self.KJ_TO_EV / 10.0


class MMFFCalculator(Calculator):
    """MMFF94 energy/forces from RDKit (kcal/mol, A -> eV, A)."""

    implemented_properties = ["energy", "forces"]
    KCAL_TO_EV = 1 / 23.060548

    def __init__(self, entry, variant="MMFF94"):
        super().__init__()
        from rdkit.Chem import AllChem

        from parameterize_ffs import rdkit_mol

        self.mol = rdkit_mol(entry)
        props = AllChem.MMFFGetMoleculeProperties(self.mol, mmffVariant=variant)
        if props is None:
            raise ValueError(f"MMFF94 has no atom types for {entry['id']}")
        self.ff = AllChem.MMFFGetMoleculeForceField(self.mol, props, nonBondedThresh=1000.0)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        pos = atoms.get_positions().ravel().tolist()
        self.results["energy"] = self.ff.CalcEnergy(pos) * self.KCAL_TO_EV
        self.results["forces"] = -np.asarray(self.ff.CalcGrad(pos)).reshape(-1, 3) * self.KCAL_TO_EV


_ENTRIES = None


def get_calculator(method, mol_id=None):
    global _ENTRIES
    if method == "mmff94":
        import json

        if _ENTRIES is None:
            _ENTRIES = {e["id"]: e for e in json.loads((WORK / "molecules.json").read_text())}
        return MMFFCalculator(_ENTRIES[mol_id])
    if method in FORCE_FIELDS:
        return OpenMMCalculator(WORK / "ff" / method / f"{mol_id}.xml")
    return ml_calculator(method)
