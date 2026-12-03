"""Assign AM1-BCC charges once per molecule and write an OpenMM System XML for
every force field to work/ff/<ff>/<id>.xml.

All FFs get the same AM1-BCC charges so the comparison stays like-for-like.

Usage: python parameterize_ffs.py [--ids c000 c001 ...] [--workers 3]
"""

import argparse
import json
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

from calculators import FORCE_FIELDS, WORK


def rdkit_mol(entry):
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    molh = Chem.AddHs(Chem.MolFromSmiles(entry["smiles"]))
    assert [a.GetSymbol() for a in molh.GetAtoms()] == entry["elements"], entry["id"]
    conf = Chem.Conformer(molh.GetNumAtoms())
    for i, p in enumerate(entry["coords"]):
        conf.SetAtomPosition(i, Point3D(*p))
    molh.AddConformer(conf, assignId=True)
    return molh


def parameterize(entry):
    import openmm
    from openff.toolkit import ForceField, Molecule
    from openmm import app

    t0 = time.time()
    out = {}
    try:
        mol = Molecule.from_rdkit(rdkit_mol(entry), allow_undefined_stereo=True, hydrogens_are_explicit=True)
        mol.assign_partial_charges("am1bcc")
    except Exception as e:  # noqa: BLE001
        return entry["id"], {"charges": f"FAILED: {str(e)[:300]}"}, time.time() - t0

    for label, ff_name in FORCE_FIELDS.items():
        path = WORK / "ff" / label / f"{entry['id']}.xml"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if ff_name.startswith("gaff"):
                from openmmforcefields.generators import GAFFTemplateGenerator

                gen = GAFFTemplateGenerator(molecules=[mol], forcefield=ff_name)
                omm_ff = app.ForceField()
                omm_ff.registerTemplateGenerator(gen.generator)
                system = omm_ff.createSystem(
                    mol.to_topology().to_openmm(), nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
                )
            else:
                ic = ForceField(ff_name).create_interchange(mol.to_topology(), charge_from_molecules=[mol])
                system = ic.to_openmm_system()
            # every FF must carry exactly the AM1-BCC charges we assigned
            nb = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
            q = [nb.getParticleParameters(i)[0]._value for i in range(mol.n_atoms)]
            ref = mol.partial_charges.m_as("elementary_charge")
            assert max(abs(a - b) for a, b in zip(q, ref)) < 1e-3, f"{label}: charges differ"
            path.write_text(openmm.XmlSerializer.serialize(system))
            out[label] = "ok"
        except Exception:  # noqa: BLE001
            out[label] = "FAILED: " + traceback.format_exc(limit=1).strip().splitlines()[-1]
    return entry["id"], out, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    entries = json.loads((WORK / "molecules.json").read_text())
    if args.ids:
        entries = [e for e in entries if e["id"] in args.ids]
    status_path = WORK / "ff_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for mol_id, out, dt in pool.imap_unordered(parameterize, entries):
            status[mol_id] = out
            bad = {k: v for k, v in out.items() if v != "ok"}
            print(f"{mol_id} {dt:5.1f}s {'OK' if not bad else bad}", flush=True)
    status_path.write_text(json.dumps(status, indent=1))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
