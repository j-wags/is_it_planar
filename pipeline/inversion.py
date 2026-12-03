"""Nitrogen-inversion profile for one molecule with any ASE calculator.

The pyramidalization coordinate h is the signed distance of N from the plane
through its three neighbours. A stiff harmonic restraint on h is added to the
calculator; all other degrees of freedom relax. Reported energies exclude the
restraint term.
"""

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize import LBFGS

EV_TO_KCAL = 23.060548
SCAN_H = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  # scanned on both sides of the plane
K_RESTRAINT = 800.0  # eV/A^2
FMAX = 0.01  # eV/A
MAX_STEPS = 400


def height(pos, n, nbrs):
    a, b, c = pos[nbrs[0]], pos[nbrs[1]], pos[nbrs[2]]
    normal = np.cross(b - a, c - a)
    return float(np.dot(normal / np.linalg.norm(normal), pos[n] - a))


def height_grad(pos, n, nbrs, eps=1e-6):
    g = np.zeros_like(pos)
    for i in [n, *nbrs]:
        for d in range(3):
            p = pos.copy()
            p[i, d] += eps
            hp = height(p, n, nbrs)
            p[i, d] -= 2 * eps
            hm = height(p, n, nbrs)
            g[i, d] = (hp - hm) / (2 * eps)
    return g


def angle_sum(pos, n, nbrs):
    tot = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            u = pos[nbrs[i]] - pos[n]
            v = pos[nbrs[j]] - pos[n]
            tot += np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
    return tot


class Restrained(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, base, n, nbrs, h0, k=K_RESTRAINT):
        super().__init__()
        self.base, self.n, self.nbrs, self.h0, self.k = base, n, nbrs, h0, k

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = atoms.copy()
        a.calc = self.base
        e = a.get_potential_energy()
        f = a.get_forces()
        pos = atoms.get_positions()
        dh = height(pos, self.n, self.nbrs) - self.h0
        self.results["base_energy"] = e
        self.results["energy"] = e + 0.5 * self.k * dh * dh
        self.results["forces"] = f - self.k * dh * height_grad(pos, self.n, self.nbrs)


def _relax(atoms, calc, n, nbrs, h0=None):
    a = atoms.copy()
    if h0 is None:
        a.calc = calc
    else:
        a.calc = Restrained(calc, n, nbrs, h0)
    opt = LBFGS(a, logfile=None)
    converged = opt.run(fmax=FMAX, steps=MAX_STEPS)
    pos = a.get_positions()
    probe = a.copy()
    probe.calc = calc
    return {
        "pos": pos,
        "energy": probe.get_potential_energy(),
        "h": height(pos, n, nbrs),
        "converged": bool(converged),
        "steps": opt.nsteps,
    }


def _push_to(pos, n, nbrs, h_target):
    """Move N along the plane normal so it sits at h_target (a starting guess)."""
    pos = pos.copy()
    a, b, c = pos[nbrs[0]], pos[nbrs[1]], pos[nbrs[2]]
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal)
    pos[n] += (h_target - height(pos, n, nbrs)) * normal
    return pos


def make_atoms(elements, coords, charges=None):
    """Atoms carrying the formal charges: tblite reads the total charge from the initial
    charges, AIMNet2 from atoms.info["charge"]. Copies made during optimisation keep both."""
    atoms = Atoms(symbols=elements, positions=np.asarray(coords, float))
    if charges is not None:
        atoms.set_initial_charges(charges)
        atoms.info["charge"] = int(sum(charges))
    return atoms


def inversion_profile(elements, coords, n, nbrs, calc, charges=None):
    """Return the scan, minimum, mirror minimum and barrier (kcal/mol) for one N."""
    atoms = make_atoms(elements, coords, charges)

    # 1. planar point, then walk outwards on each side (warm-started)
    scan = {}
    planar = _relax(atoms, calc, n, nbrs, h0=0.0)
    scan[0.0] = planar
    for sign in (+1, -1):
        prev = planar
        for h in SCAN_H[1:]:
            start = atoms.copy()
            start.set_positions(_push_to(prev["pos"], n, nbrs, sign * h))
            prev = _relax(start, calc, n, nbrs, h0=sign * h)
            scan[sign * h] = prev

    # 2. unrestrained minimisations from the lowest scan point on each side
    minima = {}
    for sign in (+1, -1):
        side = [scan[sign * h] for h in SCAN_H[1:]]
        best = min(side, key=lambda r: r["energy"])
        start = atoms.copy()
        start.set_positions(best["pos"])
        minima[sign] = _relax(start, calc, n, nbrs)

    gmin_sign = min(minima, key=lambda s: minima[s]["energy"])
    gmin = minima[gmin_sign]
    e_min = min(gmin["energy"], min(r["energy"] for r in scan.values()))
    barrier = (planar["energy"] - e_min) * EV_TO_KCAL

    hs = sorted(scan)
    return {
        "barrier": max(barrier, 0.0),
        "barrier_raw": barrier,
        "h_min": gmin["h"],
        "angle_sum_min": angle_sum(gmin["pos"], n, nbrs),
        "angle_sum_planar": angle_sum(planar["pos"], n, nbrs),
        "scan_h_target": hs,
        "scan_h": [scan[h]["h"] for h in hs],
        "scan_e": [(scan[h]["energy"] - e_min) * EV_TO_KCAL for h in hs],
        "min_pos": gmin["pos"].tolist(),
        "mirror_pos": minima[-gmin_sign]["pos"].tolist(),
        "mirror_h": minima[-gmin_sign]["h"],
        "mirror_e": (minima[-gmin_sign]["energy"] - e_min) * EV_TO_KCAL,
        "planar_pos": planar["pos"].tolist(),
        "all_converged": all(r["converged"] for r in [*scan.values(), *minima.values()]),
        "total_steps": sum(r["steps"] for r in [*scan.values(), *minima.values()]),
    }
