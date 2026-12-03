# Is It Planar?

A browser quiz about trivalent nitrogen. Each round shows a molecule (2D drawing plus 3D), circles one trivalent N, and asks whether it is planar in the gas phase. If you say pyramidal, you also guess the inversion (umbrella-flip) barrier. A slider shows the matching Eyring rate and half-life at 298 K as you move it.

After you answer, the reveal shows:
- **Reference answer**: AIMNet2 for every molecule (`REF_METHOD` in `pipeline/calculators.py`). It was trained at ωB97M-D3/def2-TZVPP and agreed most closely with the other methods on our data. The other ML potentials (MACE-OFF23 small and medium, ANI-2x) are competitors. A ⚠ flag marks cases where the ML potentials disagree about planarity.
- **Energy plot**: energy vs. N out-of-plane height for every method, including GFN2-xTB and seven force fields (Parsley 1.3, Sage 2.0, 2.2.1, 2.3.0, OpenFF 3.0.0-rc1, GAFF 2.11, MMFF94).
- **3D view**: the reference minimum with a force-field minimum superposed on it, plus an animated umbrella flip.
- **Scoreboard**: you vs. every force field. Each force field "answers" with its own barrier and is scored the same way you are.

## Play

**https://&lt;github-user&gt;.github.io/&lt;repo&gt;/**: the game is a static page (`web/`), deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to `main` that touches `web/`. RDKit.js and 3Dmol.js load from public CDNs; the data is `web/data/molecules.json`.

## Scoring

- Each molecule is worth 100 points, scored only on how close your barrier is to the reference's.
- A "planar" answer counts as a 0 kcal/mol barrier, and so does a planar reference (barrier < 0.1 kcal/mol). The planar button is just the easy way to say "no barrier".
- Credit falls off linearly with the error in log10 k(298 K) and reaches 0 at 2 orders of magnitude, about 2.7 kcal/mol.
- **Cap**: barriers above 6 kcal/mol, guessed or reference, all count as "6+". Past that, the N is effectively locked on the game's time scales.
- Every method is scored by the same rule using its own barrier.
- On the current set, guessing the same thing for every molecule averages about 44/100 for "always planar", 46 at best (always 0.5 kcal/mol), and 27 for "always 4 kcal/mol".

## How the numbers are made (`pipeline/`)

For each molecule and method, the pipeline runs these steps (all through ASE):
1. **Coordinate**: h is the signed distance of the N from the plane through its three neighbors.
2. **Planar point**: restrain h = 0 with a stiff harmonic restraint (800 eV/Å²) and relax everything else.
3. **Scan**: walk out to h = ±0.1 … ±0.5 Å, warm-starting each point from the previous one. `extend_scan.py` then continues each side from its minimum to ±0.6, 0.7, 0.8 and 0.95 Å, enough to cover the most pyramidal minima (aziridines, NF3: h ≈ 0.6–0.7 Å). If an extended point is lower than the old minimum, it re-minimizes from there.
4. **Minima**: run an unrestrained minimization from the lowest scan point on each side.
5. **Planar re-check** (`replanar.py`): in flexible molecules the scan can slide into a different conformer on its way to h = 0, which would inflate the barrier. So each minimum (and its mirror image) is also pushed to h = 0 and relaxed there, and the lower of the two planar energies is used.
6. **Barrier**: E(planar) − E(global minimum), with restraint energy excluded.

Caveats:
- This is an electronic barrier on one conformer. There is no zero-point energy, no tunneling, and no conformer search.
- The h = 0 restrained optimum approximates the inversion transition state.
- Every force field except MMFF94 uses the same AM1-BCC charges (AmberTools), assigned once per molecule, so differences come from valence and vdW terms. MMFF94 (via RDKit) uses its own bond-charge-increment charges, which are part of its definition. The OpenFF force fields are the `unconstrained` variants.
- OpenFF 3.0.0-rc1 is an unreleased file read from a local openff-forcefields checkout (`OPENFF_DEV_FF` overrides the path). It is not included in this repo.
- **Molecules**:
  - 58 hand-picked teaching cases.
  - Small molecules with trivalent N in 20 chemical situations (amide, sulfonamide, aniline, enamine, hydrazine, N-halo, N-nitroso, ynamine, aziridine, …), 6 each, made by `fragments.py`. Some are fragments of real drug molecules: each eligible N in MiniDrugBank is cut out with its local environment and the broken bonds capped. The rest are enumerated N(R1)(R2)(R3) combinations with at most one unusual substituent. Each situation is picked for diversity using MaxMin on Morgan fingerprints.
  - The drug-like and charged molecules from the first round that pass the locality rule.
- **Med-chem stereo set**: 37 entries from 34 real drugs and natural products, plus Tröger's base, made by `medchem.py`. Structures are PubChem isomeric SMILES.
  - **N classes:**
    - N is a stable stereocenter in its own right: Tröger's base only (its two N are its only stereocenters). No marketed drug has a stable trivalent N stereocenter that is not held by a ring system.
    - N cannot invert, but its configuration follows from the surrounding ring carbons: quinine, quinidine, strychnine, penicillin G, clavulanic acid.
    - N is locked pyramidal but not a stereocenter: 3-substituted quinuclidines, methenamine.
    - N inverts rapidly.
    - N is planar.
  - **Blurbs**: each says what the drug does and whether only one stereoisomer is active.
  - **Fragments**: molecules that break the locality rule are trimmed around the target N where a sensible fragment exists. Cut atoms become saturated caps, so the stereocenters near the N keep their configuration. The rest stay whole and play in the "large" size class.
- **Locality rule** (`locality.py`): no heavy atom may be more than 5 bonds from the target N, unless it interacts electronically with it. That means being part of the conjugated system that contains the N, or within 2 bonds of it (substituent groups such as a para-SO₃⁻ or OMe). Molecules that break the rule are listed in `work/excluded.json`. Their results are kept, but they aren't computed further or used in the game.

Run it:
```bash
micromamba create -f environment.yml && micromamba activate is-it-planar
cd pipeline
# The molecule list (work/molecules.json, work/excluded.json) is committed. To regenerate it:
#   python molecules.py && python molecules.py --add-charged 25 && python fragments.py && python medchem.py
bash run_all.sh      # every method on every molecule, then build_db.py; resumable
```
`run_all.sh` takes several days on a laptop, almost all of it MACE-OFF medium. Single steps: `python run_method.py <method> [--ids ...]`, `extend_scan.py`, `replanar.py`, then `python build_db.py` (writes `../web/data/molecules.json`). Raw per-method results are in `pipeline/results/`, so `build_db.py` alone reproduces the game data. `pilot.ipynb` reruns a 10-molecule subset end to end and shows the sanity checks.

## License

MIT (see `LICENSE`).
