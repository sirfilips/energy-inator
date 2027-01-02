"""1D and 2D Dihedral Potential Energy Surface (PES) Scanner for conformational analysis."""

import logging
import math
import os
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, AllChem

from energyinator.geometry import (
    parse_xyz,
    calc_dihedral,
    mol_from_smiles_and_xyz,
)
from energyinator.quantum import run_psi4_calculation

logger = logging.getLogger("energyinator")


def run_dihedral_scan(
    smiles: str,
    xyz_str: str,
    atom_indices: Tuple[int, int, int, int],
    step_deg: int = 15,
    engine: str = "mmff94",
    relaxed: bool = True,
    psi4_method: str = "b3lyp",
    psi4_basis: str = "sto-3g",
    charge: int = 0,
    multiplicity: int = 1,
    solvent: Optional[str] = None
) -> Dict[str, Any]:
    """Performs a 1D torsional potential energy surface (PES) scan over 0° to 360°.

    Supports both relaxed (constrained optimization) and rigid torsional scans.
    Highly optimized: pre-computes force-field parameters outside the loop.
    """
    a1, a2, a3, a4 = atom_indices
    base_mol = mol_from_smiles_and_xyz(smiles, xyz_str)

    angles = list(range(0, 361, step_deg))
    raw_energies = []
    xyz_list = []

    eng = engine.lower().strip()
    if eng not in ("mmff94", "mmff94s", "uff", "psi4"):
        raise ValueError(
            f"Unsupported scan engine: '{engine}'. Supported engines: mmff94, mmff94s, uff, psi4."
        )

    # Pre-calculate MMFF molecule properties once if applicable
    mmff_props = None
    if eng in ("mmff94", "mmff94s"):
        variant = "MMFF94s" if eng == "mmff94s" else "MMFF94"
        mmff_props = AllChem.MMFFGetMoleculeProperties(base_mol, mmffVariant=variant)

    if eng == "psi4":
        if relaxed:
            logger.warning(
                "Psi4 dihedral scans currently evaluate rigid single-point energies (sp_only=True); "
                "reporting relaxed=False."
            )
        from energyinator.quantum import setup_psi4, close_psi4, cleanup_psi4_residual_files
        setup_psi4(basis=psi4_basis)

    try:
        for deg in angles:
            mol_step = Chem.Mol(base_mol)
            conf = mol_step.GetConformer(0)
            rdMolTransforms.SetDihedralDeg(conf, a1, a2, a3, a4, float(deg))

            if eng in ("mmff94", "mmff94s"):
                if mmff_props is not None:
                    ff = AllChem.MMFFGetMoleculeForceField(mol_step, mmff_props, confId=0)
                    if ff is not None:
                        if relaxed:
                            ff.MMFFAddTorsionConstraint(a1, a2, a3, a4, False, float(deg), float(deg), 1000.0)
                            ff.Minimize(maxIts=250)
                        energy_kcal = ff.CalcEnergy()
                    else:
                        energy_kcal = np.nan
                else:
                    energy_kcal = np.nan
                raw_energies.append(energy_kcal)
                xyz_list.append(Chem.MolToXYZBlock(mol_step))

            elif eng == "uff":
                ff = AllChem.UFFGetMoleculeForceField(mol_step, confId=0)
                if ff is not None:
                    if relaxed:
                        ff.UFFAddTorsionConstraint(a1, a2, a3, a4, False, float(deg), float(deg), 1000.0)
                        ff.Minimize(maxIts=250)
                    energy_kcal = ff.CalcEnergy()
                else:
                    energy_kcal = np.nan
                raw_energies.append(energy_kcal)
                xyz_list.append(Chem.MolToXYZBlock(mol_step))

            elif eng == "psi4":
                current_xyz = Chem.MolToXYZBlock(mol_step)
                xyz_list.append(current_xyz)
                calc_out = run_psi4_calculation(
                    xyz_block=current_xyz,
                    conf_id=deg,
                    charge=charge,
                    multiplicity=multiplicity,
                    method=psi4_method,
                    basis=psi4_basis,
                    sp_only=True,
                    solvent=solvent,
                    calc_frequencies=False,
                    smiles_label=f"PES_Scan_{deg}deg"
                )
                if calc_out is not None:
                    raw_energies.append(calc_out["energy_kcalmol"])
                else:
                    raw_energies.append(np.nan)
    finally:
        if eng == "psi4":
            close_psi4()
            cleanup_psi4_residual_files(os.getcwd())

    raw_energies = np.array(raw_energies)
    valid_mask = ~np.isnan(raw_energies)
    if not np.any(valid_mask):
        raise RuntimeError("Unable to compute energies along the dihedral scan.")

    valid_indices = np.where(valid_mask)[0]
    min_sub_idx = int(np.argmin(raw_energies[valid_mask]))
    min_idx = int(valid_indices[min_sub_idx])

    min_val = float(raw_energies[min_idx])
    delta_kcalmol = [float(e - min_val) if not np.isnan(e) else None for e in raw_energies]
    max_barrier = float(np.max(raw_energies[valid_mask]) - min_val)
    min_angle = angles[min_idx]

    effective_relaxed = False if eng == "psi4" else bool(relaxed)
    return {
        "angles": angles,
        "energies_raw": [float(e) if not np.isnan(e) else None for e in raw_energies],
        "delta_kcalmol": delta_kcalmol,
        "xyz_list": xyz_list,
        "min_angle": min_angle,
        "min_idx": min_idx,
        "max_barrier_kcalmol": max_barrier,
        "atom_names": (a1, a2, a3, a4),
        "engine": engine,
        "relaxed": effective_relaxed
    }


def run_2d_dihedral_scan(
    smiles: str,
    xyz_str: str,
    dihedral_1: Tuple[int, int, int, int],
    dihedral_2: Tuple[int, int, int, int],
    step_deg: int = 30,
    engine: str = "mmff94",
    relaxed: bool = True
) -> Dict[str, Any]:
    """Performs a 2D torsional potential energy surface scan across two coupled dihedral angles.

    Highly optimized for performance: pre-computes force field parameters once outside the double loop.
    """
    a1, a2, a3, a4 = dihedral_1
    b1, b2, b3, b4 = dihedral_2

    base_mol = mol_from_smiles_and_xyz(smiles, xyz_str)
    angles_1 = list(range(0, 361, step_deg))
    angles_2 = list(range(0, 361, step_deg))

    eng = engine.lower().strip()
    if eng not in ("mmff94", "mmff94s", "uff"):
        raise ValueError(
            f"Unsupported 2D scan engine: '{engine}'. Supported engines: mmff94, mmff94s, uff."
        )
    mmff_props = None
    if eng in ("mmff94", "mmff94s"):
        variant = "MMFF94s" if eng == "mmff94s" else "MMFF94"
        mmff_props = AllChem.MMFFGetMoleculeProperties(base_mol, mmffVariant=variant)

    z_matrix = []
    min_e = float("inf")
    min_coords = (0, 0)

    for deg1 in angles_1:
        row = []
        for deg2 in angles_2:
            mol_step = Chem.Mol(base_mol)
            conf = mol_step.GetConformer(0)
            rdMolTransforms.SetDihedralDeg(conf, a1, a2, a3, a4, float(deg1))
            rdMolTransforms.SetDihedralDeg(conf, b1, b2, b3, b4, float(deg2))

            if eng in ("mmff94", "mmff94s"):
                if mmff_props is not None:
                    ff = AllChem.MMFFGetMoleculeForceField(mol_step, mmff_props, confId=0)
                    if ff is not None:
                        if relaxed:
                            ff.MMFFAddTorsionConstraint(a1, a2, a3, a4, False, float(deg1), float(deg1), 1000.0)
                            ff.MMFFAddTorsionConstraint(b1, b2, b3, b4, False, float(deg2), float(deg2), 1000.0)
                            ff.Minimize(maxIts=200)
                        e_val = ff.CalcEnergy()
                    else:
                        e_val = np.nan
                else:
                    e_val = np.nan
            else:
                ff = AllChem.UFFGetMoleculeForceField(mol_step, confId=0)
                if ff is not None:
                    if relaxed:
                        ff.UFFAddTorsionConstraint(a1, a2, a3, a4, False, float(deg1), float(deg1), 1000.0)
                        ff.UFFAddTorsionConstraint(b1, b2, b3, b4, False, float(deg2), float(deg2), 1000.0)
                        ff.Minimize(maxIts=200)
                    e_val = ff.CalcEnergy()
                else:
                    e_val = np.nan

            if not np.isnan(e_val) and e_val < min_e:
                min_e = e_val
                min_coords = (deg1, deg2)
            row.append(e_val)
        z_matrix.append(row)

    # Compute relative delta energies
    delta_z = []
    max_val = 0.0
    for row in z_matrix:
        d_row = []
        for val in row:
            if np.isnan(val) or np.isinf(min_e):
                d_row.append(None)
            else:
                diff = float(val - min_e)
                d_row.append(diff)
                if diff > max_val:
                    max_val = diff
        delta_z.append(d_row)

    return {
        "angles_1": angles_1,
        "angles_2": angles_2,
        "delta_z": delta_z,
        "min_deg1": min_coords[0],
        "min_deg2": min_coords[1],
        "max_barrier_kcalmol": max_val,
        "dihedral_1": dihedral_1,
        "dihedral_2": dihedral_2,
        "engine": engine,
        "relaxed": relaxed
    }


def _prepare_ring_ff(mol: Chem.Mol, prefer_mmff: bool = True) -> Tuple[Any, bool]:
    """Prepares MMFF94 properties if available, otherwise falls back to UFF."""
    if prefer_mmff and AllChem.MMFFHasAllMoleculeParams(mol):
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is not None:
            return props, True
    return None, False


def _build_ff(mol: Chem.Mol, mmff_props: Any, use_mmff: bool):
    """Builds an RDKit ForceField instance for conformer 0."""
    if use_mmff and mmff_props is not None:
        return AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=0)
    return AllChem.UFFGetMoleculeForceField(mol, confId=0)


def _add_torsion_constraint(ff, use_mmff: bool, a: int, b: int, c: int, d: int, deg: float, force_const: float):
    """Adds a harmonic torsion constraint on a 4-atom dihedral."""
    if use_mmff:
        ff.MMFFAddTorsionConstraint(int(a), int(b), int(c), int(d), False, float(deg), float(deg), float(force_const))
    else:
        ff.UFFAddTorsionConstraint(int(a), int(b), int(c), int(d), False, float(deg), float(deg), float(force_const))


def _eval_ring_energy(
    mol_step: Chem.Mol,
    mmff_props: Any,
    use_mmff: bool,
    engine: str,
    psi4_method: str,
    psi4_basis: str,
    charge: int,
    multiplicity: int,
    solvent: Optional[str],
    label: str
) -> Tuple[float, str]:
    """Evaluates unconstrained FF or Psi4 single-point energy on a ring geometry."""
    xyz_block = Chem.MolToXYZBlock(mol_step)
    if engine.lower() == "psi4":
        calc_out = run_psi4_calculation(
            xyz_block=xyz_block,
            conf_id=0,
            charge=charge,
            multiplicity=multiplicity,
            method=psi4_method,
            basis=psi4_basis,
            sp_only=True,
            solvent=solvent,
            calc_frequencies=False,
            smiles_label=label
        )
        if calc_out is not None:
            return float(calc_out["energy_kcalmol"]), xyz_block
        return float("nan"), xyz_block

    ff_raw = _build_ff(mol_step, mmff_props, use_mmff)
    if ff_raw is None:
        return float("nan"), xyz_block
    return float(ff_raw.CalcEnergy()), xyz_block


def run_ring_inversion_6(
    smiles: str,
    xyz_str: str,
    ring_atoms: Tuple[int, int, int, int, int, int],
    n_steps_half: int = 10,
    include_pseudorotation: bool = True,
    engine: str = "mmff94",
    psi4_method: str = "b3lyp",
    psi4_basis: str = "sto-3g",
    charge: int = 0,
    multiplicity: int = 1,
    solvent: Optional[str] = None
) -> Dict[str, Any]:
    """Computes a 6-membered ring inversion profile (Chair -> Half-Chair -> Twist -> Half-Chair -> Chair)
    plus optional equatorial Twist <-> Boat pseudorotation path using Cremer-Pople-inspired endocyclic constraints.
    """
    if len(ring_atoms) != 6:
        raise ValueError("run_ring_inversion_6 requires exactly 6 ring atom indices.")

    ring = [int(a) for a in ring_atoms]
    base_mol = mol_from_smiles_and_xyz(smiles, xyz_str)
    eng = engine.lower().strip()
    mmff_props, use_mmff = _prepare_ring_ff(base_mol, prefer_mmff=(eng != "uff"))

    # Canonical endocyclic dihedrals for Chair1, Twist1, and Inverted Chair2
    c1_tors = [-54.3, 54.3, -54.3, 54.3, -54.3, 54.3]
    t1_tors = [-29.2, 60.1, -29.2, -29.2, 60.1, -29.2]
    c2_tors = [54.3, -54.3, 54.3, -54.3, 54.3, -54.3]

    # Pre-settle cleanly into Chair 1
    m_cur = Chem.Mol(base_mol)
    ff_init = _build_ff(m_cur, mmff_props, use_mmff)
    if ff_init is not None:
        for k in range(6):
            _add_torsion_constraint(
                ff_init, use_mmff,
                ring[k], ring[(k + 1) % 6], ring[(k + 2) % 6], ring[(k + 3) % 6],
                c1_tors[k], 50.0
            )
        ff_init.Minimize(maxIts=500)
        ff_relax = _build_ff(m_cur, mmff_props, use_mmff)
        if ff_relax is not None:
            ff_relax.Minimize(maxIts=500)

    total_inv_steps = 2 * max(3, int(n_steps_half))
    half_steps = total_inv_steps // 2

    coords_x: List[float] = []
    main_raw_e: List[float] = []
    main_xyz: List[str] = []
    mol_twist: Optional[Chem.Mol] = None

    for step in range(total_inv_steps + 1):
        s = (step / float(half_steps))  # 0.0 -> 2.0
        coord_deg = round(s * 90.0, 2)
        if s <= 1.0:
            t1 = c1_tors[1] + s * (t1_tors[1] - c1_tors[1])
            t4 = c1_tors[4] + s * (t1_tors[4] - c1_tors[4])
        else:
            u = s - 1.0
            t1 = t1_tors[1] + u * (c2_tors[1] - t1_tors[1])
            t4 = t1_tors[4] + u * (c2_tors[4] - t1_tors[4])

        ff = _build_ff(m_cur, mmff_props, use_mmff)
        if ff is not None:
            _add_torsion_constraint(ff, use_mmff, ring[1], ring[2], ring[3], ring[4], t1, 150.0)
            _add_torsion_constraint(ff, use_mmff, ring[4], ring[5], ring[0], ring[1], t4, 150.0)
            ff.Minimize(maxIts=500)

        # Unconstrained relax at exact Chair 1 / Chair 2 endpoints
        if step in (0, total_inv_steps):
            ff_end = _build_ff(m_cur, mmff_props, use_mmff)
            if ff_end is not None:
                ff_end.Minimize(maxIts=500)

        if step == half_steps:
            mol_twist = Chem.Mol(m_cur)

        e_val, xyz_b = _eval_ring_energy(
            m_cur, mmff_props, use_mmff, eng, psi4_method, psi4_basis,
            charge, multiplicity, solvent, f"RingInv6_{coord_deg}"
        )
        coords_x.append(coord_deg)
        main_raw_e.append(e_val)
        main_xyz.append(xyz_b)

    pseudo_x: List[float] = []
    pseudo_raw_e: List[float] = []
    pseudo_xyz: List[str] = []

    if include_pseudorotation and mol_twist is not None:
        n_ps = max(12, half_steps + 2)
        m_ps = Chem.Mol(mol_twist)
        for p_idx in range(n_ps + 1):
            phi_deg = -30.0 + (120.0 * p_idx / float(n_ps))  # -30 (T1) -> 0 (B1) -> 30 (T2) -> 60 (B2) -> 90 (T3)
            x_pos = round(90.0 + (phi_deg + 30.0), 2)        # 90.0 -> 210.0 anchored at Twist 1
            t0 = 60.1 * math.sin(math.radians(phi_deg))
            t1 = 60.1 * math.sin(math.radians(phi_deg + 120.0))

            ff_ps = _build_ff(m_ps, mmff_props, use_mmff)
            if ff_ps is not None:
                _add_torsion_constraint(ff_ps, use_mmff, ring[0], ring[1], ring[2], ring[3], t0, 120.0)
                _add_torsion_constraint(ff_ps, use_mmff, ring[3], ring[4], ring[5], ring[0], t0, 120.0)
                _add_torsion_constraint(ff_ps, use_mmff, ring[1], ring[2], ring[3], ring[4], t1, 120.0)
                _add_torsion_constraint(ff_ps, use_mmff, ring[4], ring[5], ring[0], ring[1], t1, 120.0)
                ff_ps.Minimize(maxIts=500)

            e_ps, xyz_ps = _eval_ring_energy(
                m_ps, mmff_props, use_mmff, eng, psi4_method, psi4_basis,
                charge, multiplicity, solvent, f"RingPseudo_{phi_deg:.1f}"
            )
            pseudo_x.append(x_pos)
            pseudo_raw_e.append(e_ps)
            pseudo_xyz.append(xyz_ps)

    all_valid = [e for e in (main_raw_e + pseudo_raw_e) if not math.isnan(e)]
    if not all_valid:
        raise RuntimeError("Unable to compute energies along the ring inversion scan.")

    min_global = min(all_valid)
    delta_kcalmol = [round(float(e - min_global), 4) if not math.isnan(e) else None for e in main_raw_e]
    pseudo_delta = [round(float(e - min_global), 4) if not math.isnan(e) else None for e in pseudo_raw_e]

    main_valid_pairs = [(i, d) for i, d in enumerate(delta_kcalmol) if d is not None]
    min_idx = min(main_valid_pairs, key=lambda pair: pair[1])[0] if main_valid_pairs else 0
    max_barrier = max(d for _, d in main_valid_pairs) if main_valid_pairs else 0.0

    # Key conformational landmarks
    first_half = [(i, delta_kcalmol[i]) for i in range(0, half_steps + 1) if delta_kcalmol[i] is not None]
    second_half = [(i, delta_kcalmol[i]) for i in range(half_steps, len(delta_kcalmol)) if delta_kcalmol[i] is not None]
    ts1_idx = max(first_half, key=lambda p: p[1])[0] if first_half else 0
    ts2_idx = max(second_half, key=lambda p: p[1])[0] if second_half else half_steps

    boat_idx = None
    boat_barrier = None
    if pseudo_delta:
        half_ps = max(1, len(pseudo_delta) // 2)
        first_arc = [(i, pseudo_delta[i]) for i in range(0, half_ps + 1) if pseudo_delta[i] is not None]
        if first_arc:
            boat_idx = max(first_arc, key=lambda p: p[1])[0]
            twist_ref = delta_kcalmol[half_steps] if delta_kcalmol[half_steps] is not None else 0.0
            boat_barrier = round(float(pseudo_delta[boat_idx] - twist_ref), 3)

    c1_e = delta_kcalmol[0] if delta_kcalmol[0] is not None else 0.0
    c2_e = delta_kcalmol[-1] if delta_kcalmol[-1] is not None else 0.0

    return {
        "mode": "ring6_cremer_pople",
        "ring_atoms": tuple(ring),
        "coords_x": coords_x,
        "delta_kcalmol": delta_kcalmol,
        "xyz_list": main_xyz,
        "pseudo_x": pseudo_x,
        "pseudo_delta_kcalmol": pseudo_delta,
        "pseudo_xyz_list": pseudo_xyz,
        "min_idx": min_idx,
        "max_barrier_kcalmol": round(float(max_barrier), 3),
        "chair_diff_kcalmol": round(abs(float(c2_e - c1_e)), 3),
        "twist_delta_kcalmol": round(float(delta_kcalmol[half_steps]), 3) if delta_kcalmol[half_steps] is not None else None,
        "boat_barrier_kcalmol": boat_barrier,
        "key_points": {
            "chair1_idx": 0,
            "ts1_idx": ts1_idx,
            "twist_idx": half_steps,
            "ts2_idx": ts2_idx,
            "chair2_idx": len(coords_x) - 1,
            "boat_idx": boat_idx
        },
        "engine": engine
    }


def run_generic_ring_scan(
    smiles: str,
    xyz_str: str,
    ring_atoms: Tuple[int, ...],
    torsion_index: int = 0,
    max_angle: Optional[int] = None,
    step_deg: int = 10,
    engine: str = "mmff94",
    psi4_method: str = "b3lyp",
    psi4_basis: str = "sto-3g",
    charge: int = 0,
    multiplicity: int = 1,
    solvent: Optional[str] = None
) -> Dict[str, Any]:
    """Performs a sequential constrained endocyclic dihedral scan on a ring of arbitrary size (N >= 4)."""
    n_ring = len(ring_atoms)
    if n_ring < 4:
        raise ValueError("The ring must contain at least 4 atoms.")

    ring = [int(a) for a in ring_atoms]
    t_idx = int(torsion_index) % n_ring
    a1 = ring[t_idx]
    a2 = ring[(t_idx + 1) % n_ring]
    a3 = ring[(t_idx + 2) % n_ring]
    a4 = ring[(t_idx + 3) % n_ring]

    if max_angle is None:
        max_angle = 30 if n_ring == 4 else (40 if n_ring == 5 else (60 if n_ring == 6 else 70))

    base_mol = mol_from_smiles_and_xyz(smiles, xyz_str)
    eng = engine.lower().strip()
    mmff_props, use_mmff = _prepare_ring_ff(base_mol, prefer_mmff=(eng != "uff"))

    # Relax starting ring geometry to determine equilibrium endocyclic torsion
    m_eq = Chem.Mol(base_mol)
    ff_eq = _build_ff(m_eq, mmff_props, use_mmff)
    if ff_eq is not None:
        ff_eq.Minimize(maxIts=500)

    _, eq_coords = parse_xyz(Chem.MolToXYZBlock(m_eq))
    eq_ang = calc_dihedral(eq_coords[a1], eq_coords[a2], eq_coords[a3], eq_coords[a4])

    step = max(2, int(step_deg))
    grid = list(range(-int(max_angle), int(max_angle) + 1, step))
    if not grid:
        grid = [0]

    # Walk outward in both directions from equilibrium dihedral so ring doesn't snap
    up_branch = [g for g in grid if g >= eq_ang]
    down_branch = [g for g in reversed(grid) if g < eq_ang]

    step_results: Dict[int, Tuple[float, str]] = {}
    for branch in (up_branch, down_branch):
        m_cur = Chem.Mol(m_eq)
        for deg in branch:
            ff = _build_ff(m_cur, mmff_props, use_mmff)
            if ff is not None:
                _add_torsion_constraint(ff, use_mmff, a1, a2, a3, a4, float(deg), 150.0)
                ff.Minimize(maxIts=500)
            e_val, xyz_b = _eval_ring_energy(
                m_cur, mmff_props, use_mmff, eng, psi4_method, psi4_basis,
                charge, multiplicity, solvent, f"RingGen_{deg}"
            )
            step_results[deg] = (e_val, xyz_b)

    coords_x = [float(g) for g in grid]
    raw_e = [step_results[g][0] for g in grid]
    xyz_list = [step_results[g][1] for g in grid]

    valid_e = [e for e in raw_e if not math.isnan(e)]
    if not valid_e:
        raise RuntimeError("Unable to compute energies along the endocyclic ring scan.")

    min_e = min(valid_e)
    delta_kcalmol = [round(float(e - min_e), 4) if not math.isnan(e) else None for e in raw_e]
    valid_pairs = [(i, d) for i, d in enumerate(delta_kcalmol) if d is not None]
    min_idx = min(valid_pairs, key=lambda p: p[1])[0]
    max_barrier = max(d for _, d in valid_pairs)

    return {
        "mode": "ring_generic",
        "ring_atoms": tuple(ring),
        "dihedral_atoms": (a1, a2, a3, a4),
        "coords_x": coords_x,
        "delta_kcalmol": delta_kcalmol,
        "xyz_list": xyz_list,
        "min_idx": min_idx,
        "min_angle": coords_x[min_idx],
        "max_barrier_kcalmol": round(float(max_barrier), 3),
        "engine": engine
    }
