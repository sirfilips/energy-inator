"""Curated high-level literature conformational datasets and deterministic conformer builders.

All reference relative energies are defined as:
    Delta E_ref = E(state_B) - E(state_A) > 0  [kcal/mol]
so that state_A is the reference lower-energy conformer.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms

from energyinator.geometry import (
    calc_cremer_pople_6,
    calc_dihedral,
    classify_6_ring_conformation,
    find_rings,
    mol_from_smiles_and_xyz,
    parse_xyz,
)

# ==============================================================================
# 1. Curated Accuracy Benchmark Systems (11 equilibria, 5 interaction classes)
# ==============================================================================
ACCURACY_SYSTEMS: List[Dict[str, Any]] = [
    {
        "id": "butane_ag",
        "name": "n-Butane (Anti -> Gauche)",
        "smiles": "CCCC",
        "category": "Sterics / Alkane Folding",
        "state_a_label": "Anti",
        "state_b_label": "Gauche",
        "reference_delta_e_kcalmol": 0.598,
        "reference_level": "W1h-val / CCSD(T)/CBS (ACONF)",
        "citation": "Gruzman, Karton & Martin, J. Phys. Chem. A 2009, 113, 11974; Goerigk et al., PCCP 2017, 19, 32184",
        "presets": ["quick", "standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "CCCC",
            "dihedrals": [(0, 1, 2, 3)],
            "state_a_deg": [180.0],
            "state_b_deg": [65.0],
            "state_a_windows": [(140.0, 180.0)],
            "state_b_windows": [(40.0, 95.0)],
            "use_abs": True,
        },
    },
    {
        "id": "pentane_tg",
        "name": "n-Pentane (TT -> TG)",
        "smiles": "CCCCC",
        "category": "Sterics / Alkane Folding",
        "state_a_label": "TT",
        "state_b_label": "TG",
        "reference_delta_e_kcalmol": 0.614,
        "reference_level": "W1h-val / CCSD(T)/CBS (ACONF)",
        "citation": "Gruzman, Karton & Martin, J. Phys. Chem. A 2009, 113, 11974; Goerigk et al., PCCP 2017, 19, 32184",
        "presets": ["standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "CCCCC",
            "dihedrals": [(0, 1, 2, 3), (1, 2, 3, 4)],
            "state_a_deg": [180.0, 180.0],
            "state_b_deg": [180.0, 65.0],
            "state_a_windows": [(145.0, 180.0), (145.0, 180.0)],
            "state_b_windows": [(140.0, 180.0), (40.0, 95.0)],
            "use_abs": True,
        },
    },
    {
        "id": "pentane_gg",
        "name": "n-Pentane (TT -> GG)",
        "smiles": "CCCCC",
        "category": "Sterics / Alkane Folding",
        "state_a_label": "TT",
        "state_b_label": "GG",
        "reference_delta_e_kcalmol": 0.961,
        "reference_level": "W1h-val / CCSD(T)/CBS (ACONF)",
        "citation": "Gruzman, Karton & Martin, J. Phys. Chem. A 2009, 113, 11974; Goerigk et al., PCCP 2017, 19, 32184",
        "presets": ["standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "CCCCC",
            "dihedrals": [(0, 1, 2, 3), (1, 2, 3, 4)],
            "state_a_deg": [180.0, 180.0],
            "state_b_deg": [60.0, 60.0],
            "state_a_windows": [(145.0, 180.0), (145.0, 180.0)],
            "state_b_windows": [(35.0, 90.0), (35.0, 90.0)],
            "use_abs": True,
        },
    },
    {
        "id": "pentane_gx",
        "name": "n-Pentane (TT -> GX-)",
        "smiles": "CCCCC",
        "category": "Sterics / Alkane Folding",
        "state_a_label": "TT",
        "state_b_label": "GX-",
        "reference_delta_e_kcalmol": 2.813,
        "reference_level": "W1h-val / CCSD(T)/CBS (ACONF)",
        "citation": "Gruzman, Karton & Martin, J. Phys. Chem. A 2009, 113, 11974; Goerigk et al., PCCP 2017, 19, 32184",
        "presets": ["standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "CCCCC",
            "dihedrals": [(0, 1, 2, 3), (1, 2, 3, 4)],
            "state_a_deg": [180.0, 180.0],
            "state_b_deg": [60.0, -90.0],
            "state_a_windows": [(145.0, 180.0), (145.0, 180.0)],
            "state_b_windows": [(40.0, 120.0), (40.0, 125.0)],
            "use_abs": True,
            "state_b_opposite_sign": True,
        },
    },
    {
        "id": "difluoroethane_ga",
        "name": "1,2-Difluoroethane (Gauche -> Anti)",
        "smiles": "FCCF",
        "category": "Stereoelectronic (Gauche Effect)",
        "state_a_label": "Gauche",
        "state_b_label": "Anti",
        "reference_delta_e_kcalmol": 0.80,
        "reference_level": "QCISD(T)/MP2 literature",
        "citation": "Wiberg et al., J. Phys. Chem. 1995, 99, 9072",
        "presets": ["quick", "standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "FCCF",
            "dihedrals": [(0, 1, 2, 3)],
            "state_a_deg": [70.0],
            "state_b_deg": [180.0],
            "state_a_windows": [(45.0, 95.0)],
            "state_b_windows": [(145.0, 180.0)],
            "use_abs": True,
        },
    },
    {
        "id": "dichloroethane_ag",
        "name": "1,2-Dichloroethane (Anti -> Gauche)",
        "smiles": "ClCCCl",
        "category": "Stereoelectronic (Gauche Effect)",
        "state_a_label": "Anti",
        "state_b_label": "Gauche",
        "reference_delta_e_kcalmol": 1.15,
        "reference_level": "QCISD(T)/MP2 literature",
        "citation": "Wiberg et al., J. Phys. Chem. 1995, 99, 9072",
        "presets": ["standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "ClCCCl",
            "dihedrals": [(0, 1, 2, 3)],
            "state_a_deg": [180.0],
            "state_b_deg": [68.0],
            "state_a_windows": [(145.0, 180.0)],
            "state_b_windows": [(45.0, 95.0)],
            "use_abs": True,
        },
    },
    {
        "id": "butadiene_tg",
        "name": "1,3-Butadiene (s-trans -> s-gauche)",
        "smiles": "C=CC=C",
        "category": "pi-Conjugation",
        "state_a_label": "s-trans",
        "state_b_label": "s-gauche",
        "reference_delta_e_kcalmol": 2.99,
        "reference_level": "CCSD(T)/CBS",
        "citation": "Feller & Craig, J. Phys. Chem. A 2009, 113, 1601; Karpfen & Parasuk, Mol. Phys. 2004, 102, 819",
        "presets": ["standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "C=CC=C",
            "dihedrals": [(0, 1, 2, 3)],
            "state_a_deg": [180.0],
            "state_b_deg": [38.0],
            "state_a_windows": [(150.0, 180.0)],
            "state_b_windows": [(15.0, 70.0)],
            "use_abs": True,
        },
    },
    {
        "id": "ethanediol_ga",
        "name": "1,2-Ethanediol (tGg' -> tTt)",
        "smiles": "OCCO",
        "category": "Intramolecular H-Bond",
        "state_a_label": "tGg'",
        "state_b_label": "tTt",
        "reference_delta_e_kcalmol": 3.34,
        "reference_level": "CCSD(T)/CBS",
        "citation": "Howard, Jorgensen & Kjaergaard, J. Am. Chem. Soc. 2005, 127, 17096; Cramer & Truhlar, J. Am. Chem. Soc. 1994",
        "presets": ["quick", "standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "[#1]-[#8]-[#6]-[#6]-[#8]-[#1]",
            "dihedrals": [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)],
            "state_a_deg": [180.0, 62.0, -52.0],
            "state_b_deg": [180.0, 180.0, 180.0],
            "state_a_windows": [(120.0, 180.0), (35.0, 95.0), (20.0, 95.0)],
            "state_b_windows": [(130.0, 180.0), (145.0, 180.0), (130.0, 180.0)],
            "use_abs": True,
        },
    },
    {
        "id": "fluoroethanol_ga",
        "name": "2-Fluoroethanol (Gg' -> Tt)",
        "smiles": "FCCO",
        "category": "Intramolecular H-Bond",
        "state_a_label": "Gg'",
        "state_b_label": "Tt",
        "reference_delta_e_kcalmol": 1.80,
        "reference_level": "MP2/TZP literature consensus (~1.8-2.0 kcal/mol)",
        "citation": "Dixon & Smart, J. Phys. Chem. 1991, 95, 1609 (DOI: 10.1021/j100157a020)",
        "presets": ["standard", "full"],
        "geometry_spec": {
            "type": "dihedrals",
            "smarts": "[#9]-[#6]-[#6]-[#8]-[#1]",
            "dihedrals": [(0, 1, 2, 3), (1, 2, 3, 4)],
            "state_a_deg": [62.0, -58.0],
            "state_b_deg": [180.0, 180.0],
            "state_a_windows": [(35.0, 95.0), (25.0, 95.0)],
            "state_b_windows": [(145.0, 180.0), (135.0, 180.0)],
            "use_abs": True,
        },
    },
    {
        "id": "cyclohexane_ct",
        "name": "Cyclohexane (Chair -> Twist-Boat)",
        "smiles": "C1CCCCC1",
        "category": "Ring Strain",
        "state_a_label": "Chair",
        "state_b_label": "Twist-Boat",
        "reference_delta_e_kcalmol": 5.97,
        "reference_level": "DLPNO-CCSD(T)/CBS electronic gap",
        "citation": "Stylianakis et al., J. Comput.-Aided Mol. Des. 2023, 37, 607-656 (DOI: 10.1007/s10822-023-00513-5); cf. Squillacote et al., J. Am. Chem. Soc. 1975, 97, 3244 (exp. IR)",
        "presets": ["quick", "standard", "full"],
        "geometry_spec": {
            "type": "ring6_chair_twist",
        },
    },
    {
        "id": "methylcyclohexane_ea",
        "name": "Methylcyclohexane (Eq -> Ax Chair)",
        "smiles": "CC1CCCCC1",
        "category": "Ring Strain",
        "state_a_label": "Equatorial",
        "state_b_label": "Axial",
        "reference_delta_e_kcalmol": 1.75,
        "reference_level": "Experimental A-value (Delta G°)",
        "citation": "Eliel & Wilen, Stereochemistry of Organic Compounds, Wiley, 1994",
        "presets": ["standard", "full"],
        "geometry_spec": {
            "type": "ring6_eq_ax",
        },
    },
]

ACCURACY_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in ACCURACY_SYSTEMS}

# ==============================================================================
# 2. Flexible Molecules for 2-Tier vs 3-Tier Speedup & Recovery Ablation
# ==============================================================================
SPEEDUP_MOLECULES: List[Dict[str, Any]] = [
    {
        "id": "n_pentane",
        "name": "n-Pentane",
        "smiles": "CCCCC",
        "n_rotors": 2,
        "presets": ["quick", "standard", "full"],
    },
    {
        "id": "n_hexane",
        "name": "n-Hexane",
        "smiles": "CCCCCC",
        "n_rotors": 3,
        "presets": ["quick", "standard", "full"],
    },
    {
        "id": "aspirin",
        "name": "Aspirin",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "n_rotors": 3,
        "presets": ["standard", "full"],
    },
    {
        "id": "dopamine",
        "name": "Dopamine",
        "smiles": "NCCc1ccc(O)c(O)c1",
        "n_rotors": 4,
        "presets": ["full"],
    },
    {
        "id": "ibuprofen",
        "name": "Ibuprofen",
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "n_rotors": 4,
        "presets": ["standard", "full"],
    },
    {
        "id": "melatonin",
        "name": "Melatonin",
        "smiles": "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
        "n_rotors": 5,
        "presets": ["full"],
    },
    {
        "id": "procaine",
        "name": "Procaine",
        "smiles": "CCN(CC)CCOC(=O)c1ccc(N)cc1",
        "n_rotors": 7,
        "presets": ["full"],
    },
]


def get_accuracy_systems(preset: str = "quick", subset: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Returns accuracy benchmark systems filtered by preset and optional ID list."""
    if subset:
        return [ACCURACY_BY_ID[sid] for sid in subset if sid in ACCURACY_BY_ID]
    return [s for s in ACCURACY_SYSTEMS if preset in s["presets"]]


def get_speedup_molecules(preset: str = "quick", subset: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Returns speedup ablation molecules filtered by preset and optional ID list."""
    if subset:
        by_id = {m["id"]: m for m in SPEEDUP_MOLECULES}
        return [by_id[mid] for mid in subset if mid in by_id]
    return [m for m in SPEEDUP_MOLECULES if preset in m["presets"]]


# ==============================================================================
# 3. Deterministic Conformer Builders & Geometric Verification
# ==============================================================================
def _build_seeded_mol(smiles: str, random_seed: int = 42) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    cid = AllChem.EmbedMolecule(mol, params)
    if cid == -1:
        AllChem.EmbedMolecule(mol, randomSeed=int(random_seed), useRandomCoords=True)
    return mol


def _mmff_minimize(mol: Chem.Mol, constraints: Optional[List[Tuple[int, int, int, int, float, float]]] = None) -> float:
    """Minimizes conformer 0 using MMFF94 (with optional torsion constraints) and returns unconstrained energy."""
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    if constraints:
        ff_c = AllChem.MMFFGetMoleculeForceField(mol, props, confId=0)
        for a, b, c, d, deg, fc in constraints:
            ff_c.MMFFAddTorsionConstraint(int(a), int(b), int(c), int(d), False, float(deg), float(deg), float(fc))
        ff_c.Minimize(maxIts=400)
    ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=0)
    ff.Minimize(maxIts=500)
    return float(ff.CalcEnergy())


def _match_dihedral_atoms(smiles: str, smarts: str, dihedrals: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    query = Chem.MolFromSmarts(smarts)
    match = mol.GetSubstructMatch(query)
    if not match:
        raise ValueError(f"SMARTS '{smarts}' did not match SMILES '{smiles}'.")
    return [tuple(int(match[i]) for i in d) for d in dihedrals]


def _get_methylcyclohexane_exo_dihedral(mol: Chem.Mol, ring_atoms: Tuple[int, ...]) -> Tuple[int, int, int, int]:
    """Finds (C_methyl, C1_ring, C2_ring, C3_ring) to distinguish equatorial vs axial methyl."""
    ring_set = set(ring_atoms)
    for idx_in_ring, a in enumerate(ring_atoms):
        atom = mol.GetAtomWithIdx(a)
        for nbr in atom.GetNeighbors():
            if nbr.GetAtomicNum() == 6 and nbr.GetIdx() not in ring_set:
                c_me = nbr.GetIdx()
                c1 = a
                c2 = ring_atoms[(idx_in_ring + 1) % 6]
                c3 = ring_atoms[(idx_in_ring + 2) % 6]
                return (c_me, c1, c2, c3)
    raise ValueError("Could not locate methyl substituent on methylcyclohexane ring.")


def prepare_conformer_pair(sys_spec: Dict[str, Any], random_seed: int = 42) -> Dict[str, Any]:
    """Deterministically builds and MMFF94-relaxes state A and state B for an accuracy system."""
    smiles = sys_spec["smiles"]
    spec = sys_spec["geometry_spec"]
    gtype = spec["type"]

    if gtype == "dihedrals":
        atom_quads = _match_dihedral_atoms(smiles, spec["smarts"], spec["dihedrals"])
        results = {}
        for label, targets in (("a", spec["state_a_deg"]), ("b", spec["state_b_deg"])):
            mol = _build_seeded_mol(smiles, random_seed=random_seed)
            conf = mol.GetConformer(0)
            constraints = []
            for quad, deg in zip(atom_quads, targets):
                rdMolTransforms.SetDihedralDeg(conf, *quad, float(deg))
                constraints.append((*quad, float(deg), 500.0))
            energy = _mmff_minimize(mol, constraints=constraints)
            results[label] = (Chem.MolToXYZBlock(mol), energy)
        xyz_a, e_a = results["a"]
        xyz_b, e_b = results["b"]

    elif gtype == "ring6_chair_twist":
        c_tors = [-54.3, 54.3, -54.3, 54.3, -54.3, 54.3]
        t_tors = [-29.2, 60.1, -29.2, -29.2, 60.1, -29.2]
        results = {}
        for label, tors in (("a", c_tors), ("b", t_tors)):
            mol = _build_seeded_mol(smiles, random_seed=random_seed)
            ring = find_rings(mol)[0]["atoms"]
            constraints = [
                (ring[k], ring[(k + 1) % 6], ring[(k + 2) % 6], ring[(k + 3) % 6], tors[k], 200.0)
                for k in range(6)
            ]
            energy = _mmff_minimize(mol, constraints=constraints)
            results[label] = (Chem.MolToXYZBlock(mol), energy)
        xyz_a, e_a = results["a"]
        xyz_b, e_b = results["b"]

    elif gtype == "ring6_eq_ax":
        chair_1 = [-54.3, 54.3, -54.3, 54.3, -54.3, 54.3]
        chair_2 = [54.3, -54.3, 54.3, -54.3, 54.3, -54.3]
        candidates = []
        for tors in (chair_1, chair_2):
            mol = _build_seeded_mol(smiles, random_seed=random_seed)
            ring = find_rings(mol)[0]["atoms"]
            constraints = [
                (ring[k], ring[(k + 1) % 6], ring[(k + 2) % 6], ring[(k + 3) % 6], tors[k], 200.0)
                for k in range(6)
            ]
            energy = _mmff_minimize(mol, constraints=constraints)
            exo_quad = _get_methylcyclohexane_exo_dihedral(mol, ring)
            xyz_block = Chem.MolToXYZBlock(mol)
            _, coords = parse_xyz(xyz_block)
            exo_dih = abs(calc_dihedral(coords[exo_quad[0]], coords[exo_quad[1]], coords[exo_quad[2]], coords[exo_quad[3]]))
            candidates.append((exo_dih, xyz_block, energy))
        # Equatorial has larger |C_me-C1-C2-C3| dihedral (~175° vs ~65° for axial)
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, xyz_a, e_a = candidates[0]
        _, xyz_b, e_b = candidates[1]

    else:
        raise ValueError(f"Unsupported geometry_spec type: {gtype}")

    is_valid, note = verify_conformer_geometry(sys_spec, xyz_a, xyz_b)
    return {
        "xyz_a": xyz_a,
        "xyz_b": xyz_b,
        "mmff_energy_a_kcalmol": e_a,
        "mmff_energy_b_kcalmol": e_b,
        "is_valid": is_valid,
        "geometry_note": note,
    }


def verify_conformer_geometry(sys_spec: Dict[str, Any], xyz_a: str, xyz_b: str) -> Tuple[bool, str]:
    """Verifies that optimized state A and state B remain in their intended conformational basins."""
    smiles = sys_spec["smiles"]
    spec = sys_spec["geometry_spec"]
    gtype = spec["type"]

    if gtype == "dihedrals":
        atom_quads = _match_dihedral_atoms(smiles, spec["smarts"], spec["dihedrals"])
        _, coords_a = parse_xyz(xyz_a)
        _, coords_b = parse_xyz(xyz_b)
        use_abs = spec.get("use_abs", True)

        vals_a = [calc_dihedral(coords_a[q[0]], coords_a[q[1]], coords_a[q[2]], coords_a[q[3]]) for q in atom_quads]
        vals_b = [calc_dihedral(coords_b[q[0]], coords_b[q[1]], coords_b[q[2]], coords_b[q[3]]) for q in atom_quads]

        ok_a = all(
            (lo <= (abs(v) if use_abs else v) <= hi)
            for v, (lo, hi) in zip(vals_a, spec["state_a_windows"])
        )
        ok_b = all(
            (lo <= (abs(v) if use_abs else v) <= hi)
            for v, (lo, hi) in zip(vals_b, spec["state_b_windows"])
        )
        if spec.get("state_b_opposite_sign") and len(vals_b) == 2:
            ok_b = ok_b and (vals_b[0] * vals_b[1] < 0.0)
        a_str = ", ".join(f"{v:.1f}°" for v in vals_a)
        b_str = ", ".join(f"{v:.1f}°" for v in vals_b)
        note = f"{sys_spec['state_a_label']}=[{a_str}] vs {sys_spec['state_b_label']}=[{b_str}]"
        return (ok_a and ok_b), note

    if gtype == "ring6_chair_twist":
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        ring = list(find_rings(mol)[0]["atoms"])
        _, coords_a = parse_xyz(xyz_a)
        _, coords_b = parse_xyz(xyz_b)
        qa, tha, pha = calc_cremer_pople_6(coords_a[ring])
        qb, thb, phb = calc_cremer_pople_6(coords_b[ring])
        cls_a = classify_6_ring_conformation(qa, tha, pha)
        cls_b = classify_6_ring_conformation(qb, thb, phb)
        ok = (cls_a == "Chair") and (cls_b in ("Twist-Boat", "Boat"))
        note = (
            f"{cls_a}(Q={qa:.2f}, θ={tha:.1f}°) vs "
            f"{cls_b}(Q={qb:.2f}, θ={thb:.1f}°, φ={phb:.1f}°)"
        )
        return ok, note

    if gtype == "ring6_eq_ax":
        mol_a = mol_from_smiles_and_xyz(smiles, xyz_a)
        ring = find_rings(mol_a)[0]["atoms"]
        exo_quad = _get_methylcyclohexane_exo_dihedral(mol_a, ring)
        _, coords_a = parse_xyz(xyz_a)
        _, coords_b = parse_xyz(xyz_b)
        ring_idx = list(ring)
        qa, tha, pha = calc_cremer_pople_6(coords_a[ring_idx])
        qb, thb, phb = calc_cremer_pople_6(coords_b[ring_idx])
        cls_a = classify_6_ring_conformation(qa, tha, pha)
        cls_b = classify_6_ring_conformation(qb, thb, phb)
        exo_a = abs(calc_dihedral(coords_a[exo_quad[0]], coords_a[exo_quad[1]], coords_a[exo_quad[2]], coords_a[exo_quad[3]]))
        exo_b = abs(calc_dihedral(coords_b[exo_quad[0]], coords_b[exo_quad[1]], coords_b[exo_quad[2]], coords_b[exo_quad[3]]))
        ok = (cls_a == "Chair") and (cls_b == "Chair") and (exo_a > 140.0) and (exo_b < 95.0)
        note = f"Eq({cls_a}, φ_exo={exo_a:.1f}°) vs Ax({cls_b}, φ_exo={exo_b:.1f}°)"
        return ok, note

    return True, "No geometric rule defined"


def mmff94_single_point_kcalmol(smiles: str, xyz_str: str) -> float:
    """Computes MMFF94 energy (kcal/mol) for a given XYZ geometry."""
    mol = mol_from_smiles_and_xyz(smiles, xyz_str)
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=0)
    return float(ff.CalcEnergy())


def mmff94_optimize_xyz(smiles: str, xyz_str: str) -> Tuple[str, float]:
    """Runs unconstrained MMFF94 minimization on an XYZ geometry and returns (xyz, energy_kcalmol)."""
    mol = mol_from_smiles_and_xyz(smiles, xyz_str)
    energy = _mmff_minimize(mol, constraints=None)
    return Chem.MolToXYZBlock(mol), energy


def make_unique_check_arr(vals: List[float]) -> np.ndarray:
    """Utility returning a float64 NumPy array."""
    return np.asarray(vals, dtype=np.float64)
