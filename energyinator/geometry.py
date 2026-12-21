"""Geometric utilities, coordinate transformations, and XYZ handling for molecular modeling."""

import numpy as np
from typing import Any, List, Tuple, Optional, Dict
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D


def parse_xyz(xyz_str: str) -> Tuple[List[str], np.ndarray]:
    """Parses an XYZ coordinate string into atomic symbols and an Nx3 NumPy coordinate array.

    Correctly handles standard 2-line XYZ headers (atom count and comment line)
    as well as raw coordinate lines.
    """
    lines = xyz_str.strip().splitlines()
    if len(lines) >= 2 and lines[0].strip().isdigit():
        lines = lines[2:]

    symbols: List[str] = []
    coords: List[List[float]] = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 4:
            symbols.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])

    return symbols, np.array(coords, dtype=np.float64)


def parse_xyz_coords(xyz_str: str) -> List[Tuple[float, float, float]]:
    """Convenience helper returning coordinates as a list of 3-tuples (x, y, z)."""
    _, coords_np = parse_xyz(xyz_str)
    return [tuple(pt) for pt in coords_np]


def format_xyz(symbols: List[str], coords: np.ndarray, comment: str = "") -> str:
    """Formats atomic symbols and coordinates into a standard XYZ formatted string."""
    natoms = len(symbols)
    lines = [str(natoms), comment]
    for sym, (x, y, z) in zip(symbols, coords):
        lines.append(f"{sym:<2} {x:14.8f} {y:14.8f} {z:14.8f}")
    return "\n".join(lines)


def calc_distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Calculates the Euclidean distance in Angstroms between two points."""
    return float(np.linalg.norm(np.asarray(p1) - np.asarray(p2)))


def calc_angle(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Calculates the valence angle in degrees formed by p1-p2-p3 (vertex at p2)."""
    v1 = np.asarray(p1) - np.asarray(p2)
    v2 = np.asarray(p3) - np.asarray(p2)
    denom = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denom < 1e-9:
        return 0.0
    cosine = np.dot(v1, v2) / denom
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def calc_dihedral(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> float:
    """Calculates the dihedral (torsional) angle in degrees defined by four points p1-p2-p3-p4."""
    p1 = np.asarray(p1)
    p2 = np.asarray(p2)
    p3 = np.asarray(p3)
    p4 = np.asarray(p4)

    b0 = -1.0 * (p2 - p1)
    b1 = p3 - p2
    b2 = p4 - p3
    norm_b1 = np.linalg.norm(b1)
    if norm_b1 < 1e-9:
        return 0.0
    b1 /= norm_b1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def kabsch_align_xyz(ref_xyz_str: str, target_xyz_str: str) -> str:
    """Aligns and overlays target coordinates onto reference coordinates using the Kabsch algorithm."""
    symbols_ref, P = parse_xyz(ref_xyz_str)
    symbols_tgt, Q = parse_xyz(target_xyz_str)

    if len(P) != len(Q) or len(P) == 0:
        return target_xyz_str

    p_center = np.mean(P, axis=0)
    q_center = np.mean(Q, axis=0)

    P_c = P - p_center
    Q_c = Q - q_center

    H = np.dot(Q_c.T, P_c)
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)

    Q_aligned = np.dot(Q_c, R.T) + p_center
    return format_xyz(symbols_tgt, Q_aligned, comment="Aligned conformer")


def align_xyz_on_triad(
    ref_xyz_str: str,
    target_xyz_str: str,
    triad_indices: Tuple[int, int, int]
) -> str:
    """Aligns target XYZ onto reference XYZ keeping a stationary 3-atom local frame (a1, a2, a3) fixed."""
    symbols_ref, P = parse_xyz(ref_xyz_str)
    symbols_tgt, Q = parse_xyz(target_xyz_str)

    n = len(P)
    if n == 0 or len(Q) != n:
        return kabsch_align_xyz(ref_xyz_str, target_xyz_str)

    a1, a2, a3 = triad_indices
    if any(idx < 0 or idx >= n for idx in (a1, a2, a3)) or len({a1, a2, a3}) != 3:
        return kabsch_align_xyz(ref_xyz_str, target_xyz_str)

    def _local_basis(coords: np.ndarray) -> Optional[np.ndarray]:
        v1 = coords[a3] - coords[a2]
        n1 = np.linalg.norm(v1)
        if n1 < 1e-6:
            return None
        u1 = v1 / n1

        v_side = coords[a1] - coords[a2]
        n_side = np.cross(v_side, u1)
        n3 = np.linalg.norm(n_side)
        if n3 < 1e-6:
            return None
        u3 = n_side / n3
        u2 = np.cross(u3, u1)
        return np.column_stack([u1, u2, u3])

    b_ref = _local_basis(P)
    b_tgt = _local_basis(Q)
    if b_ref is None or b_tgt is None:
        return kabsch_align_xyz(ref_xyz_str, target_xyz_str)

    # Proper rotation R (det = +1) mapping target local frame to reference local frame
    R = np.dot(b_ref, b_tgt.T)
    Q_aligned = np.dot(Q - Q[a2], R.T) + P[a2]
    return format_xyz(symbols_tgt, Q_aligned, comment="Aligned PES frame")


def align_xyz_on_subset(
    ref_xyz_str: str,
    target_xyz_str: str,
    atom_indices: List[int]
) -> str:
    """Aligns target XYZ onto reference XYZ via Kabsch rotation/translation computed on atom_indices."""
    symbols_ref, P = parse_xyz(ref_xyz_str)
    symbols_tgt, Q = parse_xyz(target_xyz_str)

    n = len(P)
    if n == 0 or len(Q) != n:
        return kabsch_align_xyz(ref_xyz_str, target_xyz_str)

    valid_idx = [int(i) for i in atom_indices if 0 <= int(i) < n]
    if len(valid_idx) < 3:
        return kabsch_align_xyz(ref_xyz_str, target_xyz_str)

    P_sub = P[valid_idx]
    Q_sub = Q[valid_idx]

    p_center = np.mean(P_sub, axis=0)
    q_center = np.mean(Q_sub, axis=0)

    P_c = P_sub - p_center
    Q_c = Q_sub - q_center

    H = np.dot(Q_c.T, P_c)
    U, _, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)

    Q_aligned = np.dot(Q - q_center, R.T) + p_center
    return format_xyz(symbols_tgt, Q_aligned, comment="Aligned ring frame")


def mol_from_smiles_and_xyz(smiles: str, xyz_str: str, random_seed: int = 42) -> Chem.Mol:
    """Builds an RDKit Chem.Mol with explicit hydrogens and conformer 0 populated from an XYZ string.

    If xyz_str is empty or mismatched in atom count, falls back to deterministic seeded ETKDGv3 embedding.
    """
    mol_base = Chem.MolFromSmiles(smiles)
    if mol_base is None:
        raise ValueError(f"Invalid SMILES: '{smiles}'")
    mol = Chem.AddHs(mol_base)

    symbols, coords = parse_xyz(xyz_str)
    if len(symbols) != mol.GetNumAtoms():
        params = AllChem.ETKDGv3()
        params.randomSeed = int(random_seed)
        cid = AllChem.EmbedMolecule(mol, params)
        if cid == -1:
            AllChem.EmbedMolecule(mol, randomSeed=int(random_seed), useRandomCoords=True)
        return mol

    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, pt in enumerate(coords):
        conf.SetAtomPosition(i, Point3D(float(pt[0]), float(pt[1]), float(pt[2])))

    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    return mol


def find_rotatable_dihedrals(mol: Chem.Mol) -> List[Dict[str, Any]]:
    """Detects rotatable bonds and suggests 4-atom dihedral definitions (a1-a2-a3-a4).

    Returns a list of dicts with:
      - 'atoms': (a1, a2, a3, a4)
      - 'bond': (a2, a3)
      - 'label': human-readable description (e.g. 'C1 - C2')
    """
    # Smarts query for single bonds between non-terminal heavy atoms or key polar rotors
    pattern = Chem.MolFromSmarts("[!$(*#*)&!D1]-!@[!$(*#*)&!D1]")
    if not pattern:
        return []

    matches = mol.GetSubstructMatches(pattern)
    dihedrals = []

    for (a2, a3) in matches:
        atom2 = mol.GetAtomWithIdx(a2)
        atom3 = mol.GetAtomWithIdx(a3)

        # Pick a neighbor for a2 distinct from a3
        a1 = None
        for n in atom2.GetNeighbors():
            idx = n.GetIdx()
            if idx != a3:
                # Prefer heavy atoms over H if possible
                if a1 is None or (n.GetAtomicNum() > 1 and mol.GetAtomWithIdx(a1).GetAtomicNum() == 1):
                    a1 = idx

        # Pick a neighbor for a3 distinct from a2
        a4 = None
        for n in atom3.GetNeighbors():
            idx = n.GetIdx()
            if idx != a2:
                if a4 is None or (n.GetAtomicNum() > 1 and mol.GetAtomWithIdx(a4).GetAtomicNum() == 1):
                    a4 = idx

        if a1 is not None and a4 is not None and len({a1, a2, a3, a4}) == 4:
            sym1 = mol.GetAtomWithIdx(a1).GetSymbol()
            sym2 = atom2.GetSymbol()
            sym3 = atom3.GetSymbol()
            sym4 = mol.GetAtomWithIdx(a4).GetSymbol()
            label = f"{sym2}{a2} - {sym3}{a3} ({sym1}{a1}-{sym2}{a2}-{sym3}{a3}-{sym4}{a4})"
            dihedrals.append({
                "atoms": (a1, a2, a3, a4),
                "bond": (a2, a3),
                "label": label
            })

    return dihedrals


def find_rings(mol: Chem.Mol) -> List[Dict[str, Any]]:
    """Detects cyclic substructures (size >= 4) in an RDKit molecule.

    Returns a list of dicts sorted with flexible 6-membered rings first:
      - 'atoms': tuple of cyclic atom indices
      - 'size': ring size
      - 'is_aromatic': bool (True if all ring bonds are aromatic)
      - 'label': human-readable ring description
    """
    ring_info = mol.GetRingInfo()
    raw_rings = [tuple(int(a) for a in r) for r in ring_info.AtomRings() if len(r) >= 4]
    if not raw_rings:
        return []

    rings: List[Dict[str, Any]] = []
    for r in raw_rings:
        size = len(r)
        all_arom = True
        for k in range(size):
            b = mol.GetBondBetweenAtoms(r[k], r[(k + 1) % size])
            if b is None or not b.GetIsAromatic():
                all_arom = False
                break

        atom_desc = "-".join(f"{mol.GetAtomWithIdx(idx).GetSymbol()}{idx}" for idx in r)
        arom_suffix = " [Aromatic]" if all_arom else ""
        label = f"{size}-membered ring ({atom_desc}){arom_suffix}"
        rings.append({
            "atoms": r,
            "size": size,
            "is_aromatic": all_arom,
            "label": label
        })

    rings.sort(key=lambda item: (item["is_aromatic"], item["size"] != 6, item["size"]))
    return rings


def calc_cremer_pople_6(ring_coords: np.ndarray) -> Tuple[float, float, float]:
    """Computes Cremer-Pople ring-puckering coordinates (Q, theta, phi) for a 6-membered ring.

    Reference: Cremer, D.; Pople, J. A., J. Am. Chem. Soc. 1975, 97 (6), 1354-1358.

    Args:
        ring_coords: (6, 3) array of sequential ring-atom Cartesian coordinates in Å.

    Returns:
        (Q_angstrom, theta_deg, phi_deg) where:
          - Q >= 0 is total puckering amplitude (Å)
          - theta in [0, 180] degrees (Chair: ~0° or ~180°; Boat/Twist-Boat: ~90°)
          - phi in [0, 360) degrees (Boat: multiples of 60°; Twist-Boat: odd multiples of 30°)
    """
    pts = np.asarray(ring_coords, dtype=np.float64)
    if pts.shape != (6, 3):
        raise ValueError(f"Expected (6, 3) ring coordinate array, got {pts.shape}.")

    # Translate geometric center to origin
    centered = pts - np.mean(pts, axis=0)

    # Define mean ring plane via Cremer-Pople basis vectors R' and R''
    j_idx = np.arange(6, dtype=np.float64)
    angles = (2.0 * np.pi * j_idx) / 6.0
    r_prime = np.sum(centered * np.sin(angles)[:, None], axis=0)
    r_double = np.sum(centered * np.cos(angles)[:, None], axis=0)

    normal = np.cross(r_prime, r_double)
    norm_val = np.linalg.norm(normal)
    if norm_val < 1e-12:
        return 0.0, 0.0, 0.0
    n_hat = normal / norm_val

    # Out-of-plane displacements z_j along the mean-plane normal
    z = centered @ n_hat

    # Fourier amplitudes for N = 6 (m = 2 and m = 3)
    factor_2 = np.sqrt(2.0 / 6.0)
    a2 = factor_2 * np.sum(z * np.cos(2.0 * angles))
    b2 = -factor_2 * np.sum(z * np.sin(2.0 * angles))
    q2 = float(np.hypot(a2, b2))
    phi_rad = np.arctan2(b2, a2)
    phi_deg = float(np.degrees(phi_rad) % 360.0)

    q3 = float((1.0 / np.sqrt(6.0)) * np.sum(z * ((-1.0) ** j_idx)))
    q_total = float(np.hypot(q2, q3))
    if q_total < 1e-12:
        return 0.0, 0.0, 0.0

    theta_deg = float(np.degrees(np.arccos(np.clip(q3 / q_total, -1.0, 1.0))))
    return q_total, theta_deg, phi_deg


def classify_6_ring_conformation(q_total: float, theta_deg: float, phi_deg: float) -> str:
    """Classifies a 6-membered ring conformation from its Cremer-Pople parameters (Q, theta, phi)."""
    if q_total < 0.05:
        return "Planar"

    # Polar angle distance from Chair poles (0° or 180°)
    if theta_deg <= 22.0 or theta_deg >= 158.0:
        return "Chair"

    # Equatorial region around theta = 90°: Boat vs Twist-Boat
    if 65.0 <= theta_deg <= 115.0:
        phi_mod = phi_deg % 60.0
        dist_to_boat = min(phi_mod, 60.0 - phi_mod)
        if dist_to_boat <= 12.0:
            return "Boat"
        return "Twist-Boat"

    return "Half-Chair / Envelope"
