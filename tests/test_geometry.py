"""Tests for the energyinator.geometry module."""

import numpy as np
from rdkit import Chem
from energyinator.geometry import (
    parse_xyz,
    parse_xyz_coords,
    format_xyz,
    calc_distance,
    calc_angle,
    calc_dihedral,
    kabsch_align_xyz,
    mol_from_smiles_and_xyz,
    find_rotatable_dihedrals,
    find_rings,
    calc_cremer_pople_6,
    classify_6_ring_conformation,
)

SAMPLE_XYZ = """3
Water molecule
O   0.00000000   0.00000000   0.11740000
H   0.00000000   0.75700000  -0.46960000
H   0.00000000  -0.75700000  -0.46960000"""


def test_parse_and_format_xyz():
    symbols, coords = parse_xyz(SAMPLE_XYZ)
    assert symbols == ["O", "H", "H"]
    assert coords.shape == (3, 3)
    assert np.isclose(coords[0, 2], 0.1174)

    coords_list = parse_xyz_coords(SAMPLE_XYZ)
    assert len(coords_list) == 3
    assert isinstance(coords_list[0], tuple)

    formatted = format_xyz(symbols, coords, comment="Reconstructed")
    lines = formatted.splitlines()
    assert lines[0] == "3"
    assert lines[1] == "Reconstructed"
    assert lines[2].startswith("O ")


def test_geometric_measures():
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([1.0, 0.0, 0.0])
    p3 = np.array([1.0, 1.0, 0.0])
    p4 = np.array([1.0, 1.0, 1.0])

    dist = calc_distance(p1, p2)
    assert np.isclose(dist, 1.0)

    angle = calc_angle(p1, p2, p3)
    assert np.isclose(angle, 90.0)

    dihedral = calc_dihedral(p1, p2, p3, p4)
    assert np.isclose(abs(dihedral), 90.0)


def test_kabsch_alignment():
    # Test identical geometry has RMSD near zero
    aligned = kabsch_align_xyz(SAMPLE_XYZ, SAMPLE_XYZ)
    _, coords_orig = parse_xyz(SAMPLE_XYZ)
    _, coords_aligned = parse_xyz(aligned)
    assert np.allclose(coords_orig, coords_aligned, atol=1e-5)


def test_mol_from_smiles_and_xyz():
    mol = mol_from_smiles_and_xyz("O", SAMPLE_XYZ)
    assert mol.GetNumAtoms() == 3
    assert mol.GetNumConformers() == 1
    pos0 = mol.GetConformer(0).GetAtomPosition(0)
    assert np.isclose(pos0.z, 0.1174, atol=1e-3)


def test_find_rotatable_dihedrals():
    # Butane: CCCC has central C-C rotatable bond
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    dihedrals = find_rotatable_dihedrals(mol)
    assert len(dihedrals) >= 1
    atoms = dihedrals[0]["atoms"]
    assert len(atoms) == 4
    assert len(set(atoms)) == 4


def test_cremer_pople_and_classification():
    # Regular planar hexagon (benzene-like)
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    planar = np.column_stack([1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)])
    q_p, th_p, ph_p = calc_cremer_pople_6(planar)
    assert q_p < 1e-6
    assert classify_6_ring_conformation(q_p, th_p, ph_p) == "Planar"

    # Ideal chair (alternating +/- z displacements)
    z_chair = np.array([0.23, -0.23, 0.23, -0.23, 0.23, -0.23])
    chair = np.column_stack([1.4 * np.cos(angles), 1.4 * np.sin(angles), z_chair])
    q_c, th_c, ph_c = calc_cremer_pople_6(chair)
    assert q_c > 0.4
    assert classify_6_ring_conformation(q_c, th_c, ph_c) == "Chair"

    # Ideal boat (phi = 0, cos(2*angle) pattern)
    z_boat = 0.4 * np.cos(2 * angles)
    boat = np.column_stack([1.4 * np.cos(angles), 1.4 * np.sin(angles), z_boat])
    q_b, th_b, ph_b = calc_cremer_pople_6(boat)
    assert abs(th_b - 90.0) < 1e-3
    assert classify_6_ring_conformation(q_b, th_b, ph_b) == "Boat"

    # Ideal twist-boat (phi = 30 deg, sin(2*angle) pattern)
    z_twist = 0.4 * np.sin(2 * angles)
    twist = np.column_stack([1.4 * np.cos(angles), 1.4 * np.sin(angles), z_twist])
    q_t, th_t, ph_t = calc_cremer_pople_6(twist)
    assert abs(th_t - 90.0) < 1e-3
    assert classify_6_ring_conformation(q_t, th_t, ph_t) == "Twist-Boat"


def test_mol_from_smiles_and_xyz_deterministic():
    m1 = mol_from_smiles_and_xyz("CC1CCCCC1", "", random_seed=42)
    m2 = mol_from_smiles_and_xyz("CC1CCCCC1", "", random_seed=42)
    c1 = np.array([list(m1.GetConformer(0).GetAtomPosition(i)) for i in range(m1.GetNumAtoms())])
    c2 = np.array([list(m2.GetConformer(0).GetAtomPosition(i)) for i in range(m2.GetNumAtoms())])
    assert np.allclose(c1, c2, atol=1e-6)
    rings = find_rings(m1)
    assert len(rings) == 1 and rings[0]["size"] == 6
