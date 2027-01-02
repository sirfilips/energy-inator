import numpy as np
from rdkit import Chem
from energyinator.geometry import (
    align_xyz_on_subset,
    align_xyz_on_triad,
    calc_dihedral,
    find_rings,
    parse_xyz,
)
from energyinator.scan import (
    run_2d_dihedral_scan,
    run_dihedral_scan,
    run_generic_ring_scan,
    run_ring_inversion_6,
)
from gui.components.viewer3d import build_interactive_pes_html, build_interactive_ring_html


def test_dihedral_scan_mmff94():
    # Scan butane C0-C1-C2-C3
    res = run_dihedral_scan(
        smiles="CCCC",
        xyz_str="",
        atom_indices=(0, 1, 2, 3),
        step_deg=30,
        engine="mmff94",
        relaxed=True
    )

    assert len(res["angles"]) == 13  # 0 to 360 in 30 deg steps
    assert res["min_angle"] == 180  # anti is the global minimum
    assert res["max_barrier_kcalmol"] > 3.0
    assert len(res["xyz_list"]) == 13
    assert res["delta_kcalmol"][6] == 0.0  # 180 degrees corresponds to index 6
    assert res["relaxed"] is True


def test_dihedral_scan_mmff94s_and_invalid_engine():
    import pytest
    res_s = run_dihedral_scan(
        smiles="CCCC", xyz_str="", atom_indices=(0, 1, 2, 3), step_deg=60, engine="mmff94s", relaxed=True
    )
    assert res_s["min_angle"] == 180
    with pytest.raises(ValueError):
        run_dihedral_scan(smiles="CCCC", xyz_str="", atom_indices=(0, 1, 2, 3), step_deg=60, engine="xtb")
    with pytest.raises(ValueError):
        run_2d_dihedral_scan(
            smiles="CCCC", xyz_str="", dihedral_1=(0, 1, 2, 3), dihedral_2=(0, 1, 2, 3), step_deg=90, engine="xtb"
        )


def test_dihedral_scan_2d():
    # 2D scan on pentane or butane
    res_2d = run_2d_dihedral_scan(
        smiles="CCCC",
        xyz_str="",
        dihedral_1=(0, 1, 2, 3),
        dihedral_2=(0, 1, 2, 3),
        step_deg=60,
        engine="mmff94",
        relaxed=False
    )
    assert len(res_2d["angles_1"]) == 7  # 0, 60, 120, 180, 240, 300, 360
    assert len(res_2d["angles_2"]) == 7
    assert len(res_2d["delta_z"]) == 7
    assert len(res_2d["delta_z"][0]) == 7
    assert res_2d["max_barrier_kcalmol"] >= 0.0


def test_dihedral_scan_returns_min_idx():
    res = run_dihedral_scan(
        smiles="CCCC",
        xyz_str="",
        atom_indices=(0, 1, 2, 3),
        step_deg=30,
        engine="mmff94",
        relaxed=True
    )
    assert "min_idx" in res
    assert res["angles"][res["min_idx"]] == res["min_angle"]


def test_align_xyz_on_triad_preserves_stationary_atoms():
    res = run_dihedral_scan(
        smiles="CCCC",
        xyz_str="",
        atom_indices=(0, 1, 2, 3),
        step_deg=60,
        engine="mmff94",
        relaxed=False
    )
    ref_xyz = res["xyz_list"][3]  # 180 deg
    tgt_xyz = res["xyz_list"][1]  # 60 deg
    aligned_xyz = align_xyz_on_triad(ref_xyz, tgt_xyz, (0, 1, 2))

    _, p_ref = parse_xyz(ref_xyz)
    _, q_aln = parse_xyz(aligned_xyz)

    for idx in (0, 1, 2):
        assert np.linalg.norm(q_aln[idx] - p_ref[idx]) < 1e-6

    dih = abs(calc_dihedral(q_aln[0], q_aln[1], q_aln[2], q_aln[3]))
    assert abs(dih - 60.0) < 1e-3


def test_build_interactive_pes_html():
    res = run_dihedral_scan(
        smiles="CCCC",
        xyz_str="",
        atom_indices=(0, 1, 2, 3),
        step_deg=60,
        engine="mmff94",
        relaxed=True
    )
    syms, _ = parse_xyz(res["xyz_list"][0])
    atom_names = [f"{s}{i}" for i, s in enumerate(syms)]
    html = build_interactive_pes_html(
        angles=res["angles"],
        delta_kcalmol=res["delta_kcalmol"],
        xyz_list=res["xyz_list"],
        dihedral_atoms=(0, 1, 2, 3),
        atom_names=atom_names,
        min_idx=res["min_idx"],
        title="Test PES Hover"
    )
    assert "plotly_hover" in html
    assert "addModelsAsFrames" in html
    assert "setFrame" in html
    assert '"dihedralAtoms": [0, 1, 2, 3]' in html


def test_find_rings_and_align_subset():
    mol_cyc = Chem.AddHs(Chem.MolFromSmiles("C1CCCCC1"))
    rings_cyc = find_rings(mol_cyc)
    assert len(rings_cyc) == 1
    assert rings_cyc[0]["size"] == 6
    assert rings_cyc[0]["is_aromatic"] is False

    mol_benz = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    rings_benz = find_rings(mol_benz)
    assert len(rings_benz) == 1
    assert rings_benz[0]["is_aromatic"] is True

    assert find_rings(Chem.AddHs(Chem.MolFromSmiles("CCCC"))) == []


def test_ring_inversion_6_cyclohexane():
    mol = Chem.AddHs(Chem.MolFromSmiles("C1CCCCC1"))
    ring = find_rings(mol)[0]["atoms"]
    res = run_ring_inversion_6(
        smiles="C1CCCCC1",
        xyz_str="",
        ring_atoms=ring,
        n_steps_half=10,
        include_pseudorotation=True,
        engine="mmff94"
    )
    assert res["mode"] == "ring6_cremer_pople"
    assert len(res["coords_x"]) == 21
    assert res["delta_kcalmol"][0] < 0.2
    assert res["delta_kcalmol"][-1] < 0.2
    assert 8.0 <= res["max_barrier_kcalmol"] <= 13.0
    assert 4.5 <= res["twist_delta_kcalmol"] <= 7.5
    assert res["boat_barrier_kcalmol"] is not None and res["boat_barrier_kcalmol"] > 0.3
    assert len(res["pseudo_x"]) == len(res["pseudo_xyz_list"]) > 0

    aligned = align_xyz_on_subset(res["xyz_list"][0], res["xyz_list"][5], list(ring))
    syms, coords = parse_xyz(aligned)
    assert len(syms) == 18
    assert np.isfinite(coords).all()


def test_ring_inversion_6_methylcyclohexane():
    mol = Chem.AddHs(Chem.MolFromSmiles("CC1CCCCC1"))
    ring = find_rings(mol)[0]["atoms"]
    res = run_ring_inversion_6(
        smiles="CC1CCCCC1",
        xyz_str="",
        ring_atoms=ring,
        n_steps_half=10,
        include_pseudorotation=False,
        engine="mmff94"
    )
    assert res["chair_diff_kcalmol"] > 0.5
    assert res["pseudo_x"] == []


def test_generic_ring_scan_thf_and_cycloheptane():
    for smi, expected_size in [("C1CCOC1", 5), ("C1CCCCCC1", 7)]:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        ring = find_rings(mol)[0]["atoms"]
        assert len(ring) == expected_size
        res = run_generic_ring_scan(
            smiles=smi,
            xyz_str="",
            ring_atoms=ring,
            torsion_index=0,
            step_deg=15,
            engine="mmff94"
        )
        assert res["mode"] == "ring_generic"
        assert len(res["coords_x"]) == len(res["xyz_list"]) >= 5
        assert res["max_barrier_kcalmol"] >= 0.0
        assert res["delta_kcalmol"][res["min_idx"]] == 0.0


def test_build_interactive_ring_html():
    mol = Chem.AddHs(Chem.MolFromSmiles("C1CCCCC1"))
    ring = find_rings(mol)[0]["atoms"]
    res = run_ring_inversion_6(
        smiles="C1CCCCC1",
        xyz_str="",
        ring_atoms=ring,
        n_steps_half=5,
        include_pseudorotation=True,
        engine="mmff94"
    )
    syms, _ = parse_xyz(res["xyz_list"][0])
    atom_names = [f"{s}{i}" for i, s in enumerate(syms)]
    html = build_interactive_ring_html(
        coords_x=res["coords_x"],
        delta_kcalmol=res["delta_kcalmol"],
        xyz_list=res["xyz_list"],
        ring_atoms=list(ring),
        atom_names=atom_names,
        min_idx=res["min_idx"],
        pseudo_x=res["pseudo_x"],
        pseudo_delta_kcalmol=res["pseudo_delta_kcalmol"],
        pseudo_xyz_list=res["pseudo_xyz_list"],
        annotations=[{"x": 0.0, "y": 0.0, "text": "Chair"}]
    )
    assert "plotly_hover" in html
    assert "addModelsAsFrames" in html
    assert "setFrame" in html
    assert '"hasPseudo": true' in html
    assert "Pseudorotation" in html
