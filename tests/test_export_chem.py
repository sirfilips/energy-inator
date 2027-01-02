"""Tests for the energyinator.export_chem module."""

from energyinator.models import ConformerResult, CalculationResult
from energyinator.export_chem import (
    generate_orca_input,
    generate_gaussian_input,
    generate_multi_xyz_trajectory,
    generate_run_recipe
)

SAMPLE_XYZ = """3
Water
O   0.00000000   0.00000000   0.11740000
H   0.00000000   0.75700000  -0.46960000
H   0.00000000  -0.75700000  -0.46960000"""


def test_generate_orca_input():
    c = ConformerResult(conf_id=0, ff_energy=1.0, xyz_optimized=SAMPLE_XYZ)
    orca_inp = generate_orca_input(
        conf=c,
        method="b3lyp",
        basis="def2-SVP",
        solvent="water",
        charge=0,
        multiplicity=1,
        nprocs=4
    )
    assert "! B3LYP D3BJ def2-SVP def2/J Opt Freq CPCM(water)" in orca_inp
    assert "%pal nprocs 4 end" in orca_inp
    assert "* xyz 0 1" in orca_inp
    assert "O " in orca_inp
    assert orca_inp.strip().endswith("*")


def test_generate_gaussian_input():
    c = ConformerResult(conf_id=0, ff_energy=1.0, xyz_optimized=SAMPLE_XYZ)
    gau_inp = generate_gaussian_input(
        conf=c,
        method="b3lyp",
        basis="6-31G(d)",
        solvent="water",
        charge=0,
        multiplicity=1,
        nprocs=8,
        memory="16GB"
    )
    assert "%nprocshared=8" in gau_inp
    assert "%mem=16GB" in gau_inp
    assert "#p B3LYP/6-31G(d) opt freq scrf=(pcm,solvent=water)" in gau_inp
    assert "0 1" in gau_inp
    assert "O " in gau_inp


def test_generate_multi_xyz_trajectory():
    c1 = ConformerResult(conf_id=0, ff_energy=1.0, dft_energy_hartree=-76.4, delta_dft_kcalmol=0.0, boltzmann_pop=60.0, xyz_optimized=SAMPLE_XYZ)
    c2 = ConformerResult(conf_id=1, ff_energy=1.5, dft_energy_hartree=-76.399, delta_dft_kcalmol=0.63, boltzmann_pop=40.0, xyz_optimized=SAMPLE_XYZ)
    traj = generate_multi_xyz_trajectory([c1, c2], smiles="O")

    assert traj.count("3\n") == 2
    assert "Frame 0 | Conf 0" in traj
    assert "Frame 1 | Conf 1" in traj


def test_generate_run_recipe():
    res = CalculationResult(
        smiles="O",
        formal_charge=0,
        spin_multiplicity=1,
        method="wb97x-d",
        requested_method="b3lyp-d3bj",
        method_fallback_occurred=True,
        random_seed=123,
        basis="6-31G(d)",
        force_field="mmff94",
        min_energy_hartree=-76.4,
        min_energy_kcalmol=-47941.0,
        ensemble_dipole_debye=1.85,
        conformational_entropy_cal_mol_k=1.38
    )
    recipe = generate_run_recipe(res)
    assert recipe["target_molecule"]["smiles"] == "O"
    assert recipe["computational_parameters"]["method"] == "wb97x-d"
    assert recipe["computational_parameters"]["requested_method"] == "b3lyp-d3bj"
    assert recipe["computational_parameters"]["method_fallback_occurred"] is True
    assert recipe["computational_parameters"]["random_seed"] == 123
    assert recipe["ensemble_results_summary"]["ensemble_dipole_debye"] == 1.85
    assert recipe["ensemble_results_summary"]["conformational_entropy_cal_mol_k"] == 1.38
    assert recipe["platform"]["energyinator_version"] == "1.4.0"
    assert "rdkit_version" in recipe["platform"]
    assert "xtb_version" in recipe["platform"]
    assert "opt_method" in recipe["computational_parameters"]
    assert "opt_solvent" in recipe["computational_parameters"]
    assert "sp_solvent" in recipe["computational_parameters"]
    assert "conformational_entropy_term_kcalmol" in recipe["ensemble_results_summary"]
    assert "dft_grid_preset" in recipe["computational_parameters"]
    assert "n_workers_used" in recipe["computational_parameters"]


def test_orca_and_gaussian_method_mappings():
    c = ConformerResult(conf_id=0, ff_energy=1.0, xyz_optimized=SAMPLE_XYZ)

    orca_pbe = generate_orca_input(conf=c, method="pbe", basis="def2-SVP")
    assert "! PBE D3BJ def2-SVP def2/J" in orca_pbe
    assert "PBE0" not in orca_pbe

    orca_pbe0 = generate_orca_input(conf=c, method="pbe0", basis="def2-SVP")
    assert "! PBE0 D3BJ def2-SVP def2/J" in orca_pbe0

    orca_pople = generate_orca_input(conf=c, method="b3lyp", basis="6-31G(d)")
    assert "! B3LYP D3BJ 6-31G(d) AutoAux" in orca_pople

    gau_mem = generate_gaussian_input(conf=c, method="b3lyp", basis="6-31G(d)", memory="8 GB")
    assert "%mem=8GB" in gau_mem

    orca_mp2 = generate_orca_input(conf=c, method="mp2", basis="def2-SVP")
    assert "! RI-MP2 def2-SVP AutoAux" in orca_mp2

    gau_wb = generate_gaussian_input(conf=c, method="wb97x-d", basis="def2-SVP")
    assert "#p wB97XD/Def2SVP" in gau_wb

    gau_tz = generate_gaussian_input(conf=c, method="wb97x-d", basis="def2-TZVP")
    assert "#p wB97XD/Def2TZVP" in gau_tz

    gau_pbe = generate_gaussian_input(conf=c, method="pbe", basis="def2-SVP")
    assert "#p PBEPBE/Def2SVP" in gau_pbe

    # Solvent aliases synchronized with Psi4 SOLVENT_MAP
    for alias, expected_solv in [("h2o", "water"), ("dichloromethane", "dichloromethane")]:
        orca_s = generate_orca_input(conf=c, method="b3lyp", basis="def2-SVP", solvent=alias)
        gau_s = generate_gaussian_input(conf=c, method="b3lyp", basis="6-31G(d)", solvent=alias)
        assert f"CPCM({expected_solv})" in orca_s
        assert f"scrf=(pcm,solvent={expected_solv})" in gau_s
