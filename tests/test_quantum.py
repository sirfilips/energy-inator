from unittest.mock import patch
import numpy as np
from energyinator.quantum import (
    _compute_uhf_spin_s2,
    generate_orbital_cube,
    run_psi4_calculation,
    setup_psi4,
    close_psi4,
)

H2O_XYZ = """3
Water molecule
O  0.000000  0.000000 -0.079136
H  0.000000 -0.707107  0.627971
H  0.000000  0.707107  0.627971"""

CH3_XYZ = """4
Methyl radical
C  0.000000  0.000000  0.000000
H  1.080000  0.000000  0.000000
H -0.540000  0.935307  0.000000
H -0.540000 -0.935307  0.000000"""


def test_generate_orbital_cube_homo():
    res = generate_orbital_cube(
        xyz_str=H2O_XYZ,
        orbital_type="HOMO",
        method="scf",
        basis="sto-3g",
        grid_spacing=0.45
    )
    assert res is not None
    assert res["orbital_type"] == "HOMO"
    assert res["orbital_idx"] == 5  # H2O has 10 electrons -> 5 doubly occupied orbitals
    assert isinstance(res["orbital_energy_ev"], float)
    assert res["orbital_energy_ev"] < 0  # Bound occupied orbital
    assert isinstance(res["cube_data"], str)
    assert len(res["cube_data"]) > 1000
    assert "Psi4" in res["cube_data"] or "Cube" in res["cube_data"]


def test_generate_orbital_cube_lumo():
    homo_res = generate_orbital_cube(
        xyz_str=H2O_XYZ,
        orbital_type="HOMO",
        method="scf",
        basis="sto-3g",
        grid_spacing=0.5
    )
    lumo_res = generate_orbital_cube(
        xyz_str=H2O_XYZ,
        orbital_type="LUMO",
        method="scf",
        basis="sto-3g",
        grid_spacing=0.5
    )
    assert homo_res is not None
    assert lumo_res is not None
    assert lumo_res["orbital_idx"] == 6
    assert lumo_res["orbital_energy_ev"] > homo_res["orbital_energy_ev"]


def test_generate_orbital_cube_invalid():
    # Test graceful handling with invalid orbital or broken XYZ
    bad_res = generate_orbital_cube(
        xyz_str="bad xyz",
        orbital_type="HOMO",
        method="scf",
        basis="sto-3g"
    )
    assert bad_res is None


def test_run_psi4_frequencies_and_temperature():
    setup_psi4(memory="1 GB", threads=1, basis="sto-3g")
    try:
        res = run_psi4_calculation(
            xyz_block=H2O_XYZ,
            conf_id=0,
            charge=0,
            multiplicity=1,
            method="hf",
            basis="sto-3g",
            sp_only=False,
            calc_frequencies=True,
            temperature_k=350.0,
        )
        assert res is not None
        assert res["is_true_minimum"] is True
        assert res["n_imaginary_freqs"] == 0
        assert res["lowest_freq_cm1"] is not None and res["lowest_freq_cm1"] > 0.0
        assert res["entropy_cal_mol_k"] is not None and res["entropy_cal_mol_k"] > 0.0
        assert res["gibbs_hartree"] is not None
        assert res["method_fallback_occurred"] is False
    finally:
        close_psi4()


def test_run_psi4_open_shell_radical():
    setup_psi4(memory="1 GB", threads=1, basis="sto-3g")
    try:
        res = run_psi4_calculation(
            xyz_block=CH3_XYZ,
            conf_id=0,
            charge=0,
            multiplicity=2,
            method="hf",
            basis="sto-3g",
            sp_only=True,
        )
        assert res is not None
        assert res["energy_hartree"] < -38.0
        assert res["homo_ev"] is not None
        assert res["lumo_ev"] is not None
        assert res["gap_ev"] is not None
        assert res["spin_s2_ideal"] == 0.75
        assert res["spin_s2"] is not None
        assert 0.74 <= res["spin_s2"] <= 0.85 and res["gap_ev"] > 0.0
    finally:
        close_psi4()


def test_run_psi4_strict_method_blocks_fallback():
    setup_psi4(memory="1 GB", threads=1, basis="sto-3g")
    try:
        with patch("energyinator.quantum.psi4.energy", side_effect=RuntimeError("dftd3 executable missing")):
            res = run_psi4_calculation(
                xyz_block=H2O_XYZ,
                conf_id=0,
                charge=0,
                multiplicity=1,
                method="b3lyp-d3bj",
                basis="sto-3g",
                sp_only=True,
                allow_method_fallback=False,
            )
            assert res is None
    finally:
        close_psi4()


def test_run_psi4_skip_opt_frequencies():
    setup_psi4(memory="1 GB", threads=1, basis="sto-3g")
    try:
        opt_res = run_psi4_calculation(
            xyz_block=H2O_XYZ,
            conf_id=0,
            charge=0,
            multiplicity=1,
            method="hf",
            basis="sto-3g",
            sp_only=False,
            calc_frequencies=False,
        )
        assert opt_res is not None

        with patch("energyinator.quantum.psi4.optimize", side_effect=AssertionError("psi4.optimize should not be called")):
            freq_res = run_psi4_calculation(
                xyz_block=opt_res["xyz_optimized"],
                conf_id=0,
                charge=0,
                multiplicity=1,
                method="hf",
                basis="sto-3g",
                sp_only=False,
                calc_frequencies=True,
                temperature_k=350.0,
                skip_opt=True,
            )
        assert freq_res is not None
        assert freq_res["gibbs_hartree"] is not None
        assert freq_res["n_imaginary_freqs"] == 0
        assert freq_res["lowest_freq_cm1"] is not None and freq_res["lowest_freq_cm1"] > 0.0
        assert freq_res["is_true_minimum"] is True
        assert freq_res["entropy_cal_mol_k"] is not None and freq_res["entropy_cal_mol_k"] > 0.0
        assert freq_res["dipole_debye"] is not None
    finally:
        close_psi4()


class _MockWfn:
    def __init__(self, nalpha: int, nbeta: int, s_mat, ca_occ, cb_occ):
        self._nalpha = nalpha
        self._nbeta = nbeta
        self._s = s_mat
        self._ca = ca_occ
        self._cb = cb_occ

    def has_scalar_variable(self, _name: str) -> bool:
        return False

    def nalpha(self) -> int:
        return self._nalpha

    def nbeta(self) -> int:
        return self._nbeta

    def S(self):
        return self._s

    def Ca_subset(self, _basis: str, _subset: str):
        return self._ca

    def Cb_subset(self, _basis: str, _subset: str):
        return self._cb


def test_compute_uhf_spin_s2_zeroed_mo_returns_none():
    zero_ca = np.zeros((4, 3))
    zero_cb = np.zeros((4, 2))
    wfn = _MockWfn(nalpha=3, nbeta=2, s_mat=np.eye(4), ca_occ=zero_ca, cb_occ=zero_cb)
    assert _compute_uhf_spin_s2(wfn, spin_s2_ideal=0.75) is None


def test_compute_uhf_spin_s2_orthonormal_doublet():
    eye = np.eye(4)
    ca_occ = eye[:, :3]
    cb_occ = eye[:, :2]
    wfn = _MockWfn(nalpha=3, nbeta=2, s_mat=eye, ca_occ=ca_occ, cb_occ=cb_occ)
    assert _compute_uhf_spin_s2(wfn, spin_s2_ideal=0.75) == 0.75
