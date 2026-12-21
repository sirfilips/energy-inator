import math
from energyinator.constants import HARTREE_TO_KCALMOL
from energyinator.models import ConformerResult
from energyinator.analysis import calculate_thermodynamics


def test_calculate_thermodynamics():
    # Construct 3 mock conformers
    # Conf 0: ground state
    # Conf 1: gauche state (+0.85 kcal/mol)
    # Conf 2: degenerate gauche state (+0.85 kcal/mol)
    c0 = ConformerResult(conf_id=0, ff_energy=3.0, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9)
    c1 = ConformerResult(conf_id=1, ff_energy=4.0, dft_energy_hartree=-100.0 + 0.85 / HARTREE_TO_KCALMOL, dft_energy_kcalmol=-62750.9 + 0.85)
    c2 = ConformerResult(conf_id=2, ff_energy=4.0, dft_energy_hartree=-100.0 + 0.85 / HARTREE_TO_KCALMOL, dft_energy_kcalmol=-62750.9 + 0.85)

    res = calculate_thermodynamics([c1, c2, c0], temperature_k=298.15, energy_tol_kcalmol=0.01)

    # Sorted ascending: c0 first
    assert res[0].conf_id == 0
    assert abs(res[0].delta_dft_kcalmol) < 1e-5
    assert abs(res[1].delta_dft_kcalmol - 0.85) < 1e-4
    assert abs(res[2].delta_dft_kcalmol - 0.85) < 1e-4

    # Reporting degeneracy of c1 and c2 must be 2
    assert res[1].degeneracy == 2
    assert res[2].degeneracy == 2
    assert res[0].degeneracy == 1

    # Sum of Boltzmann populations must equal 100%
    total_pop = sum(c.boltzmann_pop for c in res)
    assert abs(total_pop - 100.0) < 1e-3

    # Isoenergetic distinct conformers must have identical populations (no double counting)
    assert math.isclose(res[1].boltzmann_pop, res[2].boltzmann_pop, abs_tol=1e-6)


def test_calculate_thermodynamics_idempotent_and_collapsed_independent():
    # collapsed_count (stochastic sampling hits) must NOT bias Boltzmann populations
    c0 = ConformerResult(conf_id=0, ff_energy=1.0, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9, collapsed_count=10)
    c1 = ConformerResult(conf_id=1, ff_energy=1.5, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9, collapsed_count=1)
    c2 = ConformerResult(conf_id=2, ff_energy=1.5, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9, collapsed_count=1)

    res_first = calculate_thermodynamics([c0, c1, c2], temperature_k=298.15, energy_tol_kcalmol=0.05)
    pops_first = [c.boltzmann_pop for c in res_first]

    # Equal-energy microstates must each be 1/3 regardless of collapsed_count
    for p in pops_first:
        assert math.isclose(p, 100.0 / 3.0, abs_tol=1e-6)

    # Calling calculate_thermodynamics a second time must be strictly idempotent
    res_second = calculate_thermodynamics(res_first, temperature_k=298.15, energy_tol_kcalmol=0.05)
    pops_second = [c.boltzmann_pop for c in res_second]
    for p1, p2 in zip(pops_first, pops_second):
        assert math.isclose(p1, p2, abs_tol=1e-9)


def test_calculate_thermodynamics_explicit_statistical_weight():
    # One representative with statistical_weight=2 must match two explicit microstates
    c0 = ConformerResult(conf_id=0, ff_energy=1.0, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9, statistical_weight=1)
    c1 = ConformerResult(conf_id=1, ff_energy=1.2, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9, statistical_weight=2)

    res = calculate_thermodynamics([c0, c1], temperature_k=298.15)
    assert math.isclose(res[0].boltzmann_pop, 100.0 / 3.0, abs_tol=1e-6)
    assert math.isclose(res[1].boltzmann_pop, 200.0 / 3.0, abs_tol=1e-6)


def test_calculate_thermodynamics_with_gibbs():
    # Test that Gibbs free energies take precedence and determine sorting order
    c0 = ConformerResult(
        conf_id=0, ff_energy=3.0, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9,
        gibbs_hartree=-99.95 + 1.2 / HARTREE_TO_KCALMOL
    )
    c1 = ConformerResult(
        conf_id=1, ff_energy=4.0, dft_energy_hartree=-99.99, dft_energy_kcalmol=-62744.6,
        gibbs_hartree=-99.95
    )

    res = calculate_thermodynamics([c0, c1], temperature_k=298.15)
    # c1 has lower Gibbs free energy and must be sorted first
    assert res[0].conf_id == 1
    assert abs(res[0].delta_gibbs_kcalmol) < 1e-5
    assert abs(res[1].delta_gibbs_kcalmol - 1.2) < 1e-4
    assert res[0].boltzmann_pop > res[1].boltzmann_pop
    assert abs(sum(c.boltzmann_pop for c in res) - 100.0) < 1e-3


def test_calculate_thermodynamics_invalid_temperature():
    c0 = ConformerResult(conf_id=0, ff_energy=1.0, dft_energy_hartree=-100.0, dft_energy_kcalmol=-62750.9)
    try:
        calculate_thermodynamics([c0], temperature_k=0.0)
        assert False, "Expected ValueError for non-positive temperature"
    except ValueError:
        pass
