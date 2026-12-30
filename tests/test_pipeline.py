"""Unit and integration tests for energyinator.pipeline."""

import json
import os
import tempfile
import pytest

from energyinator.config import CalculationConfig
from energyinator.constants import HARTREE_TO_EV, HARTREE_TO_KCALMOL
from energyinator.pipeline import _load_or_run_dft_stage, _run_search_pipeline, run_pipeline


def _make_fake_result(xyz_block: str, conf_id: int, energy_eh: float, method_used: str = "b3lyp",
                      gibbs_eh=None, enthalpy_eh=None):
    return {
        "conf_id": conf_id,
        "energy_hartree": energy_eh,
        "energy_kcalmol": energy_eh * HARTREE_TO_KCALMOL,
        "energy_ev": energy_eh * HARTREE_TO_EV,
        "xyz_optimized": xyz_block,
        "dipole_debye": 0.42,
        "homo_ev": -6.5,
        "lumo_ev": 1.2,
        "gap_ev": 7.7,
        "method_used": method_used,
        "method_fallback_occurred": False,
        "gibbs_hartree": gibbs_eh,
        "enthalpy_hartree": enthalpy_eh,
        "zpve_hartree": 0.13 if gibbs_eh is not None else None,
        "entropy_cal_mol_k": 68.5 if gibbs_eh is not None else None,
        "n_imaginary_freqs": 0 if gibbs_eh is not None else None,
        "lowest_freq_cm1": 110.0 if gibbs_eh is not None else None,
        "is_true_minimum": True if gibbs_eh is not None else None,
    }


def test_pipeline_smoke():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = CalculationConfig(
            smiles="O",  # Water molecule
            n_conformers=2,
            rmsd_threshold=0.1,
            force_field="uff",
            psi4_method="b3lyp",
            psi4_basis="sto-3g",
            sp_only=True,  # Quick single point calculation
            psi4_threads=1,
            psi4_memory="1 GB",
            output_dir=tmpdir,
        )
        res = run_pipeline(config)

        assert res.smiles == "O"
        assert res.formal_charge == 0
        assert res.spin_multiplicity == 1
        assert res.min_energy_hartree < -70.0
        assert len(res.conformers) >= 1
        assert res.excel_path is not None
        assert res.json_path is not None and os.path.exists(res.json_path)


def test_checkpoint_resume_and_invalidation(monkeypatch):
    call_count = [0]

    def fake_run_psi4_batch(tasks, on_complete, **kwargs):
        call_count[0] += 1
        for task in tasks:
            idx = task["index"]
            tkw = task["kwargs"]
            on_complete(idx, _make_fake_result(tkw["xyz_block"], tkw["conf_id"], -76.123456))

    monkeypatch.setattr("energyinator.pipeline.run_psi4_batch", fake_run_psi4_batch)

    sample_xyz = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.75 0.58\nH 0.0 -0.75 0.58\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = CalculationConfig(
            smiles="O",
            psi4_method="b3lyp",
            psi4_basis="6-31G(d)",
            dft_grid_preset="balanced",
            enable_checkpoint=True,
            output_dir=tmpdir,
        )
        base_kwargs = {
            "xyz_block": sample_xyz,
            "conf_id": 0,
            "charge": 0,
            "multiplicity": 1,
            "method": "b3lyp",
            "basis": "6-31G(d)",
            "sp_only": False,
            "calc_frequencies": False,
            "skip_opt": False,
            "solvent": None,
            "dft_grid_preset": "balanced",
            "geom_maxiter": 50,
            "temperature_k": 298.15,
        }

        # 1. First call executes batch and saves checkpoint
        res1, _ = _load_or_run_dft_stage("opt", [base_kwargs], tmpdir, cfg, "6-31G(d)")
        assert call_count[0] == 1
        assert res1[0] is not None
        assert os.path.isfile(os.path.join(tmpdir, "checkpoints", "opt_0.json"))

        # 2. Second identical call loads from checkpoint (no batch execution)
        res2, _ = _load_or_run_dft_stage("opt", [base_kwargs], tmpdir, cfg, "6-31G(d)")
        assert call_count[0] == 1
        assert res2[0]["energy_hartree"] == pytest.approx(-76.123456)

        # 3. Changing grid preset invalidates SHA-256 checkpoint key and recomputes
        changed_kwargs = dict(base_kwargs, dft_grid_preset="tight")
        res3, _ = _load_or_run_dft_stage("opt", [changed_kwargs], tmpdir, cfg, "6-31G(d)")
        assert call_count[0] == 2
        assert res3[0] is not None


@pytest.mark.parametrize("freq_top_n", [1, 0])
def test_opt_sp_resort_composite_gibbs_and_freq_top_n(monkeypatch, freq_top_n):
    freq_cids = []

    def fake_run_psi4_batch(tasks, on_complete, **kwargs):
        # Identify stage from task kwargs
        for task in tasks:
            idx = task["index"]
            tkw = task["kwargs"]
            cid = int(tkw["conf_id"])
            if tkw.get("calc_frequencies"):
                freq_cids.append(cid)
                # Optimization-level free energy/enthalpy offsets relative to E_opt
                e_opt = opt_energies[cid]
                out = _make_fake_result(
                    tkw["xyz_block"],
                    cid,
                    e_opt,
                    method_used="b3lyp",
                    gibbs_eh=e_opt + 0.111,
                    enthalpy_eh=e_opt + 0.145,
                )
            elif tkw.get("sp_only"):
                # Deliberately reverse energy order vs opt!
                sp_e = -100.50 if cid == second_cid else -100.40 - (0.01 * order_map[cid])
                out = _make_fake_result(tkw["xyz_block"], cid, sp_e, method_used="wb97x-d")
            else:
                # opt stage: first_cid is lowest during opt, second_cid is slightly higher
                e_opt = -100.00 if cid == first_cid else -99.99 + (0.001 * order_map[cid])
                opt_energies[cid] = e_opt
                out = _make_fake_result(tkw["xyz_block"], cid, e_opt, method_used="b3lyp")
            on_complete(idx, out)

    # First discover deterministic conformer IDs produced for CCCC with seed=42
    from energyinator.conformers import filter_conformers, generate_conformers_rdkit, optimize_force_field, prepare_molecule

    mol, _, _ = prepare_molecule("CCCC")
    ids = generate_conformers_rdkit(mol, n_conformers=4, rmsd_threshold=0.2, random_seed=42)
    ff_res, _ = optimize_force_field(mol, ids, force_field="mmff94")
    sel = filter_conformers(mol, ff_res, rmsd_threshold=0.2, energy_window=10.0)
    assert len(sel) >= 2, "Expected at least 2 distinct butane conformers."
    cids = [cid for cid, _, _ in sel]
    first_cid, second_cid = cids[0], cids[1]
    order_map = {cid: i for i, cid in enumerate(cids)}
    opt_energies = {}

    monkeypatch.setattr("energyinator.pipeline.run_psi4_batch", fake_run_psi4_batch)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = CalculationConfig(
            smiles="CCCC",
            n_conformers=4,
            rmsd_threshold=0.2,
            post_dft_rmsd=0.0,
            force_field="mmff94",
            psi4_method="b3lyp",
            psi4_basis="6-31G(d)",
            sp_refinement_method="wb97x-d",
            sp_refinement_basis="def2-SVP",
            calc_frequencies=True,
            freq_top_n=freq_top_n,
            enable_checkpoint=False,
            random_seed=42,
            output_dir=tmpdir,
        )
        res = _run_search_pipeline(cfg)

        # Post-SP global minimum MUST be second_cid (-100.50 Eh)
        assert res.method == "wb97x-d"
        assert res.basis == "def2-SVP"
        assert res.opt_method == "b3lyp"
        assert res.opt_basis == "6-31G(d)"
        assert res.has_frequencies is True
        assert res.conformers[0].conf_id == second_cid
        assert res.conformers[0].dft_energy_hartree == pytest.approx(-100.50)

        # Verify freq_top_n selection happened AFTER SP re-sorting
        if freq_top_n == 1:
            assert freq_cids == [second_cid]
        else:
            assert set(freq_cids) == set(cids)

        # Composite G/H shift: E_SP + (G_opt - E_opt)
        best = res.conformers[0]
        assert best.gibbs_hartree == pytest.approx(-100.50 + 0.111)
        assert best.enthalpy_hartree == pytest.approx(-100.50 + 0.145)

        # Verify FAIR exports reflect final effective SP level & provenance
        recipe = json.load(open(os.path.join(tmpdir, "calculation_recipe.json"), "r", encoding="utf-8"))
        assert recipe["computational_parameters"]["method"] == "wb97x-d"
        assert recipe["computational_parameters"]["basis"] == "def2-SVP"
        assert recipe["computational_parameters"]["opt_method"] == "b3lyp"
        assert recipe["computational_parameters"]["opt_basis"] == "6-31G(d)"

        orca_txt = open(os.path.join(tmpdir, "orca_min_energy.inp"), "r", encoding="utf-8").read()
        gau_txt = open(os.path.join(tmpdir, "gaussian_min_energy.gjf"), "r", encoding="utf-8").read()
        assert "wB97X-D3 def2-SVP" in orca_txt
        assert "wB97XD/Def2SVP" in gau_txt


def test_pipeline_charged_radical_and_solvent_end_to_end():
    # 1. Charged cation: NH4+
    with tempfile.TemporaryDirectory() as tmpdir:
        res_cat = run_pipeline(CalculationConfig(
            smiles="[NH4+]",
            n_conformers=1,
            force_field="uff",
            psi4_method="hf",
            psi4_basis="sto-3g",
            sp_only=True,
            psi4_threads=1,
            psi4_memory="1 GB",
            enable_checkpoint=False,
            output_dir=tmpdir,
        ))
        assert res_cat.formal_charge == 1
        assert res_cat.spin_multiplicity == 1
        assert res_cat.min_energy_hartree < -50.0

    # 2. Open-shell radical: CH3•
    with tempfile.TemporaryDirectory() as tmpdir:
        res_rad = run_pipeline(CalculationConfig(
            smiles="[CH3]",
            n_conformers=1,
            force_field="uff",
            psi4_method="hf",
            psi4_basis="sto-3g",
            sp_only=True,
            psi4_threads=1,
            psi4_memory="1 GB",
            enable_checkpoint=False,
            output_dir=tmpdir,
        ))
        assert res_rad.formal_charge == 0
        assert res_rad.spin_multiplicity == 2
        assert res_rad.conformers[0].homo_ev is not None
        assert res_rad.conformers[0].gap_ev is not None and res_rad.conformers[0].gap_ev > 0.0

    # 3. Implicit IEFPCM solvation: H2O in water
    with tempfile.TemporaryDirectory() as tmpdir:
        res_solv = run_pipeline(CalculationConfig(
            smiles="O",
            n_conformers=1,
            force_field="uff",
            psi4_method="hf",
            psi4_basis="sto-3g",
            sp_only=True,
            solvent="water",
            psi4_threads=1,
            psi4_memory="1 GB",
            enable_checkpoint=False,
            output_dir=tmpdir,
        ))
        assert res_solv.solvent == "water"
        recipe = json.load(open(os.path.join(tmpdir, "calculation_recipe.json"), "r", encoding="utf-8"))
        assert recipe["computational_parameters"]["solvent"] == "water"
        orca_txt = open(os.path.join(tmpdir, "orca_min_energy.inp"), "r", encoding="utf-8").read()
        gau_txt = open(os.path.join(tmpdir, "gaussian_min_energy.gjf"), "r", encoding="utf-8").read()
        assert "CPCM(water)" in orca_txt
        assert "scrf=(pcm,solvent=water)" in gau_txt


def test_pipeline_real_opt_sp_and_frequencies_water():
    with tempfile.TemporaryDirectory() as tmpdir:
        res = run_pipeline(CalculationConfig(
            smiles="O",
            n_conformers=1,
            force_field="uff",
            psi4_method="hf",
            psi4_basis="sto-3g",
            sp_refinement_method="b3lyp",
            sp_refinement_basis="sto-3g",
            sp_only=False,
            calc_frequencies=True,
            freq_top_n=1,
            psi4_threads=1,
            psi4_memory="1 GB",
            enable_checkpoint=False,
            output_dir=tmpdir,
        ))
        assert res.method == "b3lyp"
        assert res.basis == "sto-3g"
        assert res.opt_method == "hf"
        assert res.opt_basis == "sto-3g"
        assert res.has_frequencies is True
        assert res.conformers[0].is_true_minimum is True
        assert res.conformers[0].gibbs_hartree is not None


def test_checkpoint_invalidated_by_strict_method(monkeypatch):
    calls = [0]

    def fake_batch(tasks, on_complete, **kwargs):
        calls[0] += 1
        for task in tasks:
            tkw = task["kwargs"]
            on_complete(task["index"], _make_fake_result(tkw["xyz_block"], tkw["conf_id"], -76.5))

    monkeypatch.setattr("energyinator.pipeline.run_psi4_batch", fake_batch)
    xyz = "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.75 0.58\nH 0.0 -0.75 0.58\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = CalculationConfig(smiles="O", enable_checkpoint=True, output_dir=tmpdir)
        kw_fallback = {
            "xyz_block": xyz, "conf_id": 0, "charge": 0, "multiplicity": 1,
            "method": "b3lyp", "basis": "6-31G(d)", "allow_method_fallback": True,
        }
        _load_or_run_dft_stage("opt", [kw_fallback], tmpdir, cfg, "6-31G(d)")
        assert calls[0] == 1
        # Changing allow_method_fallback=False (--strict-method) must invalidate cache
        kw_strict = dict(kw_fallback, allow_method_fallback=False)
        _load_or_run_dft_stage("opt", [kw_strict], tmpdir, cfg, "6-31G(d)")
        assert calls[0] == 2


def test_opt_sp_partial_failure_excludes_unrefined_conformer(monkeypatch):
    from energyinator.conformers import filter_conformers, generate_conformers_rdkit, optimize_force_field, prepare_molecule

    mol, _, _ = prepare_molecule("CCCC")
    ids = generate_conformers_rdkit(mol, n_conformers=4, rmsd_threshold=0.2, random_seed=42)
    ff_res, _ = optimize_force_field(mol, ids, force_field="mmff94")
    sel = filter_conformers(mol, ff_res, rmsd_threshold=0.2, energy_window=10.0)
    assert len(sel) >= 2
    cids = [cid for cid, _, _ in sel]
    fail_cid = cids[0]

    def fake_batch(tasks, on_complete, **kwargs):
        for task in tasks:
            tkw = task["kwargs"]
            cid = int(tkw["conf_id"])
            if tkw.get("sp_only"):
                if cid == fail_cid:
                    on_complete(task["index"], None)
                else:
                    on_complete(task["index"], _make_fake_result(tkw["xyz_block"], cid, -100.50, method_used="wb97x-d"))
            else:
                # opt energy is far away from SP energy (-158.0 vs -100.5)
                on_complete(task["index"], _make_fake_result(tkw["xyz_block"], cid, -158.00, method_used="b3lyp"))

    monkeypatch.setattr("energyinator.pipeline.run_psi4_batch", fake_batch)
    with tempfile.TemporaryDirectory() as tmpdir:
        res = _run_search_pipeline(CalculationConfig(
            smiles="CCCC", n_conformers=4, rmsd_threshold=0.2, post_dft_rmsd=0.0,
            force_field="mmff94", psi4_method="b3lyp", psi4_basis="6-31G(d)",
            sp_refinement_method="wb97x-d", sp_refinement_basis="def2-SVP",
            enable_checkpoint=False, random_seed=42, output_dir=tmpdir,
        ))
        assert fail_cid not in [c.conf_id for c in res.conformers]
        assert all(c.dft_energy_hartree == pytest.approx(-100.50) for c in res.conformers)
        # Scratch directory must be cleaned up on pipeline exit
        assert not os.path.exists(os.path.join(tmpdir, "scratch"))


def test_pipeline_opt_gas_sp_solvent(monkeypatch):
    """Native Opt(gas) // SP(IEFPCM) passes solvent=None to opt and sp_solvent to sp_refine."""
    seen_solvents = {"opt": [], "sp_refine": []}

    def fake_batch(tasks, on_complete, **kwargs):
        for task in tasks:
            tkw = task["kwargs"]
            cid = tkw["conf_id"]
            if tkw.get("sp_only"):
                seen_solvents["sp_refine"].append(tkw.get("solvent"))
                on_complete(task["index"], _make_fake_result(tkw["xyz_block"], cid, -100.5, method_used="wb97x-d"))
            else:
                seen_solvents["opt"].append(tkw.get("solvent"))
                on_complete(task["index"], _make_fake_result(tkw["xyz_block"], cid, -100.0, method_used="b3lyp"))

    monkeypatch.setattr("energyinator.pipeline.run_psi4_batch", fake_batch)
    with tempfile.TemporaryDirectory() as tmpdir:
        res = _run_search_pipeline(CalculationConfig(
            smiles="ClCCCl", n_conformers=3, rmsd_threshold=0.2, post_dft_rmsd=0.0,
            force_field="mmff94", psi4_method="b3lyp", psi4_basis="6-31G(d)",
            solvent=None,
            sp_refinement_method="wb97x-d", sp_refinement_basis="def2-SVP",
            sp_solvent="water",
            enable_checkpoint=False, random_seed=42, output_dir=tmpdir,
        ))
        assert seen_solvents["opt"] and all(s is None for s in seen_solvents["opt"])
        assert seen_solvents["sp_refine"] and all(s == "water" for s in seen_solvents["sp_refine"])
        assert res.solvent == "water"
        assert res.opt_solvent is None
        assert res.sp_solvent == "water"
