import json
import os
import subprocess
import sys
import tempfile

from energyinator.config import CalculationConfig
from energyinator.conformers import (
    compute_single_ff_energy,
    embed_single_conformer,
    parse_smiles_list,
    prepare_molecule,
)
from energyinator.models import CalculationResult
from energyinator.pipeline import run_pipeline
from gui.services.export import create_zip_bundle, mol_file_to_smiles_list


def test_parse_smiles_list_formats():
    raw = """
    # Commento da ignorare
    CCCC
    CCO etanolo
    C/C=C/C, trans-2-butene
    C/C=C\\C; cis-2-butene
    c1ccccc1 | benzene
    acqua: O
    non_valido_smiles
    """
    valid, invalid = parse_smiles_list(raw)
    assert valid == [
        ("CCCC", ""),
        ("CCO", "etanolo"),
        ("C/C=C/C", "trans-2-butene"),
        ("C/C=C\\C", "cis-2-butene"),
        ("c1ccccc1", "benzene"),
        ("O", "acqua"),
    ]
    assert len(invalid) == 1
    assert invalid[0][1] == "non_valido_smiles"


def test_embed_and_single_ff_energy():
    mol, charge, mult = prepare_molecule("C/C=C/C")
    assert charge == 0
    assert mult == 1
    cid = embed_single_conformer(mol)
    assert cid >= 0

    e_opt, ff_opt = compute_single_ff_energy(mol, conf_id=cid, force_field="mmff94", optimize=True)
    e_sp, ff_sp = compute_single_ff_energy(mol, conf_id=cid, force_field="mmff94", optimize=False)
    assert ff_opt == "mmff94"
    assert ff_sp == "mmff94"
    assert isinstance(e_opt, float)
    assert isinstance(e_sp, float)


def test_direct_pipeline_single_conformer():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = CalculationConfig(
            smiles="O",
            calculation_mode="direct",
            target_smiles_list=["O"],
            target_labels=["acqua_singola"],
            pre_optimize_ff=True,
            force_field="uff",
            psi4_method="b3lyp",
            psi4_basis="sto-3g",
            sp_only=True,
            psi4_threads=1,
            psi4_memory="1 GB",
            output_dir=tmpdir,
        )
        res = run_pipeline(cfg)
        assert res.calculation_mode == "direct"
        assert res.is_isomeric_set is True
        assert res.total_generated == 1
        assert res.calculated_dft == 1
        assert len(res.conformers) == 1
        assert res.conformers[0].label == "acqua_singola"
        assert res.conformers[0].smiles == "O"
        assert res.conformers[0].delta_dft_kcalmol == 0.0
        assert res.conformers[0].boltzmann_pop == 100.0
        assert res.excel_path and os.path.exists(res.excel_path)
        assert res.json_path and os.path.exists(res.json_path)
        assert os.path.exists(os.path.join(tmpdir, "calculation_recipe.json"))

        reloaded = CalculationResult.from_json(res.json_path)
        assert reloaded.calculation_mode == "direct"
        assert reloaded.conformers[0].display_name == "acqua_singola"


def test_direct_pipeline_isomeric_list_no_dedup():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = CalculationConfig(
            smiles="C/C=C/C",
            calculation_mode="direct",
            target_smiles_list=["C/C=C/C", "C/C=C\\C"],
            target_labels=["trans-2-butene", "cis-2-butene"],
            pre_optimize_ff=True,
            force_field="mmff94",
            psi4_method="hf",
            psi4_basis="sto-3g",
            sp_only=True,
            psi4_threads=1,
            psi4_memory="1 GB",
            output_dir=tmpdir,
        )
        res = run_pipeline(cfg)
        assert res.calculation_mode == "direct"
        assert res.is_isomeric_set is True
        assert res.total_generated == 2
        assert res.calculated_dft == 2
        assert len(res.conformers) == 2

        labels = {c.label for c in res.conformers}
        assert labels == {"trans-2-butene", "cis-2-butene"}
        total_pop = sum(c.boltzmann_pop for c in res.conformers if c.boltzmann_pop is not None)
        assert abs(total_pop - 100.0) < 1e-4

        zip_bytes = create_zip_bundle(res)
        assert len(zip_bytes) > 0


def test_direct_pipeline_non_isomeric_list():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = CalculationConfig(
            smiles="O",
            calculation_mode="direct",
            target_smiles_list=["O", "C"],
            target_labels=["acqua", "metano"],
            pre_optimize_ff=False,
            force_field="uff",
            psi4_method="hf",
            psi4_basis="sto-3g",
            sp_only=True,
            psi4_threads=1,
            psi4_memory="1 GB",
            output_dir=tmpdir,
        )
        res = run_pipeline(cfg)
        assert res.calculation_mode == "direct"
        assert res.is_isomeric_set is False
        assert len(res.conformers) == 2
        assert all(c.delta_dft_kcalmol is None for c in res.conformers)
        assert all(c.boltzmann_pop is None for c in res.conformers)
        assert res.excel_path and os.path.exists(res.excel_path)

        zip_bytes = create_zip_bundle(res)
        assert len(zip_bytes) > 0


def test_mol_file_to_smiles_list_smi():
    data = b"O acqua\nC metano\n"
    entries = mol_file_to_smiles_list(data, "molecules.smi")
    assert entries == [("O", "acqua"), ("C", "metano")]


def test_cli_direct_list_file():
    with tempfile.TemporaryDirectory() as tmpdir:
        list_file = os.path.join(tmpdir, "inputs.json")
        out_dir = os.path.join(tmpdir, "out")
        with open(list_file, "w", encoding="utf-8") as f:
            json.dump(
                [
                    {"smiles": "O", "label": "water_1"},
                    {"smiles": "O", "label": "water_2"},
                ],
                f,
            )

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "cp1252"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "energyinator.cli",
                "--direct",
                "--direct-list-file",
                list_file,
                "--no-ff-opt",
                "--ff",
                "uff",
                "-m",
                "hf",
                "-b",
                "sto-3g",
                "--sp-only",
                "-t",
                "1",
                "--memory",
                "1 GB",
                "-o",
                out_dir,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout
        res = CalculationResult.from_json(os.path.join(out_dir, "result.json"))
        assert res.calculation_mode == "direct"
        assert len(res.conformers) == 2
        assert {c.label for c in res.conformers} == {"water_1", "water_2"}
