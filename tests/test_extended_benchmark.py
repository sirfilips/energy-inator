"""Unit tests for the extended scientific benchmark suite (benchmarks/)."""

import math
import pandas as pd
from rdkit import Chem

from benchmarks.datasets import (
    ACCURACY_SYSTEMS,
    SPEEDUP_MOLECULES,
    get_accuracy_systems,
    get_speedup_molecules,
    prepare_conformer_pair,
)
from benchmarks.run_accuracy_benchmark import (
    compute_accuracy_metrics,
    generate_accuracy_latex,
    generate_accuracy_markdown,
)
from benchmarks.run_speedup_benchmark import (
    generate_speedup_latex,
    generate_speedup_markdown,
)


def test_extended_dataset_catalog_integrity():
    assert len(ACCURACY_SYSTEMS) == 11
    assert len(SPEEDUP_MOLECULES) == 7

    for sys_spec in ACCURACY_SYSTEMS:
        assert Chem.MolFromSmiles(sys_spec["smiles"]) is not None
        assert sys_spec["reference_delta_e_kcalmol"] > 0.0
        assert sys_spec["citation"]
        assert sys_spec["presets"]

    for mol_spec in SPEEDUP_MOLECULES:
        assert Chem.MolFromSmiles(mol_spec["smiles"]) is not None
        assert mol_spec["n_rotors"] >= 1

    assert len(get_accuracy_systems("quick")) >= 4
    assert len(get_accuracy_systems("standard")) == 11
    assert len(get_accuracy_systems("full")) == 11
    assert len(get_speedup_molecules("quick")) == 2
    assert len(get_speedup_molecules("full")) == 7


def test_all_11_conformer_pairs_valid():
    for sys_spec in ACCURACY_SYSTEMS:
        pair = prepare_conformer_pair(sys_spec, random_seed=42)
        assert pair["is_valid"] is True, f"{sys_spec['id']} failed geometry check: {pair['geometry_note']}"
        assert pair["xyz_a"] and pair["xyz_b"]


def test_accuracy_metrics_and_exports():
    df_dummy = pd.DataFrame([
        {
            "system_id": "s1", "system_name": "Sys 1", "smiles": "CCCC", "category": "Sterics",
            "method_id": "M1", "delta_e_calc_kcalmol": 1.0, "delta_e_ref_kcalmol": 1.0,
            "signed_error_kcalmol": 0.0, "abs_error_kcalmol": 0.0, "status": "OK",
            "geometry_note": "ok", "elapsed_s": 1.5,
        },
        {
            "system_id": "s2", "system_name": "Sys 2", "smiles": "CCCCC", "category": "Sterics",
            "method_id": "M1", "delta_e_calc_kcalmol": 2.2, "delta_e_ref_kcalmol": 2.0,
            "signed_error_kcalmol": 0.2, "abs_error_kcalmol": 0.2, "status": "OK",
            "geometry_note": "ok", "elapsed_s": 2.5,
        },
        {
            "system_id": "s3", "system_name": "Sys 3", "smiles": "OCCO", "category": "H-Bond",
            "method_id": "M1", "delta_e_calc_kcalmol": 2.8, "delta_e_ref_kcalmol": 3.0,
            "signed_error_kcalmol": -0.2, "abs_error_kcalmol": 0.2, "status": "OK",
            "geometry_note": "ok", "elapsed_s": 3.0,
        },
    ])
    summary = compute_accuracy_metrics(df_dummy)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert math.isclose(row["mae_kcalmol"], 0.4 / 3.0, abs_tol=1e-2)
    assert math.isclose(row["rmse_kcalmol"], math.sqrt(0.08 / 3.0), abs_tol=1e-2)
    assert math.isclose(row["max_abs_error_kcalmol"], 0.2, abs_tol=1e-3)
    assert math.isclose(row["mse_kcalmol"], 0.0, abs_tol=1e-3)
    assert row["spearman_rho"] == 1.0
    assert row["r2"] > 0.95

    md = generate_accuracy_markdown(df_dummy, summary, "quick", "2026-12-21")
    tex = generate_accuracy_latex(summary, "quick")
    assert "MAE (kcal/mol)" in md
    assert "\\toprule" in tex and "\\bottomrule" in tex


def test_speedup_markdown_and_latex():
    df_sp = pd.DataFrame([{
        "id": "n_pentane", "name": "n-Pentane", "smiles": "CCCCC", "n_rotors": 2,
        "time_2tier_s": 12.0, "time_3tier_s": 4.0, "speedup": 3.0,
        "dft_calcs_2tier": 6, "dft_calcs_3tier": 2, "dft_reduction_pct": 66.7,
        "delta_e_min_kcalmol": 0.0, "rmsd_min_angstrom": 0.02, "global_min_recovered": True,
    }])
    md = generate_speedup_markdown(df_sp, "quick", "2026-12-21")
    tex = generate_speedup_latex(df_sp, "quick")
    assert "3.00×" in md
    assert "n-Pentane" in tex
    assert "\\toprule" in tex
