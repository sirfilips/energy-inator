"""Tests for the energyinator.benchmark validation suite."""

import pandas as pd
from energyinator.benchmark import (
    BENCHMARK_SYSTEMS,
    generate_benchmark_csv,
    generate_benchmark_markdown
)


def test_benchmark_systems_catalog():
    assert "butane" in BENCHMARK_SYSTEMS
    assert "ethylene_glycol" in BENCHMARK_SYSTEMS
    assert "cyclohexane" in BENCHMARK_SYSTEMS

    for key, data in BENCHMARK_SYSTEMS.items():
        assert "smiles" in data
        assert "reference_delta_e_kcalmol" in data
        assert "process_description" in data
        assert "citation" in data
        assert "scientific_significance" in data
        assert data["reference_delta_e_kcalmol"] > 0.0


def test_benchmark_csv_and_markdown_generation():
    df_dummy = pd.DataFrame([{
        "System": "n-Butane",
        "SMILES": "CCCC",
        "Conformational_Process": "Torsional equilibrium Anti -> Gauche",
        "Ref_Conformer_A": "Anti (180°)",
        "Ref_Conformer_B": "Gauche (60°)",
        "Method": "B3LYP/6-31G(d)",
        "Force_Field": "MMFF94",
        "Delta_E_Calc_kcal_mol": 0.88,
        "Delta_E_Ref_kcal_mol": 0.86,
        "Reference_Level": "CCSD(T)/CBS",
        "Absolute_Error_kcal_mol": 0.02,
        "Tolerance_kcal_mol": 0.40,
        "Validation_Status": "ACCURATE (PASS)",
        "Elapsed_s": 5.4,
        "Geometric_Notes": "Anti (180.0°) vs Gauche (64.2°)",
        "Literature_Citation": "Dixon et al., J. Phys. Chem. A 2000",
        "Scientific_Significance": "Methyl steric repulsion"
    }])

    dummy_bench = {
        "df_results": df_dummy,
        "mean_absolute_error_kcalmol": 0.02,
        "total_elapsed_s": 5.4,
        "method": "B3LYP",
        "basis": "6-31G(d)",
        "force_field": "MMFF94",
        "solvent": "Gas Phase (Vacuum)",
        "n_systems": 1,
        "n_passed": 1,
        "timestamp": "2026-10-24 13:30:00"
    }

    csv_text = generate_benchmark_csv(dummy_bench)
    assert "METHODOLOGICAL VALIDATION" in csv_text
    assert "B3LYP/6-31G(d)" in csv_text
    assert "Delta_E_Calc_kcal_mol" in csv_text
    assert "0.88" in csv_text
    assert "Dixon et al." in csv_text

    md_text = generate_benchmark_markdown(dummy_bench)
    assert "# Methodological Validation & Conformational Benchmark Report" in md_text
    assert "MAE" in md_text
    assert "0.02 kcal/mol" in md_text
    assert "n-Butane" in md_text
    assert "CCSD(T)/CBS" in md_text
