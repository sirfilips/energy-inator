"""Conformational Benchmark and Scientific Validation Suite.

Provides standard reference molecular systems with theoretical / experimental literature values:
  - n-Butane: Anti vs Gauche torsional equilibrium (steric repulsion & 1,4 interactions)
  - 1,2-Ethanediol: Gauche vs Anti equilibrium (intramolecular hydrogen bonding)
  - Cyclohexane: Chair vs Twist-Boat conformational equilibrium (ring strain)
"""

import time
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
from rdkit import Chem

from energyinator.config import CalculationConfig
from energyinator.constants import HARTREE_TO_KCALMOL
from energyinator.pipeline import run_pipeline
from energyinator.models import CalculationResult
from energyinator.geometry import (
    parse_xyz,
    calc_dihedral,
    find_rings,
    calc_cremer_pople_6,
    classify_6_ring_conformation,
)

logger = logging.getLogger("energyinator")

# Literature-curated benchmark reference data with full physical and bibliographic annotations
BENCHMARK_SYSTEMS = {
    "butane": {
        "id": "butane",
        "name": "n-Butane",
        "smiles": "CCCC",
        "process_description": "Torsional equilibrium around the C2-C3 bond: Anti (extended) -> Gauche (folded)",
        "conformation_a": "Anti (C-C-C-C dihedral ~ 180°, lowest-energy global minimum)",
        "conformation_b": "Gauche (C-C-C-C dihedral ~ ±60°, secondary conformer)",
        "reference_delta_e_kcalmol": 0.86,  # Gauche is ~0.86 kcal/mol higher than Anti in gas phase
        "reference_level": "CCSD(T)/CBS // Exp. Spectroscopy",
        "citation": "Dixon et al., J. Phys. Chem. A 2000, 104, 3438–3443; Allinger et al., JACS 1990, 112, 8293",
        "scientific_significance": "Assesses the method's ability to reproduce steric hindrance and repulsive 1,4 methyl-methyl interactions.",
        "tolerance_kcalmol": 0.40,
        "smarts_dihedral": "CCCC",
        "expected_order": "a_lowest"  # Conformation A is lowest, Delta E = E(B) - E(A)
    },
    "ethylene_glycol": {
        "id": "ethylene_glycol",
        "name": "1,2-Ethanediol (Ethylene Glycol)",
        "smiles": "OCCO",
        "process_description": "O-C-C-O torsional equilibrium: Gauche (chelated H-bond) -> Anti (open non-chelated)",
        "conformation_a": "Gauche (O-C-C-O dihedral ~ 60°, stabilized by intramolecular OH···O hydrogen bond)",
        "conformation_b": "Anti (O-C-C-O dihedral ~ 180°, open chain without intramolecular hydrogen bond)",
        "reference_delta_e_kcalmol": 1.95,  # Anti is ~1.95 kcal/mol higher than Gauche in gas phase
        "reference_level": "CCSD(T)/aug-cc-pVTZ // MW Spectroscopy",
        "citation": "Howard & Jardon, J. Phys. Chem. A 1998, 102, 6084–6089; Freeman et al., J. Mol. Struct. 2001",
        "scientific_significance": "Tests whether the quantum method / force field accurately captures weak intramolecular hydrogen bonds.",
        "tolerance_kcalmol": 0.60,
        "smarts_dihedral": "OCCO",
        "expected_order": "a_lowest"  # Conformation A (Gauche) is lowest, Delta E = E(Anti) - E(Gauche)
    },
    "cyclohexane": {
        "id": "cyclohexane",
        "name": "Cyclohexane",
        "smiles": "C1CCCCC1",
        "process_description": "Ring inversion and puckering: Chair -> Twist-Boat",
        "conformation_a": "Chair (rigid geometry free of torsional eclipsing, global minimum)",
        "conformation_b": "Twist-Boat (flexible higher-energy secondary minimum)",
        "reference_delta_e_kcalmol": 5.50,  # Twist-boat is ~5.50 kcal/mol higher than Chair
        "reference_level": "Experimental Gas-Phase / CBS-Q",
        "citation": "Squillacote et al., J. Am. Chem. Soc. 1975, 97, 3299–3300; NIST Chemistry WebBook",
        "scientific_significance": "Quantifies accuracy in estimating ring strain and 1,3-diaxial steric interactions.",
        "tolerance_kcalmol": 1.20,
        "smarts_dihedral": None,
        "expected_order": "a_lowest"
    }
}


def _analyze_conformations_by_geometry(
    system_key: str,
    res: CalculationResult,
    sys_info: Dict[str, Any]
) -> Tuple[float, str, str]:
    """Identifies conformational states via geometric torsional analysis.

    Returns:
        (computed_delta_e, status_note, geometric_details)
    """
    conformers = res.conformers
    if not conformers:
        return 0.0, "No conformers generated", "Data unavailable"

    if len(conformers) == 1:
        return 0.0, "Only 1 conformer isolated", "A single conformer was detected within the energy window"

    smarts = sys_info.get("smarts_dihedral")
    if system_key == "cyclohexane":
        mol = Chem.MolFromSmiles(sys_info["smiles"])
        rings = find_rings(mol) if mol is not None else []
        ring_atoms = rings[0]["atoms"] if rings and rings[0]["size"] == 6 else None
        if ring_atoms is not None:
            classified = []
            for c in conformers:
                xyz_data = getattr(c, "xyz", None) or getattr(c, "xyz_optimized", None) or getattr(c, "xyz_initial", "")
                if not xyz_data:
                    continue
                try:
                    _, coords = parse_xyz(xyz_data)
                    if len(coords) > max(ring_atoms):
                        q_val, th_val, ph_val = calc_cremer_pople_6(coords[list(ring_atoms)])
                        conf_type = classify_6_ring_conformation(q_val, th_val, ph_val)
                        classified.append((c, conf_type, q_val, th_val, ph_val))
                except Exception:
                    continue

            chairs = [item for item in classified if item[1] == "Chair"]
            twist_boats = [item for item in classified if item[1] == "Twist-Boat"]
            boats = [item for item in classified if item[1] == "Boat"]
            target_high = twist_boats or boats

            if chairs and target_high:
                c_chair, _, qc, tc, _ = chairs[0]
                c_high, high_label, qh, th, ph = target_high[0]
                e_chair = c_chair.dft_energy_kcalmol if c_chair.dft_energy_kcalmol is not None else (c_chair.dft_energy_hartree * HARTREE_TO_KCALMOL)
                e_high = c_high.dft_energy_kcalmol if c_high.dft_energy_kcalmol is not None else (c_high.dft_energy_hartree * HARTREE_TO_KCALMOL)
                computed_delta = round(e_high - e_chair, 2)
                geo_desc = (
                    f"Chair (Q={qc:.2f} Å, θ={tc:.1f}°) vs "
                    f"{high_label} (Q={qh:.2f} Å, θ={th:.1f}°, φ={ph:.1f}°)"
                )
                return computed_delta, f"Ring inversion Chair -> {high_label} verified via Cremer-Pople", geo_desc

            if chairs and not target_high:
                computed_delta = 0.0
                _, _, qc, tc, _ = chairs[0]
                return (
                    computed_delta,
                    "Only Chair conformation(s) sampled; no Twist-Boat/Boat conformer found",
                    f"Chair only (Q={qc:.2f} Å, θ={tc:.1f}°; {len(chairs)}/{len(conformers)} Chair)"
                )

    if not smarts:
        # Generic approach: difference between lowest energy and first higher conformer
        computed_delta = conformers[1].delta_dft_kcalmol or 0.0
        return (
            computed_delta,
            "Comparison between Global Minimum (Conf 0) and first higher conformer (Conf 1)",
            f"Conf 0 vs Conf 1: Delta E = {computed_delta:.2f} kcal/mol"
        )

    # Substructure search for dihedral definition
    mol = Chem.MolFromSmiles(sys_info["smiles"])
    if not mol:
        computed_delta = conformers[1].delta_dft_kcalmol or 0.0
        return computed_delta, "Generic analysis", f"Delta E = {computed_delta:.2f} kcal/mol"

    query = Chem.MolFromSmarts(smarts)
    match = mol.GetSubstructMatch(query)
    if len(match) < 4:
        computed_delta = conformers[1].delta_dft_kcalmol or 0.0
        return computed_delta, "Generic analysis", f"Delta E = {computed_delta:.2f} kcal/mol"

    a0, a1, a2, a3 = match[:4]

    # Measure dihedral for each conformer safely
    dihedrals = []
    for c in conformers:
        xyz_data = getattr(c, "xyz", None) or getattr(c, "xyz_optimized", None) or getattr(c, "xyz_initial", "")
        if not xyz_data:
            dihedrals.append(None)
            continue
        try:
            _, coords = parse_xyz(xyz_data)
            if len(coords) > max(a0, a1, a2, a3):
                d_val = calc_dihedral(coords[a0], coords[a1], coords[a2], coords[a3])
                dihedrals.append(d_val)
            else:
                dihedrals.append(None)
        except Exception:
            dihedrals.append(None)

    if system_key == "butane":
        # Anti: |dihedral| >= 120°; Gauche: 30° <= |dihedral| < 120°
        anti_confs = [(c, d) for c, d in zip(conformers, dihedrals) if d is not None and abs(d) >= 120.0]
        gauche_confs = [(c, d) for c, d in zip(conformers, dihedrals) if d is not None and 30.0 <= abs(d) < 120.0]

        if anti_confs and gauche_confs:
            best_anti, d_anti = anti_confs[0]
            best_gauche, d_gauche = gauche_confs[0]
            e_anti = best_anti.dft_energy_kcalmol if best_anti.dft_energy_kcalmol is not None else (best_anti.dft_energy_hartree * HARTREE_TO_KCALMOL)
            e_gauche = best_gauche.dft_energy_kcalmol if best_gauche.dft_energy_kcalmol is not None else (best_gauche.dft_energy_hartree * HARTREE_TO_KCALMOL)
            computed_delta = round(e_gauche - e_anti, 2)
            geo_desc = f"Anti (dihedral {d_anti:.1f}°) vs Gauche (dihedral {d_gauche:.1f}°)"
            return computed_delta, "Anti -> Gauche equilibrium identified geometrically", geo_desc

    elif system_key == "ethylene_glycol":
        # Gauche (H-bonded): |dihedral| < 120°; Anti (open): |dihedral| >= 120°
        gauche_confs = [(c, d) for c, d in zip(conformers, dihedrals) if d is not None and abs(d) < 120.0]
        anti_confs = [(c, d) for c, d in zip(conformers, dihedrals) if d is not None and abs(d) >= 120.0]

        if gauche_confs and anti_confs:
            best_gauche, d_gauche = gauche_confs[0]
            best_anti, d_anti = anti_confs[0]
            e_gauche = best_gauche.dft_energy_kcalmol if best_gauche.dft_energy_kcalmol is not None else (best_gauche.dft_energy_hartree * HARTREE_TO_KCALMOL)
            e_anti = best_anti.dft_energy_kcalmol if best_anti.dft_energy_kcalmol is not None else (best_anti.dft_energy_hartree * HARTREE_TO_KCALMOL)
            computed_delta = round(e_anti - e_gauche, 2)
            geo_desc = f"Chelated Gauche (dihedral {d_gauche:.1f}°) vs open Anti (dihedral {d_anti:.1f}°)"
            return computed_delta, "H-bond breaking (Gauche -> Anti) identified", geo_desc

    # Fallback to delta between conformer 1 and conformer 0
    computed_delta = conformers[1].delta_dft_kcalmol or 0.0
    d0 = dihedrals[0] if dihedrals and dihedrals[0] is not None else 0.0
    d1 = dihedrals[1] if len(dihedrals) > 1 and dihedrals[1] is not None else 0.0
    geo_desc = f"Minimum 0 ({d0:.1f}°) vs Conformer 1 ({d1:.1f}°)"
    return computed_delta, "Consecutive minima comparison", geo_desc


def run_benchmark(
    systems: Optional[List[str]] = None,
    method: str = "b3lyp",
    basis: str = "6-31G(d)",
    force_field: str = "mmff94",
    solvent: Optional[str] = None,
    sp_only: bool = True
) -> Dict[str, Any]:
    """Executes the standard conformational benchmark suite and computes statistical accuracy metrics."""
    target_keys = systems or list(BENCHMARK_SYSTEMS.keys())
    results_rows = []
    display_rows = []
    start_total = time.time()
    n_passed = 0

    solv_label = solvent if solvent else "Gas Phase (Vacuum)"

    for key in target_keys:
        if key not in BENCHMARK_SYSTEMS:
            continue
        item = BENCHMARK_SYSTEMS[key]
        cfg = CalculationConfig(
            smiles=item["smiles"],
            n_conformers=15,
            rmsd_threshold=0.20,
            force_field=force_field,
            psi4_method=method,
            psi4_basis=basis,
            solvent=solvent,
            sp_only=sp_only,
            psi4_threads=2,
            psi4_memory="2 GB",
            random_seed=42,
        )

        t0 = time.time()
        status = "ACCURATE (PASS)"
        computed_delta = 0.0
        geo_details = ""
        res: Optional[CalculationResult] = None

        try:
            res = run_pipeline(cfg)
            elapsed = round(time.time() - t0, 1)

            if len(res.conformers) >= 2:
                computed_delta, _, geo_details = _analyze_conformations_by_geometry(key, res, item)
                err = round(abs(computed_delta - item["reference_delta_e_kcalmol"]), 2)
                if err <= item["tolerance_kcalmol"]:
                    status = "ACCURATE (PASS)"
                    n_passed += 1
                elif err <= item["tolerance_kcalmol"] * 1.5:
                    status = "ACCEPTABLE (SLIGHT DEVIATION)"
                else:
                    status = "HIGH DEVIATION (WARN)"
            else:
                computed_delta = 0.0
                err = item["reference_delta_e_kcalmol"]
                status = "NOT ISOLATED (WARN)"
                geo_details = "No secondary conformer detected"

            results_rows.append({
                "System": item["name"],
                "SMILES": item["smiles"],
                "Conformational_Process": item["process_description"],
                "Ref_Conformer_A": item["conformation_a"],
                "Ref_Conformer_B": item["conformation_b"],
                "Method": f"{method.upper()}/{basis} ({solv_label})",
                "Force_Field": force_field.upper(),
                "Delta_E_Calc_kcal_mol": computed_delta,
                "Delta_E_Ref_kcal_mol": item["reference_delta_e_kcalmol"],
                "Reference_Level": item["reference_level"],
                "Absolute_Error_kcal_mol": err,
                "Tolerance_kcal_mol": item["tolerance_kcalmol"],
                "Validation_Status": status,
                "Elapsed_s": elapsed,
                "Geometric_Notes": geo_details,
                "Literature_Citation": item["citation"],
                "Scientific_Significance": item["scientific_significance"]
            })

            display_rows.append({
                "System": item["name"],
                "Process": item["process_description"].split(":")[0],
                "ΔE Calc (kcal/mol)": f"{computed_delta:.2f}",
                "ΔE Ref (kcal/mol)": f"{item['reference_delta_e_kcalmol']:.2f}",
                "Error (kcal/mol)": f"{err:.2f}",
                "Tolerance": f"±{item['tolerance_kcalmol']:.2f}",
                "Status": "✅ PASS" if "PASS" in status else ("⚠️ DEVIATION" if "DEVIATION" in status else "⚠️ WARN")
            })

        except Exception as e:
            elapsed = round(time.time() - t0, 1)
            results_rows.append({
                "System": item["name"],
                "SMILES": item["smiles"],
                "Conformational_Process": item["process_description"],
                "Ref_Conformer_A": item["conformation_a"],
                "Ref_Conformer_B": item["conformation_b"],
                "Method": f"{method.upper()}/{basis} ({solv_label})",
                "Force_Field": force_field.upper(),
                "Delta_E_Calc_kcal_mol": 0.0,
                "Delta_E_Ref_kcal_mol": item["reference_delta_e_kcalmol"],
                "Reference_Level": item["reference_level"],
                "Absolute_Error_kcal_mol": None,
                "Tolerance_kcal_mol": item["tolerance_kcalmol"],
                "Validation_Status": "FAILED (ERROR)",
                "Elapsed_s": elapsed,
                "Geometric_Notes": f"Exception: {e}",
                "Literature_Citation": item["citation"],
                "Scientific_Significance": item["scientific_significance"]
            })
            display_rows.append({
                "System": item["name"],
                "Process": item["process_description"].split(":")[0],
                "ΔE Calc (kcal/mol)": "-",
                "ΔE Ref (kcal/mol)": f"{item['reference_delta_e_kcalmol']:.2f}",
                "Error (kcal/mol)": "-",
                "Tolerance": f"±{item['tolerance_kcalmol']:.2f}",
                "Status": "❌ ERROR"
            })

    total_time = round(time.time() - start_total, 1)
    df_results = pd.DataFrame(results_rows)
    df_display = pd.DataFrame(display_rows)
    mae = df_results["Absolute_Error_kcal_mol"].dropna().mean() if not df_results["Absolute_Error_kcal_mol"].dropna().empty else 0.0

    bench_dict = {
        "df_results": df_results,
        "df_display": df_display,
        "mean_absolute_error_kcalmol": round(float(mae), 3),
        "total_elapsed_s": total_time,
        "method": method.upper(),
        "basis": basis,
        "force_field": force_field.upper(),
        "solvent": solv_label,
        "n_systems": len(target_keys),
        "n_passed": n_passed,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    # Generate standardized CSV and Markdown exports
    bench_dict["csv_content"] = generate_benchmark_csv(bench_dict)
    bench_dict["markdown_report"] = generate_benchmark_markdown(bench_dict)

    return bench_dict


def generate_benchmark_csv(bench_dict: Dict[str, Any]) -> str:
    """Produces an informative, standardized CSV report for the benchmark."""
    df: pd.DataFrame = bench_dict["df_results"]
    mae = bench_dict["mean_absolute_error_kcalmol"]
    n_sys = bench_dict["n_systems"]
    n_pass = bench_dict["n_passed"]
    verdict = "VALIDATED (HIGH ACCURACY)" if mae <= 0.50 else "MODERATE DEVIATION"

    header_lines = [
        "# ==============================================================================",
        "# ENERGYINATOR - METHODOLOGICAL VALIDATION AND CONFORMATIONAL BENCHMARK REPORT",
        f"# Run Date: {bench_dict.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}",
        f"# Quantum Method: {bench_dict.get('method', 'B3LYP')}/{bench_dict.get('basis', '6-31G(d)')}",
        f"# Preliminary Force Field: {bench_dict.get('force_field', 'MMFF94')}",
        f"# Phase / Solvent: {bench_dict.get('solvent', 'Gas Phase (Vacuum)')}",
        f"# Mean Absolute Error (MAE): {mae:.2f} kcal/mol",
        f"# Systems Tested: {n_sys} | Passed (Within Tolerance): {n_pass}",
        f"# Overall Verdict: {verdict}",
        "# =============================================================================="
    ]
    csv_body = df.to_csv(index=False)
    return "\n".join(header_lines) + "\n" + csv_body


def generate_benchmark_markdown(bench_dict: Dict[str, Any]) -> str:
    """Generates an academic, publication-ready Markdown report for the benchmark."""
    df: pd.DataFrame = bench_dict["df_results"]
    mae = bench_dict["mean_absolute_error_kcalmol"]
    timestamp = bench_dict.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    method = bench_dict.get("method", "B3LYP")
    basis = bench_dict.get("basis", "6-31G(d)")
    ff = bench_dict.get("force_field", "MMFF94")
    solv = bench_dict.get("solvent", "Gas Phase (Vacuum)")

    md = []
    md.append("# Methodological Validation & Conformational Benchmark Report")
    md.append(f"**Software:** Energyinator Molecular Suite &bull; **Date:** {timestamp}  ")
    md.append(f"**Computational Protocol:** `{method}/{basis}` ({solv}) &bull; **Force Field:** `{ff}`  ")
    md.append(f"**Mean Absolute Error (MAE):** `{mae:.2f} kcal/mol`  ")
    md.append("")
    md.append("## 1. Summary Table of Results")
    md.append("")
    md.append("| System | Process Evaluated | ΔE Calc (kcal/mol) | ΔE Ref (kcal/mol) | Reference Level | Error (kcal/mol) | Status |")
    md.append("| :--- | :--- | :---: | :---: | :--- | :---: | :---: |")

    for _, r in df.iterrows():
        err_str = f"{r['Absolute_Error_kcal_mol']:.2f}" if r['Absolute_Error_kcal_mol'] is not None else "-"
        md.append(
            f"| **{r['System']}** | {r['Conformational_Process'].split(':')[0]} | "
            f"{r['Delta_E_Calc_kcal_mol']:.2f} | {r['Delta_E_Ref_kcal_mol']:.2f} | "
            f"{r['Reference_Level']} | {err_str} | {r['Validation_Status']} |"
        )

    md.append("")
    md.append("## 2. Molecular System Details & Physical-Chemical Relevance")
    md.append("")

    for _, r in df.iterrows():
        md.append(f"### {r['System']}")
        md.append(f"- **Process Description:** {r['Conformational_Process']}")
        md.append(f"- **Minimum State (A):** {r['Ref_Conformer_A']}")
        md.append(f"- **Higher State (B):** {r['Ref_Conformer_B']}")
        md.append(f"- **Measured Geometric Data:** {r['Geometric_Notes']}")
        md.append(f"- **Chemical Significance:** {r['Scientific_Significance']}")
        md.append(f"- **Literature Citation:** *{r['Literature_Citation']}*")
        err_str = f"{r['Absolute_Error_kcal_mol']:.2f}" if r['Absolute_Error_kcal_mol'] is not None else "N/A"
        md.append(f"- **Method Accuracy:** Error = `{err_str} kcal/mol` (Tolerance: `±{r['Tolerance_kcal_mol']:.2f} kcal/mol`)")
        md.append("")

    md.append("## 3. Methodological Considerations for Publications")
    if mae <= 0.50:
        md.append(
            f"The `{method}/{basis}` protocol demonstrates high conformational accuracy "
            f"(MAE = {mae:.2f} kcal/mol ≤ 0.50 kcal/mol), supporting its reliability "
            f"for conformational exploration and Boltzmann population estimation."
        )
    else:
        md.append(
            f"The `{method}/{basis}` protocol shows a mean absolute deviation of {mae:.2f} kcal/mol. "
            f"For higher accuracy on flexible systems, consider using a basis set with polarization "
            f"and diffuse functions (e.g., 6-311+G(d,p) or def2-TZVP) or including empirical dispersion "
            f"corrections (e.g., D3BJ)."
        )

    return "\n".join(md)


def main():
    print("=" * 70)
    print(" ENERGYINATOR - Conformational Benchmark & Validation Suite")
    print("=" * 70)
    bench = run_benchmark(method="b3lyp", basis="3-21G", sp_only=True)
    print("\nBENCHMARK RESULTS:")
    print(bench["df_display"].to_string(index=False))
    print("-" * 70)
    print(f"Mean Absolute Error (MAE): {bench['mean_absolute_error_kcalmol']} kcal/mol")
    print(f"Total elapsed time:        {bench['total_elapsed_s']} s")
    print("=" * 70)


if __name__ == "__main__":
    main()
