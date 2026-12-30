"""Beyond-benchmark chemical case studies validating Energyinator beyond neutral gas phase.

Case studies:
  1. Solvent-induced conformational shift: 1,2-dichloroethane (ClCCCl) in gas, water, DMSO (IEFPCM)
  2. Protonated cation with intramolecular H-bond: [NH3+]CCO (Opt // SP + frequencies)
  3. Open-shell radical (UKS): 2-hydroxyethyl radical OC[CH2] (Opt // SP + frequencies)
  4. Flexible catecholamine neurotransmitter: Dopamine (NCCc1ccc(O)c(O)c1, 3-tier Opt // SP)

Usage:
    python -m benchmarks.run_case_studies --threads 6 --workers 2 --memory "4 GB"
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from energyinator.config import CalculationConfig
from energyinator.constants import HARTREE_TO_KCALMOL
from energyinator.geometry import calc_dihedral, parse_xyz
from energyinator.pipeline import run_pipeline
from energyinator.resources import default_physical_cores, detect_cpu_topology


def _classify_dce_gauche_anti(smiles: str, xyz_block: str) -> str:
    """Classifies 1,2-dichloroethane geometry as Gauche or Anti from Cl-C-C-Cl dihedral."""
    from rdkit import Chem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    match = mol.GetSubstructMatch(Chem.MolFromSmarts("ClCCCl"))
    if not match:
        return "Unknown"
    _, coords = parse_xyz(xyz_block)
    dih = abs(calc_dihedral(coords[match[0]], coords[match[1]], coords[match[2]], coords[match[3]]))
    return "Gauche" if dih < 120.0 else "Anti"


def _compute_gauche_population(res) -> Dict[str, Any]:
    """Computes total Boltzmann population (%) of Gauche vs Anti conformers for 1,2-dichloroethane."""
    gauche_pop = 0.0
    anti_pop = 0.0
    gauche_e = None
    anti_e = None
    for c in res.conformers:
        if not c.xyz_optimized or c.boltzmann_pop is None:
            continue
        cls = _classify_dce_gauche_anti(res.smiles, c.xyz_optimized)
        if cls == "Gauche":
            gauche_pop += float(c.boltzmann_pop)
            if gauche_e is None or (c.dft_energy_hartree is not None and c.dft_energy_hartree < gauche_e):
                gauche_e = c.dft_energy_hartree
        elif cls == "Anti":
            anti_pop += float(c.boltzmann_pop)
            if anti_e is None or (c.dft_energy_hartree is not None and c.dft_energy_hartree < anti_e):
                anti_e = c.dft_energy_hartree
    delta_ga = None
    if gauche_e is not None and anti_e is not None:
        delta_ga = round((gauche_e - anti_e) * HARTREE_TO_KCALMOL, 3)
    return {
        "gauche_pop_pct": round(gauche_pop, 2),
        "anti_pop_pct": round(anti_pop, 2),
        "delta_e_gauche_minus_anti_kcalmol": delta_ga,
        "global_min_basin": _classify_dce_gauche_anti(res.smiles, res.best_xyz_optimized or ""),
    }


def _min_nh_o_distance(xyz_block: str) -> Optional[float]:
    """Computes shortest intramolecular H(N)...O distance (Å) for protonated ethanolamine."""
    symbols, coords = parse_xyz(xyz_block)
    o_indices = [i for i, s in enumerate(symbols) if s == "O"]
    n_indices = [i for i, s in enumerate(symbols) if s == "N"]
    h_indices = [i for i, s in enumerate(symbols) if s == "H"]
    if not o_indices or not n_indices or not h_indices:
        return None
    nh_h = [
        h for h in h_indices
        if min(float(np.linalg.norm(coords[h] - coords[n])) for n in n_indices) < 1.25
    ]
    if not nh_h:
        return None
    dists = [
        float(np.linalg.norm(coords[h] - coords[o]))
        for h in nh_h
        for o in o_indices
    ]
    return round(min(dists), 3) if dists else None


def _run_case_dce_solvation(
    out_dir: Path,
    threads: int,
    workers: Optional[int],
    memory: str,
    grid_preset: str,
    seed: int,
) -> List[Dict[str, Any]]:
    records = []
    for solv in ("gas", "water", "dmso"):
        solv_arg = None if solv == "gas" else solv
        case_dir = out_dir / "work" / f"dce_{solv}"
        cfg = CalculationConfig(
            smiles="ClCCCl",
            n_conformers=20,
            rmsd_threshold=0.20,
            post_dft_rmsd=0.15,
            force_field="mmff94",
            ff_energy_window=10.0,
            use_xtb=False,
            psi4_method="b3lyp",
            psi4_basis="6-31G(d)",
            sp_refinement_method="wb97x-d",
            sp_refinement_basis="def2-SVP",
            solvent=solv_arg,
            psi4_threads=threads,
            n_workers=workers,
            psi4_memory=memory,
            dft_grid_preset=grid_preset,
            enable_checkpoint=True,
            random_seed=seed,
            allow_method_fallback=False,
            output_dir=str(case_dir),
        )
        res = run_pipeline(cfg)
        pops = _compute_gauche_population(res)
        rec = {
            "case_id": f"dce_{solv}",
            "case_group": "Solvent Shift (1,2-Dichloroethane)",
            "name": f"1,2-Dichloroethane ({solv.upper() if solv == 'dmso' else solv.capitalize()})",
            "smiles": "ClCCCl",
            "solvent": solv,
            "charge": res.formal_charge,
            "multiplicity": res.spin_multiplicity,
            "method": f"{res.method}/{res.basis}",
            "opt_level": f"{res.opt_method}/{res.opt_basis}" if res.opt_method else None,
            "elapsed_s": round(float(res.elapsed_time), 2),
            "unique_dft": res.unique_dft,
            "min_energy_hartree": float(res.min_energy_hartree),
            "ensemble_dipole_debye": res.ensemble_dipole_debye,
            "s_conf_cal_mol_k": res.conformational_entropy_cal_mol_k,
            "is_true_minimum": None,
            "lowest_freq_cm1": None,
            **pops,
        }
        print(
            f"[CASE] {rec['name']:<34} | E_min={rec['min_energy_hartree']:.6f} | "
            f"dE(G-A)={rec['delta_e_gauche_minus_anti_kcalmol']} | Gauche={rec['gauche_pop_pct']:.1f}% | "
            f"t={rec['elapsed_s']:.1f}s"
        )
        records.append(rec)
    return records


def _run_case_charged_and_radical(
    out_dir: Path,
    threads: int,
    workers: Optional[int],
    memory: str,
    grid_preset: str,
    seed: int,
) -> List[Dict[str, Any]]:
    specs = [
        ("ethanolamine_cat", "Protonated Ethanolamine (+1)", "[NH3+]CCO", "Charged Cation"),
        ("hydroxyethyl_rad", "2-Hydroxyethyl Radical (UKS)", "OC[CH2]", "Open-Shell Radical"),
    ]
    records = []
    for cid, label, smi, group in specs:
        case_dir = out_dir / "work" / cid
        cfg = CalculationConfig(
            smiles=smi,
            n_conformers=20,
            rmsd_threshold=0.20,
            post_dft_rmsd=0.15,
            force_field="mmff94",
            ff_energy_window=10.0,
            use_xtb=False,
            psi4_method="b3lyp",
            psi4_basis="6-31G(d)",
            sp_refinement_method="wb97x-d",
            sp_refinement_basis="def2-SVP",
            calc_frequencies=True,
            freq_top_n=1,
            psi4_threads=threads,
            n_workers=workers,
            psi4_memory=memory,
            dft_grid_preset=grid_preset,
            enable_checkpoint=True,
            random_seed=seed,
            allow_method_fallback=False,
            output_dir=str(case_dir),
        )
        res = run_pipeline(cfg)
        best = res.conformers[0]
        hbond_d = _min_nh_o_distance(best.xyz_optimized) if cid == "ethanolamine_cat" and best.xyz_optimized else None
        rec = {
            "case_id": cid,
            "case_group": group,
            "name": label,
            "smiles": smi,
            "solvent": "gas",
            "charge": res.formal_charge,
            "multiplicity": res.spin_multiplicity,
            "method": f"{res.method}/{res.basis}",
            "opt_level": f"{res.opt_method}/{res.opt_basis}" if res.opt_method else None,
            "elapsed_s": round(float(res.elapsed_time), 2),
            "unique_dft": res.unique_dft,
            "min_energy_hartree": float(res.min_energy_hartree),
            "gibbs_hartree": best.gibbs_hartree,
            "ensemble_dipole_debye": res.ensemble_dipole_debye,
            "homo_ev": best.homo_ev,
            "lumo_ev": best.lumo_ev,
            "gap_ev": best.gap_ev,
            "s_conf_cal_mol_k": res.conformational_entropy_cal_mol_k,
            "is_true_minimum": best.is_true_minimum,
            "n_imaginary_freqs": best.n_imaginary_freqs,
            "lowest_freq_cm1": best.lowest_freq_cm1,
            "hbond_nh_o_angstrom": hbond_d,
        }
        print(
            f"[CASE] {label:<34} | q={rec['charge']:+d}, mult={rec['multiplicity']} | "
            f"min={rec['is_true_minimum']} (nu1={rec['lowest_freq_cm1']}) | t={rec['elapsed_s']:.1f}s"
        )
        records.append(rec)
    return records


def _run_case_dopamine(
    out_dir: Path,
    threads: int,
    workers: Optional[int],
    memory: str,
    grid_preset: str,
    seed: int,
) -> Dict[str, Any]:
    case_dir = out_dir / "work" / "dopamine_3tier_sp"
    cfg = CalculationConfig(
        smiles="NCCc1ccc(O)c(O)c1",
        n_conformers=30,
        rmsd_threshold=0.20,
        post_dft_rmsd=0.15,
        force_field="mmff94",
        ff_energy_window=15.0,
        use_xtb=True,
        xtb_method="gfn2",
        xtb_opt=True,
        xtb_energy_window=6.0,
        xtb_top_n=5,
        psi4_method="b3lyp",
        psi4_basis="6-31G(d)",
        sp_refinement_method="wb97x-d",
        sp_refinement_basis="def2-SVP",
        psi4_threads=threads,
        n_workers=workers,
        psi4_memory=memory,
        dft_grid_preset=grid_preset,
        enable_checkpoint=True,
        random_seed=seed,
        allow_method_fallback=False,
        output_dir=str(case_dir),
    )
    res = run_pipeline(cfg)
    best = res.conformers[0]
    rec = {
        "case_id": "dopamine_3tier_sp",
        "case_group": "Flexible Neurotransmitter (4 rotors)",
        "name": "Dopamine (3-Tier Opt//SP)",
        "smiles": "NCCc1ccc(O)c(O)c1",
        "solvent": "gas",
        "charge": res.formal_charge,
        "multiplicity": res.spin_multiplicity,
        "method": f"{res.method}/{res.basis}",
        "opt_level": f"{res.opt_method}/{res.opt_basis}" if res.opt_method else None,
        "elapsed_s": round(float(res.elapsed_time), 2),
        "total_generated": res.total_generated,
        "unique_ff": res.unique_ff,
        "calculated_dft": res.calculated_dft,
        "unique_dft": res.unique_dft,
        "min_energy_hartree": float(res.min_energy_hartree),
        "ensemble_dipole_debye": res.ensemble_dipole_debye,
        "gap_ev": best.gap_ev,
        "s_conf_cal_mol_k": res.conformational_entropy_cal_mol_k,
        "is_true_minimum": None,
        "lowest_freq_cm1": None,
    }
    print(
        f"[CASE] {rec['name']:<34} | gen={rec['total_generated']} ff={rec['unique_ff']} "
        f"dft={rec['calculated_dft']}->{rec['unique_dft']} | t={rec['elapsed_s']:.1f}s"
    )
    return rec


def generate_case_studies_markdown(records: List[Dict[str, Any]], timestamp: str) -> str:
    lines = [
        "# Energyinator Beyond-Benchmark Chemical Case Studies",
        f"**Date:** {timestamp} &bull; **Protocol:** `ωB97X-D/def2-SVP // B3LYP/6-31G(d)` (`balanced` grid)",
        "",
        "| Case Study | SMILES | Medium | (q, 2S+1) | Unique DFT | Time (s) | Key Result |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in records:
        if r.get("gauche_pop_pct") is not None:
            key_res = f"Gauche={r['gauche_pop_pct']:.1f}%, ΔE(G-A)={r['delta_e_gauche_minus_anti_kcalmol']} kcal/mol"
        elif r.get("is_true_minimum") is not None:
            extra = f", NH···O={r['hbond_nh_o_angstrom']} Å" if r.get("hbond_nh_o_angstrom") else f", Gap={r.get('gap_ev')} eV"
            key_res = f"Min={r['is_true_minimum']} (ν₁={r['lowest_freq_cm1']} cm⁻¹){extra}"
        else:
            key_res = f"⟨μ⟩={r.get('ensemble_dipole_debye')} D, S_conf={r.get('s_conf_cal_mol_k')} cal/(mol·K)"
        lines.append(
            f"| **{r['name']}** | `{r['smiles']}` | {r['solvent']} | ({r['charge']:+d}, {r['multiplicity']}) | "
            f"{r['unique_dft']} | {r['elapsed_s']:.1f} | {key_res} |"
        )
    return "\n".join(lines) + "\n"


def run_case_studies(
    output_dir: str = "benchmarks/results/case_studies",
    cases: Optional[List[str]] = None,
    threads: Optional[int] = None,
    workers: Optional[int] = None,
    memory: str = "4 GB",
    grid_preset: str = "balanced",
    seed: int = 42,
) -> pd.DataFrame:
    topo = detect_cpu_topology()
    eff_threads = int(threads) if threads is not None else topo["recommended_threads"]
    selected = set(cases or ["dce", "ionic_radical", "dopamine"])
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    if "dce" in selected:
        records.extend(_run_case_dce_solvation(out_path, eff_threads, workers, memory, grid_preset, seed))
    if "ionic_radical" in selected:
        records.extend(_run_case_charged_and_radical(out_path, eff_threads, workers, memory, grid_preset, seed))
    if "dopamine" in selected:
        records.append(_run_case_dopamine(out_path, eff_threads, workers, memory, grid_preset, seed))

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(out_path / "case_studies_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": timestamp,
                "cpu_topology": topo,
                "threads": eff_threads,
                "workers": workers,
                "memory": memory,
                "grid_preset": grid_preset,
                "results": records,
            },
            f,
            indent=2,
        )
    df = pd.DataFrame(records)
    df.to_csv(out_path / "case_studies_results.csv", index=False)
    with open(out_path / "case_studies_report.md", "w", encoding="utf-8") as f:
        f.write(generate_case_studies_markdown(records, timestamp))
    print(f"Saved case studies to: {out_path}")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Energyinator Beyond-Benchmark Chemical Case Studies")
    parser.add_argument("--output-dir", type=str, default="benchmarks/results/case_studies")
    parser.add_argument("--cases", type=str, default="dce,ionic_radical,dopamine")
    parser.add_argument("--threads", type=int, default=default_physical_cores())
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--memory", type=str, default="4 GB")
    parser.add_argument("--grid-preset", choices=["fast", "balanced", "tight"], default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    case_list = [c.strip() for c in args.cases.split(",") if c.strip()]
    run_case_studies(
        output_dir=args.output_dir,
        cases=case_list,
        threads=args.threads,
        workers=args.workers,
        memory=args.memory,
        grid_preset=args.grid_preset,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
