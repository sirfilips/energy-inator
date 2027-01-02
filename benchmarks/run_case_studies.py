"""Beyond-benchmark chemical case studies validating Energyinator beyond neutral gas phase.

Case studies (6 distinct chemical classes):
  1. Solvent-induced conformational shift: 1,2-dichloroethane (ClCCCl) in gas, water, DMSO (native Opt(gas)//SP(IEFPCM))
  2. Protonated cation with intramolecular H-bond: [NH3+]CCO (Opt // SP + freq_top_n=0)
  3. Deprotonated anion with intramolecular H-bond: L-lactate C[C@@H](O)C(=O)[O-] in gas & water (Opt(gas)//SP(IEFPCM))
  4. Open-shell radical (UKS): 2-hydroxyethyl radical OC[CH2] (Opt // SP + freq_top_n=0 + <S^2>)
  5. Flexible catecholamine neurotransmitter: Dopamine (NCCc1ccc(O)c(O)c1, n=100, 3-tier Opt // SP)
  6. Flexible 5-rotor drug-like molecule: Melatonin (COc1ccc2[nH]cc(CCNC(C)=O)c2c1, n=100, 3-tier Opt // SP)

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


def _min_hbond_distance(xyz_block: str, donor_elem: str, acceptor_elem: str) -> Optional[float]:
    """Computes shortest intramolecular H(donor)...acceptor distance (Å)."""
    symbols, coords = parse_xyz(xyz_block)
    donors = [i for i, s in enumerate(symbols) if s == donor_elem]
    acceptors = [i for i, s in enumerate(symbols) if s == acceptor_elem]
    hydrogens = [i for i, s in enumerate(symbols) if s == "H"]
    if not donors or not acceptors or not hydrogens:
        return None
    donor_hs = [
        h for h in hydrogens
        if min(float(np.linalg.norm(coords[h] - coords[d])) for d in donors) < 1.25
    ]
    if not donor_hs:
        return None
    dists = [
        float(np.linalg.norm(coords[h] - coords[a]))
        for h in donor_hs
        for a in acceptors
        if float(np.linalg.norm(coords[h] - coords[a])) > 1.25
    ]
    return round(min(dists), 3) if dists else None


def _backbone_dihedral_deg(smiles: str, xyz_block: str, smarts: str) -> Optional[float]:
    """Computes backbone dihedral angle (degrees) matching a 4-atom SMARTS pattern."""
    from rdkit import Chem
    if not xyz_block:
        return None
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    match = mol.GetSubstructMatch(Chem.MolFromSmarts(smarts))
    if len(match) < 4:
        return None
    _, coords = parse_xyz(xyz_block)
    return round(float(calc_dihedral(coords[match[0]], coords[match[1]], coords[match[2]], coords[match[3]])), 1)


def _run_case_dce_solvation(
    out_dir: Path,
    threads: int,
    workers: Optional[int],
    memory: str,
    grid_preset: str,
    seed: int,
) -> List[Dict[str, Any]]:
    """Evaluates 1,2-dichloroethane in gas, water, and DMSO via native run_pipeline Opt(gas) // SP(IEFPCM)."""
    records = []
    media = [("gas", None, "Gas"), ("water", "water", "Water"), ("dmso", "dmso", "DMSO")]
    for key, sp_solv, label in media:
        work_dir = out_dir / "work" / f"dce_{key}"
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
            solvent=None,
            sp_solvent=sp_solv,
            psi4_threads=threads,
            n_workers=workers,
            psi4_memory=memory,
            dft_grid_preset=grid_preset,
            enable_checkpoint=True,
            random_seed=seed,
            allow_method_fallback=False,
            output_dir=str(work_dir),
        )
        res = run_pipeline(cfg)
        pops = _compute_gauche_population(res)
        rec = {
            "case_id": f"dce_{key}",
            "case_group": "Solvent Shift (1,2-Dichloroethane)",
            "name": f"1,2-Dichloroethane ({label})",
            "smiles": "ClCCCl",
            "solvent": key,
            "opt_solvent": res.opt_solvent or "gas",
            "sp_solvent": res.sp_solvent or "gas",
            "solvent_fallback_occurred": bool(res.solvent_fallback_occurred),
            "charge": res.formal_charge,
            "multiplicity": res.spin_multiplicity,
            "method": f"{res.method}/{res.basis}",
            "opt_level": f"{res.opt_method}/{res.opt_basis}" if res.opt_method else None,
            "elapsed_s": round(float(res.elapsed_time), 2),
            "unique_dft": res.unique_dft,
            "min_energy_hartree": float(res.min_energy_hartree),
            "ensemble_dipole_debye": res.ensemble_dipole_debye,
            "s_conf_cal_mol_k": res.conformational_entropy_cal_mol_k,
            "g_conf_total_kcalmol": res.conformational_gibbs_total_kcalmol,
            "is_true_minimum": None,
            "lowest_freq_cm1": None,
            **pops,
        }
        print(
            f"[CASE] {rec['name']:<38} | E_min={rec['min_energy_hartree']:.6f} | "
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
        ("ethanolamine_cat", "Protonated Ethanolamine (+1)", "[NH3+]CCO", "Charged Cation", None, 20, "N"),
        ("lactate_anion_gas", "L-Lactate Anion (-1, Gas)", "C[C@@H](O)C(=O)[O-]", "Charged Anion", None, 30, "O"),
        ("lactate_anion_water", "L-Lactate Anion (-1, Water IEFPCM)", "C[C@@H](O)C(=O)[O-]", "Charged Anion", "water", 30, "O"),
        ("hydroxyethyl_rad", "2-Hydroxyethyl Radical (UKS)", "OC[CH2]", "Open-Shell Radical", None, 30, None),
    ]
    records = []
    for cid, label, smi, group, sp_solv, n_conf, hbond_donor in specs:
        case_dir = out_dir / "work" / cid
        cfg = CalculationConfig(
            smiles=smi,
            n_conformers=n_conf,
            rmsd_threshold=0.20,
            post_dft_rmsd=0.15,
            force_field="mmff94",
            ff_energy_window=10.0,
            use_xtb=False,
            psi4_method="b3lyp",
            psi4_basis="6-31G(d)",
            sp_refinement_method="wb97x-d",
            sp_refinement_basis="def2-SVP",
            solvent=None,
            sp_solvent=sp_solv,
            calc_frequencies=True,
            freq_top_n=0,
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
        hbond_d = _min_hbond_distance(best.xyz_optimized, hbond_donor, "O") if (hbond_donor and best.xyz_optimized) else None
        s2_vals = [c.spin_s2 for c in res.conformers if c.spin_s2 is not None]
        all_min = all(bool(c.is_true_minimum) for c in res.conformers if c.is_true_minimum is not None)
        rec = {
            "case_id": cid,
            "case_group": group,
            "name": label,
            "smiles": smi,
            "solvent": sp_solv or "gas",
            "opt_solvent": res.opt_solvent or "gas",
            "sp_solvent": res.sp_solvent or "gas",
            "solvent_fallback_occurred": bool(res.solvent_fallback_occurred),
            "charge": res.formal_charge,
            "multiplicity": res.spin_multiplicity,
            "method": f"{res.method}/{res.basis}",
            "opt_level": f"{res.opt_method}/{res.opt_basis}" if res.opt_method else None,
            "elapsed_s": round(float(res.elapsed_time), 2),
            "total_generated": res.total_generated,
            "unique_ff": res.unique_ff,
            "unique_dft": res.unique_dft,
            "min_energy_hartree": float(res.min_energy_hartree),
            "gibbs_hartree": best.gibbs_hartree,
            "uses_gibbs_boltzmann": all(c.gibbs_hartree is not None for c in res.conformers),
            "ensemble_dipole_debye": res.ensemble_dipole_debye,
            "homo_ev": best.homo_ev,
            "lumo_ev": best.lumo_ev,
            "gap_ev": best.gap_ev,
            "spin_s2": best.spin_s2,
            "max_spin_s2": max(s2_vals) if s2_vals else None,
            "s_conf_cal_mol_k": res.conformational_entropy_cal_mol_k,
            "g_conf_total_kcalmol": res.conformational_gibbs_total_kcalmol,
            "is_true_minimum": best.is_true_minimum,
            "all_true_minima": all_min,
            "n_imaginary_freqs": best.n_imaginary_freqs,
            "lowest_freq_cm1": best.lowest_freq_cm1,
            "hbond_angstrom": hbond_d,
            "hbond_label": f"{hbond_donor}H···O" if hbond_donor else None,
        }
        print(
            f"[CASE] {label:<38} | q={rec['charge']:+d}, mult={rec['multiplicity']} | "
            f"uDFT={rec['unique_dft']} | min={rec['is_true_minimum']} (nu1={rec['lowest_freq_cm1']}) | "
            f"S2={rec['spin_s2']} | t={rec['elapsed_s']:.1f}s"
        )
        records.append(rec)
    return records


def _run_case_flexible_drugs(
    out_dir: Path,
    selected: set,
    threads: int,
    workers: Optional[int],
    memory: str,
    grid_preset: str,
    seed: int,
) -> List[Dict[str, Any]]:
    specs = []
    if "dopamine" in selected:
        specs.append((
            "dopamine_3tier_sp_n100",
            "Flexible Neurotransmitter (4 rotors)",
            "Dopamine (n=100, 3-Tier Opt//SP)",
            "NCCc1ccc(O)c(O)c1",
            "cCCN",
        ))
    if "melatonin" in selected:
        specs.append((
            "melatonin_3tier_sp_n100",
            "Flexible Drug-Like Molecule (5 rotors)",
            "Melatonin (n=100, 3-Tier Opt//SP)",
            "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
            "cCCN",
        ))

    records = []
    for cid, group, label, smi, dih_smarts in specs:
        case_dir = out_dir / "work" / cid
        cfg = CalculationConfig(
            smiles=smi,
            n_conformers=100,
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
            "total_generated": res.total_generated,
            "unique_ff": res.unique_ff,
            "calculated_dft": res.calculated_dft,
            "unique_dft": res.unique_dft,
            "min_energy_hartree": float(res.min_energy_hartree),
            "ensemble_dipole_debye": res.ensemble_dipole_debye,
            "gap_ev": best.gap_ev,
            "backbone_dihedral_deg": _backbone_dihedral_deg(smi, best.xyz_optimized or "", dih_smarts),
            "s_conf_cal_mol_k": res.conformational_entropy_cal_mol_k,
            "g_conf_total_kcalmol": res.conformational_gibbs_total_kcalmol,
            "is_true_minimum": None,
            "lowest_freq_cm1": None,
        }
        print(
            f"[CASE] {rec['name']:<38} | gen={rec['total_generated']} ff={rec['unique_ff']} "
            f"dft={rec['calculated_dft']}->{rec['unique_dft']} | dih={rec['backbone_dihedral_deg']}° | "
            f"t={rec['elapsed_s']:.1f}s"
        )
        records.append(rec)
    return records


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
            parts = [f"Min={r['is_true_minimum']} (ν₁={r['lowest_freq_cm1']} cm⁻¹)"]
            if r.get("hbond_angstrom") is not None:
                parts.append(f"{r.get('hbond_label', 'H-bond')}={r['hbond_angstrom']} Å")
            if r.get("spin_s2") is not None:
                parts.append(f"⟨S²⟩={r['spin_s2']:.4f}")
            key_res = ", ".join(parts)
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
    selected = set(cases or ["dce", "ionic_radical", "dopamine", "melatonin"])
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    if "dce" in selected:
        records.extend(_run_case_dce_solvation(out_path, eff_threads, workers, memory, grid_preset, seed))
    if "ionic_radical" in selected:
        records.extend(_run_case_charged_and_radical(out_path, eff_threads, workers, memory, grid_preset, seed))
    if "dopamine" in selected or "melatonin" in selected:
        records.extend(_run_case_flexible_drugs(out_path, selected, eff_threads, workers, memory, grid_preset, seed))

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
    parser.add_argument("--cases", type=str, default="dce,ionic_radical,dopamine,melatonin")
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
