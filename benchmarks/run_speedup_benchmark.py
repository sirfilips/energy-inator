"""Resumable 2-Tier vs 3-Tier (GFN2-xTB) speedup & global minimum recovery ablation.

Usage:
    python -m benchmarks.run_speedup_benchmark --preset quick
    python -m benchmarks.run_speedup_benchmark --preset standard --threads 4 --memory "4 GB"
    python -m benchmarks.run_speedup_benchmark --preset full --threads 8 --memory "8 GB"
"""

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

from benchmarks.datasets import get_speedup_molecules
from energyinator.config import CalculationConfig
from energyinator.constants import HARTREE_TO_KCALMOL
from energyinator.geometry import parse_xyz_coords
from energyinator.pipeline import run_pipeline
from energyinator.resources import default_physical_cores, detect_cpu_topology
from energyinator.xtb import is_xtb_available


SPEEDUP_PRESETS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "n_conformers": 15,
        "method": "b3lyp",
        "basis": "3-21G",
        "sp_only": True,
        "ff_window_2tier": 10.0,
        "ff_window_3tier": 15.0,
        "xtb_window": 6.0,
        "xtb_top_n": 4,
    },
    "standard": {
        "n_conformers": 30,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "sp_only": False,
        "ff_window_2tier": 10.0,
        "ff_window_3tier": 15.0,
        "xtb_window": 6.0,
        "xtb_top_n": 5,
    },
    "full": {
        "n_conformers": 50,
        "method": "wb97x-d",
        "basis": "def2-SVP",
        "sp_only": False,
        "ff_window_2tier": 10.0,
        "ff_window_3tier": 15.0,
        "xtb_window": 6.0,
        "xtb_top_n": 6,
    },
}


def _compute_min_rmsd(smiles: str, xyz_a: str, xyz_b: str) -> Optional[float]:
    """Computes symmetry-aware GetBestRMS (Å) between two XYZ geometries."""
    try:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        mol.RemoveAllConformers()
        coords_a = parse_xyz_coords(xyz_a)
        coords_b = parse_xyz_coords(xyz_b)
        if len(coords_a) != mol.GetNumAtoms() or len(coords_b) != mol.GetNumAtoms():
            return None
        for coords in (coords_a, coords_b):
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i, (x, y, z) in enumerate(coords):
                conf.SetAtomPosition(i, Point3D(x, y, z))
            mol.AddConformer(conf, assignId=True)
        return round(float(AllChem.GetBestRMS(mol, mol, 0, 1)), 3)
    except Exception:
        return None


def _fmt(val: Optional[float], decimals: int = 2) -> str:
    return "-" if val is None else f"{val:.{decimals}f}"


def generate_speedup_markdown(df: pd.DataFrame, preset: str, timestamp: str) -> str:
    """Generates a publication-ready Markdown report for the speedup ablation study."""
    cfg = SPEEDUP_PRESETS[preset]
    lines = [
        f"# 2-Tier vs 3-Tier (GFN2-xTB) Speedup & Recovery Ablation ({preset.upper()} preset)",
        f"**Date:** {timestamp} &bull; **Level:** `{cfg['method'].upper()}/{cfg['basis']}` "
        f"({'SP' if cfg['sp_only'] else 'Opt'}, `n_conf={cfg['n_conformers']}`)  ",
        "",
        "| Molecule | Rotors | t_2tier (s) | t_3tier (s) | Speedup | DFT Calls (2T→3T) | ΔE Min (kcal/mol) | RMSD Min (Å) | Recovered |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        rec_flag = "YES" if r["global_min_recovered"] else "NO"
        lines.append(
            f"| **{r['name']}** | {r['n_rotors']} | {r['time_2tier_s']:.1f} | {r['time_3tier_s']:.1f} | "
            f"**{r['speedup']:.2f}×** | {r['dft_calcs_2tier']} → {r['dft_calcs_3tier']} (-{r['dft_reduction_pct']:.0f}%) | "
            f"{_fmt(r['delta_e_min_kcalmol'], 3)} | {_fmt(r['rmsd_min_angstrom'], 3)} | {rec_flag} |"
        )
    if not df.empty:
        mean_sp = float(df["speedup"].mean())
        rec_rate = 100.0 * float(df["global_min_recovered"].mean())
        lines.extend([
            "",
            f"**Mean Speedup:** `{mean_sp:.2f}×` &bull; **Global Minimum Recovery Rate (≤ 0.10 kcal/mol):** `{rec_rate:.1f}%`",
        ])
    return "\n".join(lines) + "\n"


def generate_speedup_latex(df: pd.DataFrame, preset: str) -> str:
    """Generates a clean booktabs LaTeX table for the speedup ablation."""
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Wall-clock speedup and global minimum recovery of the 3-tier (GFN2-xTB + DFT) workflow vs 2-tier ({preset} preset).}}",
        "\\label{tab:speedup_ablation}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Molecule & Rotors & $t_{2\\text{T}}$ (s) & $t_{3\\text{T}}$ (s) & Speedup & DFT Calls & $\\Delta E_{\\min}$ & RMSD (\\AA) \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        name_tex = str(r["name"]).replace("_", "\\_")
        lines.append(
            f"{name_tex} & {r['n_rotors']} & {r['time_2tier_s']:.1f} & {r['time_3tier_s']:.1f} & "
            f"{r['speedup']:.2f}$\\times$ & {r['dft_calcs_2tier']}$\\rightarrow${r['dft_calcs_3tier']} & "
            f"{_fmt(r['delta_e_min_kcalmol'], 3)} & {_fmt(r['rmsd_min_angstrom'], 3)} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines) + "\n"


def run_speedup_benchmark(
    preset: str = "quick",
    output_dir: Optional[str] = None,
    threads: Optional[int] = None,
    memory: str = "4 GB",
    workers: Optional[int] = None,
    dft_grid_preset: str = "balanced",
    seed: int = 42,
    force: bool = False,
    subset: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Executes the resumable 2-tier vs 3-tier speedup and global-minimum recovery benchmark."""
    if not is_xtb_available():
        raise FileNotFoundError("xTB executable is required for the 3-tier speedup ablation benchmark.")

    topo = detect_cpu_topology()
    eff_threads = int(threads) if threads is not None else topo["recommended_threads"]
    out_path = Path(output_dir or f"benchmarks/results/{preset}")
    ckpt_dir = out_path / "checkpoints" / "speedup"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pcfg = SPEEDUP_PRESETS[preset]
    molecules = get_speedup_molecules(preset=preset, subset=subset)
    records: List[Dict[str, Any]] = []

    print("=" * 72)
    print(
        f" ENERGYINATOR SPEEDUP ABLATION | preset={preset} | {len(molecules)} molecules "
        f"| {pcfg['method'].upper()}/{pcfg['basis']} | threads={eff_threads} | grid={dft_grid_preset}"
    )
    print("=" * 72)

    for mol_spec in molecules:
        mol_id = mol_spec["id"]
        ckpt_file = ckpt_dir / f"{mol_id}.json"

        if ckpt_file.exists() and not force:
            with open(ckpt_file, "r", encoding="utf-8") as f:
                rec = json.load(f)
            print(
                f"[CACHE] {mol_spec['name']:<14} | 2T={rec['time_2tier_s']:6.1f}s | 3T={rec['time_3tier_s']:6.1f}s | "
                f"speedup={rec['speedup']:.2f}x | dE_min={_fmt(rec['delta_e_min_kcalmol'], 3)}"
            )
            records.append(rec)
            continue

        with tempfile.TemporaryDirectory(prefix=f"sp_2t_{mol_id}_") as td2, \
             tempfile.TemporaryDirectory(prefix=f"sp_3t_{mol_id}_") as td3:

            cfg_2t = CalculationConfig(
                smiles=mol_spec["smiles"],
                n_conformers=pcfg["n_conformers"],
                rmsd_threshold=0.20,
                post_dft_rmsd=0.15,
                force_field="mmff94",
                ff_energy_window=pcfg["ff_window_2tier"],
                use_xtb=False,
                psi4_method=pcfg["method"],
                psi4_basis=pcfg["basis"],
                sp_only=pcfg["sp_only"],
                psi4_threads=eff_threads,
                n_workers=workers,
                dft_grid_preset=dft_grid_preset,
                psi4_memory=memory,
                enable_checkpoint=False,
                random_seed=seed,
                allow_method_fallback=False,
                output_dir=td2,
            )
            cfg_3t = CalculationConfig(
                smiles=mol_spec["smiles"],
                n_conformers=pcfg["n_conformers"],
                rmsd_threshold=0.20,
                post_dft_rmsd=0.15,
                force_field="mmff94",
                ff_energy_window=pcfg["ff_window_3tier"],
                use_xtb=True,
                xtb_method="gfn2",
                xtb_opt=True,
                xtb_energy_window=pcfg["xtb_window"],
                xtb_top_n=pcfg["xtb_top_n"],
                psi4_method=pcfg["method"],
                psi4_basis=pcfg["basis"],
                sp_only=pcfg["sp_only"],
                psi4_threads=eff_threads,
                n_workers=workers,
                dft_grid_preset=dft_grid_preset,
                psi4_memory=memory,
                enable_checkpoint=False,
                random_seed=seed,
                allow_method_fallback=False,
                output_dir=td3,
            )

            res_2t = run_pipeline(cfg_2t)
            res_3t = run_pipeline(cfg_3t)

        t2 = max(0.01, float(res_2t.elapsed_time))
        t3 = max(0.01, float(res_3t.elapsed_time))
        speedup = round(t2 / t3, 2)
        dft2 = int(res_2t.calculated_dft)
        dft3 = int(res_3t.calculated_dft)
        red_pct = round(100.0 * (dft2 - dft3) / max(1, dft2), 1)
        de_min = round((res_3t.min_energy_hartree - res_2t.min_energy_hartree) * HARTREE_TO_KCALMOL, 4)
        rmsd_min = _compute_min_rmsd(mol_spec["smiles"], res_2t.best_xyz_optimized or "", res_3t.best_xyz_optimized or "")
        recovered = bool(de_min <= 0.10)

        d_dip = None
        if res_2t.ensemble_dipole_debye is not None and res_3t.ensemble_dipole_debye is not None:
            d_dip = round(float(res_3t.ensemble_dipole_debye - res_2t.ensemble_dipole_debye), 3)
        d_sconf = None
        if res_2t.conformational_entropy_cal_mol_k is not None and res_3t.conformational_entropy_cal_mol_k is not None:
            d_sconf = round(float(res_3t.conformational_entropy_cal_mol_k - res_2t.conformational_entropy_cal_mol_k), 3)

        rec = {
            "id": mol_id,
            "name": mol_spec["name"],
            "smiles": mol_spec["smiles"],
            "n_rotors": mol_spec["n_rotors"],
            "n_generated": int(res_2t.total_generated),
            "time_2tier_s": round(t2, 2),
            "time_3tier_s": round(t3, 2),
            "speedup": speedup,
            "dft_calcs_2tier": dft2,
            "dft_calcs_3tier": dft3,
            "dft_reduction_pct": red_pct,
            "min_e_2tier_hartree": float(res_2t.min_energy_hartree),
            "min_e_3tier_hartree": float(res_3t.min_energy_hartree),
            "delta_e_min_kcalmol": de_min,
            "rmsd_min_angstrom": rmsd_min,
            "global_min_recovered": recovered,
            "delta_dipole_debye": d_dip,
            "delta_s_conf_cal_mol_k": d_sconf,
        }
        with open(ckpt_file, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2)

        print(
            f"[RUN]   {mol_spec['name']:<14} | 2T={t2:6.1f}s ({dft2} DFT) | 3T={t3:6.1f}s ({dft3} DFT) | "
            f"speedup={speedup:.2f}x | dE_min={de_min:+.3f} | RMSD={_fmt(rmsd_min, 3)}"
        )
        records.append(rec)

    df = pd.DataFrame(records)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "speedup_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "preset": preset,
                "timestamp": timestamp,
                "cpu_topology": topo,
                "threads": eff_threads,
                "workers": workers,
                "grid_preset": dft_grid_preset,
                "config": pcfg,
                "results": records,
            },
            f,
            indent=2,
        )
    df.to_csv(out_path / "speedup_results.csv", index=False)
    with open(out_path / "speedup_report.md", "w", encoding="utf-8") as f:
        f.write(generate_speedup_markdown(df, preset, timestamp))
    with open(out_path / "speedup_table.tex", "w", encoding="utf-8") as f:
        f.write(generate_speedup_latex(df, preset))

    print("-" * 72)
    print(f"Saved speedup reports to: {out_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Energyinator 2-Tier vs 3-Tier Speedup Ablation Benchmark")
    parser.add_argument("--preset", choices=["quick", "standard", "full"], default="quick")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--threads", type=int, default=default_physical_cores())
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--grid-preset", choices=["fast", "balanced", "tight"], default="balanced")
    parser.add_argument("--memory", type=str, default="4 GB")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--molecules", type=str, default=None, help="Comma-separated subset of molecule IDs.")
    args = parser.parse_args()

    subset = [m.strip() for m in args.molecules.split(",") if m.strip()] if args.molecules else None
    run_speedup_benchmark(
        preset=args.preset,
        output_dir=args.output_dir,
        threads=args.threads,
        memory=args.memory,
        workers=args.workers,
        dft_grid_preset=args.grid_preset,
        seed=args.seed,
        force=args.force,
        subset=subset,
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
