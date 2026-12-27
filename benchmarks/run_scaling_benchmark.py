"""Resumable CPU & Multi-Worker Parallel Scaling Benchmark.

Compares four execution strategies on the exact same molecule(s) and random seed:
  1. seq_logical_tight:        1 worker x logical_threads (HT) x tight grid (legacy v1.1)
  2. seq_physical_balanced:    1 worker x physical_cores x balanced grid
  3. par_multiworker_balanced: Auto multi-conformer workers x physical_cores x balanced grid
  4. par_3tier_opt_sp:         Parallel 3-tier (MMFF94 -> parallel GFN2-xTB -> parallel DFT [+ Opt//SP])

Usage:
    python -m benchmarks.run_scaling_benchmark --preset quick
    python -m benchmarks.run_scaling_benchmark --preset standard --memory "8 GB"
    python -m benchmarks.run_scaling_benchmark --preset full --memory "8 GB"
"""

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from energyinator.config import CalculationConfig
from energyinator.constants import HARTREE_TO_KCALMOL
from energyinator.pipeline import run_pipeline
from energyinator.resources import detect_cpu_topology
from energyinator.xtb import is_xtb_available


SCALING_PRESETS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "molecules": [
            {"id": "n_hexane", "name": "n-Hexane", "smiles": "CCCCCC", "n_rotors": 3},
        ],
        "n_conformers": 15,
        "method": "b3lyp",
        "basis": "3-21G",
        "sp_only": True,
        "sp_refinement_method": None,
        "sp_refinement_basis": None,
        "xtb_top_n": 4,
    },
    "standard": {
        "molecules": [
            {"id": "n_hexane", "name": "n-Hexane", "smiles": "CCCCCC", "n_rotors": 3},
            {"id": "ibuprofen", "name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "n_rotors": 4},
        ],
        "n_conformers": 30,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "sp_only": False,
        "sp_refinement_method": "wb97x-d",
        "sp_refinement_basis": "def2-SVP",
        "xtb_top_n": 5,
    },
    "full": {
        "molecules": [
            {"id": "ibuprofen", "name": "Ibuprofen", "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "n_rotors": 4},
            {"id": "dopamine", "name": "Dopamine", "smiles": "NCCc1ccc(O)c(O)c1", "n_rotors": 4},
        ],
        "n_conformers": 40,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "sp_only": False,
        "sp_refinement_method": "wb97x-d",
        "sp_refinement_basis": "def2-SVP",
        "xtb_top_n": 6,
    },
}


def _build_strategies(
    topo: Dict[str, Any],
    pcfg: Dict[str, Any],
    workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    phys = topo["physical_cores"]
    logical = topo["logical_threads"]
    has_ht = logical > phys
    tight_lbl = f"Seq 1w×{logical}t (HT, tight)" if has_ht else f"Seq 1w×{phys}t (tight)"
    bal_lbl = f"Seq 1w×{phys}t (phys, balanced)" if has_ht else f"Seq 1w×{phys}t (balanced)"
    par_label = f"Par w={workers}" if workers is not None else "Par auto"
    strategies = [
        {
            "id": "seq_logical_tight",
            "label": tight_lbl,
            "n_workers": 1,
            "threads": logical,
            "grid_preset": "tight",
            "use_xtb": False,
            "use_sp_refine": False,
        },
        {
            "id": "seq_physical_balanced",
            "label": bal_lbl,
            "n_workers": 1,
            "threads": phys,
            "grid_preset": "balanced",
            "use_xtb": False,
            "use_sp_refine": False,
        },
        {
            "id": "par_multiworker_balanced",
            "label": f"{par_label} ({phys}t, balanced)",
            "n_workers": workers,
            "threads": phys,
            "grid_preset": "balanced",
            "use_xtb": False,
            "use_sp_refine": False,
        },
    ]
    if is_xtb_available():
        sp_tag = " + SP" if (pcfg.get("sp_refinement_method") and not pcfg.get("sp_only")) else ""
        strategies.append({
            "id": "par_3tier_opt_sp",
            "label": f"Par 3-Tier xTB+DFT{sp_tag}",
            "n_workers": workers,
            "threads": phys,
            "grid_preset": "balanced",
            "use_xtb": True,
            "use_sp_refine": bool(pcfg.get("sp_refinement_method") and not pcfg.get("sp_only")),
        })
    return strategies


def _fmt(val: Optional[float], decimals: int = 3) -> str:
    if val is None or pd.isna(val):
        return "-"
    return f"{float(val):.{decimals}f}"


def generate_scaling_markdown(df: pd.DataFrame, preset: str, timestamp: str, topo: Dict[str, Any]) -> str:
    """Generates a publication-ready Markdown report for the parallel scaling benchmark."""
    pcfg = SCALING_PRESETS[preset]
    mode_txt = "SP" if pcfg["sp_only"] else "Opt"
    lines = [
        f"# Parallel & Algorithmic Scaling Benchmark ({preset.upper()} preset)",
        f"**Date:** {timestamp} &bull; **CPU:** {topo['physical_cores']} physical cores / {topo['logical_threads']} logical threads "
        f"&bull; **Level:** `{pcfg['method'].upper()}/{pcfg['basis']}` ({mode_txt}, `n_conf={pcfg['n_conformers']}`)  ",
        "",
        "| Molecule | Strategy | Workers Used | Time (s) | Speedup vs Legacy | DFT Calls | ΔE Min (kcal/mol) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| **{r['molecule_name']}** | {r['strategy_label']} | {r['workers_used']} | "
            f"{r['elapsed_s']:.2f} | **{r['speedup_vs_legacy']:.2f}×** | {r['dft_calcs']} | "
            f"{_fmt(r['delta_e_min_kcalmol'], 4)} |"
        )
    return "\n".join(lines) + "\n"


def generate_scaling_latex(df: pd.DataFrame, preset: str) -> str:
    """Generates a clean booktabs LaTeX table for the parallel scaling study."""
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{CPU multi-worker and algorithmic scaling benchmark ({preset} preset) relative to legacy sequential Hyper-Threading execution.}}",
        "\\label{tab:parallel_scaling}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Molecule & Strategy & Workers & Time (s) & Speedup & $\\Delta E_{\\min}$ (kcal/mol) \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        mol_tex = str(r["molecule_name"]).replace("_", "\\_")
        strat_tex = str(r["strategy_label"]).replace("_", "\\_").replace("×", "$\\times$")
        lines.append(
            f"{mol_tex} & {strat_tex} & {r['workers_used']} & {r['elapsed_s']:.1f} & "
            f"{r['speedup_vs_legacy']:.2f}$\\times$ & {_fmt(r['delta_e_min_kcalmol'], 4)} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines) + "\n"


def run_scaling_benchmark(
    preset: str = "quick",
    output_dir: Optional[str] = None,
    memory: str = "8 GB",
    workers: Optional[int] = None,
    seed: int = 42,
    force: bool = False,
    subset: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Executes the resumable CPU/parallel scaling benchmark."""
    topo = detect_cpu_topology()
    pcfg = SCALING_PRESETS[preset]
    strategies = _build_strategies(topo, pcfg, workers=workers)

    molecules = pcfg["molecules"]
    if subset:
        wanted = {s.strip() for s in subset}
        molecules = [m for m in molecules if m["id"] in wanted]

    out_path = Path(output_dir or f"benchmarks/results/{preset}")
    ckpt_dir = out_path / "checkpoints" / "scaling"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(
        f" ENERGYINATOR SCALING BENCHMARK | preset={preset} | "
        f"{topo['physical_cores']}C/{topo['logical_threads']}T | {len(molecules)} mol x {len(strategies)} strategies"
    )
    print("=" * 72)

    records: List[Dict[str, Any]] = []

    for mol_spec in molecules:
        mol_id = mol_spec["id"]
        baseline_time: Optional[float] = None
        baseline_e_min: Optional[float] = None

        for strat in strategies:
            strat_id = strat["id"]
            ckpt_file = ckpt_dir / f"{mol_id}__{strat_id}.json"

            if ckpt_file.exists() and not force:
                with open(ckpt_file, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                tag = "[CACHE]"
            else:
                with tempfile.TemporaryDirectory(prefix=f"scale_{mol_id}_{strat_id}_") as td:
                    sp_m = pcfg["sp_refinement_method"] if strat["use_sp_refine"] else None
                    sp_b = pcfg["sp_refinement_basis"] if strat["use_sp_refine"] else None
                    cfg = CalculationConfig(
                        smiles=mol_spec["smiles"],
                        n_conformers=pcfg["n_conformers"],
                        rmsd_threshold=0.20,
                        post_dft_rmsd=0.15,
                        force_field="mmff94",
                        ff_energy_window=15.0 if strat["use_xtb"] else 10.0,
                        use_xtb=strat["use_xtb"],
                        xtb_method="gfn2",
                        xtb_opt=True,
                        xtb_energy_window=6.0,
                        xtb_top_n=pcfg["xtb_top_n"],
                        psi4_method=pcfg["method"],
                        psi4_basis=pcfg["basis"],
                        sp_only=pcfg["sp_only"],
                        psi4_threads=strat["threads"],
                        n_workers=strat["n_workers"],
                        dft_grid_preset=strat["grid_preset"],
                        psi4_memory=memory,
                        sp_refinement_method=sp_m,
                        sp_refinement_basis=sp_b,
                        enable_checkpoint=False,
                        random_seed=seed,
                        allow_method_fallback=False,
                        output_dir=td,
                    )
                    res = run_pipeline(cfg)

                rec = {
                    "molecule_id": mol_id,
                    "molecule_name": mol_spec["name"],
                    "smiles": mol_spec["smiles"],
                    "n_rotors": mol_spec["n_rotors"],
                    "strategy_id": strat_id,
                    "strategy_label": strat["label"],
                    "workers_used": int(getattr(res, "n_workers_used", 1)),
                    "threads_budget": int(strat["threads"]),
                    "grid_preset": strat["grid_preset"],
                    "use_xtb": bool(strat["use_xtb"]),
                    "use_sp_refine": bool(strat["use_sp_refine"]),
                    "dft_calcs": int(res.calculated_dft),
                    "elapsed_s": round(max(0.01, float(res.elapsed_time)), 2),
                    "min_energy_hartree": float(res.min_energy_hartree),
                    "method_final": res.method,
                    "basis_final": res.basis,
                }
                with open(ckpt_file, "w", encoding="utf-8") as f:
                    json.dump(rec, f, indent=2)
                tag = "[RUN]  "

            if baseline_time is None:
                baseline_time = rec["elapsed_s"]
                baseline_e_min = rec["min_energy_hartree"]

            rec["speedup_vs_legacy"] = round(baseline_time / max(0.01, rec["elapsed_s"]), 2)
            # Only compare Delta E directly when the final electronic level matches the baseline
            same_level = not rec["use_sp_refine"]
            if same_level and baseline_e_min is not None:
                rec["delta_e_min_kcalmol"] = round(
                    (rec["min_energy_hartree"] - baseline_e_min) * HARTREE_TO_KCALMOL, 4
                )
            else:
                rec["delta_e_min_kcalmol"] = None

            print(
                f"{tag} {mol_spec['name']:<10} | {strat_id:<25} | w={rec['workers_used']} | "
                f"{rec['elapsed_s']:6.2f}s | {rec['speedup_vs_legacy']:.2f}x | DFT={rec['dft_calcs']}"
            )
            records.append(rec)

    df = pd.DataFrame(records)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out_path.mkdir(parents=True, exist_ok=True)

    with open(out_path / "scaling_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "preset": preset,
                "timestamp": timestamp,
                "cpu_topology": topo,
                "memory": memory,
                "workers": workers,
                "results": records,
            },
            f,
            indent=2,
        )
    df.to_csv(out_path / "scaling_results.csv", index=False)
    with open(out_path / "scaling_report.md", "w", encoding="utf-8") as f:
        f.write(generate_scaling_markdown(df, preset, timestamp, topo))
    with open(out_path / "scaling_table.tex", "w", encoding="utf-8") as f:
        f.write(generate_scaling_latex(df, preset))

    print("-" * 72)
    print(f"Saved scaling reports to: {out_path}")
    return df


def main():
    parser = argparse.ArgumentParser(description="Energyinator CPU & Parallel Scaling Benchmark")
    parser.add_argument("--preset", choices=["quick", "standard", "full"], default="quick")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--memory", type=str, default="8 GB")
    parser.add_argument("--workers", type=int, default=None, help="Cap parallel workers for multi-worker strategies.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--molecules", type=str, default=None)
    args = parser.parse_args()

    subset = [m.strip() for m in args.molecules.split(",") if m.strip()] if args.molecules else None
    run_scaling_benchmark(
        preset=args.preset,
        output_dir=args.output_dir,
        memory=args.memory,
        workers=args.workers,
        seed=args.seed,
        force=args.force,
        subset=subset,
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
