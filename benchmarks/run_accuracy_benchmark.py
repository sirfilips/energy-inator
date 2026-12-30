"""Resumable accuracy benchmark runner comparing MMFF94, GFN2-xTB, and Psi4 DFT vs CCSD(T)/CBS.

Usage:
    python -m benchmarks.run_accuracy_benchmark --preset quick
    python -m benchmarks.run_accuracy_benchmark --preset standard --threads 4 --memory "4 GB"
    python -m benchmarks.run_accuracy_benchmark --preset full --threads 8 --memory "8 GB"
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from benchmarks.datasets import (
    get_accuracy_systems,
    prepare_conformer_pair,
    verify_conformer_geometry,
)
from energyinator.quantum import close_psi4
from energyinator.resources import (
    default_physical_cores,
    detect_cpu_topology,
    plan_parallel_execution,
)
from energyinator.worker import run_psi4_batch
from energyinator.xtb import is_xtb_available, run_xtb_calculation


PRESET_METHODS: Dict[str, List[Dict[str, Any]]] = {
    "quick": [
        {"id": "MMFF94", "engine": "mmff94", "opt": True},
        {"id": "GFN2-xTB", "engine": "xtb", "xtb_method": "gfn2", "opt": True},
        {"id": "B3LYP/3-21G//xTB", "engine": "psi4", "method": "b3lyp", "basis": "3-21G", "sp_only": True, "geom_from": "GFN2-xTB"},
    ],
    "standard": [
        {"id": "MMFF94", "engine": "mmff94", "opt": True},
        {"id": "GFN2-xTB", "engine": "xtb", "xtb_method": "gfn2", "opt": True},
        {"id": "B3LYP/6-31G(d)", "engine": "psi4", "method": "b3lyp", "basis": "6-31G(d)", "sp_only": False},
        {"id": "wB97X-D/def2-SVP//B3LYP", "engine": "psi4", "method": "wb97x-d", "basis": "def2-SVP", "sp_only": True, "geom_from": "B3LYP/6-31G(d)"},
    ],
    "full": [
        {"id": "MMFF94", "engine": "mmff94", "opt": True},
        {"id": "GFN2-xTB", "engine": "xtb", "xtb_method": "gfn2", "opt": True},
        {"id": "B3LYP/6-31G(d)", "engine": "psi4", "method": "b3lyp", "basis": "6-31G(d)", "sp_only": False},
        {"id": "wB97X-D/def2-SVP", "engine": "psi4", "method": "wb97x-d", "basis": "def2-SVP", "sp_only": False},
    ],
}


def _safe_slug(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in name).strip("_")


def _rankdata(arr: np.ndarray) -> np.ndarray:
    """Computes average ranks (1-based) without SciPy."""
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _pearson_r2(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    return round(r * r, 4)


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    rx = _rankdata(x)
    ry = _rankdata(y)
    return round(float(np.corrcoef(rx, ry)[0, 1]), 4)


def compute_accuracy_metrics(df_results: pd.DataFrame) -> pd.DataFrame:
    """Computes per-method statistical error metrics (MAE, RMSE, MaxErr, MSE, R2, Spearman rho)."""
    rows = []
    if df_results.empty:
        return pd.DataFrame(rows)

    for method_id, group in df_results.groupby("method_id", sort=False):
        valid = group[group["status"] == "OK"].copy()
        n_total = len(group)
        n_valid = len(valid)
        n_collapsed = int((group["status"] == "COLLAPSED").sum())
        n_failed = int((group["status"] == "ERROR").sum())

        if n_valid == 0:
            rows.append({
                "method_id": method_id,
                "n_total": n_total,
                "n_valid": 0,
                "n_collapsed": n_collapsed,
                "n_failed": n_failed,
                "mae_kcalmol": None,
                "rmse_kcalmol": None,
                "max_abs_error_kcalmol": None,
                "mse_kcalmol": None,
                "r2": None,
                "spearman_rho": None,
                "mean_elapsed_s": None,
                "total_elapsed_s": round(float(group["elapsed_s"].sum()), 2),
            })
            continue

        calc = valid["delta_e_calc_kcalmol"].to_numpy(dtype=np.float64)
        ref = valid["delta_e_ref_kcalmol"].to_numpy(dtype=np.float64)
        signed = calc - ref
        abs_err = np.abs(signed)

        rows.append({
            "method_id": method_id,
            "n_total": n_total,
            "n_valid": n_valid,
            "n_collapsed": n_collapsed,
            "n_failed": n_failed,
            "mae_kcalmol": round(float(np.mean(abs_err)), 3),
            "rmse_kcalmol": round(float(np.sqrt(np.mean(signed ** 2))), 3),
            "max_abs_error_kcalmol": round(float(np.max(abs_err)), 3),
            "mse_kcalmol": round(float(np.mean(signed)), 3),
            "r2": _pearson_r2(ref, calc),
            "spearman_rho": _spearman_rho(ref, calc),
            "mean_elapsed_s": round(float(group["elapsed_s"].mean()), 2),
            "total_elapsed_s": round(float(group["elapsed_s"].sum()), 2),
        })

    return pd.DataFrame(rows)


def _evaluate_method(
    sys_spec: Dict[str, Any],
    method_spec: Dict[str, Any],
    xyz_a_in: str,
    xyz_b_in: str,
    mmff_e_a: float,
    mmff_e_b: float,
    threads: int,
    memory: str,
    workers: Optional[int] = None,
    dft_grid_preset: str = "balanced",
) -> Dict[str, Any]:
    """Runs a single (system, method) evaluation and verifies post-opt geometries."""
    t0 = time.time()
    engine = method_spec["engine"]
    method_id = method_spec["id"]

    try:
        if engine == "mmff94":
            e_a, e_b = mmff_e_a, mmff_e_b
            xyz_a, xyz_b = xyz_a_in, xyz_b_in

        elif engine == "xtb":
            if not is_xtb_available():
                raise FileNotFoundError("xTB executable not found on system.")
            xtb_method = method_spec.get("xtb_method", "gfn2")
            xtb_opt = method_spec.get("opt", True)
            n_w, t_pw, _ = plan_parallel_execution(
                n_tasks=2,
                total_threads=threads,
                total_memory="2 GB",
                max_workers=workers,
                min_mem_per_worker_mb=256,
                prefer_threads_per_worker=1,
            )
            if n_w > 1:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fa = pool.submit(run_xtb_calculation, xyz_a_in, method=xtb_method, opt=xtb_opt, threads=t_pw)
                    fb = pool.submit(run_xtb_calculation, xyz_b_in, method=xtb_method, opt=xtb_opt, threads=t_pw)
                    res_a, res_b = fa.result(), fb.result()
            else:
                res_a = run_xtb_calculation(xyz_a_in, method=xtb_method, opt=xtb_opt, threads=t_pw)
                res_b = run_xtb_calculation(xyz_b_in, method=xtb_method, opt=xtb_opt, threads=t_pw)
            e_a = float(res_a["energy_kcalmol"])
            e_b = float(res_b["energy_kcalmol"])
            xyz_a = res_a["xyz_optimized"]
            xyz_b = res_b["xyz_optimized"]

        elif engine == "psi4":
            n_w, t_pw, mem_pw = plan_parallel_execution(
                n_tasks=2,
                total_threads=threads,
                total_memory=memory,
                max_workers=workers,
                min_mem_per_worker_mb=1024,
                prefer_threads_per_worker=1,
            )
            tasks = [
                {
                    "index": 0,
                    "kwargs": {
                        "xyz_block": xyz_a_in,
                        "conf_id": 0,
                        "charge": 0,
                        "multiplicity": 1,
                        "method": method_spec["method"],
                        "basis": method_spec["basis"],
                        "sp_only": method_spec.get("sp_only", False),
                        "allow_method_fallback": False,
                        "dft_grid_preset": dft_grid_preset,
                    },
                },
                {
                    "index": 1,
                    "kwargs": {
                        "xyz_block": xyz_b_in,
                        "conf_id": 1,
                        "charge": 0,
                        "multiplicity": 1,
                        "method": method_spec["method"],
                        "basis": method_spec["basis"],
                        "sp_only": method_spec.get("sp_only", False),
                        "allow_method_fallback": False,
                        "dft_grid_preset": dft_grid_preset,
                    },
                },
            ]
            with tempfile.TemporaryDirectory(prefix=f"acc_psi4_{sys_spec['id']}_") as td_scratch:
                try:
                    out_a, out_b = run_psi4_batch(
                        tasks=tasks,
                        n_workers=n_w,
                        threads_per_worker=t_pw,
                        memory_per_worker=mem_pw,
                        basis=method_spec["basis"],
                        base_scratch_dir=td_scratch,
                        log_dir=None,
                        setup_in_process=(n_w <= 1),
                    )
                finally:
                    if n_w <= 1:
                        close_psi4()
            if out_a is None or out_b is None:
                raise RuntimeError(f"Psi4 failed for {sys_spec['id']} with {method_id}.")
            e_a = float(out_a["energy_kcalmol"])
            e_b = float(out_b["energy_kcalmol"])
            xyz_a = out_a["xyz_optimized"]
            xyz_b = out_b["xyz_optimized"]
        else:
            raise ValueError(f"Unsupported engine: {engine}")

        elapsed = round(time.time() - t0, 2)
        delta_e = round(e_b - e_a, 4)
        ref = float(sys_spec["reference_delta_e_kcalmol"])
        is_valid, geo_note = verify_conformer_geometry(sys_spec, xyz_a, xyz_b)
        status = "OK" if is_valid else "COLLAPSED"

        return {
            "system_id": sys_spec["id"],
            "system_name": sys_spec["name"],
            "smiles": sys_spec["smiles"],
            "category": sys_spec["category"],
            "method_id": method_id,
            "delta_e_calc_kcalmol": delta_e,
            "delta_e_ref_kcalmol": ref,
            "signed_error_kcalmol": round(delta_e - ref, 4),
            "abs_error_kcalmol": round(abs(delta_e - ref), 4),
            "reference_level": sys_spec["reference_level"],
            "citation": sys_spec["citation"],
            "status": status,
            "geometry_note": geo_note,
            "elapsed_s": elapsed,
            "xyz_a": xyz_a,
            "xyz_b": xyz_b,
        }

    except Exception as exc:
        elapsed = round(time.time() - t0, 2)
        return {
            "system_id": sys_spec["id"],
            "system_name": sys_spec["name"],
            "smiles": sys_spec["smiles"],
            "category": sys_spec["category"],
            "method_id": method_id,
            "delta_e_calc_kcalmol": None,
            "delta_e_ref_kcalmol": float(sys_spec["reference_delta_e_kcalmol"]),
            "signed_error_kcalmol": None,
            "abs_error_kcalmol": None,
            "reference_level": sys_spec["reference_level"],
            "citation": sys_spec["citation"],
            "status": "ERROR",
            "geometry_note": f"Error: {exc}",
            "elapsed_s": elapsed,
            "xyz_a": None,
            "xyz_b": None,
        }


def _fmt_num(val: Optional[float], decimals: int = 3) -> str:
    return "-" if val is None else f"{val:.{decimals}f}"


def generate_accuracy_markdown(df_results: pd.DataFrame, df_summary: pd.DataFrame, preset: str, timestamp: str) -> str:
    """Generates a publication-ready Markdown report for the accuracy benchmark."""
    lines = [
        f"# Extended Conformational Accuracy Benchmark ({preset.upper()} preset)",
        f"**Date:** {timestamp} &bull; **Reference Standard:** Curated High-Level Literature References  ",
        "",
        "## 1. Summary Metrics by Method",
        "",
        "| Method | Valid / Total | MAE (kcal/mol) | RMSE (kcal/mol) | Max Error | MSE (Signed) | $R^2$ | Spearman $\\rho$ | Total Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df_summary.iterrows():
        lines.append(
            f"| **{r['method_id']}** | {r['n_valid']} / {r['n_total']} | "
            f"{_fmt_num(r['mae_kcalmol'])} | {_fmt_num(r['rmse_kcalmol'])} | "
            f"{_fmt_num(r['max_abs_error_kcalmol'])} | {_fmt_num(r['mse_kcalmol'])} | "
            f"{_fmt_num(r['r2'], 3)} | {_fmt_num(r['spearman_rho'], 3)} | {r['total_elapsed_s']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Per-System Results",
        "",
        "| System | Category | Method | ΔE Calc | ΔE Ref | Error | Status | Geometry |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ])
    for _, r in df_results.iterrows():
        lines.append(
            f"| {r['system_name']} | {r['category']} | {r['method_id']} | "
            f"{_fmt_num(r['delta_e_calc_kcalmol'])} | {r['delta_e_ref_kcalmol']:.3f} | "
            f"{_fmt_num(r['signed_error_kcalmol'])} | {r['status']} | {r['geometry_note']} |"
        )
    return "\n".join(lines) + "\n"


def generate_accuracy_latex(df_summary: pd.DataFrame, preset: str) -> str:
    """Generates a clean booktabs LaTeX table for manuscript inclusion."""
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Conformational accuracy benchmark ({preset} preset) against curated high-level literature references (energies in kcal/mol).}}",
        "\\label{tab:accuracy_benchmark}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Method & $N$ & MAE & RMSE & Max Err & MSE & $R^2$ & $\\rho$ \\\\",
        "\\midrule",
    ]
    for _, r in df_summary.iterrows():
        method_tex = str(r["method_id"]).replace("_", "\\_")
        lines.append(
            f"{method_tex} & {r['n_valid']}/{r['n_total']} & "
            f"{_fmt_num(r['mae_kcalmol'])} & {_fmt_num(r['rmse_kcalmol'])} & "
            f"{_fmt_num(r['max_abs_error_kcalmol'])} & {_fmt_num(r['mse_kcalmol'])} & "
            f"{_fmt_num(r['r2'], 3)} & {_fmt_num(r['spearman_rho'], 3)} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines) + "\n"


def run_accuracy_benchmark(
    preset: str = "quick",
    output_dir: Optional[str] = None,
    threads: Optional[int] = None,
    memory: str = "4 GB",
    workers: Optional[int] = None,
    dft_grid_preset: str = "balanced",
    force: bool = False,
    subset: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Executes the resumable accuracy benchmark and writes CSV/JSON/MD/LaTeX outputs."""
    topo = detect_cpu_topology()
    eff_threads = int(threads) if threads is not None else topo["recommended_threads"]
    out_path = Path(output_dir or f"benchmarks/results/{preset}")
    ckpt_dir = out_path / "checkpoints" / "accuracy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    systems = get_accuracy_systems(preset=preset, subset=subset)
    methods = PRESET_METHODS[preset]
    all_records: List[Dict[str, Any]] = []

    print("=" * 72)
    print(
        f" ENERGYINATOR ACCURACY BENCHMARK | preset={preset} | {len(systems)} systems x {len(methods)} methods "
        f"| threads={eff_threads} | grid={dft_grid_preset}"
    )
    print("=" * 72)

    for sys_spec in systems:
        pair = prepare_conformer_pair(sys_spec, random_seed=42)
        if not pair["is_valid"]:
            print(f"[WARN] Initial MMFF94 pair for {sys_spec['id']} failed check: {pair['geometry_note']}")

        xyz_cache: Dict[str, Tuple[str, str]] = {
            "__init__": (pair["xyz_a"], pair["xyz_b"])
        }

        for m_spec in methods:
            m_id = m_spec["id"]
            ckpt_file = ckpt_dir / f"{sys_spec['id']}__{_safe_slug(m_id)}.json"

            if ckpt_file.exists() and not force:
                with open(ckpt_file, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                print(f"[CACHE] {sys_spec['id']:<22} | {m_id:<24} | dE={_fmt_num(rec['delta_e_calc_kcalmol'])} | {rec['status']}")
            else:
                geom_key = m_spec.get("geom_from")
                xyz_a_in, xyz_b_in = xyz_cache.get(geom_key, xyz_cache["__init__"])
                rec = _evaluate_method(
                    sys_spec=sys_spec,
                    method_spec=m_spec,
                    xyz_a_in=xyz_a_in,
                    xyz_b_in=xyz_b_in,
                    mmff_e_a=pair["mmff_energy_a_kcalmol"],
                    mmff_e_b=pair["mmff_energy_b_kcalmol"],
                    threads=eff_threads,
                    memory=memory,
                    workers=workers,
                    dft_grid_preset=dft_grid_preset,
                )
                with open(ckpt_file, "w", encoding="utf-8") as f:
                    json.dump(rec, f, indent=2)
                print(
                    f"[RUN]   {sys_spec['id']:<22} | {m_id:<24} | "
                    f"dE={_fmt_num(rec['delta_e_calc_kcalmol'])} (ref {rec['delta_e_ref_kcalmol']:.3f}) | "
                    f"{rec['status']} | {rec['elapsed_s']:.1f}s"
                )

            if rec.get("xyz_a") and rec.get("xyz_b"):
                xyz_cache[m_id] = (rec["xyz_a"], rec["xyz_b"])

            slim_rec = {k: v for k, v in rec.items() if k not in ("xyz_a", "xyz_b")}
            all_records.append(slim_rec)

    df_results = pd.DataFrame(all_records)
    df_summary = compute_accuracy_metrics(df_results)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "accuracy_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "preset": preset,
                "timestamp": timestamp,
                "cpu_topology": topo,
                "threads": eff_threads,
                "workers": workers,
                "grid_preset": dft_grid_preset,
                "summary": df_summary.to_dict(orient="records"),
                "results": all_records,
            },
            f,
            indent=2,
        )
    df_results.to_csv(out_path / "accuracy_results.csv", index=False)
    df_summary.to_csv(out_path / "accuracy_summary.csv", index=False)
    with open(out_path / "accuracy_report.md", "w", encoding="utf-8") as f:
        f.write(generate_accuracy_markdown(df_results, df_summary, preset, timestamp))
    with open(out_path / "accuracy_table.tex", "w", encoding="utf-8") as f:
        f.write(generate_accuracy_latex(df_summary, preset))

    print("-" * 72)
    print("SUMMARY:")
    print(df_summary[["method_id", "n_valid", "n_total", "mae_kcalmol", "rmse_kcalmol", "r2", "spearman_rho"]].to_string(index=False))
    print(f"Saved reports to: {out_path}")
    return df_results, df_summary


def main():
    parser = argparse.ArgumentParser(description="Energyinator Extended Conformational Accuracy Benchmark")
    parser.add_argument("--preset", choices=["quick", "standard", "full"], default="quick")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--threads", type=int, default=default_physical_cores())
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--grid-preset", choices=["fast", "balanced", "tight"], default="balanced")
    parser.add_argument("--memory", type=str, default="4 GB")
    parser.add_argument("--force", action="store_true", help="Re-run even if checkpoint JSON exists.")
    parser.add_argument("--systems", type=str, default=None, help="Comma-separated subset of system IDs.")
    args = parser.parse_args()

    subset = [s.strip() for s in args.systems.split(",") if s.strip()] if args.systems else None
    run_accuracy_benchmark(
        preset=args.preset,
        output_dir=args.output_dir,
        threads=args.threads,
        memory=args.memory,
        workers=args.workers,
        dft_grid_preset=args.grid_preset,
        force=args.force,
        subset=subset,
    )


if __name__ == "__main__":
    sys.exit(main() or 0)
