"""Resumable Phase B orchestrator for JCIM revision calculations.

Steps (selectable via --steps):
  1. crest_rmsd     : Symmetry-aware RMSD of Energyinator ibuprofen min vs all 12 CREST conformers (<5 s)
  2. tzvp_11        : wB97X-D/def2-TZVP SP on saved B3LYP/6-31G(d) geometries of all 11 benchmark systems
  3. case_studies   : Expanded 6-class case studies (DCE native Opt(gas)//SP(IEFPCM), [NH3+]CCO freq=all,
                      L-lactate anion gas/water, OC[CH2] UKS <S^2>+freq, dopamine n=100, melatonin n=100)
  4. crest_clean    : Clean, non-salvaged CREST 3.0.2 ibuprofen run with disk-backed TMPDIR=/var/tmp
  5. crest_top5_dft : B3LYP/6-31G(d) Opt + wB97X-D/def2-SVP SP on CREST's top-5 ibuprofen conformers

Usage:
    python -m benchmarks.run_phase_b_jcim --steps crest_rmsd
    python -m benchmarks.run_phase_b_jcim --steps tzvp_11,case_studies,crest_clean,crest_top5_dft \\
        --threads 6 --workers 2 --memory "4 GB" --crest-bin /root/miniforge3/envs/crest/bin/crest
"""

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.compare_tools import (
    _run_subprocess_monitored,
    build_initial_xyz,
    count_conformers_within_window,
    detect_crest_binary,
    get_crest_version,
    parse_multi_xyz_energies,
)
from benchmarks.run_case_studies import run_case_studies
from energyinator.constants import HARTREE_TO_KCALMOL
from energyinator.geometry import mol_from_smiles_and_xyz
from energyinator.resources import default_physical_cores, plan_parallel_execution
from energyinator.worker import run_psi4_batch

IBUPROFEN_SMILES = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
CC6_IDS = {"butane_ag", "pentane_tg", "pentane_gg", "pentane_gx", "butadiene_tg", "ethanediol_ga"}


def _symmetry_rmsd_pair(smiles: str, xyz_ref: str, xyz_probe: str) -> Tuple[float, float]:
    """Returns (all_atom_rmsd, heavy_atom_rmsd) using symmetry-aware GetBestRMS."""
    m_ref = mol_from_smiles_and_xyz(smiles, xyz_ref)
    m_prb = mol_from_smiles_and_xyz(smiles, xyz_probe)
    all_atom = float(AllChem.GetBestRMS(m_prb, m_ref))
    m_ref_h = Chem.RemoveHs(m_ref)
    m_prb_h = Chem.RemoveHs(m_prb)
    heavy = float(AllChem.GetBestRMS(m_prb_h, m_ref_h))
    return round(all_atom, 4), round(heavy, 4)


def step_crest_rmsd(out_dir: Path) -> Dict[str, Any]:
    """Checks whether Energyinator's ibuprofen global min is already among CREST's 12 conformers."""
    en_path = Path("benchmarks/results/compare_standard/checkpoints/comparison/ibuprofen__energyinator_3tier_sp.json")
    clean_crest_path = out_dir / "crest_ibuprofen_clean" / "crest_conformers.xyz"
    legacy_crest_path = Path("benchmarks/results/compare_standard/salvaged_crest_ibuprofen/crest_conformers.xyz")
    crest_path = clean_crest_path if clean_crest_path.exists() else legacy_crest_path
    if not en_path.exists() or not crest_path.exists():
        raise FileNotFoundError(f"Required saved files missing: {en_path} or {crest_path}")

    en_data = json.loads(en_path.read_text(encoding="utf-8"))
    en_xyz = en_data["best_xyz"]
    frames = parse_multi_xyz_energies(crest_path.read_text(encoding="utf-8"))
    e_min_crest = min(f["energy_hartree"] for f in frames if f["energy_hartree"] is not None)

    rows = []
    for rank, fr in enumerate(frames, 1):
        rmsd_all, rmsd_heavy = _symmetry_rmsd_pair(IBUPROFEN_SMILES, en_xyz, fr["xyz"])
        rel_kcal = (fr["energy_hartree"] - e_min_crest) * HARTREE_TO_KCALMOL if fr["energy_hartree"] is not None else None
        rows.append({
            "crest_rank": rank,
            "xtb_energy_hartree": fr["energy_hartree"],
            "xtb_rel_kcalmol": round(rel_kcal, 4) if rel_kcal is not None else None,
            "rmsd_all_atom_angstrom": rmsd_all,
            "rmsd_heavy_atom_angstrom": rmsd_heavy,
        })

    closest_all = min(rows, key=lambda r: r["rmsd_all_atom_angstrom"])
    closest_heavy = min(rows, key=lambda r: r["rmsd_heavy_atom_angstrom"])
    payload = {
        "timestamp": datetime.now().isoformat(),
        "molecule": "ibuprofen",
        "smiles": IBUPROFEN_SMILES,
        "n_crest_conformers": len(rows),
        "closest_all_atom": closest_all,
        "closest_heavy_atom": closest_heavy,
        "all_conformers": rows,
    }
    out_file = out_dir / "ibuprofen_crest_ensemble_rmsd.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[CREST RMSD] Checked {len(rows)} CREST conformers vs Energyinator ibuprofen global min.")
    print(f"  Closest (all-atom):   rank #{closest_all['crest_rank']} | dE_xTB={closest_all['xtb_rel_kcalmol']} kcal/mol | RMSD={closest_all['rmsd_all_atom_angstrom']} Å (heavy={closest_all['rmsd_heavy_atom_angstrom']} Å)")
    print(f"  Closest (heavy-atom): rank #{closest_heavy['crest_rank']} | dE_xTB={closest_heavy['xtb_rel_kcalmol']} kcal/mol | RMSD={closest_heavy['rmsd_heavy_atom_angstrom']} Å (all={closest_heavy['rmsd_all_atom_angstrom']} Å)")
    return payload


def step_tzvp_11(out_dir: Path, threads: int, workers: Optional[int], memory: str) -> Dict[str, Any]:
    """Evaluates wB97X-D/def2-TZVP SP on all 11 saved B3LYP/6-31G(d) conformer pairs."""
    acc_dir = Path("benchmarks/results/standard/checkpoints/accuracy")
    opt_files = sorted(acc_dir.glob("*__B3LYP_6-31G_d.json"))
    if len(opt_files) != 11:
        raise FileNotFoundError(f"Expected 11 B3LYP/6-31G(d) checkpoints in {acc_dir}, found {len(opt_files)}")

    ckpt_dir = out_dir / "checkpoints" / "tzvp_11"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = out_dir / "scratch_tzvp"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    nw, tpw, wmem = plan_parallel_execution(
        n_tasks=2,
        total_threads=threads,
        total_memory=memory,
        max_workers=workers,
        min_mem_per_worker_mb=1536,
        prefer_threads_per_worker=2 if threads >= 4 else 1,
        worker_overhead_mb=450,
    )

    records: List[Dict[str, Any]] = []
    for opt_file in opt_files:
        opt_data = json.loads(opt_file.read_text(encoding="utf-8"))
        sys_id = opt_data["system_id"]
        ckpt_path = ckpt_dir / f"{sys_id}.json"
        if ckpt_path.exists():
            rec = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if rec.get("status") == "OK":
                records.append(rec)
                print(f"[TZVP SKIP] {sys_id}: dE={rec['delta_e_tzvp_kcalmol']:.3f} kcal/mol (err={rec['signed_error_tzvp_kcalmol']:+.3f})")
                continue

        svp_path = acc_dir / f"{sys_id}__wB97X-D_def2-SVP__B3LYP.json"
        svp_data = json.loads(svp_path.read_text(encoding="utf-8")) if svp_path.exists() else {}

        t0 = time.perf_counter()
        tasks = [
            {
                "index": 0,
                "kwargs": {
                    "xyz_block": opt_data["xyz_a"],
                    "conf_id": 0,
                    "charge": 0,
                    "multiplicity": 1,
                    "method": "wb97x-d",
                    "basis": "def2-TZVP",
                    "sp_only": True,
                    "smiles_label": f"{sys_id}_A",
                    "dft_grid_preset": "balanced",
                    "allow_method_fallback": False,
                },
            },
            {
                "index": 1,
                "kwargs": {
                    "xyz_block": opt_data["xyz_b"],
                    "conf_id": 1,
                    "charge": 0,
                    "multiplicity": 1,
                    "method": "wb97x-d",
                    "basis": "def2-TZVP",
                    "sp_only": True,
                    "smiles_label": f"{sys_id}_B",
                    "dft_grid_preset": "balanced",
                    "allow_method_fallback": False,
                },
            },
        ]
        outs = run_psi4_batch(
            tasks=tasks,
            n_workers=nw,
            threads_per_worker=tpw,
            memory_per_worker=wmem,
            basis="def2-TZVP",
            base_scratch_dir=str(scratch_dir),
            log_dir=str(ckpt_dir),
            setup_in_process=(nw <= 1),
        )
        elapsed_s = round(time.perf_counter() - t0, 2)
        if outs[0] is None or outs[1] is None:
            raise RuntimeError(f"def2-TZVP SP failed on {sys_id}: outs={[bool(o) for o in outs]}")

        e_a = float(outs[0]["energy_hartree"])
        e_b = float(outs[1]["energy_hartree"])
        de_tz = (e_b - e_a) * HARTREE_TO_KCALMOL
        de_ref = float(opt_data["delta_e_ref_kcalmol"])
        err_tz = de_tz - de_ref
        rec = {
            "system_id": sys_id,
            "system_name": opt_data["system_name"],
            "category": opt_data["category"],
            "is_cc6": sys_id in CC6_IDS,
            "status": "OK",
            "energy_a_hartree": e_a,
            "energy_b_hartree": e_b,
            "delta_e_tzvp_kcalmol": round(de_tz, 4),
            "delta_e_svp_kcalmol": svp_data.get("delta_e_calc_kcalmol"),
            "delta_e_ref_kcalmol": de_ref,
            "signed_error_tzvp_kcalmol": round(err_tz, 4),
            "abs_error_tzvp_kcalmol": round(abs(err_tz), 4),
            "signed_error_svp_kcalmol": svp_data.get("signed_error_kcalmol"),
            "elapsed_s": elapsed_s,
        }
        ckpt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)
        print(
            f"[TZVP OK] {sys_id:<22} | TZVP={de_tz:.3f} ({err_tz:+.3f}) | "
            f"SVP={rec['delta_e_svp_kcalmol']} | ref={de_ref:.3f} | t={elapsed_s:.1f}s"
        )

    shutil.rmtree(scratch_dir, ignore_errors=True)

    errs_all = np.array([r["signed_error_tzvp_kcalmol"] for r in records], dtype=float)
    errs_cc6 = np.array([r["signed_error_tzvp_kcalmol"] for r in records if r["is_cc6"]], dtype=float)
    summary = {
        "n_systems": len(records),
        "mae_kcalmol": round(float(np.mean(np.abs(errs_all))), 4),
        "rmse_kcalmol": round(float(np.sqrt(np.mean(errs_all ** 2))), 4),
        "max_abs_error_kcalmol": round(float(np.max(np.abs(errs_all))), 4),
        "mse_kcalmol": round(float(np.mean(errs_all)), 4),
        "cc6_mae_kcalmol": round(float(np.mean(np.abs(errs_cc6))), 4),
        "cc6_mse_kcalmol": round(float(np.mean(errs_cc6)), 4),
        "total_elapsed_s": round(sum(r["elapsed_s"] for r in records), 2),
    }
    payload = {"timestamp": datetime.now().isoformat(), "level": "wB97X-D/def2-TZVP//B3LYP/6-31G(d)", "summary": summary, "results": records}
    (out_dir / "tzvp_sp_11_systems.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# ωB97X-D/def2-TZVP // B3LYP/6-31G(d) Single-Point Check (11 Systems)",
        f"**MAE (11):** {summary['mae_kcalmol']:.3f} kcal/mol | **RMSE:** {summary['rmse_kcalmol']:.3f} | "
        f"**MSE:** {summary['mse_kcalmol']:+.3f} | **Max Err:** {summary['max_abs_error_kcalmol']:.3f} | "
        f"**CC-6 MAE:** {summary['cc6_mae_kcalmol']:.3f} (MSE {summary['cc6_mse_kcalmol']:+.3f}) | "
        f"**Time:** {summary['total_elapsed_s']:.1f} s",
        "",
        "| System | CC-6 | ΔE Ref | ΔE def2-SVP (Err) | ΔE def2-TZVP (Err) | Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        svp_s = f"{r['delta_e_svp_kcalmol']:.3f} ({r['signed_error_svp_kcalmol']:+.3f})" if r["delta_e_svp_kcalmol"] is not None else "-"
        md.append(
            f"| {r['system_name']} | {'Yes' if r['is_cc6'] else 'No'} | {r['delta_e_ref_kcalmol']:.3f} | "
            f"{svp_s} | {r['delta_e_tzvp_kcalmol']:.3f} ({r['signed_error_tzvp_kcalmol']:+.3f}) | {r['elapsed_s']:.1f} |"
        )
    (out_dir / "tzvp_sp_11_systems.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[TZVP DONE] MAE={summary['mae_kcalmol']:.3f} | CC-6 MAE={summary['cc6_mae_kcalmol']:.3f} | Time={summary['total_elapsed_s']:.1f}s")
    return payload


def step_crest_clean(out_dir: Path, threads: int, crest_bin: str, seed: int = 42) -> Dict[str, Any]:
    """Runs a clean, non-salvaged CREST 3.0.2 ibuprofen search with persistent outputs and Peak RSS."""
    crest_dir = out_dir / "crest_ibuprofen_clean"
    crest_dir.mkdir(parents=True, exist_ok=True)
    res_file = crest_dir / "crest_clean_result.json"
    if res_file.exists():
        existing = json.loads(res_file.read_text(encoding="utf-8"))
        if existing.get("status") == "OK":
            print(f"[CREST CLEAN SKIP] Already completed in {existing['elapsed_s']} s (Peak RSS={existing['peak_ram_mb']} MB)")
            return existing

    resolved = detect_crest_binary(crest_bin)
    if not resolved:
        raise FileNotFoundError(f"CREST binary not found: {crest_bin}")

    start_xyz = build_initial_xyz(IBUPROFEN_SMILES, seed=seed)
    input_path = crest_dir / "input.xyz"
    input_path.write_text(start_xyz, encoding="utf-8")

    cmd = [resolved, input_path.name, "--gfn2", "-T", str(max(1, int(threads))), "--ewin", "6.0", "--chrg", "0", "--uhf", "0"]
    env = os.environ.copy()
    env["OMP_STACKSIZE"] = "2G"
    env["OMP_NUM_THREADS"] = f"{max(1, int(threads))},1"
    env["MKL_NUM_THREADS"] = "1"
    env["TMPDIR"] = "/var/tmp"
    crest_parent = str(Path(resolved).resolve().parent)
    env["PATH"] = crest_parent + os.pathsep + env.get("PATH", "")

    print(f"[CREST CLEAN] Running: {' '.join(cmd)} in {crest_dir} (TMPDIR=/var/tmp)")
    proc_res = _run_subprocess_monitored(cmd, cwd=crest_dir, env=env, timeout_s=14400)

    confs_file = crest_dir / "crest_conformers.xyz"
    best_file = crest_dir / "crest_best.xyz"
    n_total = None
    n_win3 = None
    native_e = None
    if confs_file.exists():
        frames = parse_multi_xyz_energies(confs_file.read_text(encoding="utf-8"))
        n_total = len(frames)
        energies = [f["energy_hartree"] for f in frames if f["energy_hartree"] is not None]
        n_win3 = count_conformers_within_window(energies, 3.0)
        if energies:
            native_e = min(energies)
    if best_file.exists():
        b_frames = parse_multi_xyz_energies(best_file.read_text(encoding="utf-8"))
        if b_frames and b_frames[0]["energy_hartree"] is not None:
            native_e = b_frames[0]["energy_hartree"]

    payload = {
        "timestamp": datetime.now().isoformat(),
        "tool": "crest_gfn2",
        "tool_version": get_crest_version(resolved),
        "threads": threads,
        "tmpdir": "/var/tmp",
        "status": proc_res["status"],
        "returncode": proc_res["returncode"],
        "elapsed_s": proc_res["elapsed_s"],
        "peak_ram_mb": proc_res["peak_ram_mb"],
        "n_confs_generated": n_total,
        "n_confs_within_3kcal": n_win3,
        "native_energy_hartree": native_e,
        "stdout_tail": (proc_res.get("stdout_tail") or "")[-1000:],
        "stderr_tail": (proc_res.get("stderr_tail") or "")[-1000:],
    }
    res_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[CREST CLEAN DONE] status={payload['status']} | t={payload['elapsed_s']}s | "
        f"Peak RSS={payload['peak_ram_mb']} MB | confs={n_total} (win3={n_win3})"
    )
    return payload


def step_crest_top5_dft(out_dir: Path, threads: int, workers: Optional[int], memory: str) -> Dict[str, Any]:
    """Optimizes CREST's top-5 ibuprofen conformers at B3LYP/6-31G(d) and refines at wB97X-D/def2-SVP."""
    clean_confs = out_dir / "crest_ibuprofen_clean" / "crest_conformers.xyz"
    salvaged_confs = Path("benchmarks/results/compare_standard/salvaged_crest_ibuprofen/crest_conformers.xyz")
    confs_path = clean_confs if clean_confs.exists() else salvaged_confs
    source_tag = "crest_clean" if confs_path == clean_confs else "salvaged_crest_ibuprofen"
    if not confs_path.exists():
        raise FileNotFoundError(f"Neither {clean_confs} nor {salvaged_confs} exists.")

    en_path = Path("benchmarks/results/compare_standard/checkpoints/comparison/ibuprofen__energyinator_3tier_sp.json")
    en_data = json.loads(en_path.read_text(encoding="utf-8"))
    en_xyz = en_data["best_xyz"]
    en_e_sp = float(en_data["ref_dft_energy_hartree"])

    frames = parse_multi_xyz_energies(confs_path.read_text(encoding="utf-8"))[:5]
    ckpt_dir = out_dir / "checkpoints" / "crest_top5_dft"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = out_dir / "scratch_crest_top5"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    nw_opt, tpw_opt, wmem_opt = plan_parallel_execution(
        n_tasks=len(frames), total_threads=threads, total_memory=memory, max_workers=workers,
        min_mem_per_worker_mb=1024, prefer_threads_per_worker=1, worker_overhead_mb=450,
    )
    nw_sp, tpw_sp, wmem_sp = plan_parallel_execution(
        n_tasks=len(frames), total_threads=threads, total_memory=memory, max_workers=workers,
        min_mem_per_worker_mb=1536, prefer_threads_per_worker=2 if threads >= 4 else 1, worker_overhead_mb=450,
    )

    opt_results: Dict[int, Dict[str, Any]] = {}
    pending_opt = []
    for i, fr in enumerate(frames):
        cp = ckpt_dir / f"opt_rank{i + 1}.json"
        if cp.exists():
            opt_results[i] = json.loads(cp.read_text(encoding="utf-8"))
        else:
            pending_opt.append({
                "index": i,
                "kwargs": {
                    "xyz_block": fr["xyz"], "conf_id": i + 1, "charge": 0, "multiplicity": 1,
                    "method": "b3lyp", "basis": "6-31G(d)", "sp_only": False,
                    "smiles_label": f"ibu_crest_r{i + 1}", "dft_grid_preset": "balanced",
                    "geom_maxiter": 60, "allow_method_fallback": False,
                },
            })

    t_opt = 0.0
    if pending_opt:
        t0 = time.perf_counter()

        def _on_opt(idx: int, res: Optional[Dict[str, Any]]) -> None:
            if res is not None:
                opt_results[idx] = res
                (ckpt_dir / f"opt_rank{idx + 1}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        run_psi4_batch(
            tasks=pending_opt, n_workers=nw_opt, threads_per_worker=tpw_opt, memory_per_worker=wmem_opt,
            basis="6-31G(d)", base_scratch_dir=str(scratch_dir), log_dir=str(ckpt_dir),
            on_complete=_on_opt, setup_in_process=(nw_opt <= 1),
        )
        t_opt = round(time.perf_counter() - t0, 2)

    sp_results: Dict[int, Dict[str, Any]] = {}
    pending_sp = []
    for i in range(len(frames)):
        if i not in opt_results:
            continue
        cp = ckpt_dir / f"sp_rank{i + 1}.json"
        if cp.exists():
            sp_results[i] = json.loads(cp.read_text(encoding="utf-8"))
        else:
            pending_sp.append({
                "index": i,
                "kwargs": {
                    "xyz_block": opt_results[i]["xyz_optimized"], "conf_id": i + 1, "charge": 0, "multiplicity": 1,
                    "method": "wb97x-d", "basis": "def2-SVP", "sp_only": True,
                    "smiles_label": f"ibu_crest_r{i + 1}_sp", "dft_grid_preset": "balanced",
                    "allow_method_fallback": False,
                },
            })

    t_sp = 0.0
    if pending_sp:
        t0 = time.perf_counter()

        def _on_sp(idx: int, res: Optional[Dict[str, Any]]) -> None:
            if res is not None:
                sp_results[idx] = res
                (ckpt_dir / f"sp_rank{idx + 1}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        run_psi4_batch(
            tasks=pending_sp, n_workers=nw_sp, threads_per_worker=tpw_sp, memory_per_worker=wmem_sp,
            basis="def2-SVP", base_scratch_dir=str(scratch_dir), log_dir=str(ckpt_dir),
            on_complete=_on_sp, setup_in_process=(nw_sp <= 1),
        )
        t_sp = round(time.perf_counter() - t0, 2)

    shutil.rmtree(scratch_dir, ignore_errors=True)

    rows = []
    for i, fr in enumerate(frames):
        sp = sp_results.get(i)
        opt = opt_results.get(i)
        if not sp or not opt:
            rows.append({"crest_rank": i + 1, "status": "FAILED"})
            continue
        e_sp = float(sp["energy_hartree"])
        delta_vs_en = (e_sp - en_e_sp) * HARTREE_TO_KCALMOL
        rmsd_all, rmsd_heavy = _symmetry_rmsd_pair(IBUPROFEN_SMILES, en_xyz, opt["xyz_optimized"])
        rows.append({
            "crest_rank": i + 1,
            "status": "OK",
            "xtb_energy_hartree": fr["energy_hartree"],
            "b3lyp_opt_hartree": float(opt["energy_hartree"]),
            "wb97xd_sp_hartree": e_sp,
            "delta_vs_energyinator_kcalmol": round(delta_vs_en, 4),
            "post_dft_rmsd_all_angstrom": rmsd_all,
            "post_dft_rmsd_heavy_angstrom": rmsd_heavy,
        })

    ok_rows = [r for r in rows if r.get("status") == "OK"]
    best_crest = min(ok_rows, key=lambda r: r["wb97xd_sp_hartree"]) if ok_rows else None
    payload = {
        "timestamp": datetime.now().isoformat(),
        "source": source_tag,
        "energyinator_ref_hartree": en_e_sp,
        "opt_elapsed_s": t_opt,
        "sp_elapsed_s": t_sp,
        "best_crest_top5": best_crest,
        "results": rows,
    }
    (out_dir / "crest_ibuprofen_top5_dft.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Symmetric Top-5 DFT Refinement of CREST Ibuprofen Ensemble",
        f"**Source:** `{source_tag}` | **Energyinator Ref E_SP:** `{en_e_sp:.8f} Eh`",
        "",
        "| CREST Rank | B3LYP Opt (Eh) | ωB97X-D SP (Eh) | ΔE vs Energyinator (kcal/mol) | RMSD all (Å) | RMSD heavy (Å) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        if r.get("status") == "OK":
            md.append(
                f"| #{r['crest_rank']} | {r['b3lyp_opt_hartree']:.6f} | {r['wb97xd_sp_hartree']:.6f} | "
                f"{r['delta_vs_energyinator_kcalmol']:+.4f} | {r['post_dft_rmsd_all_angstrom']:.4f} | {r['post_dft_rmsd_heavy_angstrom']:.4f} |"
            )
        else:
            md.append(f"| #{r['crest_rank']} | FAILED | - | - | - | - |")
    (out_dir / "crest_ibuprofen_top5_dft.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if best_crest:
        print(
            f"[CREST TOP5 DONE] Best=rank #{best_crest['crest_rank']} | "
            f"dE vs Energyinator={best_crest['delta_vs_energyinator_kcalmol']:+.4f} kcal/mol | "
            f"RMSD_all={best_crest['post_dft_rmsd_all_angstrom']:.4f} Å"
        )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Energyinator JCIM Phase B Orchestrator")
    parser.add_argument("--steps", type=str, default="tzvp_11,case_studies,crest_clean,crest_rmsd,crest_top5_dft")
    parser.add_argument("--output-dir", type=str, default="benchmarks/results/phase_b_jcim")
    parser.add_argument("--threads", type=int, default=default_physical_cores())
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory", type=str, default="4 GB")
    parser.add_argument("--crest-bin", type=str, default="crest")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    print(f"=== Phase B JCIM | Steps: {steps} | threads={args.threads} workers={args.workers} mem={args.memory} ===")

    for step in steps:
        t0 = time.perf_counter()
        print(f"\n--- Starting step: {step} ({datetime.now().isoformat()}) ---")
        if step == "crest_rmsd":
            step_crest_rmsd(out_dir)
        elif step == "tzvp_11":
            step_tzvp_11(out_dir, args.threads, args.workers, args.memory)
        elif step == "case_studies":
            run_case_studies(
                output_dir=str(out_dir / "case_studies"),
                cases=["dce", "ionic_radical", "dopamine"],
                threads=args.threads,
                workers=args.workers,
                memory=args.memory,
                grid_preset="balanced",
                seed=42,
            )
        elif step == "crest_clean":
            step_crest_clean(out_dir, args.threads, args.crest_bin, seed=42)
        elif step == "crest_top5_dft":
            step_crest_top5_dft(out_dir, args.threads, args.workers, args.memory)
        else:
            raise ValueError(f"Unknown step: {step}")
        print(f"--- Finished step: {step} in {time.perf_counter() - t0:.1f}s ---")

    print("\n=== Phase B JCIM complete ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
