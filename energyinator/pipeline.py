import hashlib
import os
import json
import shutil
import time
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from energyinator.config import CalculationConfig
from energyinator.models import ConformerResult, CalculationResult
from energyinator.resources import plan_parallel_execution, recommend_psi4_worker_profile
from energyinator.worker import run_psi4_batch
from energyinator.conformers import (
    prepare_molecule,
    generate_conformers_rdkit,
    optimize_force_field,
    filter_conformers,
    deduplicate_post_dft,
    embed_single_conformer,
    compute_single_ff_energy
)
from energyinator.quantum import close_psi4, cleanup_psi4_residual_files
from energyinator.analysis import calculate_thermodynamics, calculate_ensemble_observables
from energyinator.export_chem import (
    generate_orca_input,
    generate_gaussian_input,
    generate_multi_xyz_trajectory,
    generate_run_recipe
)
from energyinator.io import setup_run_logger, close_run_logger, save_conformer_xyz, export_results_excel

logger = logging.getLogger("energyinator")


def _normalize_solvent_val(solvent: Optional[str]) -> Optional[str]:
    """Normalizes gas/vacuum/none solvent strings to None, else returns lowercase name."""
    if not solvent:
        return None
    s = str(solvent).strip().lower()
    if s in ("", "none", "gas", "vacuum"):
        return None
    return s


def _filter_partial_pcm_fallbacks(items, outs, solvent_requested: Optional[str], stage_label: str):
    """Prevents mixing gas-phase fallback energies with IEFPCM-solvated conformers."""
    if _normalize_solvent_val(solvent_requested) is None:
        return items, outs, False
    valid_pairs = [(x, o) for x, o in zip(items, outs) if o is not None]
    if not valid_pairs:
        return items, outs, False
    fb_flags = [bool(o.get("solvent_fallback_occurred")) for _, o in valid_pairs]
    if any(fb_flags) and not all(fb_flags):
        kept_items = [x for (x, o) in valid_pairs if not o.get("solvent_fallback_occurred")]
        kept_outs = [o for (x, o) in valid_pairs if not o.get("solvent_fallback_occurred")]
        dropped = sum(1 for f in fb_flags if f)
        logger.warning(
            "PCMSolver failed on %d conformer(s) during %s; dropping gas-phase fallback entries "
            "to avoid mixing gas-phase and IEFPCM energies in the same ensemble.",
            dropped,
            stage_label,
        )
        return kept_items, kept_outs, True
    return items, outs, any(fb_flags)


def _build_checkpoint_key(stage: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Builds a deterministic metadata signature for validating a conformer checkpoint."""
    xyz_text = (kwargs.get("xyz_block") or "").strip()
    xyz_hash = hashlib.sha256(xyz_text.encode("utf-8")).hexdigest()[:16]
    return {
        "stage": stage,
        "conf_id": int(kwargs.get("conf_id", 0)),
        "charge": int(kwargs.get("charge", 0)),
        "multiplicity": int(kwargs.get("multiplicity", 1)),
        "method": str(kwargs.get("method", "")).lower().strip(),
        "basis": str(kwargs.get("basis", "")).strip(),
        "sp_only": bool(kwargs.get("sp_only", False)),
        "calc_frequencies": bool(kwargs.get("calc_frequencies", False)),
        "skip_opt": bool(kwargs.get("skip_opt", False)),
        "solvent": (kwargs.get("solvent") or "").lower().strip(),
        "dft_grid_preset": str(kwargs.get("dft_grid_preset", "balanced")).lower().strip(),
        "geom_maxiter": int(kwargs.get("geom_maxiter", 50)),
        "temperature_k": round(float(kwargs.get("temperature_k", 298.15)), 4),
        "allow_method_fallback": bool(kwargs.get("allow_method_fallback", True)),
        "xyz_hash": xyz_hash,
    }


def _load_or_run_dft_stage(
    stage: str,
    task_kwargs_list: List[Dict[str, Any]],
    output_dir: str,
    config: CalculationConfig,
    basis_for_setup: str,
    progress_label: str = "DFT",
    desc: str = "Psi4 Quantum",
) -> Tuple[List[Optional[Dict[str, Any]]], int]:
    """Executes a DFT stage with optional per-conformer checkpointing and multi-worker parallelism.

    Returns (results_ordered_by_input, workers_used).
    """
    n_total = len(task_kwargs_list)
    if n_total == 0:
        return [], 1

    results: List[Optional[Dict[str, Any]]] = [None] * n_total
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    if config.enable_checkpoint:
        os.makedirs(ckpt_dir, exist_ok=True)

    pending_tasks: List[Dict[str, Any]] = []
    ckpt_meta_by_idx: Dict[int, Tuple[str, Dict[str, Any]]] = {}
    done_count = 0

    for idx, kwargs in enumerate(task_kwargs_list):
        conf_id = int(kwargs.get("conf_id", idx))
        ckpt_key = _build_checkpoint_key(stage, kwargs)
        ckpt_path = os.path.join(ckpt_dir, f"{stage}_{conf_id}.json")
        ckpt_meta_by_idx[idx] = (ckpt_path, ckpt_key)

        loaded = None
        if config.enable_checkpoint and os.path.isfile(ckpt_path):
            try:
                with open(ckpt_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if payload.get("key") == ckpt_key and isinstance(payload.get("result"), dict):
                    loaded = payload["result"]
            except Exception as ck_err:
                logger.debug(f"Ignoring unreadable checkpoint {ckpt_path}: {ck_err}")

        if loaded is not None:
            results[idx] = loaded
            done_count += 1
            logger.info(
                f"{progress_label} progress: [{done_count}/{n_total}] "
                f"Conformer {conf_id} loaded from checkpoint."
            )
        else:
            pending_tasks.append({"index": idx, "kwargs": kwargs})

    if not pending_tasks:
        return results, 1

    method_for_stage = str(task_kwargs_list[0].get("method", config.psi4_method))
    min_mem_mb, prefer_tpw = recommend_psi4_worker_profile(
        stage=stage,
        basis=basis_for_setup,
        method=method_for_stage,
        total_threads=config.psi4_threads,
    )
    n_workers, threads_per_worker, mem_per_worker = plan_parallel_execution(
        n_tasks=len(pending_tasks),
        total_threads=config.psi4_threads,
        total_memory=config.psi4_memory,
        max_workers=config.n_workers,
        min_mem_per_worker_mb=min_mem_mb,
        prefer_threads_per_worker=prefer_tpw,
        worker_overhead_mb=450,
    )

    mode_lbl = "Parallel" if n_workers > 1 else "Sequential"
    logger.info(
        f"{mode_lbl} Psi4 execution ({stage}): {n_workers} worker(s) × "
        f"{threads_per_worker} thread(s) × {mem_per_worker} each "
        f"({len(pending_tasks)} pending / {n_total} total)..."
    )

    scratch_dir = os.path.join(output_dir, "scratch")
    pbar = tqdm(total=len(pending_tasks), desc=desc, unit="conf")
    completed_counter = [done_count]

    def _on_complete(task_idx: int, res_dict: Optional[Dict[str, Any]]) -> None:
        results[task_idx] = res_dict
        completed_counter[0] += 1
        pbar.update(1)
        conf_id = task_kwargs_list[task_idx].get("conf_id", task_idx)
        status_txt = "done" if res_dict is not None else "failed"
        logger.info(
            f"{progress_label} progress: [{completed_counter[0]}/{n_total}] "
            f"Conformer {conf_id} ({status_txt})."
        )
        if config.enable_checkpoint and res_dict is not None:
            ckpt_path, ckpt_key = ckpt_meta_by_idx[task_idx]
            try:
                with open(ckpt_path, "w", encoding="utf-8") as f:
                    json.dump({"key": ckpt_key, "result": res_dict}, f, indent=2)
            except Exception as w_err:
                logger.debug(f"Could not write checkpoint {ckpt_path}: {w_err}")

    try:
        run_psi4_batch(
            tasks=pending_tasks,
            n_workers=n_workers,
            threads_per_worker=threads_per_worker,
            memory_per_worker=mem_per_worker,
            basis=basis_for_setup,
            base_scratch_dir=scratch_dir,
            log_dir=output_dir,
            on_complete=_on_complete,
            setup_in_process=(n_workers <= 1),
        )
    finally:
        pbar.close()

    return results, n_workers


def _export_fair_and_json(
    output_dir: str,
    processed_confs: List[ConformerResult],
    res: CalculationResult,
    config: CalculationConfig,
    best_conf: ConformerResult,
    charge: int,
    multiplicity: int,
    timestamp: str
) -> None:
    """Exports FAIR interoperability files (multi-XYZ, ORCA, Gaussian, recipe) and result.json."""
    try:
        traj_str = generate_multi_xyz_trajectory(processed_confs, smiles=res.smiles)
        traj_path = os.path.join(output_dir, f"trajectory_ensemble_{timestamp}.xyz")
        with open(traj_path, "w", encoding="utf-8") as f:
            f.write(traj_str)

        orca_str = generate_orca_input(
            best_conf,
            method=res.method,
            basis=res.basis,
            solvent=res.solvent,
            charge=charge,
            multiplicity=multiplicity,
            nprocs=config.psi4_threads
        )
        with open(os.path.join(output_dir, "orca_min_energy.inp"), "w", encoding="utf-8") as f:
            f.write(orca_str)

        gau_str = generate_gaussian_input(
            best_conf,
            method=res.method,
            basis=res.basis,
            solvent=res.solvent,
            charge=charge,
            multiplicity=multiplicity,
            nprocs=config.psi4_threads,
            memory=config.psi4_memory
        )
        with open(os.path.join(output_dir, "gaussian_min_energy.gjf"), "w", encoding="utf-8") as f:
            f.write(gau_str)

        recipe_data = generate_run_recipe(res)
        with open(os.path.join(output_dir, "calculation_recipe.json"), "w", encoding="utf-8") as f:
            json.dump(recipe_data, f, indent=2)

        logger.info("FAIR interoperability package exported (ORCA, Gaussian, Trajectory XYZ, Recipe JSON).")
    except Exception as e_fair:
        logger.warning(f"Unable to generate FAIR interoperability files: {e_fair}")

    json_path = os.path.join(output_dir, "result.json")
    try:
        res.save_json(json_path)
        res.json_path = json_path
        logger.info(f"Structured summary saved to: {json_path}")
    except Exception as e:
        logger.warning(f"Unable to save JSON summary: {e}")


def run_pipeline(config: CalculationConfig) -> CalculationResult:
    """Dispatches execution between exploratory conformational search and direct conformer energy mode."""
    if getattr(config, "calculation_mode", "search") == "direct":
        return run_direct_energy_pipeline(config)
    return _run_search_pipeline(config)


def _run_search_pipeline(config: CalculationConfig) -> CalculationResult:
    """Executes the complete hybrid conformational search and quantum chemistry workflow."""
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. Setup output directory
    if config.output_dir:
        output_dir = os.path.abspath(config.output_dir)
    else:
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "output", f"result_{timestamp}")

    os.makedirs(output_dir, exist_ok=True)
    log_handler = setup_run_logger(output_dir)

    logger.info("=" * 65)
    logger.info("  ENERGYINATOR - Hybrid Quantum Conformer Search Pipeline")
    logger.info("=" * 65)
    logger.info(f"Target SMILES: {config.smiles}")
    if config.solvent:
        logger.info(f"Implicit solvation (PCM): {config.solvent.upper()}")

    try:
        # 2. Prepare molecule and determine electronic state
        mol, auto_charge, auto_mult = prepare_molecule(config.smiles)
        charge = config.charge if config.charge is not None else auto_charge
        multiplicity = config.multiplicity if config.multiplicity is not None else auto_mult
        logger.info(f"Molecular electronic state: Charge={charge}, Spin multiplicity={multiplicity}")

        # 3. Generate initial 3D conformers with RDKit
        initial_ids = generate_conformers_rdkit(
            mol,
            n_conformers=config.n_conformers,
            rmsd_threshold=config.rmsd_threshold,
            random_seed=config.random_seed,
            num_threads=config.psi4_threads,
        )

        # 4. Classical Force Field optimization (MMFF94 / UFF)
        ff_results, effective_ff = optimize_force_field(
            mol,
            initial_ids,
            force_field=config.force_field,
            num_threads=config.psi4_threads,
        )

        # 5. Symmetrical RMSD and Energy-window filtering
        selected_confs = filter_conformers(
            mol,
            ff_results,
            rmsd_threshold=config.rmsd_threshold,
            energy_window=config.ff_energy_window,
            top_n=config.top_n
        )

        if not selected_confs:
            raise RuntimeError("No conformers passed classical filtering.")

        # 5.5 Optional: Semiempirical GFN-xTB intermediate screening tier
        xtb_used = False
        xtb_method_used = None
        confs_for_dft: List[ConformerResult] = []

        if config.use_xtb:
            from energyinator.xtb import is_xtb_available, refine_conformers_with_xtb
            if is_xtb_available():
                logger.info("=" * 65)
                logger.info(f"  INTERMEDIATE TIER: Semiempirical GFN-xTB Refinement ({config.xtb_method.upper()})")
                logger.info("=" * 65)

                initial_xtb_confs = []
                for conf_id, ff_energy, delta_ff in selected_confs:
                    xyz_b = Chem.MolToXYZBlock(mol, confId=conf_id)
                    c_obj = ConformerResult(
                        conf_id=conf_id,
                        ff_energy=ff_energy,
                        delta_ff_kcalmol=delta_ff,
                        xyz_initial=xyz_b,
                        xyz_optimized=xyz_b
                    )
                    initial_xtb_confs.append(c_obj)

                xtb_refined = refine_conformers_with_xtb(
                    conformers=initial_xtb_confs,
                    method=config.xtb_method,
                    opt=config.xtb_opt,
                    charge=charge,
                    multiplicity=multiplicity,
                    solvent=config.solvent,
                    energy_window_kcalmol=config.xtb_energy_window,
                    top_n=config.xtb_top_n or config.top_n,
                    threads=config.psi4_threads,
                    n_workers=config.n_workers,
                )
                if xtb_refined and any(c.xtb_energy_hartree is not None for c in xtb_refined):
                    xtb_used = True
                    xtb_method_used = config.xtb_method.upper()
                    confs_for_dft = xtb_refined
                elif xtb_refined:
                    logger.warning("GFN-xTB refinement produced no converged xTB energies; keeping classical ordering.")
            else:
                logger.warning("xTB requested but executable not found on system. Proceeding with standard DFT workflow.")

        if not confs_for_dft:
            for conf_id, ff_energy, delta_ff in selected_confs:
                xyz_b = Chem.MolToXYZBlock(mol, confId=conf_id)
                confs_for_dft.append(
                    ConformerResult(
                        conf_id=conf_id,
                        ff_energy=ff_energy,
                        delta_ff_kcalmol=delta_ff,
                        xyz_initial=xyz_b,
                        xyz_optimized=xyz_b
                    )
                )

        # 6 & 7. Quantum calculations (checkpointed, auto-parallel across conformers)
        smiles_clean = Chem.MolToSmiles(Chem.RemoveHs(mol))
        calc_type_desc = "Single-Point" if config.sp_only else "Optimization"
        logger.info(
            f"Starting Psi4 quantum calculations ({calc_type_desc}) on {len(confs_for_dft)} conformers "
            f"[Method: {config.psi4_method}, Basis: {config.psi4_basis}, Grid: {config.dft_grid_preset}]..."
        )

        dft_tasks = [
            {
                "xyz_block": c_in.xyz_optimized or c_in.xyz_initial,
                "conf_id": c_in.conf_id,
                "charge": charge,
                "multiplicity": multiplicity,
                "method": config.psi4_method,
                "basis": config.psi4_basis,
                "sp_only": config.sp_only,
                "solvent": config.solvent,
                "calc_frequencies": False,
                "smiles_label": smiles_clean,
                "temperature_k": config.temperature_k,
                "allow_method_fallback": config.allow_method_fallback,
                "dft_grid_preset": config.dft_grid_preset,
                "geom_maxiter": config.geom_maxiter,
            }
            for c_in in confs_for_dft
        ]

        dft_outs, workers_used = _load_or_run_dft_stage(
            stage="opt" if not config.sp_only else "sp",
            task_kwargs_list=dft_tasks,
            output_dir=output_dir,
            config=config,
            basis_for_setup=config.psi4_basis,
            progress_label="DFT",
            desc="Psi4 Quantum",
        )
        max_workers_used = workers_used

        conformer_results = []
        opt_method_used = config.psi4_method
        effective_method_used = config.psi4_method
        effective_basis_used = config.psi4_basis
        opt_basis_used: Optional[str] = None
        opt_method_record: Optional[str] = None
        method_fallback_occurred = False
        solvent_fallback_occurred = False
        confs_for_dft, dft_outs, fb_opt = _filter_partial_pcm_fallbacks(
            confs_for_dft, dft_outs, config.solvent, "opt/sp"
        )
        if fb_opt:
            solvent_fallback_occurred = True

        for c_in, calc_out in zip(confs_for_dft, dft_outs):
            if calc_out is not None:
                opt_method_used = calc_out.get("method_used", config.psi4_method)
                effective_method_used = opt_method_used
                if calc_out.get("method_fallback_occurred"):
                    method_fallback_occurred = True
                if calc_out.get("solvent_fallback_occurred"):
                    solvent_fallback_occurred = True
                c_res = ConformerResult(
                    conf_id=c_in.conf_id,
                    ff_energy=c_in.ff_energy,
                    delta_ff_kcalmol=c_in.delta_ff_kcalmol,
                    xtb_energy_hartree=c_in.xtb_energy_hartree,
                    xtb_energy_kcalmol=c_in.xtb_energy_kcalmol,
                    delta_xtb_kcalmol=c_in.delta_xtb_kcalmol,
                    xtb_gap_ev=c_in.xtb_gap_ev,
                    xtb_dipole_debye=c_in.xtb_dipole_debye,
                    dft_energy_hartree=calc_out["energy_hartree"],
                    dft_energy_kcalmol=calc_out["energy_kcalmol"],
                    dft_energy_ev=calc_out["energy_ev"],
                    dipole_debye=calc_out.get("dipole_debye"),
                    homo_ev=calc_out.get("homo_ev"),
                    lumo_ev=calc_out.get("lumo_ev"),
                    gap_ev=calc_out.get("gap_ev"),
                    spin_s2=calc_out.get("spin_s2"),
                    xyz_initial=c_in.xyz_initial,
                    xyz_optimized=calc_out["xyz_optimized"]
                )
                conformer_results.append(c_res)

        if not conformer_results:
            raise RuntimeError("No conformer was calculated successfully with Psi4.")

        # 8. Post-DFT RMSD Deduplication (Filter collapsed geometries)
        if config.post_dft_rmsd > 0 and len(conformer_results) > 1 and not config.sp_only:
            logger.info(f"Checking for collapsed conformers post-DFT (RMSD threshold: {config.post_dft_rmsd} Å)...")
            unique_confs = deduplicate_post_dft(
                base_mol=mol,
                conformer_results=conformer_results,
                rmsd_threshold=config.post_dft_rmsd
            )
        else:
            unique_confs = conformer_results

        # 8.5 Optional Single-Point Refinement (Opt // SP composite workflow)
        opt_energies_by_cid: Dict[int, float] = {
            c.conf_id: c.dft_energy_hartree for c in unique_confs if c.dft_energy_hartree is not None
        }
        sp_refinement_active = bool(
            config.sp_refinement_method
            and config.sp_refinement_basis
            and not config.sp_only
        )
        opt_solv_norm = _normalize_solvent_val(config.solvent)
        sp_solvent_eff = (
            _normalize_solvent_val(config.sp_solvent)
            if config.sp_solvent is not None
            else opt_solv_norm
        )
        if config.sp_solvent is not None and not sp_refinement_active:
            logger.warning(
                "sp_solvent='%s' was specified without sp_refinement_method/sp_refinement_basis; ignoring sp_solvent.",
                config.sp_solvent,
            )
        if sp_refinement_active:
            sp_grid = "tight" if config.dft_grid_preset == "tight" else "balanced"
            logger.info(
                f"Single-Point refinement (Opt // SP): evaluating {len(unique_confs)} unique conformer(s) "
                f"at {config.sp_refinement_method.upper()}/{config.sp_refinement_basis} (grid: {sp_grid})..."
            )
            sp_tasks = [
                {
                    "xyz_block": c.xyz_optimized or c.xyz_initial,
                    "conf_id": c.conf_id,
                    "charge": charge,
                    "multiplicity": multiplicity,
                    "method": config.sp_refinement_method,
                    "basis": config.sp_refinement_basis,
                    "sp_only": True,
                    "solvent": sp_solvent_eff,
                    "calc_frequencies": False,
                    "smiles_label": f"{smiles_clean}_sp",
                    "temperature_k": config.temperature_k,
                    "allow_method_fallback": config.allow_method_fallback,
                    "dft_grid_preset": sp_grid,
                    "geom_maxiter": config.geom_maxiter,
                }
                for c in unique_confs
            ]
            sp_outs, sp_workers = _load_or_run_dft_stage(
                stage="sp_refine",
                task_kwargs_list=sp_tasks,
                output_dir=output_dir,
                config=config,
                basis_for_setup=config.sp_refinement_basis,
                progress_label="SP Refinement",
                desc="Psi4 SP Refine",
            )
            max_workers_used = max(max_workers_used, sp_workers)
            unique_confs, sp_outs, fb_sp = _filter_partial_pcm_fallbacks(
                unique_confs, sp_outs, sp_solvent_eff, "sp_refine"
            )
            if fb_sp:
                solvent_fallback_occurred = True
            refined_confs: List[ConformerResult] = []
            dropped_confs: List[int] = []
            for c, sp_out in zip(unique_confs, sp_outs):
                if sp_out is not None:
                    effective_method_used = sp_out.get("method_used", config.sp_refinement_method)
                    if sp_out.get("method_fallback_occurred"):
                        method_fallback_occurred = True
                    if sp_out.get("solvent_fallback_occurred"):
                        solvent_fallback_occurred = True
                    c.dft_energy_hartree = sp_out["energy_hartree"]
                    c.dft_energy_kcalmol = sp_out["energy_kcalmol"]
                    c.dft_energy_ev = sp_out["energy_ev"]
                    if sp_out.get("dipole_debye") is not None:
                        c.dipole_debye = sp_out.get("dipole_debye")
                    if sp_out.get("homo_ev") is not None:
                        c.homo_ev = sp_out.get("homo_ev")
                    if sp_out.get("lumo_ev") is not None:
                        c.lumo_ev = sp_out.get("lumo_ev")
                    if sp_out.get("gap_ev") is not None:
                        c.gap_ev = sp_out.get("gap_ev")
                    if sp_out.get("spin_s2") is not None:
                        c.spin_s2 = sp_out.get("spin_s2")
                    refined_confs.append(c)
                else:
                    dropped_confs.append(c.conf_id)
            if refined_confs:
                if dropped_confs:
                    logger.warning(
                        "Single-Point refinement failed for conformer(s) %s; excluding them to avoid mixing "
                        "raw Hartree energies from different levels of theory.",
                        dropped_confs,
                    )
                unique_confs = refined_confs
                opt_method_record = opt_method_used
                opt_basis_used = config.psi4_basis
                effective_basis_used = config.sp_refinement_basis
                unique_confs.sort(
                    key=lambda c: c.dft_energy_hartree if c.dft_energy_hartree is not None else float("inf")
                )
            else:
                sp_refinement_active = False
                logger.warning("Single-Point refinement failed on all conformers; retaining optimization energies.")

        # 9. Optional Vibrational Frequencies & Gibbs free energy on top conformers
        if config.calc_frequencies and not config.sp_only:
            n_freq = len(unique_confs) if config.freq_top_n <= 0 else min(config.freq_top_n, len(unique_confs))
            logger.info(f"Calculating vibrational frequencies and thermal corrections for top {n_freq} conformer(s)...")
            freq_tasks = [
                {
                    "xyz_block": unique_confs[i].xyz_optimized,
                    "conf_id": unique_confs[i].conf_id,
                    "charge": charge,
                    "multiplicity": multiplicity,
                    "method": opt_method_used,
                    "basis": config.psi4_basis,
                    "sp_only": False,
                    "solvent": config.solvent,
                    "calc_frequencies": True,
                    "smiles_label": f"{smiles_clean}_freq",
                    "temperature_k": config.temperature_k,
                    "allow_method_fallback": config.allow_method_fallback,
                    "skip_opt": True,
                    "dft_grid_preset": config.dft_grid_preset,
                    "geom_maxiter": config.geom_maxiter,
                }
                for i in range(n_freq)
            ]
            freq_outs, freq_workers = _load_or_run_dft_stage(
                stage="freq",
                task_kwargs_list=freq_tasks,
                output_dir=output_dir,
                config=config,
                basis_for_setup=config.psi4_basis,
                progress_label="Frequencies",
                desc="Psi4 Freq",
            )
            max_workers_used = max(max_workers_used, freq_workers)
            for i, freq_out in enumerate(freq_outs):
                if freq_out:
                    if freq_out.get("solvent_fallback_occurred"):
                        solvent_fallback_occurred = True
                    c = unique_confs[i]
                    raw_gibbs = freq_out.get("gibbs_hartree")
                    raw_enthalpy = freq_out.get("enthalpy_hartree")
                    e_opt = opt_energies_by_cid.get(c.conf_id)
                    if sp_refinement_active and e_opt is not None and c.dft_energy_hartree is not None:
                        shift = c.dft_energy_hartree - e_opt
                        c.gibbs_hartree = (raw_gibbs + shift) if raw_gibbs is not None else None
                        if _normalize_solvent_val(sp_solvent_eff) != _normalize_solvent_val(config.solvent):
                            c.enthalpy_hartree = None
                        else:
                            c.enthalpy_hartree = (raw_enthalpy + shift) if raw_enthalpy is not None else None
                    else:
                        c.gibbs_hartree = raw_gibbs
                        c.enthalpy_hartree = raw_enthalpy
                    c.zpve_hartree = freq_out.get("zpve_hartree")
                    c.entropy_cal_mol_k = freq_out.get("entropy_cal_mol_k")
                    c.n_imaginary_freqs = freq_out.get("n_imaginary_freqs")
                    c.lowest_freq_cm1 = freq_out.get("lowest_freq_cm1")
                    c.is_true_minimum = freq_out.get("is_true_minimum")

        # Save XYZ files for unique conformers
        for c_res in unique_confs:
            save_conformer_xyz(output_dir, c_res, timestamp)

        # 10. Post-DFT Analysis (Relative energies, Degeneracy, Boltzmann populations)
        processed_confs = calculate_thermodynamics(
            unique_confs,
            temperature_k=config.temperature_k,
            energy_tol_kcalmol=config.energy_degeneracy_tol
        )

        # 11. Export Excel
        excel_path = export_results_excel(output_dir, processed_confs, timestamp)

        # 11b. Calculate Ensemble Observables (Boltzmann-weighted averages & S_conf)
        ensemble_props = calculate_ensemble_observables(
            processed_confs,
            temperature_k=config.temperature_k
        )

        # 12. Summary result building
        best_conf = processed_confs[0]
        worst_conf = processed_confs[-1]
        e_valid = [c for c in processed_confs if c.dft_energy_hartree is not None]
        min_e_conf = min(e_valid, key=lambda c: c.dft_energy_hartree) if e_valid else best_conf
        max_e_conf = max(e_valid, key=lambda c: c.dft_energy_hartree) if e_valid else worst_conf
        elapsed = time.time() - start_time

        has_freqs = any(c.gibbs_hartree is not None for c in processed_confs)

        effective_solvent = sp_solvent_eff if sp_refinement_active else _normalize_solvent_val(config.solvent)
        if solvent_fallback_occurred:
            logger.warning(
                "PCMSolver failed on at least one conformer; gas-phase fallback occurred "
                "(recorded in result.json / calculation_recipe.json as solvent_fallback_occurred=true)."
            )

        res = CalculationResult(
            smiles=config.smiles,
            formal_charge=charge,
            spin_multiplicity=multiplicity,
            method=effective_method_used,
            basis=effective_basis_used,
            force_field=effective_ff,
            solvent=effective_solvent,
            used_xtb=xtb_used,
            xtb_method=xtb_method_used,
            total_generated=len(initial_ids),
            unique_ff=len(selected_confs),
            calculated_dft=len(conformer_results),
            unique_dft=len(processed_confs),
            min_energy_hartree=min_e_conf.dft_energy_hartree,
            min_energy_kcalmol=min_e_conf.dft_energy_kcalmol,
            min_energy_ev=min_e_conf.dft_energy_ev,
            max_energy_hartree=max_e_conf.dft_energy_hartree,
            max_energy_kcalmol=max_e_conf.dft_energy_kcalmol,
            max_energy_ev=max_e_conf.dft_energy_ev,
            has_frequencies=has_freqs,
            best_xyz_optimized=best_conf.xyz_optimized,
            best_output_path=best_conf.output_path,
            worst_xyz_optimized=worst_conf.xyz_optimized,
            worst_output_path=worst_conf.output_path,
            ensemble_dipole_debye=ensemble_props.get("ensemble_dipole_debye"),
            ensemble_homo_ev=ensemble_props.get("ensemble_homo_ev"),
            ensemble_lumo_ev=ensemble_props.get("ensemble_lumo_ev"),
            ensemble_gap_ev=ensemble_props.get("ensemble_gap_ev"),
            conformational_entropy_cal_mol_k=ensemble_props.get("conformational_entropy_cal_mol_k"),
            conformational_free_energy_kcalmol=ensemble_props.get("conformational_free_energy_kcalmol"),
            conformational_entropy_term_kcalmol=ensemble_props.get("conformational_entropy_term_kcalmol"),
            conformational_gibbs_total_kcalmol=ensemble_props.get("conformational_gibbs_total_kcalmol"),
            conformers=processed_confs,
            elapsed_time=elapsed,
            output_dir=output_dir,
            excel_path=excel_path,
            calculation_mode="search",
            is_isomeric_set=True,
            temperature_k=config.temperature_k,
            requested_method=config.psi4_method,
            method_fallback_occurred=method_fallback_occurred,
            random_seed=config.random_seed,
            opt_method=opt_method_record,
            opt_basis=opt_basis_used,
            opt_solvent=config.solvent if sp_refinement_active else None,
            sp_solvent=sp_solvent_eff if sp_refinement_active else None,
            solvent_fallback_occurred=solvent_fallback_occurred,
            n_workers_used=max_workers_used,
            dft_grid_preset=config.dft_grid_preset,
        )

        # 12b & 13. FAIR Interoperability Exports & Structured JSON
        _export_fair_and_json(
            output_dir=output_dir,
            processed_confs=processed_confs,
            res=res,
            config=config,
            best_conf=best_conf,
            charge=charge,
            multiplicity=multiplicity,
            timestamp=timestamp
        )

        logger.info("=" * 65)
        logger.info(f"Calculation completed in {elapsed:.2f} seconds!")
        logger.info(f"Global minimum: {res.min_energy_hartree:.6f} Eh ({res.min_energy_kcalmol:.2f} kcal/mol)")
        logger.info(f"Best geometry: {res.best_output_path}")
        logger.info("=" * 65)

        return res

    finally:
        # Crucial for Windows: release psi4 output and file logging locks, and clean scratch
        close_psi4()
        cleanup_psi4_residual_files(output_dir)
        cleanup_psi4_residual_files(os.getcwd())
        scratch_dir = os.path.join(output_dir, "scratch")
        if os.path.isdir(scratch_dir):
            shutil.rmtree(scratch_dir, ignore_errors=True)
        close_run_logger(log_handler)


def run_direct_energy_pipeline(config: CalculationConfig) -> CalculationResult:
    """Executes quantitative quantum energy calculations for user-specified conformer(s)/SMILES
    without exploratory conformational sampling or filtering."""
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if config.output_dir:
        output_dir = os.path.abspath(config.output_dir)
    else:
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        output_dir = os.path.join(script_dir, "output", f"result_{timestamp}")

    os.makedirs(output_dir, exist_ok=True)
    log_handler = setup_run_logger(output_dir)

    logger.info("=" * 65)
    logger.info("  ENERGYINATOR - Direct Conformer Energy Calculation")
    logger.info("=" * 65)

    try:
        raw_smiles = [s.strip() for s in (config.target_smiles_list or []) if s and s.strip()]
        if not raw_smiles and config.smiles and config.smiles.strip():
            raw_smiles = [config.smiles.strip()]

        if not raw_smiles:
            raise ValueError("No SMILES specified for direct calculation.")

        raw_labels = list(config.target_labels or [])
        target_entries: List[Tuple[int, str, str]] = []
        for idx, smi in enumerate(raw_smiles, 1):
            lbl = raw_labels[idx - 1].strip() if idx - 1 < len(raw_labels) and raw_labels[idx - 1] else ""
            if not lbl:
                lbl = f"Conf {idx}"
            target_entries.append((idx, smi, lbl))

        logger.info(f"Direct mode: {len(target_entries)} specific conformer(s) to evaluate.")
        if config.solvent:
            logger.info(f"Implicit solvation (PCM): {config.solvent.upper()}")

        # 1. Prepare single 3D geometry and classical FF energy for each specified structure
        logger.info("Preparing initial 3D geometry and Force Field evaluation...")
        prepared_confs: List[ConformerResult] = []
        signatures = []
        effective_ff = config.force_field.lower().strip()

        for idx, smi, lbl in target_entries:
            mol, auto_charge, auto_mult = prepare_molecule(smi)
            entry_charge = config.charge if config.charge is not None else auto_charge
            entry_mult = config.multiplicity if config.multiplicity is not None else auto_mult
            formula = rdMolDescriptors.CalcMolFormula(mol)
            signatures.append((formula, entry_charge, entry_mult))

            cid = embed_single_conformer(mol, random_seed=config.random_seed + idx)
            ff_energy, effective_ff = compute_single_ff_energy(
                mol,
                conf_id=cid,
                force_field=config.force_field,
                optimize=config.pre_optimize_ff
            )
            xyz_b = Chem.MolToXYZBlock(mol, confId=cid)
            prepared_confs.append(
                ConformerResult(
                    conf_id=idx,
                    ff_energy=ff_energy,
                    delta_ff_kcalmol=0.0,
                    xyz_initial=xyz_b,
                    xyz_optimized=xyz_b,
                    smiles=smi,
                    label=lbl,
                    formal_charge=entry_charge,
                    spin_multiplicity=entry_mult
                )
            )
            logger.info(
                f"  [{idx}/{len(target_entries)}] {lbl} ({smi}) | Formula={formula}, "
                f"Charge={entry_charge}, Mult={entry_mult}, E_FF={ff_energy:.2f} kcal/mol"
            )

        is_isomeric_set = len(set(signatures)) <= 1
        if is_isomeric_set and prepared_confs:
            min_ff = min(c.ff_energy for c in prepared_confs)
            for c in prepared_confs:
                c.delta_ff_kcalmol = 0.0 if abs(c.ff_energy - min_ff) < 1e-6 else (c.ff_energy - min_ff)

        # 2. Optional GFN-xTB intermediate refinement (NO energy-window / top_n discarding)
        xtb_used = False
        xtb_method_used = None
        if config.use_xtb:
            from energyinator.xtb import is_xtb_available, run_xtb_batch
            if is_xtb_available():
                logger.info("=" * 65)
                logger.info(f"  INTERMEDIATE TIER: Semiempirical GFN-xTB Refinement ({config.xtb_method.upper()})")
                logger.info("=" * 65)
                batch_xtb = run_xtb_batch(
                    conformers=prepared_confs,
                    method=config.xtb_method,
                    opt=config.xtb_opt,
                    solvent=config.solvent,
                    threads=config.psi4_threads,
                    n_workers=config.n_workers,
                    per_conformer_state=True,
                )
                xtb_success_any = False
                for idx_c, xtb_out in batch_xtb:
                    if xtb_out is None:
                        continue
                    c = prepared_confs[idx_c]
                    c.xtb_energy_hartree = xtb_out["energy_hartree"]
                    c.xtb_energy_kcalmol = xtb_out["energy_kcalmol"]
                    c.xtb_gap_ev = xtb_out.get("gap_ev")
                    c.xtb_dipole_debye = xtb_out.get("dipole_debye")
                    if config.xtb_opt and xtb_out.get("converged"):
                        c.xyz_optimized = xtb_out["xyz_optimized"]
                    xtb_success_any = True
                if xtb_success_any:
                    xtb_used = True
                    xtb_method_used = config.xtb_method.upper()
                    if is_isomeric_set:
                        valid_xtb = [c.xtb_energy_kcalmol for c in prepared_confs if c.xtb_energy_kcalmol is not None]
                        if valid_xtb:
                            min_xtb = min(valid_xtb)
                            for c in prepared_confs:
                                if c.xtb_energy_kcalmol is not None:
                                    c.delta_xtb_kcalmol = round(c.xtb_energy_kcalmol - min_xtb, 2)
            else:
                logger.warning("xTB requested but executable not found on system. Proceeding directly with Psi4.")

        # 3 & 4. Quantum calculations on every specified structure (checkpointed, auto-parallel)
        calc_type_desc = "Single-Point" if config.sp_only else "Optimization"
        logger.info(
            f"Starting Psi4 quantum calculations ({calc_type_desc}) on {len(prepared_confs)} conformer(s) "
            f"[Method: {config.psi4_method}, Basis: {config.psi4_basis}, Grid: {config.dft_grid_preset}]..."
        )

        run_freqs_inline = bool(config.calc_frequencies and not config.sp_only)
        direct_tasks = [
            {
                "xyz_block": c_in.xyz_optimized or c_in.xyz_initial,
                "conf_id": c_in.conf_id,
                "charge": c_in.formal_charge if c_in.formal_charge is not None else 0,
                "multiplicity": c_in.spin_multiplicity if c_in.spin_multiplicity is not None else 1,
                "method": config.psi4_method,
                "basis": config.psi4_basis,
                "sp_only": config.sp_only,
                "solvent": config.solvent,
                "calc_frequencies": run_freqs_inline,
                "smiles_label": c_in.display_name or (c_in.smiles or raw_smiles[0]),
                "temperature_k": config.temperature_k,
                "allow_method_fallback": config.allow_method_fallback,
                "dft_grid_preset": config.dft_grid_preset,
                "geom_maxiter": config.geom_maxiter,
            }
            for c_in in prepared_confs
        ]

        direct_outs, workers_used = _load_or_run_dft_stage(
            stage="direct_opt" if not config.sp_only else "direct_sp",
            task_kwargs_list=direct_tasks,
            output_dir=output_dir,
            config=config,
            basis_for_setup=config.psi4_basis,
            progress_label="DFT",
            desc="Psi4 Direct",
        )
        max_workers_used = workers_used

        conformer_results: List[ConformerResult] = []
        opt_method_used = config.psi4_method
        effective_method_used = config.psi4_method
        effective_basis_used = config.psi4_basis
        opt_method_record: Optional[str] = None
        opt_basis_used: Optional[str] = None
        method_fallback_occurred = False
        solvent_fallback_occurred = False
        prepared_confs, direct_outs, fb_dir = _filter_partial_pcm_fallbacks(
            prepared_confs, direct_outs, config.solvent, "direct_opt/sp"
        )
        if fb_dir:
            solvent_fallback_occurred = True

        for c_in, calc_out in zip(prepared_confs, direct_outs):
            if calc_out is not None:
                opt_method_used = calc_out.get("method_used", config.psi4_method)
                effective_method_used = opt_method_used
                if calc_out.get("method_fallback_occurred"):
                    method_fallback_occurred = True
                if calc_out.get("solvent_fallback_occurred"):
                    solvent_fallback_occurred = True
                c_res = ConformerResult(
                    conf_id=c_in.conf_id,
                    ff_energy=c_in.ff_energy,
                    delta_ff_kcalmol=c_in.delta_ff_kcalmol,
                    xtb_energy_hartree=c_in.xtb_energy_hartree,
                    xtb_energy_kcalmol=c_in.xtb_energy_kcalmol,
                    delta_xtb_kcalmol=c_in.delta_xtb_kcalmol,
                    xtb_gap_ev=c_in.xtb_gap_ev,
                    xtb_dipole_debye=c_in.xtb_dipole_debye,
                    dft_energy_hartree=calc_out["energy_hartree"],
                    dft_energy_kcalmol=calc_out["energy_kcalmol"],
                    dft_energy_ev=calc_out["energy_ev"],
                    gibbs_hartree=calc_out.get("gibbs_hartree"),
                    zpve_hartree=calc_out.get("zpve_hartree"),
                    enthalpy_hartree=calc_out.get("enthalpy_hartree"),
                    entropy_cal_mol_k=calc_out.get("entropy_cal_mol_k"),
                    n_imaginary_freqs=calc_out.get("n_imaginary_freqs"),
                    lowest_freq_cm1=calc_out.get("lowest_freq_cm1"),
                    is_true_minimum=calc_out.get("is_true_minimum"),
                    dipole_debye=calc_out.get("dipole_debye"),
                    homo_ev=calc_out.get("homo_ev"),
                    lumo_ev=calc_out.get("lumo_ev"),
                    gap_ev=calc_out.get("gap_ev"),
                    spin_s2=calc_out.get("spin_s2"),
                    xyz_initial=c_in.xyz_initial,
                    xyz_optimized=calc_out["xyz_optimized"],
                    smiles=c_in.smiles,
                    label=c_in.label,
                    formal_charge=c_in.formal_charge,
                    spin_multiplicity=c_in.spin_multiplicity
                )
                conformer_results.append(c_res)
            else:
                logger.warning(f"Psi4 calculation failed for {c_in.display_name} ({c_in.smiles}).")

        if not conformer_results:
            raise RuntimeError("None of the specified conformers were calculated successfully with Psi4.")

        # 4.5 Optional Single-Point Refinement (Opt // SP) in direct mode
        sp_refinement_active = bool(
            config.sp_refinement_method and config.sp_refinement_basis and not config.sp_only
        )
        direct_opt_solv_norm = _normalize_solvent_val(config.solvent)
        sp_solvent_eff = (
            _normalize_solvent_val(config.sp_solvent)
            if config.sp_solvent is not None
            else direct_opt_solv_norm
        )
        if config.sp_solvent is not None and not sp_refinement_active:
            logger.warning(
                "sp_solvent='%s' was specified without sp_refinement_method/sp_refinement_basis; ignoring sp_solvent.",
                config.sp_solvent,
            )
        if sp_refinement_active:
            sp_grid = "tight" if config.dft_grid_preset == "tight" else "balanced"
            logger.info(
                f"Direct Single-Point refinement (Opt // SP): evaluating {len(conformer_results)} conformer(s) "
                f"at {config.sp_refinement_method.upper()}/{config.sp_refinement_basis} (grid: {sp_grid})..."
            )
            sp_tasks = [
                {
                    "xyz_block": c.xyz_optimized or c.xyz_initial,
                    "conf_id": c.conf_id,
                    "charge": c.formal_charge if c.formal_charge is not None else 0,
                    "multiplicity": c.spin_multiplicity if c.spin_multiplicity is not None else 1,
                    "method": config.sp_refinement_method,
                    "basis": config.sp_refinement_basis,
                    "sp_only": True,
                    "solvent": sp_solvent_eff,
                    "calc_frequencies": False,
                    "smiles_label": f"{c.display_name}_sp",
                    "temperature_k": config.temperature_k,
                    "allow_method_fallback": config.allow_method_fallback,
                    "dft_grid_preset": sp_grid,
                    "geom_maxiter": config.geom_maxiter,
                }
                for c in conformer_results
            ]
            sp_outs, sp_workers = _load_or_run_dft_stage(
                stage="direct_sp_refine",
                task_kwargs_list=sp_tasks,
                output_dir=output_dir,
                config=config,
                basis_for_setup=config.sp_refinement_basis,
                progress_label="SP Refinement",
                desc="Psi4 SP Refine",
            )
            max_workers_used = max(max_workers_used, sp_workers)
            conformer_results, sp_outs, fb_dsp = _filter_partial_pcm_fallbacks(
                conformer_results, sp_outs, sp_solvent_eff, "direct_sp_refine"
            )
            if fb_dsp:
                solvent_fallback_occurred = True
            refined_direct: List[ConformerResult] = []
            dropped_direct: List[str] = []
            for c, sp_out in zip(conformer_results, sp_outs):
                if sp_out is not None:
                    effective_method_used = sp_out.get("method_used", config.sp_refinement_method)
                    if sp_out.get("method_fallback_occurred"):
                        method_fallback_occurred = True
                    if sp_out.get("solvent_fallback_occurred"):
                        solvent_fallback_occurred = True
                    old_e = c.dft_energy_hartree
                    new_e = sp_out["energy_hartree"]
                    if old_e is not None and new_e is not None:
                        shift = new_e - old_e
                        if c.gibbs_hartree is not None:
                            c.gibbs_hartree += shift
                        if c.enthalpy_hartree is not None:
                            if _normalize_solvent_val(sp_solvent_eff) != direct_opt_solv_norm:
                                c.enthalpy_hartree = None
                            else:
                                c.enthalpy_hartree += shift
                    c.dft_energy_hartree = new_e
                    c.dft_energy_kcalmol = sp_out["energy_kcalmol"]
                    c.dft_energy_ev = sp_out["energy_ev"]
                    if sp_out.get("dipole_debye") is not None:
                        c.dipole_debye = sp_out.get("dipole_debye")
                    if sp_out.get("homo_ev") is not None:
                        c.homo_ev = sp_out.get("homo_ev")
                    if sp_out.get("lumo_ev") is not None:
                        c.lumo_ev = sp_out.get("lumo_ev")
                    if sp_out.get("gap_ev") is not None:
                        c.gap_ev = sp_out.get("gap_ev")
                    if sp_out.get("spin_s2") is not None:
                        c.spin_s2 = sp_out.get("spin_s2")
                    refined_direct.append(c)
                else:
                    dropped_direct.append(c.display_name)
            if refined_direct:
                if dropped_direct:
                    logger.warning(
                        "Direct Single-Point refinement failed for %s; excluding to avoid mixing "
                        "raw Hartree energies from different levels of theory.",
                        dropped_direct,
                    )
                conformer_results = refined_direct
                opt_method_record = opt_method_used
                opt_basis_used = config.psi4_basis
                effective_basis_used = config.sp_refinement_basis
            else:
                sp_refinement_active = False

        # Re-evaluate is_isomeric_set on successfully calculated conformers
        calc_sigs = []
        for c_res in conformer_results:
            m_tmp = Chem.MolFromSmiles(c_res.smiles or raw_smiles[0])
            f_tmp = rdMolDescriptors.CalcMolFormula(Chem.AddHs(m_tmp)) if m_tmp else (c_res.smiles or "")
            calc_sigs.append((f_tmp, c_res.formal_charge, c_res.spin_multiplicity))
        is_isomeric_set = len(set(calc_sigs)) <= 1

        # 5. Relative energies & thermodynamics (only physically meaningful for isomeric sets)
        if is_isomeric_set:
            processed_confs = calculate_thermodynamics(
                conformer_results,
                temperature_k=config.temperature_k,
                energy_tol_kcalmol=config.energy_degeneracy_tol
            )
            ensemble_props = calculate_ensemble_observables(
                processed_confs,
                temperature_k=config.temperature_k
            )
        else:
            logger.info("Non-isomeric set (different formulas/charges): reporting absolute energies without Delta E / Boltzmann.")
            processed_confs = sorted(conformer_results, key=lambda c: c.conf_id)
            for c_res in processed_confs:
                c_res.delta_dft_kcalmol = None
                c_res.delta_dft_kjmol = None
                c_res.delta_gibbs_kcalmol = None
                c_res.boltzmann_pop = None
            ensemble_props = {}

        # Save XYZ files
        for c_res in processed_confs:
            save_conformer_xyz(output_dir, c_res, timestamp)

        # 6. Export Excel
        excel_path = export_results_excel(output_dir, processed_confs, timestamp)

        best_conf = processed_confs[0]
        worst_conf = processed_confs[-1]
        min_e_conf = min(processed_confs, key=lambda c: c.dft_energy_hartree)
        max_e_conf = max(processed_confs, key=lambda c: c.dft_energy_hartree)
        elapsed = time.time() - start_time
        has_freqs = any(c.gibbs_hartree is not None for c in processed_confs)

        rep_smiles = best_conf.smiles or raw_smiles[0]
        rep_charge = best_conf.formal_charge if best_conf.formal_charge is not None else 0
        rep_mult = best_conf.spin_multiplicity if best_conf.spin_multiplicity is not None else 1

        effective_solvent = sp_solvent_eff if sp_refinement_active else direct_opt_solv_norm
        if solvent_fallback_occurred:
            logger.warning(
                "PCMSolver failed on at least one conformer in direct mode; gas-phase fallback occurred "
                "(recorded as solvent_fallback_occurred=true)."
            )

        res = CalculationResult(
            smiles=rep_smiles,
            formal_charge=rep_charge,
            spin_multiplicity=rep_mult,
            method=effective_method_used,
            basis=effective_basis_used,
            force_field=effective_ff,
            solvent=effective_solvent,
            used_xtb=xtb_used,
            xtb_method=xtb_method_used,
            total_generated=len(target_entries),
            unique_ff=len(prepared_confs),
            calculated_dft=len(conformer_results),
            unique_dft=len(processed_confs),
            min_energy_hartree=min_e_conf.dft_energy_hartree,
            min_energy_kcalmol=min_e_conf.dft_energy_kcalmol,
            min_energy_ev=min_e_conf.dft_energy_ev,
            max_energy_hartree=max_e_conf.dft_energy_hartree,
            max_energy_kcalmol=max_e_conf.dft_energy_kcalmol,
            max_energy_ev=max_e_conf.dft_energy_ev,
            has_frequencies=has_freqs,
            best_xyz_optimized=best_conf.xyz_optimized,
            best_output_path=best_conf.output_path,
            worst_xyz_optimized=worst_conf.xyz_optimized,
            worst_output_path=worst_conf.output_path,
            ensemble_dipole_debye=ensemble_props.get("ensemble_dipole_debye"),
            ensemble_homo_ev=ensemble_props.get("ensemble_homo_ev"),
            ensemble_lumo_ev=ensemble_props.get("ensemble_lumo_ev"),
            ensemble_gap_ev=ensemble_props.get("ensemble_gap_ev"),
            conformational_entropy_cal_mol_k=ensemble_props.get("conformational_entropy_cal_mol_k"),
            conformational_free_energy_kcalmol=ensemble_props.get("conformational_free_energy_kcalmol"),
            conformational_entropy_term_kcalmol=ensemble_props.get("conformational_entropy_term_kcalmol"),
            conformational_gibbs_total_kcalmol=ensemble_props.get("conformational_gibbs_total_kcalmol"),
            conformers=processed_confs,
            elapsed_time=elapsed,
            output_dir=output_dir,
            excel_path=excel_path,
            calculation_mode="direct",
            is_isomeric_set=is_isomeric_set,
            temperature_k=config.temperature_k,
            requested_method=config.psi4_method,
            method_fallback_occurred=method_fallback_occurred,
            random_seed=config.random_seed,
            opt_method=opt_method_record,
            opt_basis=opt_basis_used,
            opt_solvent=config.solvent if sp_refinement_active else None,
            sp_solvent=sp_solvent_eff if sp_refinement_active else None,
            solvent_fallback_occurred=solvent_fallback_occurred,
            n_workers_used=max_workers_used,
            dft_grid_preset=config.dft_grid_preset,
        )

        _export_fair_and_json(
            output_dir=output_dir,
            processed_confs=processed_confs,
            res=res,
            config=config,
            best_conf=best_conf,
            charge=rep_charge,
            multiplicity=rep_mult,
            timestamp=timestamp
        )

        logger.info("=" * 65)
        logger.info(f"Direct calculation completed in {elapsed:.2f} seconds!")
        logger.info(f"Lowest observed energy: {res.min_energy_hartree:.6f} Eh ({res.min_energy_kcalmol:.2f} kcal/mol)")
        logger.info("=" * 65)

        return res

    finally:
        close_psi4()
        cleanup_psi4_residual_files(output_dir)
        cleanup_psi4_residual_files(os.getcwd())
        scratch_dir = os.path.join(output_dir, "scratch")
        if os.path.isdir(scratch_dir):
            shutil.rmtree(scratch_dir, ignore_errors=True)
        close_run_logger(log_handler)
