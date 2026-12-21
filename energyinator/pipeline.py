import os
import json
import time
import logging
from datetime import datetime
from typing import List, Tuple
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from energyinator.config import CalculationConfig
from energyinator.models import ConformerResult, CalculationResult
from energyinator.conformers import (
    prepare_molecule,
    generate_conformers_rdkit,
    optimize_force_field,
    filter_conformers,
    deduplicate_post_dft,
    embed_single_conformer,
    compute_single_ff_energy
)
from energyinator.quantum import setup_psi4, close_psi4, run_psi4_calculation, cleanup_psi4_residual_files
from energyinator.analysis import calculate_thermodynamics, calculate_ensemble_observables
from energyinator.export_chem import (
    generate_orca_input,
    generate_gaussian_input,
    generate_multi_xyz_trajectory,
    generate_run_recipe
)
from energyinator.io import setup_run_logger, close_run_logger, save_conformer_xyz, export_results_excel

logger = logging.getLogger("energyinator")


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
            method=config.psi4_method,
            basis=config.psi4_basis,
            solvent=config.solvent,
            charge=charge,
            multiplicity=multiplicity,
            nprocs=config.psi4_threads
        )
        with open(os.path.join(output_dir, "orca_min_energy.inp"), "w", encoding="utf-8") as f:
            f.write(orca_str)

        gau_str = generate_gaussian_input(
            best_conf,
            method=config.psi4_method,
            basis=config.psi4_basis,
            solvent=config.solvent,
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
        )

        # 4. Classical Force Field optimization (MMFF94 / UFF)
        ff_results, effective_ff = optimize_force_field(mol, initial_ids, force_field=config.force_field)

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
                    threads=config.psi4_threads
                )
                if xtb_refined:
                    xtb_used = True
                    xtb_method_used = config.xtb_method.upper()
                    confs_for_dft = xtb_refined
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

        # 6. Setup Psi4
        scratch_dir = os.path.join(output_dir, "scratch")
        setup_psi4(
            memory=config.psi4_memory,
            threads=config.psi4_threads,
            basis=config.psi4_basis,
            log_file=os.path.join(output_dir, "psi4_output.dat"),
            scratch_dir=scratch_dir
        )

        # 7. Quantum calculations
        smiles_clean = Chem.MolToSmiles(Chem.RemoveHs(mol))
        calc_type_desc = "Single-Point" if config.sp_only else "Optimization"
        logger.info(
            f"Starting Psi4 quantum calculations ({calc_type_desc}) on {len(confs_for_dft)} conformers "
            f"[Method: {config.psi4_method}, Basis: {config.psi4_basis}]..."
        )

        conformer_results = []
        effective_method_used = config.psi4_method
        method_fallback_occurred = False
        total_selected = len(confs_for_dft)

        for idx, c_in in enumerate(tqdm(confs_for_dft, desc="Psi4 Quantum", unit="conf"), 1):
            conf_id = c_in.conf_id
            logger.info(f"DFT progress: [{idx}/{total_selected}] Conformer {conf_id} ({idx}/{total_selected})...")
            xyz_block = c_in.xyz_optimized or c_in.xyz_initial

            calc_out = run_psi4_calculation(
                xyz_block=xyz_block,
                conf_id=conf_id,
                charge=charge,
                multiplicity=multiplicity,
                method=config.psi4_method,
                basis=config.psi4_basis,
                sp_only=config.sp_only,
                solvent=config.solvent,
                calc_frequencies=False,
                smiles_label=smiles_clean,
                temperature_k=config.temperature_k,
                allow_method_fallback=config.allow_method_fallback,
            )

            if calc_out is not None:
                effective_method_used = calc_out.get("method_used", config.psi4_method)
                if calc_out.get("method_fallback_occurred"):
                    method_fallback_occurred = True
                c_res = ConformerResult(
                    conf_id=conf_id,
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

        # 9. Optional Vibrational Frequencies & Gibbs free energy on top conformers
        if config.calc_frequencies and not config.sp_only:
            n_freq = min(max(1, config.freq_top_n), len(unique_confs))
            logger.info(f"Calculating vibrational frequencies and thermal corrections for top {n_freq} conformer(s)...")
            for i in range(n_freq):
                c = unique_confs[i]
                freq_out = run_psi4_calculation(
                    xyz_block=c.xyz_optimized,
                    conf_id=c.conf_id,
                    charge=charge,
                    multiplicity=multiplicity,
                    method=effective_method_used,
                    basis=config.psi4_basis,
                    sp_only=False,
                    solvent=config.solvent,
                    calc_frequencies=True,
                    smiles_label=f"{smiles_clean}_freq",
                    temperature_k=config.temperature_k,
                    allow_method_fallback=config.allow_method_fallback,
                    skip_opt=True,
                )
                if freq_out:
                    c.gibbs_hartree = freq_out.get("gibbs_hartree")
                    c.zpve_hartree = freq_out.get("zpve_hartree")
                    c.enthalpy_hartree = freq_out.get("enthalpy_hartree")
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
        elapsed = time.time() - start_time

        has_freqs = any(c.gibbs_hartree is not None for c in processed_confs)

        res = CalculationResult(
            smiles=config.smiles,
            formal_charge=charge,
            spin_multiplicity=multiplicity,
            method=effective_method_used,
            basis=config.psi4_basis,
            force_field=effective_ff,
            solvent=config.solvent,
            used_xtb=xtb_used,
            xtb_method=xtb_method_used,
            total_generated=len(initial_ids),
            unique_ff=len(selected_confs),
            calculated_dft=len(conformer_results),
            unique_dft=len(processed_confs),
            min_energy_hartree=best_conf.dft_energy_hartree,
            min_energy_kcalmol=best_conf.dft_energy_kcalmol,
            min_energy_ev=best_conf.dft_energy_ev,
            max_energy_hartree=worst_conf.dft_energy_hartree,
            max_energy_kcalmol=worst_conf.dft_energy_kcalmol,
            max_energy_ev=worst_conf.dft_energy_ev,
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
            from energyinator.xtb import is_xtb_available, run_xtb_calculation
            if is_xtb_available():
                logger.info("=" * 65)
                logger.info(f"  INTERMEDIATE TIER: Semiempirical GFN-xTB Refinement ({config.xtb_method.upper()})")
                logger.info("=" * 65)
                xtb_success_any = False
                for c in prepared_confs:
                    try:
                        xtb_out = run_xtb_calculation(
                            xyz_str=c.xyz_optimized or c.xyz_initial,
                            method=config.xtb_method,
                            opt=config.xtb_opt,
                            charge=c.formal_charge or 0,
                            multiplicity=c.spin_multiplicity or 1,
                            solvent=config.solvent,
                            threads=config.psi4_threads
                        )
                        c.xtb_energy_hartree = xtb_out["energy_hartree"]
                        c.xtb_energy_kcalmol = xtb_out["energy_kcalmol"]
                        c.xtb_gap_ev = xtb_out.get("gap_ev")
                        c.xtb_dipole_debye = xtb_out.get("dipole_debye")
                        if config.xtb_opt and xtb_out.get("converged"):
                            c.xyz_optimized = xtb_out["xyz_optimized"]
                        xtb_success_any = True
                    except Exception as e_xtb:
                        logger.warning(f"GFN-xTB failed for {c.display_name}: {e_xtb}. Keeping previous geometry.")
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

        # 3. Setup Psi4
        scratch_dir = os.path.join(output_dir, "scratch")
        setup_psi4(
            memory=config.psi4_memory,
            threads=config.psi4_threads,
            basis=config.psi4_basis,
            log_file=os.path.join(output_dir, "psi4_output.dat"),
            scratch_dir=scratch_dir
        )

        # 4. Quantum calculations on every specified structure (no deduplication/discarding)
        calc_type_desc = "Single-Point" if config.sp_only else "Optimization"
        logger.info(
            f"Starting Psi4 quantum calculations ({calc_type_desc}) on {len(prepared_confs)} conformer(s) "
            f"[Method: {config.psi4_method}, Basis: {config.psi4_basis}]..."
        )

        conformer_results: List[ConformerResult] = []
        effective_method_used = config.psi4_method
        method_fallback_occurred = False
        total_targets = len(prepared_confs)
        run_freqs_inline = bool(config.calc_frequencies and not config.sp_only)

        for idx, c_in in enumerate(tqdm(prepared_confs, desc="Psi4 Direct", unit="conf"), 1):
            logger.info(f"DFT progress: [{idx}/{total_targets}] {c_in.display_name} ({idx}/{total_targets})...")
            xyz_block = c_in.xyz_optimized or c_in.xyz_initial
            smi_label = c_in.smiles or raw_smiles[0]

            calc_out = run_psi4_calculation(
                xyz_block=xyz_block,
                conf_id=c_in.conf_id,
                charge=c_in.formal_charge if c_in.formal_charge is not None else 0,
                multiplicity=c_in.spin_multiplicity if c_in.spin_multiplicity is not None else 1,
                method=config.psi4_method,
                basis=config.psi4_basis,
                sp_only=config.sp_only,
                solvent=config.solvent,
                calc_frequencies=run_freqs_inline,
                smiles_label=c_in.display_name or smi_label,
                temperature_k=config.temperature_k,
                allow_method_fallback=config.allow_method_fallback,
            )

            if calc_out is not None:
                effective_method_used = calc_out.get("method_used", config.psi4_method)
                if calc_out.get("method_fallback_occurred"):
                    method_fallback_occurred = True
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

        best_conf = min(processed_confs, key=lambda c: c.dft_energy_hartree)
        worst_conf = max(processed_confs, key=lambda c: c.dft_energy_hartree)
        elapsed = time.time() - start_time
        has_freqs = any(c.gibbs_hartree is not None for c in processed_confs)

        rep_smiles = best_conf.smiles or raw_smiles[0]
        rep_charge = best_conf.formal_charge if best_conf.formal_charge is not None else 0
        rep_mult = best_conf.spin_multiplicity if best_conf.spin_multiplicity is not None else 1

        res = CalculationResult(
            smiles=rep_smiles,
            formal_charge=rep_charge,
            spin_multiplicity=rep_mult,
            method=effective_method_used,
            basis=config.psi4_basis,
            force_field=effective_ff,
            solvent=config.solvent,
            used_xtb=xtb_used,
            xtb_method=xtb_method_used,
            total_generated=len(target_entries),
            unique_ff=len(prepared_confs),
            calculated_dft=len(conformer_results),
            unique_dft=len(processed_confs),
            min_energy_hartree=best_conf.dft_energy_hartree,
            min_energy_kcalmol=best_conf.dft_energy_kcalmol,
            min_energy_ev=best_conf.dft_energy_ev,
            max_energy_hartree=worst_conf.dft_energy_hartree,
            max_energy_kcalmol=worst_conf.dft_energy_kcalmol,
            max_energy_ev=worst_conf.dft_energy_ev,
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
        close_run_logger(log_handler)
