import os
import sys
import json
import argparse
import logging
from energyinator.config import CalculationConfig
from energyinator.conformers import parse_smiles_list
from energyinator.pipeline import run_pipeline
from energyinator.resources import default_physical_cores

# Ensure console streams never crash with UnicodeEncodeError on Windows cp1252
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            try:
                _stream.reconfigure(errors="replace")
            except Exception:
                pass

# Initialize console logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)


def parse_args():
    parser = argparse.ArgumentParser(
        prog="energyinator",
        description="Energyinator: Hybrid framework for conformational sampling and quantum chemistry (RDKit + xTB + Psi4)."
    )
    parser.add_argument(
        "smiles",
        nargs="?",
        default=None,
        help="SMILES string of the target molecule (prompted interactively if omitted)."
    )
    parser.add_argument(
        "-f", "--input-file",
        type=str,
        default=None,
        help="File containing a list of SMILES strings for batch processing (one SMILES per line)."
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Directly compute energies of the specified SMILES/conformers without exploratory conformational search."
    )
    parser.add_argument(
        "--direct-list-file",
        type=str,
        default=None,
        help="JSON or text file (.smi/.txt) containing specific conformers (SMILES and optional labels) for direct mode."
    )
    parser.add_argument(
        "--no-ff-opt",
        action="store_true",
        help="In direct mode, skip Force Field pre-relaxation (perform initial 3D embedding only)."
    )
    parser.add_argument(
        "-n", "--n-conformers",
        type=int,
        default=50,
        help="Number of initial conformers to generate with ETKDGv3 (default: 50)."
    )
    parser.add_argument(
        "-r", "--rmsd-threshold",
        type=float,
        default=0.2,
        help="RMSD threshold (in Å) for classical duplicate filtering (default: 0.2)."
    )
    parser.add_argument(
        "--post-dft-rmsd",
        type=float,
        default=0.15,
        help="Post-DFT RMSD threshold (in Å) to deduplicate collapsed conformers (default: 0.15)."
    )
    parser.add_argument(
        "--ff",
        type=str,
        choices=["mmff94", "mmff94s", "uff"],
        default="mmff94",
        help="Classical force field for pre-relaxation (default: mmff94)."
    )
    parser.add_argument(
        "-w", "--energy-window",
        type=float,
        default=10.0,
        help="FF energy window in kcal/mol: discard high-strain conformers before Psi4 (default: 10.0, 0 to disable)."
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Maximum number of unique conformers to evaluate with Psi4 (default: all within the window)."
    )
    parser.add_argument(
        "--use-xtb",
        action="store_true",
        help="Enable the intermediate semiempirical GFN-xTB tier before ab initio DFT calculations."
    )
    parser.add_argument(
        "--xtb-method",
        type=str,
        default="gfn2",
        choices=["gfn2", "gfn1", "gfnff"],
        help="Semiempirical xTB method (default: gfn2; options: gfn1, gfnff)."
    )
    parser.add_argument(
        "--xtb-sp",
        action="store_true",
        help="Run single-point xTB instead of geometry optimization."
    )
    parser.add_argument(
        "--xtb-window",
        type=float,
        default=6.0,
        help="xTB energy window in kcal/mol to filter conformers before Psi4 (default: 6.0)."
    )
    parser.add_argument(
        "--xtb-top-n",
        type=int,
        default=None,
        help="Maximum number of xTB conformers to forward to Psi4."
    )
    parser.add_argument(
        "-m", "--method",
        type=str,
        default="b3lyp",
        help="Quantum mechanical DFT / ab-initio method for Psi4 (default: b3lyp; options: wb97x-d, pbe, hf, mp2, etc.)."
    )
    parser.add_argument(
        "-b", "--basis",
        type=str,
        default="6-31G(d)",
        help="Basis set for Psi4 quantum calculations (default: 6-31G(d))."
    )
    parser.add_argument(
        "--solvent",
        type=str,
        default=None,
        help="Implicit solvent (PCM model, e.g., water, chloroform, dmso, methanol, toluene)."
    )
    parser.add_argument(
        "--sp-solvent",
        type=str,
        default=None,
        help="Optional implicit solvent override for Opt // SP refinement (enables gas-phase Opt // IEFPCM SP)."
    )
    parser.add_argument(
        "--frequencies",
        action="store_true",
        help="Compute vibrational frequencies and thermal corrections (Gibbs, ZPVE, Entropy) on the ground state."
    )
    default_threads = default_physical_cores()
    parser.add_argument(
        "-t", "--threads",
        type=int,
        default=default_threads,
        help=f"Number of CPU threads for parallel calculations (default: {default_threads}, physical cores)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel conformer workers (default: auto based on physical cores & RAM; 1 for sequential)."
    )
    parser.add_argument(
        "--grid-preset",
        type=str,
        choices=["fast", "balanced", "tight"],
        default="balanced",
        help="DFT integration grid and geometry convergence preset (default: balanced)."
    )
    parser.add_argument(
        "--geom-maxiter",
        type=int,
        default=50,
        help="Maximum geometry optimization iterations per conformer (default: 50)."
    )
    parser.add_argument(
        "--sp-method",
        type=str,
        default=None,
        help="Optional high-level DFT method for single-point energy refinement after geometry optimization (Opt // SP)."
    )
    parser.add_argument(
        "--sp-basis",
        type=str,
        default=None,
        help="Basis set for optional single-point energy refinement (Opt // SP)."
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable per-conformer checkpoint/resume inside output_dir/checkpoints."
    )
    parser.add_argument(
        "--freq-top-n",
        type=int,
        default=1,
        help="Number of lowest-energy conformers for harmonic frequency calculations (0 for all unique conformers)."
    )
    parser.add_argument(
        "--memory",
        type=str,
        default="8 GB",
        help="Maximum RAM allocated to Psi4 (default: '8 GB')."
    )
    parser.add_argument(
        "--sp-only",
        action="store_true",
        help="Run single-point calculation only instead of full geometry optimization."
    )
    parser.add_argument(
        "--charge",
        type=int,
        default=None,
        help="Override formal molecular charge (auto-detected by RDKit if omitted)."
    )
    parser.add_argument(
        "--multiplicity",
        type=int,
        default=None,
        help="Override spin multiplicity (auto-detected if omitted)."
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=298.15,
        help="Temperature in Kelvin for the Boltzmann distribution (default: 298.15 K)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible RDKit conformer generation (default: 42)."
    )
    parser.add_argument(
        "--strict-method",
        action="store_true",
        help="Disable automatic functional fallback if an external dispersion program (e.g., dftd3) is missing."
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default=None,
        help="Custom output directory for generated files."
    )
    return parser.parse_args()


def print_summary(res):
    print("\n" + "=" * 65)
    if getattr(res, "calculation_mode", "search") == "direct":
        print(f"DIRECT ENERGY CALCULATION RESULTS ({res.calculated_dft} conformers)")
    else:
        print(f"QUANTUM OPTIMIZATION RESULTS FOR: {res.smiles}")
    print("=" * 65)
    print(f"State: Charge = {res.formal_charge}, Spin Multiplicity = {res.spin_multiplicity}")
    print(f"Level of theory: {res.method.upper()} / {res.basis}")
    if getattr(res, "opt_method", None) and getattr(res, "opt_basis", None):
        print(f"Geometry opt level: {res.opt_method.upper()} / {res.opt_basis} (Opt // SP)")
    opt_solv = getattr(res, "opt_solvent", None)
    sp_solv = getattr(res, "sp_solvent", None)
    if opt_solv or sp_solv:
        if sp_solv and sp_solv != opt_solv:
            print(f"Solvation (PCM): Opt={opt_solv or 'gas'} // SP={sp_solv}")
        elif res.solvent:
            print(f"Solvation (PCM): {res.solvent.capitalize()}")
    elif res.solvent:
        print(f"Solvation (PCM): {res.solvent.capitalize()}")
    if getattr(res, "solvent_fallback_occurred", False):
        print("WARNING: PCMSolver failed on at least one conformer (gas-phase fallback occurred).")
    if res.spin_multiplicity > 1 and res.conformers and getattr(res.conformers[0], "spin_s2", None) is not None:
        print(f"Ground-state <S^2>: {res.conformers[0].spin_s2:.6f}")
    print(f"Force field: {res.force_field.upper()}")
    if getattr(res, "calculation_mode", "search") == "direct":
        print(f"Requested conformers: {res.total_generated} | Calculated DFT: {res.calculated_dft}")
        print("-" * 65)
        for c in res.conformers:
            d_e_txt = f" | Delta E = {c.delta_dft_kcalmol:.2f} kcal/mol" if c.delta_dft_kcalmol is not None else ""
            pop_txt = f" | Pop = {c.boltzmann_pop:.1f}%" if c.boltzmann_pop is not None else ""
            print(f"  {c.display_name} ({c.smiles or res.smiles}): {c.dft_energy_hartree:.6f} Eh ({c.dft_energy_kcalmol:.2f} kcal/mol){d_e_txt}{pop_txt}")
    else:
        print(f"Generated conformers: {res.total_generated} | FF filtered: {res.unique_ff} | DFT calculated: {res.calculated_dft} | DFT unique: {res.unique_dft}")
    print("-" * 65)
    print(f"LOWEST energy (Global minimum):   {res.min_energy_hartree:.6f} Hartree")
    print(f"                             --> {res.min_energy_kcalmol:.2f} kcal/mol")
    print(f"                             --> {res.min_energy_ev:.2f} eV")
    print(f"Minimum geometry saved to:        {res.best_output_path}")
    print("-" * 65)
    print(f"HIGHEST energy:                   {res.max_energy_hartree:.6f} Hartree")
    print(f"                             --> {res.max_energy_kcalmol:.2f} kcal/mol")
    print(f"                             --> {res.max_energy_ev:.2f} eV")
    print(f"Delta E max-min:                  {res.max_energy_kcalmol - res.min_energy_kcalmol:.2f} kcal/mol")
    print("-" * 65)
    if res.excel_path:
        print(f"Complete Excel report:            {res.excel_path}")
    print(f"Total elapsed time:               {res.elapsed_time:.2f} seconds")
    print("=" * 65 + "\n")


def _load_direct_entries_from_file(filepath: str):
    """Loads direct-mode SMILES/label entries from a JSON or text (.smi/.txt) file."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File '{filepath}' not found.")
    if filepath.lower().endswith(".json"):
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        entries = []
        for item in raw:
            if isinstance(item, dict) and item.get("smiles"):
                entries.append((str(item["smiles"]).strip(), str(item.get("label", "")).strip()))
            elif isinstance(item, str) and item.strip():
                entries.append((item.strip(), ""))
        return entries, []
    with open(filepath, "r", encoding="utf-8") as f:
        return parse_smiles_list(f.read())


def main():
    args = parse_args()

    # Direct Conformer Energy mode (single SMILES or explicit list of conformers)
    if args.direct or args.direct_list_file:
        smiles_list = []
        labels_list = []

        source_file = args.direct_list_file or args.input_file
        if source_file:
            try:
                valid_entries, invalid_lines = _load_direct_entries_from_file(source_file)
            except Exception as e:
                print(f"Error reading conformer list: {e}")
                sys.exit(1)
            if invalid_lines:
                print(f"Warning: {len(invalid_lines)} invalid line(s) ignored in the list.")
            smiles_list = [s for s, _ in valid_entries]
            labels_list = [lbl for _, lbl in valid_entries]
        else:
            smiles = args.smiles
            if not smiles:
                smiles = input("Enter the SMILES string of the conformer: ").strip()
            if smiles:
                smiles_list = [smiles]
                labels_list = [""]

        if not smiles_list:
            print("Error: No valid SMILES provided for direct calculation.")
            sys.exit(1)

        config = CalculationConfig(
            smiles=smiles_list[0],
            calculation_mode="direct",
            target_smiles_list=smiles_list,
            target_labels=labels_list,
            pre_optimize_ff=not args.no_ff_opt,
            force_field=args.ff,
            use_xtb=args.use_xtb,
            xtb_method=args.xtb_method,
            xtb_opt=not args.xtb_sp,
            psi4_memory=args.memory,
            psi4_threads=args.threads,
            n_workers=args.workers,
            psi4_method=args.method,
            psi4_basis=args.basis,
            dft_grid_preset=args.grid_preset,
            geom_maxiter=args.geom_maxiter,
            sp_refinement_method=args.sp_method,
            sp_refinement_basis=args.sp_basis,
            enable_checkpoint=not args.no_checkpoint,
            sp_only=args.sp_only,
            solvent=args.solvent,
            sp_solvent=args.sp_solvent,
            calc_frequencies=args.frequencies,
            charge=args.charge,
            multiplicity=args.multiplicity,
            temperature_k=args.temp,
            random_seed=args.seed,
            allow_method_fallback=not args.strict_method,
            output_dir=args.output_dir
        )
        try:
            res = run_pipeline(config)
            print_summary(res)
        except Exception as e:
            print(f"\nError during direct calculation: {e}")
            sys.exit(1)
        return

    # Process batch file if specified
    if args.input_file:
        if not os.path.isfile(args.input_file):
            print(f"Error: File '{args.input_file}' not found.")
            sys.exit(1)
        with open(args.input_file, "r", encoding="utf-8") as f:
            smiles_list = [line.strip() for line in f if line.strip() and not line.startswith("#")]

        print(f"Starting batch processing for {len(smiles_list)} molecules...")
        for idx, smi in enumerate(smiles_list, 1):
            print(f"\n[{idx}/{len(smiles_list)}] Processing SMILES: {smi}")
            mol_output_dir = os.path.join(args.output_dir, f"mol_{idx:03d}") if args.output_dir else None
            config = CalculationConfig(
                smiles=smi,
                n_conformers=args.n_conformers,
                rmsd_threshold=args.rmsd_threshold,
                post_dft_rmsd=args.post_dft_rmsd,
                force_field=args.ff,
                ff_energy_window=args.energy_window if args.energy_window > 0 else None,
                top_n=args.top_n,
                use_xtb=args.use_xtb,
                xtb_method=args.xtb_method,
                xtb_opt=not args.xtb_sp,
                xtb_energy_window=args.xtb_window if args.xtb_window > 0 else None,
                xtb_top_n=args.xtb_top_n,
                psi4_memory=args.memory,
                psi4_threads=args.threads,
                n_workers=args.workers,
                psi4_method=args.method,
                psi4_basis=args.basis,
                dft_grid_preset=args.grid_preset,
                geom_maxiter=args.geom_maxiter,
                sp_refinement_method=args.sp_method,
                sp_refinement_basis=args.sp_basis,
                enable_checkpoint=not args.no_checkpoint,
                sp_only=args.sp_only,
                solvent=args.solvent,
                sp_solvent=args.sp_solvent,
                calc_frequencies=args.frequencies,
                freq_top_n=args.freq_top_n,
                charge=args.charge,
                multiplicity=args.multiplicity,
                temperature_k=args.temp,
                random_seed=args.seed,
                allow_method_fallback=not args.strict_method,
                output_dir=mol_output_dir
            )
            try:
                res = run_pipeline(config)
                print_summary(res)
            except Exception as e:
                print(f"Error while processing {smi}: {e}")
        return

    # Single molecule run
    smiles = args.smiles
    if not smiles:
        smiles = input("Enter the SMILES string of the molecule: ").strip()
        if not smiles:
            print("Error: No SMILES string provided.")
            sys.exit(1)

    config = CalculationConfig(
        smiles=smiles,
        n_conformers=args.n_conformers,
        rmsd_threshold=args.rmsd_threshold,
        post_dft_rmsd=args.post_dft_rmsd,
        force_field=args.ff,
        ff_energy_window=args.energy_window if args.energy_window > 0 else None,
        top_n=args.top_n,
        use_xtb=args.use_xtb,
        xtb_method=args.xtb_method,
        xtb_opt=not args.xtb_sp,
        xtb_energy_window=args.xtb_window if args.xtb_window > 0 else None,
        xtb_top_n=args.xtb_top_n,
        psi4_memory=args.memory,
        psi4_threads=args.threads,
        n_workers=args.workers,
        psi4_method=args.method,
        psi4_basis=args.basis,
        dft_grid_preset=args.grid_preset,
        geom_maxiter=args.geom_maxiter,
        sp_refinement_method=args.sp_method,
        sp_refinement_basis=args.sp_basis,
        enable_checkpoint=not args.no_checkpoint,
        sp_only=args.sp_only,
        solvent=args.solvent,
        sp_solvent=args.sp_solvent,
        calc_frequencies=args.frequencies,
        freq_top_n=args.freq_top_n,
        charge=args.charge,
        multiplicity=args.multiplicity,
        temperature_k=args.temp,
        random_seed=args.seed,
        allow_method_fallback=not args.strict_method,
        output_dir=args.output_dir
    )

    try:
        res = run_pipeline(config)
        print_summary(res)
    except Exception as e:
        print(f"\nError during calculation: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
