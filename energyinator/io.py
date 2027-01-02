import os
import logging
import pandas as pd
from typing import List
from energyinator.models import ConformerResult

logger = logging.getLogger("energyinator")


def setup_run_logger(output_dir: str) -> logging.FileHandler:
    """Configures logging to record execution details inside the specific run directory."""
    log_file = os.path.join(output_dir, "run.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    file_handler.setFormatter(file_formatter)

    root_logger = logging.getLogger("energyinator")
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    return file_handler


def close_run_logger(file_handler: logging.FileHandler):
    """Closes and removes file handler from logger (vital on Windows to release file locks)."""
    if file_handler:
        root_logger = logging.getLogger("energyinator")
        try:
            file_handler.flush()
            file_handler.close()
            root_logger.removeHandler(file_handler)
        except Exception:
            pass


def save_conformer_xyz(output_dir: str, conf: ConformerResult, timestamp: str) -> str:
    """Saves the optimized 3D geometry of a conformer to an XYZ file."""
    filename = f"optimized_geom_{timestamp}_{conf.conf_id}.xyz"
    filepath = os.path.join(output_dir, filename)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write((conf.xyz_optimized or conf.xyz_initial or "").strip() + "\n")

    conf.output_path = filepath
    return filepath


def export_results_excel(output_dir: str, conformers: List[ConformerResult], timestamp: str) -> str:
    """Generates a well-formatted Excel spreadsheet summarizing thermodynamic and structural data."""
    rows = []
    has_gibbs = any(c.gibbs_hartree is not None for c in conformers)
    has_freqs = any(c.n_imaginary_freqs is not None for c in conformers)
    has_identity = any(getattr(c, "label", None) or getattr(c, "smiles", None) for c in conformers)

    for c in conformers:
        xyz_name = os.path.basename(c.output_path) if c.output_path else ""
        row = {
            "Conformer_ID": c.conf_id,
        }
        if has_identity:
            row["Label"] = c.display_name
            row["SMILES"] = c.smiles or ""
            if c.formal_charge is not None:
                row["Charge"] = c.formal_charge
            if c.spin_multiplicity is not None:
                row["Multiplicity"] = c.spin_multiplicity

        row.update({
            "Degeneracy": c.degeneracy,
            "Collapsed_Duplicates": getattr(c, "collapsed_count", 1),
            "Energy_Hartree": c.dft_energy_hartree,
            "Energy_kcalmol": c.dft_energy_kcalmol,
            "Energy_eV": c.dft_energy_ev,
            "Delta_E_kcalmol": c.delta_dft_kcalmol,
            "Delta_E_kJmol": c.delta_dft_kjmol,
            "Boltzmann_Pop_%": c.boltzmann_pop
        })

        if has_gibbs:
            row["Gibbs_Hartree"] = c.gibbs_hartree
            row["Delta_G_kcalmol"] = c.delta_gibbs_kcalmol
            row["ZPVE_Hartree"] = c.zpve_hartree
            row["Entropy_cal_mol_K"] = c.entropy_cal_mol_k

        if has_gibbs or has_freqs:
            row["Imaginary_Freqs"] = c.n_imaginary_freqs
            row["Lowest_Freq_cm-1"] = c.lowest_freq_cm1
            row["Is_True_Minimum"] = c.is_true_minimum

        row.update({
            "Dipole_Debye": c.dipole_debye,
            "HOMO_eV": c.homo_ev,
            "LUMO_eV": c.lumo_ev,
            "Gap_eV": c.gap_ev,
            "Spin_S2": getattr(c, "spin_s2", None),
            "FF_Energy_kcalmol": c.ff_energy,
            "Delta_FF_kcalmol": c.delta_ff_kcalmol,
            "XYZ_File": xyz_name
        })
        rows.append(row)

    df = pd.DataFrame(rows)
    if "Spin_S2" in df.columns and df["Spin_S2"].isna().all():
        df = df.drop(columns=["Spin_S2"])
    # Sort by Delta G when available for all conformers (matching calculate_thermodynamics), else Delta E
    if "Delta_G_kcalmol" in df.columns and not df.empty and df["Delta_G_kcalmol"].notna().all():
        df = df.sort_values(by="Delta_G_kcalmol", ascending=True)
    elif "Delta_E_kcalmol" in df.columns and not df.empty and df["Delta_E_kcalmol"].notna().any():
        df = df.sort_values(by="Delta_E_kcalmol", ascending=True)

    excel_path = os.path.join(output_dir, f"conformers_energies_{timestamp}.xlsx")
    df.to_excel(excel_path, index=False)
    logger.info(f"Excel report exported successfully to: {excel_path}")
    return excel_path
