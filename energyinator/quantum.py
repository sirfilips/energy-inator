import logging
import os
import tempfile
import glob
import shutil
import numpy as np
try:
    import psi4
except ImportError:
    psi4 = None
from typing import Dict, Any, Optional, Tuple

from energyinator.constants import (
    HARTREE_TO_KCALMOL,
    HARTREE_TO_CALMOL,
    HARTREE_TO_EV,
    HARTREE_TO_KJMOL,
    BOHR_TO_ANGSTROM,
    AU_TO_DEBYE,
)

logger = logging.getLogger("energyinator")


def _require_psi4():
    """Returns the imported psi4 module or raises an actionable ImportError."""
    if psi4 is None:
        raise ImportError(
            "Psi4 is required for quantum chemistry calculations. "
            "Install via `mamba env create -f environment.yml` or run inside Docker."
        )
    return psi4


# Solvents supported by Psi4 PCM
SOLVENT_MAP = {
    "water": "Water",
    "h2o": "Water",
    "chloroform": "Chloroform",
    "dmso": "Dimethylsulfoxide",
    "methanol": "Methanol",
    "toluene": "Toluene",
    "acetonitrile": "Acetonitrile",
    "dcm": "Dichloromethane",
    "dichloromethane": "Dichloromethane",
    "thf": "Tetrahydrofuran",
    "ethanol": "Ethanol"
}

# DFT integration grid and geometry convergence presets
DFT_GRID_PRESETS = {
    "fast": {
        "dft_radial_points": 50,
        "dft_spherical_points": 194,
        "dft_pruning_scheme": "robust",
        "g_convergence": "gau_loose",
    },
    "balanced": {
        "dft_radial_points": 75,
        "dft_spherical_points": 302,
        "dft_pruning_scheme": "robust",
        "g_convergence": "qchem",
    },
    "tight": {
        "dft_radial_points": 75,
        "dft_spherical_points": 302,
        "dft_pruning_scheme": "none",
        "g_convergence": "gau_tight",
    },
}


def setup_psi4(
    memory: str = "8 GB",
    threads: int = 8,
    basis: str = "6-31G(d)",
    log_file: Optional[str] = None,
    scratch_dir: Optional[str] = None
):
    """Configures global Psi4 runtime settings and scratch directory."""
    _require_psi4()
    psi4.set_memory(memory)
    psi4.set_num_threads(threads)
    psi4.set_options({"basis": basis})

    # Configure dedicated scratch path to avoid polluting workspace root
    if scratch_dir:
        os.makedirs(scratch_dir, exist_ok=True)
        try:
            psi4.core.IOManager.shared_object().set_default_path(scratch_dir.replace("\\", "/"))
        except Exception as e:
            logger.debug(f"Unable to set Psi4 scratch path: {e}")

    if log_file:
        psi4.core.set_output_file(log_file, False)
    else:
        # Cross-platform safe null stream (avoids /dev/null error on Windows)
        devnull = "nul" if os.name == "nt" else "/dev/null"
        try:
            psi4.core.set_output_file(devnull, False)
        except Exception:
            try:
                psi4.core.be_quiet()
            except Exception:
                pass


def close_psi4():
    """Flushes and releases Psi4 output files and caches (important on Windows)."""
    if psi4 is None:
        return
    try:
        psi4.core.close_outfile()
    except Exception:
        pass
    try:
        psi4.core.clean()
    except Exception:
        pass
    # Restore scratch directory to persistent system temp to avoid crashes if custom scratch dir is deleted
    try:
        sys_temp = tempfile.gettempdir().replace("\\", "/")
        psi4.core.IOManager.shared_object().set_default_path(sys_temp)
    except Exception:
        pass
    # Reopen null device so subsequent calculations don't write to a closed C++ FILE* pointer
    devnull = "nul" if os.name == "nt" else "/dev/null"
    try:
        psi4.core.set_output_file(devnull, False)
    except Exception:
        pass


def cleanup_psi4_residual_files(directory: str):
    """Cleans up stray scratch files created by PCM or Psi4 in a directory."""
    patterns = ["cavity.npz", "cavity.off*", "PEDRA.OUT*", "psi.*.clean", "timer.dat"]
    for pat in patterns:
        for f in glob.glob(os.path.join(directory, pat)):
            try:
                if os.path.isfile(f):
                    os.remove(f)
            except Exception:
                pass


def _is_missing_dftd3_error(err: Exception) -> bool:
    """Returns True only when Psi4 fails due to a missing external dftd3 executable."""
    msg = str(err).lower()
    return ("dftd3" in msg) or ("s-dftd3" in msg) or ("empirical dispersion" in msg)


def configure_solvent_pcm(solvent: Optional[str]) -> Tuple[bool, bool]:
    """Configures implicit solvent model (IEFPCM) in Psi4 if requested.

    Returns:
        Tuple[bool, bool]: ``(pcm_active, pcm_failed)``.
    """
    _require_psi4()
    if not solvent or solvent.strip().lower() in ["none", "gas", "vacuum", ""]:
        psi4.set_options({"pcm": False})
        return False, False

    solv_clean = solvent.strip().lower()
    solv_name = SOLVENT_MAP.get(solv_clean, solvent.strip().capitalize())

    pcm_spec = f"""Units = Angstrom
Medium {{
  SolverType = IEFPCM
  Solvent = {solv_name}
}}
Cavity {{
  Type = GePol
  Area = 0.3
  Scaling = False
  RadiiSet = UFF
}}"""
    try:
        psi4.set_options({"pcm": True, "pcm_scf_type": "total"})
        psi4.pcm_helper(pcm_spec)
        logger.info(f"Implicit solvation model IEFPCM configured successfully for: {solv_name}")
        return True, False
    except Exception as e:
        logger.error(f"Unable to initialize PCM for solvent '{solvent}': {e}. Continuing in gas phase.")
        psi4.set_options({"pcm": False})
        return False, True


def _extract_frontier_orbitals_ev(wfn, multiplicity: int):
    """Extracts HOMO, LUMO, and HOMO-LUMO gap (eV), handling closed- and open-shell wavefunctions."""
    eps_a = wfn.epsilon_a()
    nalpha = wfn.nalpha()
    if eps_a is None or nalpha <= 0 or eps_a.dim() <= nalpha:
        return None, None, None

    homo_a = float(eps_a.get(nalpha - 1) * HARTREE_TO_EV)
    lumo_a = float(eps_a.get(nalpha) * HARTREE_TO_EV)

    homo_ev = homo_a
    lumo_ev = lumo_a

    if multiplicity > 1:
        try:
            eps_b = wfn.epsilon_b()
            nbeta = wfn.nbeta()
            if eps_b is not None:
                if nbeta > 0 and eps_b.dim() > nbeta - 1:
                    homo_b = float(eps_b.get(nbeta - 1) * HARTREE_TO_EV)
                    homo_ev = max(homo_a, homo_b)
                if eps_b.dim() > nbeta:
                    lumo_b = float(eps_b.get(nbeta) * HARTREE_TO_EV)
                    lumo_ev = min(lumo_a, lumo_b)
        except Exception as err:
            logger.debug(f"Beta orbital energies unavailable; using alpha orbitals: {err}")

    return homo_ev, lumo_ev, float(lumo_ev - homo_ev)


def _compute_uhf_spin_s2(wfn, spin_s2_ideal: float) -> Optional[float]:
    """Computes <S^2> for an open-shell UHF/UKS wavefunction (variable lookup + exact analytic fallback)."""
    if wfn is None:
        return None
    for var_name in ("SCF <S^2>", "CURRENT <S^2>", "<S^2>"):
        try:
            if hasattr(wfn, "has_scalar_variable") and wfn.has_scalar_variable(var_name):
                return round(float(wfn.scalar_variable(var_name)), 6)
            if psi4 is not None and psi4.core.has_variable(var_name):
                return round(float(psi4.core.variable(var_name)), 6)
        except Exception:
            continue
    try:
        nalpha = int(wfn.nalpha())
        nbeta = int(wfn.nbeta())
        if nbeta <= 0:
            return round(float(spin_s2_ideal), 6)
        if nalpha <= 0:
            return None
        s_mat = np.asarray(wfn.S())
        ca_occ = np.asarray(wfn.Ca_subset("AO", "OCC"))
        cb_occ = np.asarray(wfn.Cb_subset("AO", "OCC"))
        if ca_occ.size == 0 or cb_occ.size == 0:
            return None
        if float(np.linalg.norm(ca_occ)) < 1e-8 or float(np.linalg.norm(cb_occ)) < 1e-8:
            return None
        ov = ca_occ.T @ s_mat @ cb_occ
        sz = (nalpha - nbeta) / 2.0
        s2_val = sz * (sz + 1.0) + nbeta - float(np.sum(ov * ov))
        return round(float(s2_val), 6)
    except Exception as s2_err:
        logger.debug(f"Could not compute analytic <S^2>: {s2_err}")
        return None


def run_psi4_calculation(
    xyz_block: str,
    conf_id: int,
    charge: int = 0,
    multiplicity: int = 1,
    method: str = "b3lyp",
    basis: str = "6-31G(d)",
    sp_only: bool = False,
    solvent: Optional[str] = None,
    calc_frequencies: bool = False,
    smiles_label: str = "",
    temperature_k: float = 298.15,
    allow_method_fallback: bool = True,
    imag_freq_threshold_cm1: float = -10.0,
    skip_opt: bool = False,
    dft_grid_preset: str = "balanced",
    geom_maxiter: int = 50,
    use_soscf: bool = True,
) -> Optional[Dict[str, Any]]:
    """Executes a single Psi4 calculation (geometry optimization, single point, or frequencies).

    When ``calc_frequencies=True`` and ``skip_opt=True`` (with ``sp_only=False``),
    skips geometry optimization and runs ``psi4.frequency`` directly on the input
    geometry (useful when the geometry was already optimized in a prior step; note
    that orbital energies may be omitted by a standalone frequency wavefunction if
    no reference SCF wavefunction is attached).

    Explicitly accounts for formal charge, spin multiplicity (RHF/UHF reference),
    solvent model, thermochemical temperature, imaginary frequency validation,
    and coordinate units.
    """
    _require_psi4()
    try:
        # Correctly parse standard XYZ block (Line 0: natoms, Line 1: comment/empty, Line 2+: atoms)
        raw_lines = xyz_block.splitlines()
        if len(raw_lines) >= 2 and raw_lines[0].strip().isdigit():
            atom_lines = [line.strip() for line in raw_lines[2:] if line.strip()]
        else:
            atom_lines = [line.strip() for line in raw_lines if line.strip()]

        coords_str = "\n".join(atom_lines)
        geom_input = f"{charge} {multiplicity}\n{coords_str}\nsymmetry c1\nunits angstrom"

        mol = psi4.geometry(geom_input)

        # Reset global Psi4 options and QCVariables so previous tasks in the same worker
        # cannot leak pcm/t/g_convergence/cubeprop_* or stale energies/dipoles/S^2.
        try:
            psi4.core.clean_options()
        except Exception:
            pass
        try:
            psi4.core.clean_variables()
        except Exception:
            pass

        # Configure reference wavefunction explicitly (Psi4 maps uhf->UKS, rhf->RKS for DFT)
        grid_key = (dft_grid_preset or "balanced").strip().lower()
        grid_opts = DFT_GRID_PRESETS.get(grid_key, DFT_GRID_PRESETS["balanced"])
        psi4_opts: Dict[str, Any] = {
            "basis": basis,
            "reference": "uhf" if multiplicity > 1 else "rhf",
            "scf_type": "df",
            "soscf": bool(use_soscf),
            "maxiter": 100,
            "geom_maxiter": max(10, int(geom_maxiter)),
            "dft_radial_points": grid_opts["dft_radial_points"],
            "dft_spherical_points": grid_opts["dft_spherical_points"],
            "dft_pruning_scheme": grid_opts["dft_pruning_scheme"],
        }
        requested_method = method.lower().strip()
        if any(k in requested_method for k in ("mp2", "ccsd", "b2plyp", "dsd-")):
            psi4_opts["freeze_core"] = True
        if not sp_only:
            psi4_opts["g_convergence"] = grid_opts["g_convergence"]
        psi4.set_options(psi4_opts)

        # Configure solvent if specified
        pcm_active, pcm_failed = configure_solvent_pcm(solvent)
        if pcm_active and not sp_only:
            logger.warning(
                "Psi4 IEFPCM does not support analytic gradients; geometry optimization will use finite differences. "
                "Consider optimizing in gas phase and applying implicit solvation in the SP refinement stage (--sp-solvent)."
            )

        # Execute calculation
        effective_method = requested_method
        method_fallback_occurred = False
        wfn = None
        freq_wfn = None
        ran_freq_inline = False

        if calc_frequencies and skip_opt and not sp_only:
            if temperature_k <= 0:
                raise ValueError(f"temperature_k must be positive, got {temperature_k}.")
            logger.info(
                f"Calculating vibrational frequencies and thermochemistry "
                f"for conformer {conf_id} at T = {temperature_k:.2f} K (skipping re-optimization)..."
            )
            psi4.set_options({"t": float(temperature_k)})
            try:
                energy_hartree, freq_wfn = psi4.frequency(effective_method, molecule=mol, return_wfn=True)
            except Exception as err:
                if _is_missing_dftd3_error(err):
                    if not allow_method_fallback:
                        raise RuntimeError(
                            f"Method '{requested_method}' requires external 'dftd3' program which is unavailable, "
                            "and method fallback is disabled (strict mode)."
                        ) from err
                    logger.warning(
                        f"Method '{requested_method}' requires external dftd3 program which is not configured. "
                        "Falling back to built-in dispersion-corrected functional 'wb97x-d'..."
                    )
                    effective_method = "wb97x-d"
                    method_fallback_occurred = True
                    energy_hartree, freq_wfn = psi4.frequency(effective_method, molecule=mol, return_wfn=True)
                else:
                    raise err
            ref_wfn = freq_wfn.reference_wavefunction() if hasattr(freq_wfn, "reference_wavefunction") else None
            wfn = ref_wfn if ref_wfn is not None else freq_wfn
            ran_freq_inline = True
        else:
            try:
                if sp_only:
                    energy_hartree, wfn = psi4.energy(effective_method, molecule=mol, return_wfn=True)
                else:
                    energy_hartree, wfn = psi4.optimize(effective_method, molecule=mol, return_wfn=True)
            except Exception as err:
                # Handle missing external dispersion programs (e.g. s-dftd3)
                if _is_missing_dftd3_error(err):
                    if not allow_method_fallback:
                        raise RuntimeError(
                            f"Method '{requested_method}' requires external 'dftd3' program which is unavailable, "
                            "and method fallback is disabled (strict mode)."
                        ) from err
                    logger.warning(
                        f"Method '{requested_method}' requires external dftd3 program which is not configured. "
                        "Falling back to built-in dispersion-corrected functional 'wb97x-d'..."
                    )
                    effective_method = "wb97x-d"
                    method_fallback_occurred = True
                    if sp_only:
                        energy_hartree, wfn = psi4.energy(effective_method, molecule=mol, return_wfn=True)
                    else:
                        energy_hartree, wfn = psi4.optimize(effective_method, molecule=mol, return_wfn=True)
                else:
                    raise err

        active_mol = psi4.core.get_active_molecule()
        if active_mol is None:
            active_mol = mol

        natoms = active_mol.natom()
        coords = []
        for i in range(natoms):
            sym = active_mol.symbol(i)
            x = active_mol.x(i) * BOHR_TO_ANGSTROM
            y = active_mol.y(i) * BOHR_TO_ANGSTROM
            z = active_mol.z(i) * BOHR_TO_ANGSTROM
            coords.append(f"{sym:<2} {x:14.8f} {y:14.8f} {z:14.8f}")

        # Form formatted XYZ representation
        header = f"{natoms}\n{smiles_label} | Conf {conf_id} | E = {energy_hartree:.8f} Eh"
        xyz_optimized = f"{header}\n" + "\n".join(coords)

        energy_kcalmol = energy_hartree * HARTREE_TO_KCALMOL
        energy_ev = energy_hartree * HARTREE_TO_EV
        energy_kjmol = energy_hartree * HARTREE_TO_KJMOL

        # Vibrational Frequencies & Gibbs free energy (optional)
        gibbs_hartree = None
        zpve_hartree = None
        enthalpy_hartree = None
        entropy_cal_mol_k = None
        n_imaginary_freqs = None
        lowest_freq_cm1 = None
        is_true_minimum = None

        if calc_frequencies and not sp_only:
            try:
                if not ran_freq_inline:
                    if temperature_k <= 0:
                        raise ValueError(f"temperature_k must be positive, got {temperature_k}.")
                    logger.info(
                        f"Calculating vibrational frequencies and thermochemistry "
                        f"for conformer {conf_id} at T = {temperature_k:.2f} K..."
                    )
                    psi4.set_options({"t": float(temperature_k)})
                    _, freq_wfn = psi4.frequency(effective_method, molecule=active_mol, return_wfn=True)

                # Inspect harmonic vibrational frequencies for imaginary modes
                try:
                    freqs_obj = freq_wfn.frequencies() if freq_wfn is not None else None
                    if freqs_obj is not None:
                        freqs_arr = np.asarray(freqs_obj.to_array(), dtype=np.float64)
                        if freqs_arr.size > 0:
                            lowest_freq_cm1 = float(np.min(freqs_arr))
                            n_imaginary_freqs = int(np.sum(freqs_arr < imag_freq_threshold_cm1))
                            is_true_minimum = (n_imaginary_freqs == 0)
                            if n_imaginary_freqs > 0:
                                logger.warning(
                                    f"Conformer {conf_id} is NOT a true local minimum: "
                                    f"{n_imaginary_freqs} imaginary frequency(ies) detected "
                                    f"(lowest = {lowest_freq_cm1:.1f} cm^-1)."
                                )
                            else:
                                logger.info(
                                    f"Conformer {conf_id} verified as true local minimum "
                                    f"(0 imaginary freqs, lowest = {lowest_freq_cm1:.1f} cm^-1)."
                                )
                except Exception as fcheck_err:
                    logger.debug(f"Could not inspect harmonic frequencies for conf {conf_id}: {fcheck_err}")

                if psi4.core.has_variable("GIBBS FREE ENERGY"):
                    gibbs_hartree = float(psi4.core.variable("GIBBS FREE ENERGY"))
                if psi4.core.has_variable("ZPVE"):
                    zpve_hartree = float(psi4.core.variable("ZPVE"))
                if psi4.core.has_variable("ENTHALPY"):
                    enthalpy_hartree = float(psi4.core.variable("ENTHALPY"))
                if enthalpy_hartree is not None and gibbs_hartree is not None:
                    entropy_cal_mol_k = float(
                        (enthalpy_hartree - gibbs_hartree) / float(temperature_k) * HARTREE_TO_CALMOL
                    )
            except Exception as freq_err:
                logger.warning(f"Frequency calculation failed for conformer {conf_id}: {freq_err}")

        # Extract electronic properties (Dipole, HOMO, LUMO, Gap, open-shell <S^2>)
        dipole_debye = None
        homo_ev = None
        lumo_ev = None
        gap_ev = None
        spin_s2 = None
        s_val = (max(1, int(multiplicity)) - 1) / 2.0
        spin_s2_ideal = float(s_val * (s_val + 1.0))
        try:
            if psi4.core.has_variable("CURRENT DIPOLE"):
                dip_vec = psi4.core.variable("CURRENT DIPOLE")
                dipole_debye = float(np.linalg.norm(dip_vec) * AU_TO_DEBYE)
                if charge != 0:
                    logger.info(
                        f"Conformer {conf_id} is charged (q={charge:+d}): dipole moment "
                        f"({dipole_debye:.2f} D) is origin-dependent (evaluated at Psi4 center of mass)."
                    )

            if wfn is not None:
                homo_ev, lumo_ev, gap_ev = _extract_frontier_orbitals_ev(wfn, multiplicity)

            if multiplicity > 1:
                spin_s2 = _compute_uhf_spin_s2(wfn, spin_s2_ideal)
                if spin_s2 is not None and abs(spin_s2 - spin_s2_ideal) > 0.10:
                    logger.warning(
                        f"Spin contamination detected for conformer {conf_id}: "
                        f"<S^2> = {spin_s2:.4f} (ideal S(S+1) = {spin_s2_ideal:.4f})."
                    )
        except Exception as prop_err:
            logger.debug(f"Electronic properties could not be computed for conf {conf_id}: {prop_err}")

        psi4.core.clean()

        return {
            "conf_id": conf_id,
            "energy_hartree": energy_hartree,
            "energy_kcalmol": energy_kcalmol,
            "energy_ev": energy_ev,
            "energy_kjmol": energy_kjmol,
            "gibbs_hartree": gibbs_hartree,
            "zpve_hartree": zpve_hartree,
            "enthalpy_hartree": enthalpy_hartree,
            "entropy_cal_mol_k": entropy_cal_mol_k,
            "n_imaginary_freqs": n_imaginary_freqs,
            "lowest_freq_cm1": lowest_freq_cm1,
            "is_true_minimum": is_true_minimum,
            "xyz_optimized": xyz_optimized,
            "requested_method": requested_method,
            "method_used": effective_method,
            "method_fallback_occurred": method_fallback_occurred,
            "solvent_fallback_occurred": pcm_failed,
            "dipole_debye": dipole_debye,
            "homo_ev": homo_ev,
            "lumo_ev": lumo_ev,
            "gap_ev": gap_ev,
            "spin_s2": spin_s2,
            "spin_s2_ideal": spin_s2_ideal,
        }

    except Exception as e:
        logger.warning(f"Error during Psi4 calculation for conformer {conf_id}: {repr(e)}")
        if psi4 is not None:
            psi4.core.clean()
        return None


def generate_orbital_cube(
    xyz_str: str,
    orbital_type: str = "HOMO",
    method: str = "b3lyp",
    basis: str = "6-31G(d)",
    charge: int = 0,
    multiplicity: int = 1,
    solvent: Optional[str] = None,
    grid_spacing: float = 0.35,
    allow_method_fallback: bool = True,
) -> Optional[Dict[str, Any]]:
    """Generates 3D volumetric grid (Gaussian Cube) for a molecular orbital (HOMO, LUMO, etc.)."""
    _require_psi4()
    try:
        devnull = "nul" if os.name == "nt" else "/dev/null"
        try:
            psi4.core.set_output_file(devnull, False)
        except Exception:
            pass

        raw_lines = xyz_str.strip().splitlines()
        if len(raw_lines) >= 2 and raw_lines[0].strip().isdigit():
            atom_lines = [line.strip() for line in raw_lines[2:] if line.strip()]
        else:
            atom_lines = [line.strip() for line in raw_lines if line.strip()]

        coords_str = "\n".join(atom_lines)
        geom_input = f"{charge} {multiplicity}\n{coords_str}\nsymmetry c1\nunits angstrom"

        mol = psi4.geometry(geom_input)
        try:
            psi4.core.clean_options()
        except Exception:
            pass
        try:
            psi4.core.clean_variables()
        except Exception:
            pass
        bal_grid = DFT_GRID_PRESETS["balanced"]
        cube_opts: Dict[str, Any] = {
            "basis": basis,
            "reference": "uhf" if multiplicity > 1 else "rhf",
            "scf_type": "df",
            "soscf": True,
            "maxiter": 100,
            "dft_radial_points": bal_grid["dft_radial_points"],
            "dft_spherical_points": bal_grid["dft_spherical_points"],
            "dft_pruning_scheme": bal_grid["dft_pruning_scheme"],
        }
        if any(k in method.lower().strip() for k in ("mp2", "ccsd", "b2plyp", "dsd-")):
            cube_opts["freeze_core"] = True
        psi4.set_options(cube_opts)
        configure_solvent_pcm(solvent)

        requested_method = method.lower().strip()
        effective_method = requested_method
        try:
            _, wfn = psi4.energy(effective_method, molecule=mol, return_wfn=True)
        except Exception as err:
            if _is_missing_dftd3_error(err):
                if not allow_method_fallback:
                    raise RuntimeError(
                        f"Method '{requested_method}' requires external 'dftd3' program which is unavailable, "
                        "and method fallback is disabled (strict mode)."
                    ) from err
                logger.warning("Falling back to built-in dispersion-corrected functional 'wb97x-d'...")
                effective_method = "wb97x-d"
                _, wfn = psi4.energy(effective_method, molecule=mol, return_wfn=True)
            else:
                raise err

        if wfn is None:
            raise RuntimeError("Psi4 did not produce a valid wavefunction for orbital generation.")

        nalpha = wfn.nalpha()
        nmo = wfn.nmo()
        orb_label = orbital_type.strip().upper()

        if orb_label == "HOMO":
            orb_idx = nalpha
        elif orb_label == "LUMO":
            orb_idx = nalpha + 1
        elif orb_label in ["HOMO-1", "HOMO - 1"]:
            orb_idx = nalpha - 1
        elif orb_label in ["LUMO+1", "LUMO + 1"]:
            orb_idx = nalpha + 2
        elif orb_label in ["HOMO-2", "HOMO - 2"]:
            orb_idx = nalpha - 2
        elif orb_label in ["LUMO+2", "LUMO + 2"]:
            orb_idx = nalpha + 3
        else:
            try:
                orb_idx = int(orb_label)
            except ValueError:
                orb_idx = nalpha

        if orb_idx < 1 or orb_idx > nmo:
            raise ValueError(f"Orbital index {orb_idx} out of range (total available orbitals: {nmo}).")

        eps_a = wfn.epsilon_a()
        orbital_energy_ev = None
        if eps_a is not None and eps_a.dim() >= orb_idx:
            orbital_energy_ev = float(eps_a.get(orb_idx - 1) * HARTREE_TO_EV)

        td = tempfile.mkdtemp(prefix="psi4_cube_")
        try:
            psi4.set_options({
                "cubeprop_tasks": ["orbitals"],
                "cubeprop_orbitals": [orb_idx],
                "cubic_grid_spacing": [grid_spacing, grid_spacing, grid_spacing],
                "cubeprop_filepath": td.replace("\\", "/")
            })
            psi4.cubeprop(wfn)

            cube_files = glob.glob(os.path.join(td, "*.cube"))
            if not cube_files:
                raise FileNotFoundError(f"No .cube file produced in {td}")

            with open(cube_files[0], "r", encoding="utf-8") as f:
                cube_data = f.read()

        finally:
            shutil.rmtree(td, ignore_errors=True)
            psi4.core.clean()

        return {
            "orbital_type": orbital_type,
            "orbital_idx": orb_idx,
            "orbital_energy_ev": orbital_energy_ev,
            "cube_data": cube_data,
            "method": effective_method,
            "basis": basis
        }

    except Exception as e:
        logger.warning(f"Error during 3D orbital cube generation: {repr(e)}")
        return None
    finally:
        if psi4 is not None:
            try:
                psi4.core.clean()
            except Exception:
                pass
        cleanup_psi4_residual_files(os.getcwd())
