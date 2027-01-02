from dataclasses import dataclass, field
from typing import List, Optional

from energyinator.resources import default_physical_cores


@dataclass
class CalculationConfig:
    """Configuration settings for conformational search and quantum chemistry calculations."""
    smiles: str = ""
    calculation_mode: str = "search"  # "search" (exploratory) or "direct" (specific conformers)
    target_smiles_list: Optional[List[str]] = None
    target_labels: Optional[List[str]] = None
    pre_optimize_ff: bool = True  # In "direct" mode, pre-relax 3D geometry with FF before Psi4
    n_conformers: int = 50
    rmsd_threshold: float = 0.2
    force_field: str = "mmff94"  # "mmff94", "mmff94s", or "uff"
    ff_energy_window: Optional[float] = 10.0  # kcal/mol relative to FF minimum (None to disable)
    top_n: Optional[int] = None  # Max number of conformers for Psi4 (None for all)

    # Semiempirical GFN-xTB intermediate tier settings
    use_xtb: bool = False
    xtb_method: str = "gfn2"  # "gfn2", "gfn1", "gfnff"
    xtb_opt: bool = True  # Optimize geometry with xTB before DFT
    xtb_energy_window: Optional[float] = 6.0  # kcal/mol relative to xTB minimum
    xtb_top_n: Optional[int] = None  # Max conformers after xTB filtering to pass to Psi4

    # Psi4 quantum calculation settings
    psi4_memory: str = "8 GB"
    psi4_threads: int = field(default_factory=default_physical_cores)
    n_workers: Optional[int] = None  # None = auto multi-conformer scheduling; 1 = sequential in-process
    psi4_method: str = "b3lyp"  # Default aligned across API, CLI, GUI, and benchmark
    psi4_basis: str = "6-31G(d)"
    dft_grid_preset: str = "balanced"  # "fast", "balanced", or "tight"
    geom_maxiter: int = 50  # Max geometry optimization iterations per conformer
    sp_refinement_method: Optional[str] = None  # Optional high-level SP refinement method (Opt // SP)
    sp_refinement_basis: Optional[str] = None  # Optional high-level SP refinement basis set
    enable_checkpoint: bool = True  # Per-conformer checkpoint/resume inside output_dir/checkpoints
    sp_only: bool = False  # Single Point only (faster) vs full geometry optimization
    solvent: Optional[str] = None  # Implicit solvent (PCM): None / "gas", "water", "chloroform", "dmso", etc.
    sp_solvent: Optional[str] = None  # Optional solvent override for SP refinement (enables Opt(gas) // SP(IEFPCM))
    calc_frequencies: bool = False  # Compute vibrational frequencies and Gibbs free energy (G)
    freq_top_n: int = 1  # How many top conformers to compute frequencies for (default: 1, global min)
    allow_method_fallback: bool = True  # Allow fallback to wb97x-d if external dftd3 is unavailable

    # Post-DFT analysis settings
    post_dft_rmsd: float = 0.15  # RMSD threshold in Angstrom to detect collapsed conformers
    energy_degeneracy_tol: float = 0.05  # kcal/mol threshold for degeneracy clustering
    temperature_k: float = 298.15  # Temperature for Boltzmann distribution calculation

    # Molecular properties (auto-detected if None)
    charge: Optional[int] = None
    multiplicity: Optional[int] = None

    # Reproducibility & paths
    random_seed: int = 42  # Deterministic seed for RDKit conformer embedding
    output_dir: Optional[str] = None
    verbose: bool = True
