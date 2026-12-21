# Changelog

All notable changes to **Energyinator** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-21

### Added
- **3-Tier Hierarchical Workflow (GFN-xTB)**: Native integration of `GFN2-xTB`, `GFN1-xTB`, and `GFN-FF` as an intermediate semiempirical screening and optimization tier between RDKit force fields and Psi4 DFT.
- **Direct Conformer Energy Mode**: CLI (`--direct`, `--direct-list-file`, `--no-ff-opt`) and GUI support to evaluate single or multi-structure user-specified SMILES lists without exploratory sampling or deduplication.
- **Live Hover 3D PES Preview & Cyclic Ring Inversion**: Synchronized Plotly + 3Dmol.js widgets for 1D torsional scans, Cremer-Pople-inspired 6-membered ring inversion (`Chair → Half-Chair → Twist ↔ Boat → Chair`), and generic endocyclic ring scans.
- **3D Molecular Orbital Visualization**: Volumetric Gaussian Cube generation via Psi4 for HOMO/LUMO and adjacent orbitals with adjustable isovalue and opacity.
- **Ensemble Thermodynamics**: Boltzmann-weighted macroscopic observables ($\langle\mu\rangle$, $\langle\text{Gap}\rangle$), conformational mixing entropy ($S_{\text{conf}}$), and $-T S_{\text{conf}}$ stabilization.
- **FAIR & HPC Interoperability**: Generators for ORCA (`.inp`), Gaussian (`.gjf`), multi-frame `.xyz` trajectories, and reproducible `calculation_recipe.json` metadata (now including `energyinator_version`).
- **Scientific Validation & Benchmark Suite**: Curated literature reference systems (*n*-butane, 1,2-ethanediol, cyclohexane) with geometric tracking and CSV/Markdown report exports.
- **Cross-Platform GUI Launcher**: Added `energyinator-gui` console script via `energyinator/gui_launcher.py`.
- **Research Software Infrastructure**: Added GitHub Actions CI (`ruff` lint + Conda `pytest` suite), `CITATION.cff`, `CONTRIBUTING.md`, `CHANGELOG.md`, and GitHub issue/PR templates.

### Changed
- Translated the entire repository (documentation, core package, CLI, Streamlit GUI, embedded HTML/JS viewers, reports, and tests) into English.
- Renamed `avvia_gui.bat` to `launch_gui.bat`.
- Aligned `pyproject.toml` and `environment.yml` dependencies, optional extras (`gui`, `dev`), and canonical version `1.1.0`.
- Harmonized author/copyright metadata across `LICENSE`, `pyproject.toml`, and `CITATION.cff`.

### Fixed
- **Statistical Thermodynamics & Degeneracy Rigor**: Separated post-DFT sampling duplicate counts (`collapsed_count`) and cluster-level reporting counts (`degeneracy`) from physical thermodynamic degeneracy (`statistical_weight`, default `1`). `calculate_thermodynamics` is now strictly idempotent, sorts by Gibbs free energy when available for all conformers, validates `temperature_k > 0`, and `calculate_ensemble_observables` computes exact entropy $S_{\text{conf}} = -R \sum_i p_i \ln(p_i / g_i)$.
- **Thermochemistry & Electronic Structure (`quantum.py`)**: Passed `temperature_k` directly to Psi4 (`t` option) and entropy calculation (removing hardcoded `298.15`), added harmonic imaginary frequency inspection (`n_imaginary_freqs`, `lowest_freq_cm1`, `is_true_minimum`), configured explicit `rhf`/`uhf` reference selection with alpha/beta frontier orbital extraction for open-shell radicals, and added `--strict-method` / `allow_method_fallback=False` plus fallback provenance tracking (`requested_method`, `method_fallback_occurred`).
- **Centralized Physical Constants**: Created `energyinator/constants.py` with NIST/CODATA conversion factors used across `quantum.py`, `analysis.py`, `xtb.py`, `benchmark.py`, and `tab_thermo.py`.
- **xTB Execution (`xtb.py`)**: Passed `env=env` to `subprocess.run` so `OMP_NUM_THREADS` / `MKL_NUM_THREADS` take effect, and fixed falsy `0.0` energy handling.
- **Reproducibility & Ring Classification**: Added deterministic `random_seed` (`--seed`, default `42`) across ETKDGv3 embedding and `mol_from_smiles_and_xyz`; implemented Cremer-Pople puckering coordinates (`calc_cremer_pople_6`, `classify_6_ring_conformation`) for geometric verification of cyclohexane conformers in the benchmark suite.

### Removed
- Removed stray Psi4 scratch artifact `timer.dat` from the repository root.

## [1.0.0] - 2026-10-22

### Added
- Modularized codebase into the `energyinator/` core package and `gui/` Streamlit Molecular Studio.
- Interactive 1D/2D torsional Potential Energy Surface (PES) scanner.
- Electronic properties extraction (dipole moment, HOMO, LUMO, gap).
- Automated unit test suite covering core modules.

## [0.2.0] - 2026-07-04

### Changed
- Refactored Energyinator conformer generation and Psi4 workflow for improved performance and maintainability.
