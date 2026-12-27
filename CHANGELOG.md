# Changelog

All notable changes to **Energyinator** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.1] - 2026-12-28

### Added
- **CLI Frequency Control (`energyinator/cli.py`)**: Added `--freq-top-n` flag (`default=1`; set `0` to compute harmonic vibrational frequencies for all unique conformers).

### Changed
- **Thermodynamic & Degeneracy UI Clarity (`gui/tabs/tab_export.py`, `gui/tabs/tab_thermo.py`, `README.md`)**: Renamed export column `"Degeneracy (g_i)"` to `"Energy Cluster Size"`, updated the $S_{\text{conf}}$ tooltip to explicitly note `/ g_i`, and clarified the entropic contribution as `"Entropic Term (-T·S_conf)"` ($\Delta G_{\text{conf,ent}} = -T S_{\text{conf}}$).
- **Benchmark Provenance & Labels (`benchmarks/datasets.py`, `benchmarks/run_scaling_benchmark.py`, `benchmarks/plot_results.py`, `README.md`)**: Clarified literature reference levels and citations across the 11-system conformational benchmark (distinguishing W1h-val/CCSD(T)/CBS, QCISD(T)/MP2, MP2/TZP, and experimental A-values), sanitized `(HT, tight)`/`(phys, balanced)` labels when physical and logical core counts match, added Greek `ω` formatting, 3-decimal bar labels, and improved headroom/annotation placement in Figs. 1–4 (including integer y-ticks in Fig. 2 Panel B).
- **FAIR Recipe Provenance (`energyinator/export_chem.py`, `energyinator/pipeline.py`)**: Added `xtb_version`, `opt_method`, `opt_basis`, `dft_grid_preset`, and `n_workers_used` to `calculation_recipe.json`, and passed the effective final energy level (`res.method`/`res.basis`) after `Opt // SP` refinement.

### Fixed
- **ORCA & Gaussian Keyword Mappings (`energyinator/export_chem.py`)**: Corrected method translations for `pbe`, `pbe0`, `wb97x-d`, `b3lyp`, `hf`, and `mp2` (preventing `pbe` from mapping to `PBE0` in ORCA and ensuring `wB97XD`/`PBEPBE`/`PBE1PBE`/`B3LYP` keywords in Gaussian).
- **Post-`Opt // SP` Re-sorting & Frequency Selection (`energyinator/pipeline.py`)**: Re-sorted `unique_confs` by refined single-point energy before harmonic frequency calculations, and supported `freq_top_n <= 0` to run frequencies on all unique conformers.
- **CLI Batch Mode Forwarding (`energyinator/cli.py`)**: Forwarded all v1.2 flags (`n_workers`, `dft_grid_preset`, `geom_maxiter`, `sp_refinement_method`, `sp_refinement_basis`, `enable_checkpoint`, `freq_top_n`) in `-f / --input-file` batch runs.

## [1.2.0] - 2026-12-27

### Added
- **Extended Scientific Benchmark Suite (`benchmarks/`)**: Added 11 curated CCSD(T)/CBS conformational equilibria across 5 interaction classes (`run_accuracy_benchmark.py`), 2-tier vs 3-tier GFN2-xTB speedup & recovery ablation (`run_speedup_benchmark.py`), CPU/parallel scaling benchmark (`run_scaling_benchmark.py`), unified runner (`run_all.py`), LaTeX/Markdown exports, and 300 DPI PNG/PDF publication figure generator (`plot_results.py`).
- **Hardware-Aware Parallel Execution (`energyinator/resources.py`, `energyinator/worker.py`)**: Automatic physical-core vs logical-thread detection via `psutil`, memory/thread budget splitting across conformers, and Windows/Linux-safe `spawn` `ProcessPoolExecutor` for Psi4 with isolated per-worker `PSI_SCRATCH` directories and `atexit` cleanup.
- **Parallel Multi-Conformer GFN-xTB (`energyinator/xtb.py`)**: Added `run_xtb_batch()` using `ThreadPoolExecutor` over isolated `xtb` OS subprocesses in both `search` and `direct` modes.
- **Psi4 Algorithmic Tuning (`energyinator/quantum.py`)**: Explicit `scf_type="df"`, `soscf=True`, `maxiter=100`, configurable `geom_maxiter`, and `DFT_GRID_PRESETS` (`fast`, `balanced`, `tight`).
- **Integrated `Opt // SP` Refinement & Pipeline Checkpointing (`energyinator/pipeline.py`)**: Optional high-level single-point energy refinement after geometry optimization (with composite Gibbs/enthalpy energy shifting when vibrational frequencies are enabled) and SHA-256-validated per-conformer checkpoint/resume under `output_dir/checkpoints/`.
- **CLI & GUI Performance Controls**: Added `--workers`, `--grid-preset`, `--geom-maxiter`, `--sp-method`, `--sp-basis`, and `--no-checkpoint` CLI flags, updated `-t / --threads` default to physical cores, and added matching controls (plus `def2-TZVP`) to the Streamlit sidebar.
- **Author ORCID Metadata**: Added author ORCID (`0009-0007-5256-7323`) to `CITATION.cff`.

### Changed
- Added `matplotlib` and `psutil` to `environment.yml`, added `psutil` to `pyproject.toml` dependencies, and added the `benchmarks` optional extra (`matplotlib`).
- Extended CI lint/compile checks in `.github/workflows/ci.yml` and `CONTRIBUTING.md` to cover `benchmarks/`.
- Overhauled `README.md` with verified `v1.2.0` ProLiant (12 vCPU) CCSD(T)/CBS standard benchmark results, a compact horizontal Mermaid workflow diagram, cross-platform installation instructions, and updated CLI reference.

### Fixed
- **Scaling Report Formatting & Worker Cap (`benchmarks/run_scaling_benchmark.py`, `benchmarks/run_all.py`)**: Rendered missing/NaN `ΔE Min` values for `Opt // SP` rows as `-` in Markdown and LaTeX outputs instead of `nan`, and added explicit `--workers` forwarding to cap parallel memory usage on constrained servers.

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
