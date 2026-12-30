# AGENTS.md

Guidelines for AI coding agents and automated contributors working in **Energyinator**.

## Project Overview

Energyinator is an open-source Python framework for 3-tier conformational sampling and quantum chemistry:

1. **Tier 1 (RDKit)**: `ETKDGv3` conformer generation, `MMFF94`/`MMFF94s`/`UFF` relaxation, symmetry-aware RMSD pruning.
2. **Tier 2 (GFN-xTB, optional)**: parallel `GFN2-xTB`/`GFN1-xTB`/`GFN-FF` screening and pre-optimization.
3. **Tier 3 (Psi4)**: multi-worker `DFT`/`HF`/`MP2` geometry optimization, optional `Opt // SP` refinement, IEFPCM solvation, and harmonic frequencies.

## Repository Layout

- `energyinator/` — Core package (`pipeline.py`, `resources.py`, `worker.py`, `quantum.py`, `xtb.py`, `conformers.py`, `scan.py`, `analysis.py`, `constants.py`, `export_chem.py`, `cli.py`, `config.py`, `models.py`).
- `gui/` — Decoupled Streamlit Molecular Studio (`components/`, `tabs/`, `services/`, `styles.py`); entrypoint is `app_gui.py`.
- `benchmarks/` — Reproducible accuracy, 2-tier vs 3-tier speedup, and parallel scaling suite (`datasets.py`, `run_*.py`, `plot_results.py`).
- `tests/` — Automated `pytest` unit and integration suite.
- `Dockerfile`, `.dockerignore`, `docker-compose.yml` — Containerized GUI, CLI, and benchmark runtime (`micromamba` + `conda-forge`).
- `environment.yml`, `pyproject.toml` — Dependency and package metadata.

## Scientific & Engineering Invariants

1. **Statistical Thermodynamics (`energyinator/analysis.py`)**:
   - Keep physical thermodynamic degeneracy `statistical_weight` ($g_i$, default `1`) strictly separate from post-DFT `collapsed_count` and energy-cluster reporting counts.
   - Keep `calculate_thermodynamics()` idempotent and validate `temperature_k > 0`.
   - Compute conformational mixing entropy as $S_{\text{conf}} = -R \sum_i p_i \ln(p_i / g_i)$ and label $-T S_{\text{conf}}$ explicitly as the entropic term ($\Delta G_{\text{conf,ent}}$), not total $\Delta G_{\text{conf}}$.
2. **Physical Constants (`energyinator/constants.py`)**:
   - Import all unit conversion factors exclusively from `energyinator/constants.py` (NIST/CODATA); do not hardcode duplicate magic numbers.
3. **Psi4 Concurrency (`energyinator/worker.py`, `energyinator/resources.py`)**:
   - Never run Psi4 concurrently across threads or share a `PSI_SCRATCH` directory.
   - Multi-conformer Psi4 parallelism must go through `worker.py` using `spawn`-based `ProcessPoolExecutor`.
   - Do **not** import `psi4` at module top level in `worker.py`: set per-PID `PSI_SCRATCH` and OpenMP/MKL/OpenBLAS/NumExpr thread caps *before* importing `psi4`.
4. **xTB Execution (`energyinator/xtb.py`)**:
   - Run `xtb` in isolated temporary directories via `subprocess.run(..., env=env)` with explicit `OMP_NUM_THREADS`/`MKL_NUM_THREADS`.
   - Check optional energies with `is not None` (never truthiness, since `0.0` is valid).
5. **`Opt // SP` Refinement & FAIR Provenance (`energyinator/pipeline.py`, `energyinator/export_chem.py`)**:
   - Always re-sort `unique_confs` by refined single-point energy before harmonic frequency calculations.
   - Shift composite thermochemical values via `E_SP + (G_opt - E_opt)` and `E_SP + (H_opt - E_opt)`.
   - Pass effective final `res.method`/`res.basis` into `calculation_recipe.json` and exported inputs, preserving `opt_method`, `opt_basis`, `dft_grid_preset`, `n_workers_used`, and `xtb_version`.
6. **External QM Keyword Mappings (`energyinator/export_chem.py`)**:
   - Preserve verified ORCA mappings (`pbe` -> `PBE D3BJ`, `pbe0` -> `PBE0 D3BJ`, `wb97x-d` -> `wB97X-D3`, `b3lyp` -> `B3LYP D3BJ`, `hf` -> `HF`, `mp2` -> `RI-MP2`).
   - Preserve verified Gaussian mappings (`wb97x-d` -> `wB97XD`, `pbe` -> `PBEPBE`, `pbe0` -> `PBE1PBE`, `b3lyp` -> `B3LYP`, `hf` -> `HF`, `mp2` -> `MP2`).
7. **Reproducibility & Integrity**:
   - Honor `random_seed` (`--seed`), `allow_method_fallback` (`--strict-method`), and SHA-256-validated checkpoints.
   - Never fabricate citations, DOIs, software versions, or benchmark metrics.

## Verification Commands

```bash
# Lint & bytecode compile check
ruff check energyinator gui tests benchmarks app_gui.py Energyinator.py
python -m compileall -q app_gui.py Energyinator.py energyinator gui tests benchmarks

# Full test suite (inside energyinator Conda/Docker environment)
pytest -v

# Fast offline unit subset (no Psi4/xTB execution)
pytest -v -k "not psi4 and not xtb and not pipeline"
```

## Versioning & Git Hygiene

- Keep versions synchronized across `energyinator/__init__.py`, `pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`, `README.md`, and `tests/test_export_chem.py`.
- Never commit scratch/runtime artifacts or gitignored local files (`output/`, `benchmarks/results/`, `timer.dat`, `*.cube`, `PEDRA.OUT*`, `*.log`, local drafts).
- Stage files explicitly with `git add <files>` rather than `git add -A`.
