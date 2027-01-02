# Extended Scientific Benchmark & Speedup Ablation Suite

This directory provides a **reproducible, resumable, publication-grade benchmark suite** designed to rigorously evaluate **Energyinator** along two axes required for peer-reviewed publications (e.g., *JOSS*, *J. Chem. Educ.*, *ChemRxiv*, or computational chemistry journals):

1. **Part A — Conformational Accuracy (`run_accuracy_benchmark.py`)**: Evaluates 11 curated conformational equilibria across 5 physical interaction classes against curated high-level literature reference energies (computing `MAE`, `RMSE`, `Max Error`, `MSE`, $R^2$, and Spearman $\rho$), with automated post-optimization geometric basin verification (dihedrals and Cremer-Pople ring-puckering coordinates).
2. **Part B — 2-Tier vs 3-Tier Speedup & Recovery Ablation (`run_speedup_benchmark.py`)**: Quantifies wall-clock speedup, DFT call reduction, global minimum recovery rate ($\Delta E_{\min} \le 0.10\text{ kcal/mol}$ and symmetry-aware RMSD), and ensemble observable consistency ($\langle\mu\rangle$, $S_{\text{conf}}$) when enabling the intermediate **GFN2-xTB** tier.
3. **Part C — Parallel & Algorithmic Scaling (`run_scaling_benchmark.py`)**: Compares legacy sequential Hyper-Threading execution (`tight` grid) against physical-core `balanced` execution, auto multi-conformer worker pools (`ProcessPoolExecutor` with isolated `PSI_SCRATCH`), and parallel 3-tier `GFN2-xTB + DFT (+ Opt//SP)` workflows.
4. **Part D — Three-Way Open-Source Comparison (`compare_tools.py`) & Case Studies (`run_case_studies.py`)**: Benchmarks Energyinator against `CREST 3.0.2` and `AQME 1.6.0` at a common Psi4 DFT single-point reference level, and evaluates beyond-benchmark systems (polar IEFPCM solvation shifts, protonated cations, open-shell UKS radicals, and dopamine).
5. **Part E — Publication Figures (`plot_results.py`)**: Automatically produces 300 DPI `.png` and vector `.pdf` figures plus `booktabs` LaTeX (`.tex`) and Markdown (`.md`) tables (`fig1`–`fig6`).

---

## Presets & Expected Runtimes

| Preset | Accuracy Suite | Speedup Ablation | Approximate Runtime |
| :--- | :--- | :--- | :--- |
| **`quick`** | 4 representative systems (`MMFF94`, `GFN2-xTB`, `B3LYP/3-21G//xTB`) | 2 alkanes (`n-pentane`, `n-hexane`, `n=15`, `B3LYP/3-21G` SP) | ~3–5 min (2 threads) |
| **`standard`** | All 11 systems (`MMFF94`, `GFN2-xTB`, `B3LYP/6-31G(d)` opt, `wB97X-D/def2-SVP//B3LYP`) | 4 molecules (`n-pentane`, `n-hexane`, `aspirin`, `ibuprofen`, `n=30`, `B3LYP/6-31G(d)` opt) | ~20–45 min |
| **`full`** | All 11 systems (`MMFF94`, `GFN2-xTB`, `B3LYP/6-31G(d)` opt, `wB97X-D/def2-SVP` opt) | 7 molecules up to 7 rotors (`n=50`, `wB97X-D/def2-SVP` opt) | ~2–4+ hours |

---

## Usage

```bash
# Fast smoke test (end-to-end tables + figures)
python -m benchmarks.run_all --preset quick

# Standard publication-ready benchmark (recommended)
python -m benchmarks.run_all --preset standard --threads 4 --memory "4 GB"

# Full high-accuracy benchmark (resumable if interrupted)
python -m benchmarks.run_all --preset full --threads 8 --memory "8 GB"
```

### Resuming Interrupted Runs
Every individual `(system, method)` calculation and every speedup molecule is checkpointed as JSON under `benchmarks/results/<preset>/checkpoints/`. If a long run is interrupted, re-running the exact same command automatically resumes from the last completed job. Pass `--force` to ignore checkpoints and recompute everything.

### Generated Artifacts (`benchmarks/results/<preset>/`)
- `accuracy_results.{json,csv}`, `accuracy_summary.csv`, `accuracy_report.md`, `accuracy_table.tex`
- `speedup_results.{json,csv}`, `speedup_report.md`, `speedup_table.tex`
- `scaling_results.{json,csv}`, `scaling_report.md`, `scaling_table.tex`
- `figures/fig1_accuracy_parity_mae.{png,pdf}`
- `figures/fig2_speedup_ablation.{png,pdf}`
- `figures/fig3_ring_inversion_cremer_pople.{png,pdf}`
- `figures/fig4_parallel_scaling.{png,pdf}`

*(Note: `benchmarks/results/` is gitignored so large raw outputs do not bloat the repository.)*

---

## Curated Literature Reference Systems

All reference energies are defined as $\Delta E_{\text{ref}} = E(\text{State B}) - E(\text{State A}) > 0$ (kcal/mol):

| ID | System | Class | Equilibrium | $\Delta E_{\text{ref}}$ | Level & Citation |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `butane_ag` | *n*-Butane | Sterics | Anti → Gauche | 0.598 | W1h-val / ACONF (Gruzman et al., *JPCA* 2009) |
| `pentane_tg` | *n*-Pentane | Sterics | TT → TG | 0.614 | W1h-val / ACONF (Gruzman et al., *JPCA* 2009) |
| `pentane_gg` | *n*-Pentane | Sterics | TT → GG | 0.961 | W1h-val / ACONF (Gruzman et al., *JPCA* 2009) |
| `pentane_gx` | *n*-Pentane | Sterics | TT → GX⁻ | 2.813 | W1h-val / ACONF (Gruzman et al., *JPCA* 2009) |
| `difluoroethane_ga` | 1,2-Difluoroethane | Stereoelectronic (Gauche Effect) | Gauche → Anti | 0.80 | QCISD(T)/MP2 literature (Wiberg et al., *JPC* 1995) |
| `dichloroethane_ag` | 1,2-Dichloroethane | Stereoelectronic (Gauche Effect) | Anti → Gauche | 1.15 | QCISD(T)/MP2 literature (Wiberg et al., *JPC* 1995) |
| `butadiene_tg` | 1,3-Butadiene | $\pi$-Conjugation | *s-trans* → *s-gauche* | 2.99 | CCSD(T)/CBS (Feller & Craig, *JPCA* 2009) |
| `ethanediol_ga` | 1,2-Ethanediol | H-Bond | tGg' → tTt | 3.34 | CCSD(T)/CBS (Howard et al., *JACS* 2005) |
| `fluoroethanol_ga` | 2-Fluoroethanol | H-Bond | Gg' → Tt | 1.80 | MP2/TZP literature (Dixon & Smart, *JPC* 1991) |
| `cyclohexane_ct` | Cyclohexane | Ring Strain | Chair → Twist-Boat | 5.97 | Provisional electronic gap; cf. Squillacote et al., *JACS* 1975, 97, 3244 (exp. IR) |
| `methylcyclohexane_ea` | Methylcyclohexane | Ring Strain | Eq → Ax Chair | 1.75 | Experimental *A*-value (Eliel & Wilen 1994) |
