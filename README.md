# Energyinator

[![CI](https://github.com/sirfilips/energy-inator/actions/workflows/ci.yml/badge.svg)](https://github.com/sirfilips/energy-inator/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--5256--7323-A6CE39.svg)](https://orcid.org/0009-0007-5256-7323)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25699450.svg)](https://doi.org/10.5281/zenodo.25699450)
[![ChemRxiv](https://img.shields.io/badge/ChemRxiv-10.26434%2Fchemrxiv.15015206%2Fv1-B31B1B.svg)](https://doi.org/10.26434/chemrxiv.15015206/v1)

**Hybrid 3-tier framework for conformational sampling, parallel semiempirical screening (GFN-xTB), and *ab initio* quantum chemistry (Psi4)**

[Features](#key-features) · [Architecture](#workflow-architecture) · [Benchmarks](#benchmark-highlights) · [Installation](#installation) · [GUI](#web-gui-streamlit-molecular-studio) · [CLI](#command-line-interface) · [Citation](#how-to-cite)

Energyinator automates 3D conformational analysis and quantum-mechanical characterization of organic molecules starting from SMILES strings or structure files. It couples **RDKit** (`ETKDGv3` + `MMFF94`/`UFF`), **GFN-xTB** (`GFN2-xTB`/`GFN1-xTB`/`GFN-FF`), and **Psi4** (`DFT`/`HF`/`MP2`, IEFPCM solvation, harmonic frequencies) inside a resumable, multi-worker pipeline with an interactive **Streamlit Molecular Studio**, relaxed 1D/2D PES and ring-inversion scans, 3D orbital isosurfaces, Boltzmann ensemble thermodynamics, and FAIR/HPC exports.

---

## Workflow Architecture

```mermaid
flowchart LR
    In["SMILES / SDF / 2D Sketch"] --> T1["Tier 1: RDKit ETKDGv3\nMMFF94/UFF + RMSD Filter"]
    T1 --> T2["Tier 2 (Optional): GFN-xTB\nParallel Opt & Energy Window"]
    T2 --> T3["Tier 3: Multi-Worker Psi4\nDFT Opt // SP + Frequencies"]
    T3 --> Out["Boltzmann Ensemble, S_conf\nORCA / Gaussian / FAIR Recipe"]
```

---

## Key Features

### Multi-Tier Sampling & Quantum Engine
* **Tier 1 — RDKit Conformational Search**: Multithreaded `ETKDGv3` embedding with deterministic `--seed`, classical `MMFF94` / `MMFF94s` pre-relaxation (automatic `UFF` fallback), and symmetry-aware `GetBestRMS` deduplication.
* **Tier 2 — Parallel GFN-xTB Screening**: Concurrent `GFN2-xTB`, `GFN1-xTB`, or `GFN-FF` optimization/filtering across conformers via isolated subprocesses, cutting expensive DFT evaluations by up to **75%** on flexible pharmaceuticals.
* **Tier 3 — Multi-Worker Psi4 DFT & *Ab Initio***: Supports `B3LYP`, `ωB97X-D`, `PBE`, `HF`, and `MP2` with `STO-3G`, `3-21G`, `6-31G(d)`, `6-311+G(d,p)`, `def2-SVP`, and `def2-TZVP`, explicit `RHF`/`UHF` references for open-shell radicals, IEFPCM implicit solvation, and harmonic frequency checks (detecting imaginary modes).
* **Integrated `Opt // SP` Refinement**: Optimize geometries at a fast level (e.g., `B3LYP/6-31G(d)`) and refine final energies/properties with a higher-level single point (e.g., `ωB97X-D/def2-SVP`), automatically shifting Gibbs free energies and enthalpies when frequencies are enabled.
* **Direct Conformer Energy Mode**: Evaluate explicit user-specified SMILES or isomer lists directly (`--direct` / `--direct-list-file`) without exploratory sampling or deduplication.

### Performance & Reliability
* **Hardware-Aware Core Scheduling**: Detects physical vs logical CPU cores via `psutil` to avoid Hyper-Threading FPU contention in OpenMP/BLAS workloads and automatically splits cores and RAM across workers.
* **Isolated Multi-Process Psi4 Pool**: Windows- and Linux-safe `spawn` workers with private per-process `PSI_SCRATCH` directories and `atexit` cleanup to prevent scratch collisions.
* **Algorithmic Tuning**: Explicit density fitting (`scf_type="df"`), second-order SCF (`soscf=True`), configurable `geom_maxiter`, and grid/convergence presets (`fast`, `balanced`, `tight`).
* **Checkpointing & Strict Provenance**: SHA-256-validated per-conformer checkpoints under `output_dir/checkpoints/` for interrupt/resume, plus `--strict-method` and fallback tracking.

### Thermodynamics, Visualization & FAIR Exports
* **Boltzmann Ensemble Observables**: Macroscopic weighted averages ($\langle\mu\rangle$, $\langle\text{Gap}\rangle$) and exact conformational mixing entropy accounting for physical degeneracy $g_i$ (kept strictly separate from sampling `collapsed_count`):
  $$S_{\text{conf}} = -R \sum_{i=1}^{N} p_i \ln\!\left(\frac{p_i}{g_i}\right), \qquad \Delta G_{\text{conf,ent}} = -T S_{\text{conf}}$$
* **3D Viewer & Orbital Isosurfaces**: WebGL 3Dmol.js rendering of Psi4 Gaussian Cube files (`HOMO`/`LUMO` ±1, ±2), Kabsch (SVD) conformer overlay, and interactive bond/angle/dihedral inspection.
* **1D/2D PES & Ring Inversion**: Auto-detection of rotatable bonds and cyclic substructures, live hover-linked Plotly + 3Dmol.js torsional scans, 2D Ramachandran-like energy maps, and Cremer-Pople 6-membered ring inversion & pseudorotation profiles.
* **FAIR & HPC Interoperability**: One-click export of Excel (`.xlsx`), multi-frame `.xyz` trajectories, ready-to-run **ORCA** (`.inp`) and **Gaussian** (`.gjf`) inputs, `calculation_recipe.json` metadata, and a complete ZIP bundle.
* **2D Sketcher & PubChem Resolver**: Embedded Ketcher editor and automatic SMILES lookup by common name.

---

## Benchmark Highlights

All validation benchmarks are reproducible and resumable via [benchmarks/](benchmarks/README.md).

### 1. Conformational Accuracy vs Curated High-Level Literature Benchmarks (`--preset standard`, 11 Systems)

Evaluated on a 12-vCPU Linux server (`ProLiant`, `balanced` grid) across 5 physical interaction classes: alkane sterics, stereoelectronic gauche effect, $\pi$-conjugation, intramolecular H-bonding, and ring strain (with post-optimization dihedral and Cremer-Pople geometric verification). Reference energies combine W1h-val/CCSD(T)/CBS, QCISD(T)/MP2, MP2/TZP, and experimental A-value literature values.

| Method | Valid / Total | MAE (kcal/mol) | RMSE (kcal/mol) | Max Error | MSE (Signed) | CC-6 MAE | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MMFF94** | 11 / 11 | 0.364 | 0.438 | 0.887 | +0.083 | 0.451 | 0.0 |
| **GFN2-xTB** | 11 / 11 | 0.531 | 0.738 | 1.745 | -0.449 | 0.452 | 7.6 |
| **B3LYP/6-31G(d)** | 11 / 11 | 0.475 | 0.528 | 0.933 | +0.389 | 0.394 | 1283.7 |
| **ωB97X-D/def2-SVP//B3LYP** | 11 / 11 | 0.276 | 0.294 | 0.387 | -0.119 | 0.246 | 376.2* |
| **ωB97X-D/def2-TZVP//B3LYP** | **11 / 11** | **0.210** | **0.260** | 0.637 | **-0.059** | **0.207** | 1010.9* |

> *Incremental single-point refinement time only (22 SPs on identical `B3LYP/6-31G(d)` geometries). Upgrading to `ωB97X-D/def2-TZVP//B3LYP/6-31G(d)` cuts overall MAE by **23.8%** (`0.276 → 0.210 kcal/mol`, `CC-6 MAE = 0.207 kcal/mol`, `MSE = -0.059 kcal/mol`), while `ωB97X-D/def2-SVP//B3LYP/6-31G(d)` places all 11 systems within **±0.5 kcal/mol** (`MAE = 0.276 kcal/mol`, `CC-6 MAE = 0.246 kcal/mol`).

### 2. 3-Tier Speedup Ablation & Parallel Scaling (`ProLiant`, 12 vCPU, `--preset standard`)

* **2-Tier vs 3-Tier (`B3LYP/6-31G(d)` Opt, `n_conf=30`):** Mean speedup **2.23×** with **100% global minimum recovery** ($\Delta E_{\min} \le 0.10\text{ kcal/mol}$). On **Ibuprofen** (4 rotors, 18 unique conformers), runtime drops from **20762.2 s → 4314.9 s (4.81×, −72% DFT calls)** recovering the exact same minimum ($\Delta E_{\min} = 0.000\text{ kcal/mol}$, `RMSD = 0.003 Å`).
* **Parallel & Algorithmic Scaling vs Legacy Sequential (`B3LYP/6-31G(d)` Opt, `n_conf=30`):**
  * ***n*-Hexane:** `3022.1 s` (`Seq 1w×12t tight`) → **`622.9 s`** (`Par 3-Tier + Opt//SP`, 5 workers) — **4.85× speedup**.
  * **Ibuprofen:** `49318.4 s` (`13.7 h`, `Seq 1w×12t tight`) → **`5870.0 s`** (`1.6 h`, `Par 3-Tier + Opt//SP`, 4 workers) — **8.40× speedup** while simultaneously upgrading the final electronic energy level to `ωB97X-D/def2-SVP//B3LYP`.

### 3. Three-Way Open-Source Comparison & Chemical Case Studies (`v1.4.0`)

* **Controlled Three-Way Comparison (`Energyinator 3-Tier Opt//SP` vs `CREST 3.0.2` vs `AQME 1.6.0`, 6 threads, `ωB97X-D/def2-SVP` SP reference):** Evaluated at a common DFT single-point level across *n*-pentane, *n*-hexane, aspirin, and ibuprofen. On **ibuprofen**, the clean `CREST 3.0.2` run takes **5766.2 s** (`ΔE_SP = +1.739 kcal/mol`, mirror all-atom RMSD `1.589 Å` / heavy-atom `1.099 Å`). Symmetric Top-5 DFT refinement (`CREST 3.0.2 + Top-5 DFT Opt//SP`) totals **~11,688 s** cumulative vs **6632.1 s** for Energyinator's complete 3-tier `Opt // SP` pipeline (**1.74–1.76× faster end-to-end**), with CREST Rank #3 relaxing to **`-0.0008 kcal/mol`** (mirror all-atom RMSD **`0.0024 Å`** / heavy-atom **`0.0016 Å`**, resolving `(R)/(S)` enantiomer parity).
* **Beyond-Benchmark Chemical Case Studies (5 classes, 8 runs):** Native `Opt(gas)//SP(IEFPCM)` shifts **1,2-dichloroethane** from *anti* (18.85% *gauche* in gas) to *gauche* (**71.93%** in water, **70.97%** in DMSO). Full harmonic frequency checks (`--freq-top-n 0`) confirm true minima for protonated ethanolamine (`+1`, `ν₁ = 206.3 cm⁻¹`, `NH···O = 1.989 Å`) and L-lactate anion (`-1`, gas & water, `ν₁ = 88.3 cm⁻¹`, `OH···O⁻ = 1.760 Å`), characterize the 5-conformer open-shell 2-hydroxyethyl radical (`OC[CH2]`, UKS doublet, `<S²> = 0.7544`, 4 true minima + 1 flagged 0.49% saddle point), and recover folded *gauche* **dopamine** (`-62.4°`, 5 unique DFT conformers).

```bash
# Fast smoke test (accuracy + speedup + scaling + 4 figures)
python -m benchmarks.run_all --preset quick

# Standard publication-grade benchmark (resumable checkpoints)
python -m benchmarks.run_all --preset standard --memory "8 GB"

# Three-way open-source comparison (Energyinator vs CREST vs AQME)
python -m benchmarks.compare_tools --preset standard --tools energyinator_3tier_sp,crest_gfn2,aqme_rdkit --threads 6 --workers 2 --memory "4 GB"

# Beyond-benchmark chemical case studies (solvation, cation, radical, dopamine)
python -m benchmarks.run_case_studies --threads 6 --workers 2 --memory "4 GB"
```

---

## Installation

### System Requirements
* **OS:** Linux (x86_64), Windows 10/11 (64-bit), or macOS
* **Python:** 3.10 – 3.12 (recommended via Conda / Mamba from `conda-forge`)
* **Hardware:** Quad-core CPU and 8 GB RAM minimum (8+ cores / 16 GB+ recommended)

### Linux / macOS (Miniforge / Mamba)
```bash
git clone https://github.com/sirfilips/energy-inator.git
cd energy-inator

mamba env create -f environment.yml
conda activate energyinator
pip install --no-deps -e .
```

### Windows (Conda)
```powershell
git clone https://github.com/sirfilips/energy-inator.git
cd energy-inator

conda env create --prefix .\.venv -f environment.yml
conda activate .\.venv
pip install --no-deps -e .
```

### Docker (Linux / macOS / Windows / Servers)
Run the full RDKit + GFN-xTB + Psi4 + Streamlit stack without local Conda setup:

```bash
# Start the Streamlit Molecular Studio on http://localhost:8501
docker compose up -d

# Or build and run manually
docker build -t energyinator .
docker run --rm -p 8501:8501 -v ./output:/app/output energyinator

# Run CLI calculations with persistent outputs
docker run --rm -v ./output:/app/output energyinator \
  energyinator "CCCC" -n 30 -m b3lyp -b "6-31G(d)" -o /app/output

# Run the benchmark suite inside Docker
docker run --rm -v ./benchmarks/results:/app/benchmarks/results energyinator \
  python -m benchmarks.run_all --preset quick
```

*(Optional)* Verify your installation:
```bash
python -c "import psi4, rdkit, psutil, matplotlib; print('Psi4:', psi4.__version__, '| RDKit:', rdkit.__version__)"
xtb --version
```

---

## Web GUI (Streamlit Molecular Studio)

![Energyinator Streamlit Molecular Studio featuring 1,1'-binaphthyl in the Ketcher 2D editor and atom-indexed topology view](docs/images/gui_molecular_studio.jpg)

Launch cross-platform from any terminal:
```bash
energyinator-gui
# or: streamlit run app_gui.py
# or on Windows: double-click launch_gui.bat
```

The interface is organized into 5 tabs:
1. **3D Structure & Geometry** — Interactive 3D viewer, `HOMO`/`LUMO` orbital isosurfaces, geometry inspector, and Kabsch overlay.
2. **Torsional Scan (PES)** — 1D/2D relaxed scans with synchronized 3D hover preview and Cremer-Pople ring inversion profiles.
3. **Energetics & Populations** — Relative energy bars, Boltzmann donut chart, ensemble averages ($\langle\mu\rangle$, $\langle\text{Gap}\rangle$, $S_{\text{conf}}$), and RMSD heatmap.
4. **Data Table & Export** — Sortable table plus Excel, `.xyz`, trajectory, ORCA `.inp`, Gaussian `.gjf`, `calculation_recipe.json`, and ZIP bundle downloads.
5. **Calculation Logs** — Live execution `run.log` and Psi4 output inspector.

---

## Command-Line Interface

```bash
# Standard conformational search (auto physical cores & multi-worker Psi4)
python -m energyinator.cli "CCCC" -n 30 -m b3lyp -b 6-31G(d)

# 3-tier parallel workflow with Opt // SP refinement
python -m energyinator.cli "CC(C)Cc1ccc(C(C)C(=O)O)cc1" -n 40 \
  --use-xtb --xtb-method gfn2 --xtb-window 6.0 --xtb-top-n 5 \
  -m b3lyp -b "6-31G(d)" --sp-method wb97x-d --sp-basis def2-SVP \
  --grid-preset balanced --memory "8 GB"

# Implicit aqueous solvation + harmonic vibrational thermochemistry
python -m energyinator.cli "c1ccccc1O" --solvent water --frequencies -o ./phenol_results

# Direct evaluation of explicit conformers/isomers from a SMILES file
python -m energyinator.cli --direct --direct-list-file isomers.smi -m wb97x-d -b def2-SVP
```

### CLI Options

| Flag | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `smiles` | Positional | `None` | Target SMILES string |
| `--input-file` | `-f` | `None` | File with SMILES list for batch runs |
| `--direct` | | `False` | Evaluate specified conformer(s) directly without sampling |
| `--direct-list-file` | | `None` | JSON/text (`.smi`/`.txt`) file of conformers for direct mode |
| `--no-ff-opt` | | `False` | Skip force-field pre-relaxation in direct mode |
| `--n-conformers` | `-n` | `50` | Initial ETKDGv3 conformers to generate |
| `--rmsd-threshold` | `-r` | `0.20` | Pre-DFT RMSD deduplication threshold (Å) |
| `--post-dft-rmsd` | | `0.15` | Post-DFT RMSD deduplication threshold (Å) |
| `--ff` | | `mmff94` | Force field (`mmff94`, `mmff94s`, `uff`) |
| `--energy-window` | `-w` | `10.0` | FF energy window in kcal/mol (`0` to disable) |
| `--top-n` | | `None` | Max unique conformers forwarded to Psi4 |
| `--use-xtb` | | `False` | Enable intermediate parallel GFN-xTB tier |
| `--xtb-method` | | `gfn2` | Semiempirical method (`gfn2`, `gfn1`, `gfnff`) |
| `--xtb-sp` | | `False` | Single-point xTB instead of optimization |
| `--xtb-window` | | `6.0` | xTB energy window in kcal/mol |
| `--xtb-top-n` | | `None` | Max xTB conformers forwarded to DFT |
| `--method` | `-m` | `b3lyp` | Psi4 method (`b3lyp`, `wb97x-d`, `pbe`, `hf`, `mp2`) |
| `--basis` | `-b` | `6-31G(d)` | Psi4 basis set (`6-31G(d)`, `def2-SVP`, `def2-TZVP`, etc.) |
| `--sp-method` | | `None` | Optional high-level method for `Opt // SP` refinement |
| `--sp-basis` | | `None` | Basis set for optional `Opt // SP` refinement |
| `--sp-solvent` | | `None` | Optional IEFPCM solvent for `Opt(gas) // SP(IEFPCM)` refinement (use `gas` for gas-phase SP) |
| `--grid-preset` | | `balanced` | DFT grid & convergence preset (`fast`, `balanced`, `tight`) |
| `--geom-maxiter` | | `50` | Max geometry optimization iterations per conformer |
| `--threads` | `-t` | Physical cores | Total CPU thread budget (auto-detected via `psutil`) |
| `--workers` | | `Auto` | Parallel conformer workers (`1` for sequential) |
| `--memory` | | `'8 GB'` | Total RAM budget allocated across Psi4 worker(s) |
| `--solvent` | | `None` | Implicit IEFPCM solvent (`water`, `chloroform`, `dmso`, etc.) |
| `--frequencies` | | `False` | Harmonic frequencies and Gibbs free energy ($\Delta G^\circ$) |
| `--freq-top-n` | | `1` | Number of lowest-energy unique conformers for frequencies (`0` for all) |
| `--sp-only` | | `False` | Single-point energy only (skip optimization) |
| `--charge` / `--multiplicity` | | `Auto` | Override formal charge / spin multiplicity |
| `--temp` | | `298.15` | Temperature (K) for Boltzmann statistics & thermochemistry |
| `--seed` | | `42` | Deterministic seed for RDKit conformer embedding |
| `--strict-method` | | `False` | Disable automatic fallback if external `dftd3` is unavailable |
| `--no-checkpoint` | | `False` | Disable per-conformer checkpoint/resume |
| `--output-dir` | `-o` | `output/` | Custom output directory |

---

## Repository Structure

```text
energy-inator/
├── energyinator/     # Core package (pipeline, resources, worker, quantum, xtb, conformers, scan, analysis, export_chem)
├── gui/              # Streamlit Molecular Studio (components, tabs, services, styles)
├── benchmarks/       # Literature conformational accuracy, 3-tier speedup, and parallel scaling suite + figure generator
├── tests/            # Automated pytest unit and integration suite
├── app_gui.py        # Streamlit entrypoint
├── AGENTS.md         # Engineering and scientific invariants for AI coding agents
├── Dockerfile        # Micromamba container image (RDKit + GFN-xTB + Psi4 + GUI)
├── docker-compose.yml # Local/server Compose config for GUI and CLI profiles
├── environment.yml   # Conda / Mamba environment specification
├── pyproject.toml    # Package metadata, scripts, pytest & ruff configuration
└── CITATION.cff      # Machine-readable citation metadata
```

Run the test suite with:
```bash
python -m pytest -v
```

---

## How to Cite

If you use **Energyinator** in research, education, or publications, please cite the **ChemRxiv preprint (v1)** ([10.26434/chemrxiv.15015206/v1](https://doi.org/10.26434/chemrxiv.15015206/v1)) and/or the software archive using [CITATION.cff](CITATION.cff). For software reproducibility, the BibTeX entry below cites the specific **v1.4.0** version DOI ([10.5281/zenodo.25896670](https://doi.org/10.5281/zenodo.25896670)); to refer to the latest release across all versions, use the **Concept DOI** ([10.5281/zenodo.25699450](https://doi.org/10.5281/zenodo.25699450)).

```bibtex
@article{zanardi2026energyinator_preprint,
  author  = {Zanardi, Filippo},
  title   = {Energyinator: An Open-Source, Parallel 3-Tier Framework for Conformational Search, Semiempirical Screening, and Reproducible Quantum Chemistry},
  journal = {ChemRxiv},
  year    = {2026},
  doi     = {10.26434/chemrxiv.15015206/v1},
  url     = {https://doi.org/10.26434/chemrxiv.15015206/v1},
  note    = {Preprint (v1)}
}

@software{zanardi2026energyinator,
  author       = {Zanardi, Filippo},
  title        = {Energyinator: Hybrid 3-Tier Framework for Conformational Sampling, Semiempirical Screening (GFN-xTB), and Quantum Chemistry (Psi4)},
  version      = {1.4.0},
  year         = {2027},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25896670},
  license      = {MIT},
  url          = {https://github.com/sirfilips/energy-inator}
}
```

Underlying methods: **RDKit** ([rdkit.org](https://www.rdkit.org)) · **ETKDGv3** (Wang et al., *J. Chem. Inf. Model.* 2020, 60, 2044) · **GFN2-xTB** (Bannwarth, Ehlert & Grimme, *J. Chem. Theory Comput.* 2019, 15, 1652) · **Psi4** (Smith et al., *J. Chem. Phys.* 2020, 152, 184108) · **Kabsch Alignment** (*Acta Cryst. A* 1976, 32, 922) · **FAIR Principles** (Wilkinson et al., *Sci. Data* 2016, 3, 160018).

---

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md). Released under the **MIT License** ([LICENSE](LICENSE)).
