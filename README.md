# Energyinator

[![CI](https://github.com/sirfilips/energy-inator/actions/workflows/ci.yml/badge.svg)](https://github.com/sirfilips/energy-inator/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**High-Efficiency Hybrid Framework for Conformational Sampling, Semiempirical Screening (GFN-xTB), and Quantum Chemistry (Psi4)**

Energyinator is an integrated Python platform designed to automate three-dimensional conformational searching and accurate quantum-mechanical characterization of organic molecular systems starting from SMILES strings or structure files. It implements a **3-tier hierarchical workflow** that balances scientific accuracy against computational cost by combining:

1. **RDKit**: Stochastic conformer generation (ETKDGv3 algorithm) and classical force-field pre-relaxation (**MMFF94 / MMFF94s / UFF**).
2. **GFN-xTB (Grimme Lab, Bonn)**: Fast intermediate semiempirical tight-binding quantum refinement and filtering (**GFN2-xTB / GFN1-xTB / GFN-FF**).
3. **Psi4**: High-precision *ab initio* quantum chemistry (**DFT** with empirical dispersion corrections, **HF**, **MP2**), implicit continuum solvation (IEFPCM), and vibrational frequencies.

The platform ships with an interactive **Streamlit Molecular Studio** featuring a 2D sketcher, a WebGL 3D viewer with **molecular orbital isosurfaces (HOMO/LUMO)**, relaxed torsional potential energy surface scans (**1D/2D PES** and **cyclic ring inversion**), **Boltzmann ensemble-averaged properties**, a **scientific benchmark & validation suite**, and automated **HPC/FAIR exports** (ORCA, Gaussian, multi-frame XYZ, and calculation recipes).

---

## 3-Tier Workflow Architecture

```mermaid
flowchart TD
    SMILES["SMILES String / 2D Structure"] --> Tier1["Tier 1: RDKit ETKDGv3"]
    Tier1 --> RelaxFF["Pre-relaxation (MMFF94 / UFF)"]
    RelaxFF --> FilterFF["RMSD Deduplication & Classical Energy Window"]

    FilterFF --> Tier2["Tier 2 (Optional): GFN-xTB"]
    Tier2 --> RelaxXTB["Semiempirical Optimization (GFN2-xTB)"]
    RelaxXTB --> FilterXTB["xTB Energy Window & Re-ranking"]

    FilterXTB --> Tier3["Tier 3: Psi4 Quantum Engine"]
    Tier3 --> DFT["Geometry Optimization / Single-Point DFT"]
    DFT --> Dedupl["Post-DFT RMSD Deduplication"]
    Dedupl --> Freq["Vibrational Frequencies & Thermochemistry (Gibbs ΔG°)"]

    Freq --> Ensemble["Boltzmann Ensemble Properties & S_conf"]
    Ensemble --> HPC["HPC Exports (ORCA .inp, Gaussian .gjf, Multi-XYZ, FAIR Recipe)"]
```

---

## Key Features

### 1. Conformational Sampling & Filtering
* **Multithreaded Stochastic Generation**: 3D conformational sampling with RDKit's ETKDGv3 algorithm handling stereochemistry and complex ring systems.
* **Classical Force Fields**: Pre-relaxation using **MMFF94** (or MMFF94s), with automatic fallback to **UFF** when parameters are unavailable.
* **Dual RMSD Deduplication (Pre- & Post-DFT)**: Removes duplicate structures both before and after quantum optimization (`GetBestRMS` with symmetry automorphisms) to catch collapsed minima.
* **Direct Conformer Energy Mode**: Evaluate single user-supplied conformers or explicit SMILES/structure lists directly without exploratory sampling or filtering.
* **Automatic Electronic State Detection**: Infers net formal charge and spin multiplicity ($2S+1$) automatically, with manual override support.

### 2. Intermediate Semiempirical Quantum Tier (GFN-xTB)
* **Native xTB Integration**: Supports Stefan Grimme's tight-binding suite (**GFN2-xTB**, GFN1-xTB, and GFN-FF).
* **Accelerated DFT Convergence**: Pre-optimizes conformers semiempirically in seconds so Psi4 starts near true quantum minima, reducing SCF cycles and optimization steps.
* **xTB Energy-Window Filtering**: Discards high-energy rotamers before running expensive *ab initio* DFT calculations.

### 3. Psi4 Quantum Engine (DFT & *Ab Initio*)
* **Broad Method & Basis Support**: Hybrid DFT (`B3LYP`, `wB97X-D`, `PBE`), *ab initio* (`HF`, `MP2`) paired with standard basis sets (`6-31G(d)`, `6-311+G(d,p)`, `def2-SVP`, `3-21G`, `STO-3G`).
* **Implicit Solvation (IEFPCM)**: Dielectric continuum solvation for water, chloroform, DMSO, methanol, toluene, acetonitrile, and dichloromethane.
* **Vibrational Thermochemistry**: Computes harmonic frequencies for zero-point vibrational energy (ZPVE), enthalpy ($H$), entropy ($S$), and Gibbs free energy ($\Delta G^\circ_{298}$).

### 4. Ensemble Thermodynamics
* **Boltzmann-Weighted Observables**: Computes macroscopic ensemble averages weighted over equilibrium conformer populations:
  $$\langle \mu \rangle = \sum_i p_i \mu_i \quad (\text{Average dipole moment}) \qquad \langle \text{Gap} \rangle = \sum_i p_i \Delta E_{\text{HOMO-LUMO}, i}$$
* **Conformational Mixing Entropy ($S_{\text{conf}}$)**: Quantifies the entropic stabilization from molecular flexibility:
  $$S_{\text{conf}} = -R \sum_{i=1}^{N} p_i \ln p_i, \quad \Delta G_{\text{conf}} = -T S_{\text{conf}}$$
* **Degeneracy Handling ($g_i$)**: Accounts for collapsed/symmetry-equivalent microstates when computing Boltzmann populations.

### 5. 3D Visualization & Orbital Isosurfaces (HOMO / LUMO)
* **Volumetric Molecular Orbital Rendering**: Generates Psi4 Gaussian Cube files and renders interactive 3D orbital lobes (positive in blue, negative in red) with adjustable isovalue and opacity.
* **Conformer Overlay**: Kabsch (SVD) optimal rigid-body alignment to visually compare any conformer against the global minimum.
* **Integrated Geometry Inspector**: Measure bond distances (Å), valence angles (°), and dihedral angles (°) directly on calculated coordinates.

### 6. Relaxed Torsional Scans (1D/2D PES & Ring Inversion)
* **Auto-Detection of Rotatable Bonds & Rings**: Automatically identifies flexible single bonds and cyclic substructures (4-membered and larger).
* **1D Relaxed PES Scan with Live 3D Hover**: Scans dihedrals from 0° to 360° with synchronized Plotly + 3Dmol.js playback.
* **2D Potential Energy Maps (Ramachandran-like)**: Interactive 2D contour maps and 3D surfaces for coupled dihedral pairs.
* **Cyclic Ring Inversion & Puckering**: Cremer-Pople-inspired 6-membered ring inversion (Chair → Half-Chair → Twist ↔ Boat → Inverted Chair) plus generic endocyclic scans for rings of arbitrary size.

### 7. Scientific Validation & Benchmark Suite
* **Curated Literature Reference Systems**:
  * **$n$-Butane**: Anti vs Gauche torsional equilibrium ($\Delta E_{\text{ref}} = 0.86\text{ kcal/mol}$, CCSD(T)/CBS, Dixon et al. 2000).
  * **1,2-Ethanediol**: Intramolecular H-bond breaking Gauche vs Anti ($\Delta E_{\text{ref}} = 1.95\text{ kcal/mol}$, Howard & Jardon 1998).
  * **Cyclohexane**: Chair vs Twist-Boat ring inversion ($\Delta E_{\text{ref}} = 5.50\text{ kcal/mol}$, Squillacote et al. 1975).
* **Automated Geometric Tracking**: Classifies target conformers using characteristic dihedral angles.
* **Exportable Reports**: Computes Mean Absolute Error (MAE in kcal/mol) and generates annotated CSV and Markdown reports.

### 8. FAIR Interoperability & HPC Exports
* **ORCA Input Generator (`.inp`)**: Ready-to-run input templates with dispersion, `%pal`, `%maxcore`, solvation, and optimized coordinates.
* **Gaussian Input Generator (`.gjf`)**: Route section with `%chk`, `%mem`, `%nprocshared`, coordinates, and PCM options.
* **Multi-Frame XYZ Trajectory**: Concatenated `.xyz` ensemble compatible with PyMOL, VMD, Avogadro, ChimeraX, and Ovito.
* **FAIR Run Recipe (`calculation_recipe.json`)**: Structured metadata capturing software versions, platform details, parameters, and ensemble summary statistics.
* **Full ZIP Bundle**: One-click download containing all geometries, tables, HPC templates, recipe JSON, and scientific summary report.

### 9. 2D Molecular Editor (Ketcher) & PubChem Resolver
* **Integrated Ketcher 2D Sketcher**: Draw and edit molecules directly inside the web interface with live SMILES synchronization.
* **PubChem Name Resolver**: Look up molecules by common name (e.g., *ibuprofen*, *aspirin*, *caffeine*) to fetch canonical SMILES via PubChem, NCBI E-utilities, and NIH Cactus.

---

## System Requirements

| Requirement | Minimum | Recommended |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11 (64-bit), Linux (x86_64), macOS | Windows 11 or Ubuntu 22.04+ |
| **Python** | 3.10 | 3.10 – 3.12 |
| **Package Manager** | Miniconda or Anaconda | Miniconda |
| **RAM** | 8 GB | 16 GB+ |
| **CPU** | Quad-Core | 8+ Cores (multithreading for Psi4, xTB, and RDKit) |
| **Disk Space** | 5 GB | 10 GB+ |

---

## Quick Installation

### 1. Clone the Repository
```bash
git clone https://github.com/sirfilips/energy-inator.git
cd energy-inator
```

### 2. Create the Conda Environment
The environment file installs Python, Psi4, RDKit, GFN-xTB, and GUI dependencies:

```bash
conda env create --prefix .\.venv -f environment.yml
conda activate .\.venv
```

If you already have an active Conda environment:
```bash
conda install -c conda-forge psi4 rdkit xtb
pip install streamlit plotly py3dmol openpyxl tqdm streamlit-ketcher requests
```

---

## Usage

### Web Graphical Interface (Streamlit Molecular Studio)

After installing the package (`pip install --no-deps -e .`), launch the GUI cross-platform from any terminal:
```bash
energyinator-gui
```

On Windows, you can also double-click the launcher script:
```text
launch_gui.bat
```

Or invoke Streamlit directly:
```bash
streamlit run app_gui.py
```

The GUI is organized into 5 specialized tabs:

1. **3D Structure & Geometry**:
   * Interactive WebGL 3D viewer (rotate, zoom, pan).
   * **Orbital Isosurface**: Volumetric 3D rendering for **HOMO** / **LUMO** and adjacent orbitals with adjustable isovalue and opacity.
   * **Geometry Inspector**: Measure distances (Å), bond angles (°), and dihedrals (°).
   * **Conformer Overlay**: Kabsch alignment comparing any conformer against the global minimum.
2. **Torsional Scan (PES)**:
   * 1D relaxed or rigid torsional scan with live hover-linked 3D preview and playback slider.
   * 2D Ramachandran-like contour map and 3D potential energy surface for coupled rotors.
   * Cyclic ring inversion (Cremer-Pople 6-membered rings) and generic endocyclic scans.
3. **Energetics & Populations**:
   * Relative energy bar chart ($\Delta E$) and Boltzmann population donut chart.
   * **Ensemble Thermodynamics** card with $\langle\mu\rangle$, $\langle\text{Gap}\rangle$, conformational entropy ($S_{\text{conf}}$), and $-TS_{\text{conf}}$.
   * Dipole moments, pairwise RMSD diversity heatmap, and HOMO-LUMO reactivity diagram.
4. **Data Table & Export**:
   * Complete sortable conformer table with energies, populations, electronic properties, and file names.
   * Downloads for Excel (`.xlsx`), global minimum `.xyz`, multi-frame `.xyz` trajectory, **ORCA** (`.inp`), **Gaussian** (`.gjf`), `calculation_recipe.json`, and the complete **ZIP** bundle.
5. **Calculation Logs**:
   * Live execution `run.log` and raw Psi4 output (`psi4_output.dat`).

---

## Command-Line Interface (CLI)

Energyinator can be executed headlessly for scripting, HPC clusters, or batch jobs:

```bash
# Standard conformational search with B3LYP/6-31G(d)
python -m energyinator.cli "CCCC" -n 30 -m b3lyp -b 6-31G(d)

# 3-tier hierarchical workflow with semiempirical GFN2-xTB pre-screening
python -m energyinator.cli "CCO" -n 50 --use-xtb --xtb-method gfn2 --xtb-window 6.0 --top-n 5

# Implicit aqueous solvation and Gibbs free energy thermochemistry
python -m energyinator.cli "c1ccccc1O" --solvent water --frequencies -o ./phenol_results

# Direct energy evaluation of explicit conformers/isomers from a file
python -m energyinator.cli --direct --direct-list-file isomers.smi -m wb97x-d -b def2-SVP
```

### CLI Argument Reference

| Flag | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `smiles` | Positional | `None` | SMILES string of the target molecule |
| `--input-file` | `-f` | `None` | Text file containing a list of SMILES for batch runs |
| `--direct` | | `False` | Evaluate specified SMILES/conformers directly without conformational search |
| `--direct-list-file` | | `None` | JSON or text file (`.smi`/`.txt`) with conformers and optional labels for direct mode |
| `--no-ff-opt` | | `False` | In direct mode, skip Force Field pre-relaxation |
| `--n-conformers` | `-n` | `50` | Number of initial stochastic conformers to generate |
| `--rmsd-threshold` | `-r` | `0.20` | Classical RMSD threshold (Å) for RDKit deduplication |
| `--post-dft-rmsd` | | `0.15` | Post-DFT RMSD threshold (Å) to deduplicate collapsed minima |
| `--ff` | | `mmff94` | Classical force field (`mmff94`, `mmff94s`, `uff`) |
| `--energy-window` | `-w` | `10.0` | FF energy window in kcal/mol (`0` to disable) |
| `--top-n` | | `None` | Maximum number of unique conformers forwarded to Psi4 |
| `--use-xtb` | | `False` | **Enable the intermediate semiempirical GFN-xTB tier** |
| `--xtb-method` | | `gfn2` | Semiempirical method (`gfn2`, `gfn1`, `gfnff`) |
| `--xtb-sp` | | `False` | Run single-point xTB instead of geometry optimization |
| `--xtb-window` | | `6.0` | xTB energy window in kcal/mol for pre-DFT filtering |
| `--xtb-top-n` | | `None` | Maximum number of xTB conformers forwarded to DFT |
| `--method` | `-m` | `b3lyp` | Quantum method (`b3lyp`, `wb97x-d`, `pbe`, `hf`, `mp2`) |
| `--basis` | `-b` | `6-31G(d)` | Basis set for Psi4 (`6-31G(d)`, `6-311+G(d,p)`, `def2-SVP`, etc.) |
| `--solvent` | | `None` | Implicit PCM solvent (`water`, `chloroform`, `dmso`, etc.) |
| `--frequencies` | | `False` | Compute vibrational frequencies and Gibbs free energy ($\Delta G^\circ$) |
| `--threads` | `-t` | `8` | Number of CPU threads for parallel calculations |
| `--memory` | | `'8 GB'` | Maximum RAM allocated to Psi4 |
| `--sp-only` | | `False` | Single-point energy only instead of geometry optimization |
| `--charge` | | `Auto` | Override formal molecular charge |
| `--multiplicity` | | `Auto` | Override spin multiplicity |
| `--temp` | | `298.15` | Temperature in Kelvin for Boltzmann statistics |
| `--output-dir` | `-o` | `output/` | Custom output directory |

---

## Unit Tests

The repository includes an automated unit test suite covering conformer generation, GFN-xTB integration, Psi4 calculations, orbital cube generation, Kabsch geometry alignment, 1D/2D PES & ring inversion scans, ensemble thermodynamics, benchmarking, direct energy mode, and FAIR exports:

```bash
python -m pytest -v
```

---

## Extended Scientific Benchmark Suite

For publication-grade validation against literature **CCSD(T)/CBS** references (11 equilibria across 5 interaction classes) plus a **2-tier vs 3-tier (GFN2-xTB) speedup ablation** and automated 300 DPI figures, see [benchmarks/README.md](benchmarks/README.md):

```bash
# Fast smoke test (~1–2 min)
python -m benchmarks.run_all --preset quick

# Standard publication-ready benchmark (~20–45 min)
python -m benchmarks.run_all --preset standard --threads 4 --memory "4 GB"

# Full high-accuracy benchmark (resumable, multi-hour)
python -m benchmarks.run_all --preset full --threads 8 --memory "8 GB"
```

---

## References & Citations

If you use **Energyinator** in research, theses, or publications, please cite the underlying computational methods and software:

* **RDKit**: Landrum, G. et al. *RDKit: Open-source cheminformatics*. [https://www.rdkit.org](https://www.rdkit.org)
* **Psi4**: Smith, D. G. A. et al. *Psi4 1.4: Open-Source Software for High-Throughput Quantum Chemistry*. *J. Chem. Phys.* **2020**, 152, 184108.
* **GFN-xTB**: Bannwarth, C.; Ehlert, S.; Grimme, S. *GFN2-xTB—An Accurate and Broadly Parametrized Self-Consistent Tight-Binding Quantum Chemical Method*. *J. Chem. Theory Comput.* **2019**, 15, 3, 1652–1671.
* **ETKDGv3 Algorithm**: Wang, S.; Riniker, S. *Better Informed Distance Geometry: Using Classical Molecular Dynamics to Improve RDKit's Conformation Generation*. *J. Chem. Inf. Model.* **2020**, 60, 4, 2044–2058.
* **Kabsch Alignment**: Kabsch, W. *A solution for the best rotation to relate two sets of vectors*. *Acta Cryst. A* **1976**, 32, 922–923.
* **FAIR Guiding Principles**: Wilkinson, M. D. et al. *The FAIR Guiding Principles for scientific data management and stewardship*. *Sci. Data* **2016**, 3, 160018.

---

## How to Cite

If you use **Energyinator** in research, education, or publications, please cite the software using the metadata in [CITATION.cff](CITATION.cff):

```bibtex
@software{zanardi2026energyinator,
  author       = {Zanardi, Filippo},
  title        = {Energyinator: Hybrid 3-Tier Framework for Conformational Sampling, Semiempirical Screening (GFN-xTB), and Quantum Chemistry (Psi4)},
  version      = {1.1.0},
  year         = {2026},
  license      = {MIT},
  url          = {https://github.com/sirfilips/energy-inator}
}
```

---

## Contributing & Changelog

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Release notes are tracked in [CHANGELOG.md](CHANGELOG.md).

---

## License

This project is distributed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
