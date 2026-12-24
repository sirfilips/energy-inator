# Contributing to Energyinator

Thank you for your interest in contributing to **Energyinator**! Contributions improving scientific rigor, documentation, usability, or software quality are warmly welcomed.

## Development Setup

1. **Fork and clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/energy-inator.git
   cd energy-inator
   ```

2. **Create the Conda environment** (installs Python, Psi4, RDKit, GFN-xTB, GUI packages, `pytest`, and `ruff`):
   ```bash
   conda env create -f environment.yml
   conda activate energyinator
   pip install --no-deps -e .
   ```

## Running Tests & Linting

Before opening a pull request, please run both the linter and the test suite locally:

```bash
# Lint check (same rule set as CI)
ruff check energyinator gui tests benchmarks app_gui.py Energyinator.py

# Bytecode compilation check
python -m compileall -q app_gui.py Energyinator.py energyinator gui tests benchmarks

# Full unit test suite
pytest -v
```

## Contribution Guidelines

- **Language**: All code, comments, docstrings, UI strings, logs, and documentation should be written in clear English.
- **Scientific Reproducibility**:
  - Do not introduce silent fallbacks that alter quantum-chemical methods or physical constants without explicit logging/warning.
  - Centralize physical constants (e.g., Hartree-to-kcal/mol CODATA values) instead of duplicating magic numbers.
  - When adding or modifying benchmark systems, include full bibliographic references and reference levels of theory.
- **FAIR Metadata**: Preserve backward compatibility of `result.json` and `calculation_recipe.json` fields when possible.
- **Tests**: Add unit tests under `tests/` for new functionality or bug fixes. Prefer deterministic seeds for stochastic RDKit conformer generation inside tests.
- **Commits & Pull Requests**: Keep PRs focused and concise, reference any related issue, and update `CHANGELOG.md` and `README.md` when adding user-facing features.

## Reporting Issues

Please use the provided GitHub Issue Templates and include:
- Operating system and Python version
- Installed versions of RDKit, Psi4, and xTB
- Minimal reproducible example (SMILES string, CLI command or GUI settings)
- Full error traceback or relevant `run.log` excerpt
