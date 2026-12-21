"""Energyinator: Conformer Generation and Quantum Chemistry Energy Calculator.

Backward-compatible entry point delegating to the modular energyinator package.
"""

from energyinator.config import CalculationConfig
from energyinator.pipeline import run_pipeline
from energyinator.cli import main
from energyinator import calculate_psi4_energy

# Maintain legacy module-level variables for backward compatibility
PSI4_MEMORY = '8 GB'
PSI4_THREADS = 8
PSI4_METHOD = 'b3lyp'
PSI4_BASIS = '6-31G(d)'

__all__ = [
    "CalculationConfig",
    "run_pipeline",
    "main",
    "calculate_psi4_energy",
    "PSI4_MEMORY",
    "PSI4_THREADS",
    "PSI4_METHOD",
    "PSI4_BASIS",
]

if __name__ == "__main__":
    main()
