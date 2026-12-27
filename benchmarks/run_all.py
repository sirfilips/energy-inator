"""Unified CLI orchestrating the extended accuracy benchmark, speedup ablation, and figures.

Examples:
    python -m benchmarks.run_all --preset quick
    python -m benchmarks.run_all --preset standard --threads 4 --memory "4 GB"
    python -m benchmarks.run_all --preset full --threads 8 --memory "8 GB"
"""

import argparse
import sys

from benchmarks.plot_results import generate_all_figures
from benchmarks.run_accuracy_benchmark import run_accuracy_benchmark
from benchmarks.run_scaling_benchmark import run_scaling_benchmark
from benchmarks.run_speedup_benchmark import run_speedup_benchmark
from energyinator.resources import default_physical_cores


def main():
    parser = argparse.ArgumentParser(description="Energyinator Extended Scientific Benchmark Suite")
    parser.add_argument("--preset", choices=["quick", "standard", "full"], default="quick")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--threads", type=int, default=default_physical_cores())
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--grid-preset", choices=["fast", "balanced", "tight"], default="balanced")
    parser.add_argument("--memory", type=str, default="8 GB")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Ignore existing checkpoints and recompute all jobs.")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--skip-speedup", action="store_true")
    parser.add_argument("--skip-scaling", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir or f"benchmarks/results/{args.preset}"

    if not args.skip_accuracy:
        run_accuracy_benchmark(
            preset=args.preset,
            output_dir=out_dir,
            threads=args.threads,
            memory=args.memory,
            workers=args.workers,
            dft_grid_preset=args.grid_preset,
            force=args.force,
        )

    if not args.skip_speedup:
        run_speedup_benchmark(
            preset=args.preset,
            output_dir=out_dir,
            threads=args.threads,
            memory=args.memory,
            workers=args.workers,
            dft_grid_preset=args.grid_preset,
            seed=args.seed,
            force=args.force,
        )

    if not args.skip_scaling:
        run_scaling_benchmark(
            preset=args.preset,
            output_dir=out_dir,
            memory=args.memory,
            workers=args.workers,
            seed=args.seed,
            force=args.force,
        )

    if not args.skip_plots:
        generate_all_figures(out_dir)

    print(f"\nAll requested benchmark stages completed. Results directory: {out_dir}")


if __name__ == "__main__":
    sys.exit(main() or 0)
