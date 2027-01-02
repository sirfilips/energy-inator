"""Hardware-aware CPU topology detection, memory parsing, and parallel worker scheduling.

Uses only stdlib and optional psutil (zero Psi4/RDKit imports) so it is safe to import
in lightweight launcher processes and worker initializers.
"""

import os
import re
from typing import Any, Dict, Optional, Tuple


def detect_cpu_topology() -> Dict[str, Any]:
    """Detects physical CPU cores and logical threads on the current host.

    Returns a dict with:
      - physical_cores: number of physical cores (falls back to logical threads if unknown)
      - logical_threads: number of logical CPUs / hardware threads
      - recommended_threads: recommended thread budget for BLAS/OpenMP workloads (physical cores)
    """
    logical = os.cpu_count() or 2
    physical: Optional[int] = None

    try:
        import psutil  # type: ignore

        p_val = psutil.cpu_count(logical=False)
        l_val = psutil.cpu_count(logical=True)
        if l_val and l_val > 0:
            logical = int(l_val)
        if p_val and p_val > 0:
            physical = int(p_val)
    except Exception:
        physical = None

    if physical is None or physical <= 0:
        physical = logical

    # Ensure physical never exceeds logical
    physical = min(physical, logical)

    return {
        "physical_cores": int(physical),
        "logical_threads": int(logical),
        "recommended_threads": max(1, int(physical)),
    }


def default_physical_cores() -> int:
    """Returns the recommended physical-core thread budget for DFT / OpenMP workloads."""
    return detect_cpu_topology()["recommended_threads"]


def parse_memory_mb(mem_str: str) -> int:
    """Parses a human-readable memory string (e.g. '8 GB', '4096 MB', '2.5 GB') into integer MB.

    Defaults to 4096 MB on parse failure and clamps minimum to 512 MB.
    """
    if mem_str is None:
        return 4096
    raw = str(mem_str).strip()
    if not raw:
        return 4096

    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]*)\s*$", raw)
    if not m:
        return 4096

    value = float(m.group(1))
    unit = m.group(2).lower()

    if unit in ("", "mb", "mib", "m"):
        mb = value
    elif unit in ("gb", "gib", "g"):
        mb = value * 1024.0
    elif unit in ("tb", "tib", "t"):
        mb = value * 1024.0 * 1024.0
    elif unit in ("kb", "kib", "k"):
        mb = value / 1024.0
    else:
        return 4096

    return max(512, int(round(mb)))


def format_memory_mb(mb: int) -> str:
    """Formats an integer memory size in MB into a Psi4-compatible memory string."""
    safe_mb = max(512, int(mb))
    return f"{safe_mb} MB"


def recommend_psi4_worker_profile(
    stage: str,
    basis: str,
    method: str,
    total_threads: int,
) -> Tuple[int, int]:
    """Recommends (min_mem_per_worker_mb, prefer_threads_per_worker) for a Psi4 stage.

    Heavy stages (SP refinement, frequencies, MP2, or TZ/diffuse/def2-SVP bases) allocate
    more memory per worker and prefer >=2 threads per worker when CPU budget allows,
    reducing duplicated process RSS and improving DF-SCF/BLAS cache locality.
    """
    stage_l = (stage or "").lower().strip()
    basis_l = (basis or "").lower().strip()
    method_l = (method or "").lower().strip()
    heavy = (
        stage_l in ("sp_refine", "direct_sp_refine", "freq", "direct_freq")
        or "tz" in basis_l
        or "qz" in basis_l
        or "aug" in basis_l
        or "+" in basis_l
        or "def2-svp" in basis_l
        or "mp2" in method_l
    )
    if heavy:
        tpw = 2 if int(total_threads) >= 4 else 1
        return 1536, tpw
    return 1024, 1


def plan_parallel_execution(
    n_tasks: int,
    total_threads: int,
    total_memory: str = "4 GB",
    max_workers: Optional[int] = None,
    min_mem_per_worker_mb: int = 1024,
    prefer_threads_per_worker: int = 1,
    clamp_to_physical: bool = True,
    worker_overhead_mb: int = 0,
) -> Tuple[int, int, str]:
    """Plans (n_workers, threads_per_worker, worker_memory_str) for multi-conformer batches.

    Example on a 4-physical-core / 8-logical-thread CPU with 8 GB RAM:
      - 5 tasks (auto) -> (4, 1, "2048 MB")
      - 2 tasks (auto) -> (2, 2, "4096 MB")
      - 1 task  (auto) -> (1, 4, "8192 MB")
    """
    n_tasks = max(0, int(n_tasks))
    total_threads = max(1, int(total_threads))
    total_mem_mb = parse_memory_mb(total_memory)
    min_mem_mb = max(128, int(min_mem_per_worker_mb))
    prefer_tpw = max(1, int(prefer_threads_per_worker))
    overhead_mb = max(0, int(worker_overhead_mb))

    if max_workers is None and clamp_to_physical:
        phys_cores = detect_cpu_topology()["physical_cores"]
        effective_threads = max(1, min(total_threads, phys_cores))
    else:
        effective_threads = total_threads

    if n_tasks <= 1 or (max_workers is not None and max_workers <= 1):
        return 1, effective_threads, format_memory_mb(total_mem_mb)

    max_by_mem = max(1, total_mem_mb // (min_mem_mb + overhead_mb))

    if max_workers is None:
        max_by_threads = max(1, effective_threads // prefer_tpw)
        n_workers = min(n_tasks, max_by_mem, max_by_threads)
    else:
        n_workers = min(n_tasks, int(max_workers), max_by_mem, max(1, effective_threads))

    n_workers = max(1, int(n_workers))
    threads_per_worker = max(1, effective_threads // n_workers)
    if overhead_mb > 0 and n_workers > 1:
        mem_per_worker_mb = min(total_mem_mb, max(min_mem_mb, (total_mem_mb // n_workers) - overhead_mb))
    else:
        mem_per_worker_mb = min(total_mem_mb, max(min_mem_mb, total_mem_mb // n_workers))
    if mem_per_worker_mb < 512:
        mem_per_worker_mb = 512

    return n_workers, threads_per_worker, format_memory_mb(mem_per_worker_mb)
