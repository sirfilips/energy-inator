"""Windows-safe isolated multi-process worker pool for Psi4 quantum calculations.

CRITICAL: This module intentionally avoids importing `psi4` or `energyinator.quantum`
at top level so spawned worker processes can configure isolated `PSI_SCRATCH` and
OpenMP/MKL thread environment variables BEFORE Psi4 loads its native libraries.
"""

import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
import multiprocessing as mp
import os
import shutil
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("energyinator")

_WORKER_STATE: Dict[str, Any] = {}


def _cleanup_worker_scratch() -> None:
    """Closes Psi4 handles and removes the worker's private scratch directory."""
    scratch_dir = _WORKER_STATE.get("scratch_dir")
    try:
        from energyinator.quantum import close_psi4

        close_psi4()
    except Exception:
        pass
    try:
        os.chdir(tempfile.gettempdir())
    except Exception:
        pass
    if scratch_dir and os.path.isdir(scratch_dir):
        shutil.rmtree(scratch_dir, ignore_errors=True)
    _WORKER_STATE.clear()


def _init_psi4_worker(
    base_scratch_dir: str,
    threads_per_worker: int,
    memory_per_worker: str,
    basis: str,
    log_dir: Optional[str],
) -> None:
    """Initializes an isolated Psi4 runtime inside a spawned worker process."""
    pid = os.getpid()
    base_scratch_abs = os.path.abspath(base_scratch_dir)
    log_dir_abs = os.path.abspath(log_dir) if log_dir else None
    worker_scratch = os.path.join(base_scratch_abs, f"worker_{pid}")
    os.makedirs(worker_scratch, exist_ok=True)

    # Set scratch and BLAS/OpenMP thread limits BEFORE importing Psi4
    os.environ["PSI_SCRATCH"] = worker_scratch
    thread_str = str(max(1, int(threads_per_worker)))
    os.environ["OMP_NUM_THREADS"] = thread_str
    os.environ["MKL_NUM_THREADS"] = thread_str
    os.environ["OPENBLAS_NUM_THREADS"] = thread_str
    os.environ["NUMEXPR_NUM_THREADS"] = thread_str

    worker_log: Optional[str] = None
    if log_dir_abs:
        os.makedirs(log_dir_abs, exist_ok=True)
        worker_log = os.path.join(log_dir_abs, f"psi4_worker_{pid}.dat")

    from energyinator.quantum import setup_psi4

    # Change worker cwd to its private scratch directory so PCMSolver files
    # (PEDRA.OUT, cavity.npz, etc.) never collide across concurrent workers.
    os.chdir(worker_scratch)

    setup_psi4(
        memory=memory_per_worker,
        threads=max(1, int(threads_per_worker)),
        basis=basis,
        log_file=worker_log,
        scratch_dir=worker_scratch,
    )

    _WORKER_STATE["scratch_dir"] = worker_scratch
    _WORKER_STATE["log_file"] = worker_log
    atexit.register(_cleanup_worker_scratch)


def _execute_psi4_task(task: Dict[str, Any]) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Executes a single Psi4 calculation task inside an initialized worker process."""
    from energyinator.quantum import cleanup_psi4_residual_files, run_psi4_calculation

    idx = int(task["index"])
    kwargs = dict(task["kwargs"])
    try:
        res = run_psi4_calculation(**kwargs)
    except Exception as err:
        logger.warning("Worker PID %d failed on task %d: %r", os.getpid(), idx, err)
        res = None
    finally:
        scratch_dir = _WORKER_STATE.get("scratch_dir")
        if scratch_dir:
            cleanup_psi4_residual_files(scratch_dir)
    return idx, res


def run_psi4_batch(
    tasks: List[Dict[str, Any]],
    n_workers: int,
    threads_per_worker: int,
    memory_per_worker: str,
    basis: str,
    base_scratch_dir: str,
    log_dir: Optional[str] = None,
    on_complete: Optional[Callable[[int, Optional[Dict[str, Any]]], None]] = None,
    setup_in_process: bool = False,
) -> List[Optional[Dict[str, Any]]]:
    """Executes a batch of Psi4 tasks either sequentially or across isolated worker processes.

    Each entry in `tasks` must be a dict with:
      - "index": int identifier for ordering & callback reporting
      - "kwargs": dict of keyword arguments for `energyinator.quantum.run_psi4_calculation`

    Returns a list of result dicts ordered strictly by ascending `task["index"]`.
    """
    if not tasks:
        return []

    base_scratch_dir = os.path.abspath(base_scratch_dir)
    log_dir = os.path.abspath(log_dir) if log_dir else None

    sorted_tasks = sorted(tasks, key=lambda t: int(t["index"]))
    pos_by_index = {int(t["index"]): pos for pos, t in enumerate(sorted_tasks)}
    results: List[Optional[Dict[str, Any]]] = [None] * len(sorted_tasks)

    effective_workers = max(1, min(int(n_workers), len(sorted_tasks)))

    if effective_workers <= 1:
        from energyinator.quantum import run_psi4_calculation, setup_psi4

        if setup_in_process:
            os.makedirs(base_scratch_dir, exist_ok=True)
            log_file = os.path.join(log_dir, "psi4_output.dat") if log_dir else None
            setup_psi4(
                memory=memory_per_worker,
                threads=max(1, int(threads_per_worker)),
                basis=basis,
                log_file=log_file,
                scratch_dir=base_scratch_dir,
            )

        for task in sorted_tasks:
            idx = int(task["index"])
            try:
                res = run_psi4_calculation(**task["kwargs"])
            except Exception as err:
                logger.warning("Sequential Psi4 task %d failed: %r", idx, err)
                res = None
            results[pos_by_index[idx]] = res
            if on_complete is not None:
                on_complete(idx, res)
        return results

    os.makedirs(base_scratch_dir, exist_ok=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=effective_workers,
        mp_context=ctx,
        initializer=_init_psi4_worker,
        initargs=(
            base_scratch_dir,
            max(1, int(threads_per_worker)),
            memory_per_worker,
            basis,
            log_dir,
        ),
    ) as executor:
        futures = {executor.submit(_execute_psi4_task, task): int(task["index"]) for task in sorted_tasks}
        for fut in as_completed(futures):
            orig_idx = futures[fut]
            try:
                idx, res = fut.result()
            except Exception as err:
                logger.warning("Psi4 worker future failed for task %d: %r", orig_idx, err)
                idx, res = orig_idx, None
            results[pos_by_index[idx]] = res
            if on_complete is not None:
                on_complete(idx, res)

    return results
