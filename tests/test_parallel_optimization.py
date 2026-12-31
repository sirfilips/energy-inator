"""Unit and integration tests for CPU parallelism, Psi4 tuning, Opt//SP, checkpointing, and scaling."""

import os
import tempfile
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

from benchmarks.run_scaling_benchmark import (
    generate_scaling_latex,
    generate_scaling_markdown,
)
from energyinator.config import CalculationConfig
from energyinator.models import ConformerResult
from energyinator.pipeline import run_pipeline
from energyinator.quantum import close_psi4
from energyinator.resources import (
    default_physical_cores,
    detect_cpu_topology,
    format_memory_mb,
    parse_memory_mb,
    plan_parallel_execution,
)
from energyinator.worker import run_psi4_batch
from energyinator.xtb import is_xtb_available, run_xtb_batch


def test_cpu_topology_and_memory_helpers():
    topo = detect_cpu_topology()
    assert topo["physical_cores"] >= 1
    assert topo["logical_threads"] >= topo["physical_cores"]
    assert topo["recommended_threads"] == topo["physical_cores"]
    assert default_physical_cores() == topo["physical_cores"]

    assert parse_memory_mb("8 GB") == 8192
    assert parse_memory_mb("4096 MB") == 4096
    assert parse_memory_mb("2.5GB") == 2560
    assert parse_memory_mb("128 MB") == 512  # clamped minimum
    assert parse_memory_mb("invalid") == 4096
    assert format_memory_mb(2048) == "2048 MB"
    assert format_memory_mb(100) == "512 MB"


def test_plan_parallel_execution_cases():
    # Single task always uses 1 worker with full budget
    w, t, m = plan_parallel_execution(1, total_threads=4, total_memory="8 GB", clamp_to_physical=False)
    assert (w, t, m) == (1, 4, "8192 MB")

    # Explicit sequential override
    w, t, m = plan_parallel_execution(6, total_threads=4, total_memory="8 GB", max_workers=1, clamp_to_physical=False)
    assert (w, t, m) == (1, 4, "8192 MB")

    # 5 tasks on 4 cores / 8 GB -> 4 workers x 1 thread x 2048 MB
    w, t, m = plan_parallel_execution(5, total_threads=4, total_memory="8 GB", max_workers=None, clamp_to_physical=False)
    assert (w, t, m) == (4, 1, "2048 MB")

    # 2 tasks on 4 cores / 8 GB -> 2 workers x 2 threads x 4096 MB
    w, t, m = plan_parallel_execution(2, total_threads=4, total_memory="8 GB", max_workers=None, clamp_to_physical=False)
    assert (w, t, m) == (2, 2, "4096 MB")

    # Memory-limited: 2048 MB with min 1024 MB allows at most 2 workers
    w, t, m = plan_parallel_execution(
        8, total_threads=8, total_memory="2 GB", max_workers=None, min_mem_per_worker_mb=1024, clamp_to_physical=False
    )
    assert (w, t, m) == (2, 4, "1024 MB")


def _make_butane_pair():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    cids = list(AllChem.EmbedMultipleConfs(mol, numConfs=2, params=params))
    assert len(cids) == 2
    AllChem.MMFFOptimizeMoleculeConfs(mol, mmffVariant="MMFF94")
    return [Chem.MolToXYZBlock(mol, confId=cid) for cid in cids]


def test_parallel_xtb_matches_sequential():
    if not is_xtb_available():
        return
    xyzs = _make_butane_pair()
    confs_seq = [ConformerResult(conf_id=i, ff_energy=0.0, xyz_initial=x, xyz_optimized=x) for i, x in enumerate(xyzs)]
    confs_par = [ConformerResult(conf_id=i, ff_energy=0.0, xyz_initial=x, xyz_optimized=x) for i, x in enumerate(xyzs)]

    res_seq = run_xtb_batch(confs_seq, method="gfn2", opt=False, threads=2, n_workers=1)
    res_par = run_xtb_batch(confs_par, method="gfn2", opt=False, threads=2, n_workers=2)

    assert len(res_seq) == 2 and len(res_par) == 2
    for (_, r_s), (_, r_p) in zip(res_seq, res_par):
        assert r_s is not None and r_p is not None
        assert abs(r_s["energy_hartree"] - r_p["energy_hartree"]) < 1e-6


def test_parallel_psi4_matches_sequential_isolated_scratch():
    xyzs = _make_butane_pair()
    tasks = [
        {
            "index": i,
            "kwargs": {
                "xyz_block": xyz,
                "conf_id": i,
                "charge": 0,
                "multiplicity": 1,
                "method": "b3lyp",
                "basis": "3-21G",
                "sp_only": True,
                "dft_grid_preset": "balanced",
            },
        }
        for i, xyz in enumerate(xyzs)
    ]

    with tempfile.TemporaryDirectory(prefix="test_psi4_seq_") as td_seq, \
         tempfile.TemporaryDirectory(prefix="test_psi4_par_") as td_par:
        try:
            seq_out = run_psi4_batch(
                tasks=tasks,
                n_workers=1,
                threads_per_worker=1,
                memory_per_worker="1 GB",
                basis="3-21G",
                base_scratch_dir=td_seq,
                setup_in_process=True,
            )
        finally:
            close_psi4()

        completed_ids = []
        par_out = run_psi4_batch(
            tasks=tasks,
            n_workers=2,
            threads_per_worker=1,
            memory_per_worker="1 GB",
            basis="3-21G",
            base_scratch_dir=td_par,
            on_complete=lambda idx, res: completed_ids.append(idx),
            setup_in_process=False,
        )

    assert len(seq_out) == 2 and len(par_out) == 2
    assert set(completed_ids) == {0, 1}
    for r_s, r_p in zip(seq_out, par_out):
        assert r_s is not None and r_p is not None
        assert abs(r_s["energy_hartree"] - r_p["energy_hartree"]) < 1e-6


def test_pipeline_opt_sp_and_checkpoint_reload():
    with tempfile.TemporaryDirectory(prefix="test_opt_sp_") as td:
        cfg = CalculationConfig(
            smiles="CCO",
            n_conformers=4,
            top_n=1,
            psi4_method="b3lyp",
            psi4_basis="sto-3g",
            sp_refinement_method="b3lyp",
            sp_refinement_basis="3-21G",
            dft_grid_preset="fast",
            psi4_threads=1,
            n_workers=1,
            psi4_memory="1 GB",
            enable_checkpoint=True,
            output_dir=td,
        )
        res1 = run_pipeline(cfg)
        assert res1.opt_method == "b3lyp"
        assert res1.opt_basis == "sto-3g"
        assert res1.method == "b3lyp"
        assert res1.basis == "3-21G"
        assert res1.dft_grid_preset == "fast"

        ckpt_dir = os.path.join(td, "checkpoints")
        assert os.path.isdir(ckpt_dir)
        assert any(name.startswith("opt_") for name in os.listdir(ckpt_dir))
        assert any(name.startswith("sp_refine_") for name in os.listdir(ckpt_dir))

        # Second run in same output_dir should reload exact energies from checkpoints
        res2 = run_pipeline(cfg)
        assert abs(res1.min_energy_hartree - res2.min_energy_hartree) < 1e-9
        assert res2.elapsed_time <= res1.elapsed_time + 2.0


def test_scaling_report_generators():
    df = pd.DataFrame([
        {
            "molecule_name": "n-Hexane",
            "strategy_label": "Seq 1w×8t (HT, tight)",
            "workers_used": 1,
            "elapsed_s": 50.0,
            "speedup_vs_legacy": 1.0,
            "dft_calcs": 6,
            "delta_e_min_kcalmol": 0.0,
        },
        {
            "molecule_name": "n-Hexane",
            "strategy_label": "Par auto (4t, balanced)",
            "workers_used": 4,
            "elapsed_s": 20.0,
            "speedup_vs_legacy": 2.5,
            "dft_calcs": 6,
            "delta_e_min_kcalmol": 0.0001,
        },
        {
            "molecule_name": "n-Hexane",
            "strategy_label": "Par 3-Tier xTB+DFT + SP",
            "workers_used": 4,
            "elapsed_s": 10.0,
            "speedup_vs_legacy": 5.0,
            "dft_calcs": 4,
            "delta_e_min_kcalmol": float("nan"),
        },
    ])
    topo = {"physical_cores": 4, "logical_threads": 8}
    md = generate_scaling_markdown(df, "quick", "2026-12-23 20:00:00", topo)
    tex = generate_scaling_latex(df, "quick")

    assert "n-Hexane" in md and "2.50×" in md and "| - |" in md
    assert "\\begin{table}" in tex and "2.50$\\times$" in tex and "& - \\\\" in tex
    assert "nan" not in md.lower()
    assert "nan" not in tex.lower()


def test_cli_freq_top_n_parsing(monkeypatch):
    import sys
    from energyinator import cli

    monkeypatch.setattr(
        sys,
        "argv",
        ["energyinator", "CCCC", "--frequencies", "--freq-top-n", "0", "--sp-method", "wb97x-d", "--sp-basis", "def2-SVP"],
    )
    args = cli.parse_args()
    assert args.frequencies is True
    assert args.freq_top_n == 0
    assert args.sp_method == "wb97x-d"
    assert args.sp_basis == "def2-SVP"


def test_overhead_aware_scheduling_and_worker_profile():
    from energyinator.resources import plan_parallel_execution, recommend_psi4_worker_profile

    # Without overhead: 8 GB / 1024 MB = 8 workers
    nw0, tpw0, mem0 = plan_parallel_execution(n_tasks=8, total_threads=8, total_memory="8 GB", max_workers=8, min_mem_per_worker_mb=1024)
    assert nw0 == 8

    # With 450 MB per-worker baseline RSS overhead: 8192 // (1024 + 450) = 5 workers max
    nw1, tpw1, mem1 = plan_parallel_execution(
        n_tasks=8, total_threads=8, total_memory="8 GB", max_workers=8,
        min_mem_per_worker_mb=1024, worker_overhead_mb=450,
    )
    assert nw1 == 5
    assert int(mem1.split()[0]) >= 1024

    # Heavy stages (SP refinement, freq, def2-SVP, TZ, MP2) request >=1536 MB & >=2 tpw on >=4 cores
    min_mb, tpw = recommend_psi4_worker_profile("sp_refine", "def2-SVP", "wb97x-d", total_threads=6)
    assert min_mb == 1536 and tpw == 2
    min_mb_diff, tpw_diff = recommend_psi4_worker_profile("opt", "6-311+G(d,p)", "b3lyp", total_threads=6)
    assert min_mb_diff == 1536 and tpw_diff == 2
    min_mb_opt, tpw_opt = recommend_psi4_worker_profile("opt", "6-31G(d)", "b3lyp", total_threads=6)
    assert min_mb_opt == 1024 and tpw_opt == 1


def test_worker_init_resolves_relative_paths_before_chdir(tmp_path, monkeypatch):
    """Relative scratch/log dirs must be resolved to absolute paths before worker os.chdir()."""
    import os
    import types
    import sys
    import energyinator.worker as worker_mod

    orig_cwd = os.getcwd()
    captured = {}

    fake_quantum = types.ModuleType("energyinator.quantum")

    def fake_setup_psi4(memory, threads, basis, log_file=None, scratch_dir=None):
        captured["log_file"] = log_file
        captured["scratch_dir"] = scratch_dir
        captured["cwd_during_setup"] = os.getcwd()

    def fake_close_psi4():
        pass

    fake_quantum.setup_psi4 = fake_setup_psi4
    fake_quantum.close_psi4 = fake_close_psi4

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "energyinator.quantum", fake_quantum)
    try:
        worker_mod._init_psi4_worker(
            base_scratch_dir="rel_scratch",
            threads_per_worker=1,
            memory_per_worker="1024 MB",
            basis="6-31G(d)",
            log_dir="rel_logs",
        )
        assert captured["log_file"] is not None
        assert os.path.isabs(captured["log_file"])
        assert os.path.isabs(captured["scratch_dir"])
        assert os.path.isdir(os.path.dirname(captured["log_file"]))
        assert os.path.abspath(captured["cwd_during_setup"]) == os.path.abspath(captured["scratch_dir"])
    finally:
        os.chdir(orig_cwd)
        worker_mod._WORKER_STATE.clear()
