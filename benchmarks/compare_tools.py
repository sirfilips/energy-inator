"""Multi-software conformational benchmark harness (Energyinator vs CREST).

Runs comparable conformational searches via modular tool adapters inside isolated
temporary directories with per-pair checkpointing, timeout enforcement, process-tree
RSS peak monitoring, and optional apples-to-apples Psi4 DFT single-point evaluation
on every tool's best conformer.

Usage:
    python -m benchmarks.compare_tools --preset quick --molecules n_pentane
    python -m benchmarks.compare_tools --preset standard --threads 8 --memory "8 GB"
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import psutil
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D

import energyinator
from benchmarks.datasets import get_speedup_molecules
from energyinator.constants import HARTREE_TO_KCALMOL
from energyinator.geometry import parse_xyz_coords
from energyinator.resources import default_physical_cores, detect_cpu_topology


COMPARISON_PRESETS: Dict[str, Dict[str, Any]] = {
    "quick": {
        "n_conformers": 15,
        "opt_method": "b3lyp",
        "opt_basis": "3-21G",
        "sp_only": True,
        "sp_method": "wb97x-d",
        "sp_basis": "3-21G",
        "ref_method": "b3lyp",
        "ref_basis": "3-21G",
        "ewin_kcal": 6.0,
        "xtb_top_n": 4,
        "crest_quick": True,
        "timeout_s": 300,
    },
    "standard": {
        "n_conformers": 30,
        "opt_method": "b3lyp",
        "opt_basis": "6-31G(d)",
        "sp_only": False,
        "sp_method": "wb97x-d",
        "sp_basis": "def2-SVP",
        "ref_method": "wb97x-d",
        "ref_basis": "def2-SVP",
        "ewin_kcal": 6.0,
        "xtb_top_n": 5,
        "crest_quick": False,
        "timeout_s": 14400,
    },
    "full": {
        "n_conformers": 50,
        "opt_method": "b3lyp",
        "opt_basis": "6-31G(d)",
        "sp_only": False,
        "sp_method": "wb97x-d",
        "sp_basis": "def2-SVP",
        "ref_method": "wb97x-d",
        "ref_basis": "def2-SVP",
        "ewin_kcal": 6.0,
        "xtb_top_n": 6,
        "crest_quick": False,
        "timeout_s": 28800,
    },
}

TOOL_LABELS: Dict[str, str] = {
    "energyinator_2tier": "Energyinator (2-Tier)",
    "energyinator_3tier": "Energyinator (3-Tier)",
    "energyinator_3tier_sp": "Energyinator (3-Tier Opt//SP)",
    "crest_gfn2": "CREST (GFN2-xTB)",
    "aqme_rdkit": "AQME (RDKit/MMFF94)",
}

SUPPORTED_TOOLS = tuple(TOOL_LABELS.keys())
_FLOAT_RE = re.compile(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?")


def parse_multi_xyz_energies(xyz_text: str) -> List[Dict[str, Any]]:
    """Parses a multi-frame XYZ string (e.g., crest_conformers.xyz).

    Returns a list of dicts containing ``n_atoms``, ``energy_hartree`` (first float
    found on the comment line, or ``None``), ``comment``, and ``xyz``.
    """
    frames: List[Dict[str, Any]] = []
    lines = xyz_text.splitlines()
    idx = 0
    total = len(lines)

    while idx < total:
        raw_header = lines[idx].strip()
        if not raw_header:
            idx += 1
            continue
        if not raw_header.isdigit():
            break
        n_atoms = int(raw_header)
        if idx + 1 + n_atoms >= total:
            break
        comment = lines[idx + 1].strip()
        atom_lines = lines[idx + 2:idx + 2 + n_atoms]
        match = _FLOAT_RE.search(comment)
        energy = float(match.group(0)) if match else None
        xyz_block = "\n".join([str(n_atoms), comment, *atom_lines])
        frames.append({
            "n_atoms": n_atoms,
            "energy_hartree": energy,
            "comment": comment,
            "xyz": xyz_block,
        })
        idx += 2 + n_atoms

    return frames


def count_conformers_within_window(energies_hartree: List[float], window_kcalmol: float = 3.0) -> int:
    """Counts conformers whose energy is within ``window_kcalmol`` of the minimum."""
    valid = [float(e) for e in energies_hartree if e is not None]
    if not valid:
        return 0
    e_min = min(valid)
    return sum(1 for e in valid if (e - e_min) * HARTREE_TO_KCALMOL <= float(window_kcalmol) + 1e-9)


def detect_crest_binary(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locates the ``crest`` executable (explicit path, PATH, or sibling Conda env)."""
    if explicit_path:
        cand = Path(explicit_path)
        return str(cand) if cand.is_file() else None

    found = shutil.which("crest")
    if found:
        return found

    # Check sibling conda environment (<envs_dir>/crest/bin/crest)
    exe_path = Path(sys.executable).resolve()
    candidates = [
        exe_path.parent.parent.parent / "crest" / "bin" / "crest",
        exe_path.parent.parent.parent / "crest" / "Library" / "bin" / "crest.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def get_crest_version(crest_bin: str) -> Optional[str]:
    """Queries CREST version string safely."""
    try:
        proc = subprocess.run(
            [crest_bin, "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        for line in out.splitlines():
            m = re.search(r"version\s+([0-9]+\.[0-9]+(?:\.[0-9]+)?)", line, re.IGNORECASE)
            if m:
                return m.group(1)
        m = re.search(r"([0-9]+\.[0-9]+\.[0-9]+)", out)
        return m.group(1) if m else None
    except Exception:
        return None


def detect_aqme_python(explicit_path: Optional[str] = None) -> Optional[str]:
    """Locates a Python interpreter with ``aqme`` installed."""
    if explicit_path:
        cand = Path(explicit_path)
        return str(cand) if cand.is_file() else None

    exe_path = Path(sys.executable).resolve()
    candidates = [
        exe_path.parent.parent.parent / "aqme" / "bin" / "python",
        exe_path.parent.parent.parent / "aqme" / "python.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    try:
        import importlib.util
        if importlib.util.find_spec("aqme") is not None:
            return sys.executable
    except Exception:
        pass
    return None


def get_aqme_version(aqme_python: str) -> Optional[str]:
    """Queries the installed AQME version via importlib.metadata."""
    try:
        proc = subprocess.run(
            [aqme_python, "-c", "import importlib.metadata as m; print(m.version('aqme'))"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        ver = (proc.stdout or "").strip()
        return ver if proc.returncode == 0 and ver else None
    except Exception:
        return None


def build_initial_xyz(smiles: str, seed: int = 42) -> str:
    """Builds a deterministic MMFF94-relaxed (fallback UFF) starting XYZ from SMILES."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    cid = AllChem.EmbedMolecule(mol, params)
    if cid == -1:
        AllChem.EmbedMolecule(mol, randomSeed=int(seed), useRandomCoords=True)

    if AllChem.MMFFHasAllMoleculeParams(mol):
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=0)
        if ff is not None:
            ff.Minimize(maxIts=500)
    else:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=0)
        if ff is not None:
            ff.Minimize(maxIts=500)
    return Chem.MolToXYZBlock(mol)


def _compute_min_rmsd(smiles: str, xyz_a: str, xyz_b: str) -> Optional[float]:
    """Computes symmetry-aware GetBestRMS (Å) between two XYZ geometries."""
    if not xyz_a or not xyz_b:
        return None
    try:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        mol.RemoveAllConformers()
        coords_a = parse_xyz_coords(xyz_a)
        coords_b = parse_xyz_coords(xyz_b)
        if len(coords_a) != mol.GetNumAtoms() or len(coords_b) != mol.GetNumAtoms():
            return None
        for coords in (coords_a, coords_b):
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i, (x, y, z) in enumerate(coords):
                conf.SetAtomPosition(i, Point3D(x, y, z))
            mol.AddConformer(conf, assignId=True)
        return round(float(AllChem.GetBestRMS(mol, mol, 0, 1)), 3)
    except Exception:
        return None


def _sample_tree_rss_mb(root_pid: int) -> float:
    """Returns total resident set size (MB) for ``root_pid`` and all descendants."""
    try:
        parent = psutil.Process(root_pid)
        total = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                total += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total / (1024.0 * 1024.0)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0.0


def _terminate_tree(root_pid: int) -> None:
    """Gracefully terminates a subprocess and its descendant tree."""
    try:
        parent = psutil.Process(root_pid)
        procs = parent.children(recursive=True) + [parent]
        for p in procs:
            try:
                p.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        _, alive = psutil.wait_procs(procs, timeout=5.0)
        for p in alive:
            try:
                p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


def _run_subprocess_monitored(
    cmd: List[str],
    cwd: Path,
    env: Dict[str, str],
    timeout_s: Optional[int] = None,
    poll_interval_s: float = 0.25,
) -> Dict[str, Any]:
    """Runs a subprocess while polling peak RSS memory and enforcing timeout."""
    t0 = time.perf_counter()
    peak_ram_mb = 0.0
    timed_out = False

    with open(cwd / "_stdout.log", "w", encoding="utf-8") as fout, \
         open(cwd / "_stderr.log", "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=fout, stderr=ferr)
        while proc.poll() is None:
            peak_ram_mb = max(peak_ram_mb, _sample_tree_rss_mb(proc.pid))
            elapsed = time.perf_counter() - t0
            if timeout_s is not None and elapsed > float(timeout_s):
                timed_out = True
                _terminate_tree(proc.pid)
                proc.wait(timeout=10)
                break
            time.sleep(poll_interval_s)
        peak_ram_mb = max(peak_ram_mb, _sample_tree_rss_mb(proc.pid))
        returncode = proc.returncode

    elapsed_s = time.perf_counter() - t0
    stdout_tail = (cwd / "_stdout.log").read_text(encoding="utf-8", errors="replace")[-1500:]
    stderr_tail = (cwd / "_stderr.log").read_text(encoding="utf-8", errors="replace")[-1500:]

    if timed_out:
        status = "TIMEOUT"
    elif returncode in (-9, 137):
        status = "OOM_KILLED"
    elif returncode == 0:
        status = "OK"
    else:
        status = "ERROR"

    return {
        "status": status,
        "returncode": returncode,
        "elapsed_s": round(elapsed_s, 2),
        "peak_ram_mb": round(peak_ram_mb, 1),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }


def _config_signature(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def run_energyinator_adapter(
    mol_spec: Dict[str, Any],
    variant: str,
    pcfg: Dict[str, Any],
    threads: int,
    workers: Optional[int],
    memory: str,
    dft_grid_preset: str,
    seed: int = 42,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs an Energyinator pipeline variant with optional persistent conformer checkpointing."""
    from contextlib import nullcontext
    import threading
    from energyinator.config import CalculationConfig
    from energyinator.pipeline import run_pipeline

    use_xtb = variant in ("energyinator_3tier", "energyinator_3tier_sp")
    use_sp = variant == "energyinator_3tier_sp"
    use_persistent = work_dir is not None

    if use_persistent:
        work_dir = Path(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        ckpt_sub = work_dir / "checkpoints"
        had_prior_ckpts = ckpt_sub.is_dir() and any(ckpt_sub.glob("*.json"))
        ctx = nullcontext(str(work_dir))
    else:
        had_prior_ckpts = False
        ctx = tempfile.TemporaryDirectory(prefix=f"cmp_{variant}_{mol_spec['id']}_")

    with ctx as td:
        cfg = CalculationConfig(
            smiles=mol_spec["smiles"],
            n_conformers=int(pcfg["n_conformers"]),
            rmsd_threshold=0.20,
            post_dft_rmsd=0.15,
            force_field="mmff94",
            ff_energy_window=15.0 if use_xtb else 10.0,
            use_xtb=use_xtb,
            xtb_method="gfn2",
            xtb_opt=True,
            xtb_energy_window=float(pcfg["ewin_kcal"]),
            xtb_top_n=int(pcfg["xtb_top_n"]),
            psi4_method=pcfg["opt_method"],
            psi4_basis=pcfg["opt_basis"],
            sp_only=bool(pcfg["sp_only"]),
            sp_refinement_method=pcfg["sp_method"] if use_sp else None,
            sp_refinement_basis=pcfg["sp_basis"] if use_sp else None,
            psi4_threads=int(threads),
            n_workers=workers,
            dft_grid_preset=dft_grid_preset,
            psi4_memory=memory,
            enable_checkpoint=use_persistent,
            random_seed=int(seed),
            allow_method_fallback=False,
            output_dir=td,
        )

        t0 = time.perf_counter()
        peak_lock = threading.Lock()
        peak_rss_box = [_sample_tree_rss_mb(os.getpid())]
        stop_evt = threading.Event()
        my_pid = os.getpid()

        def _poll_rss() -> None:
            while not stop_evt.is_set():
                sample = _sample_tree_rss_mb(my_pid)
                with peak_lock:
                    if sample > peak_rss_box[0]:
                        peak_rss_box[0] = sample
                stop_evt.wait(0.25)

        monitor = threading.Thread(target=_poll_rss, daemon=True)
        monitor.start()
        try:
            res = run_pipeline(cfg)
            stop_evt.set()
            monitor.join(timeout=2.0)
            elapsed_s = round(float(res.elapsed_time or (time.perf_counter() - t0)), 2)
            with peak_lock:
                peak_ram_mb = round(max(peak_rss_box[0], _sample_tree_rss_mb(my_pid)), 1)
            energies = [c.dft_energy_hartree for c in res.conformers if c.dft_energy_hartree is not None]
            return {
                "tool": variant,
                "tool_label": TOOL_LABELS[variant],
                "tool_version": energyinator.__version__,
                "status": "OK",
                "elapsed_s": elapsed_s,
                "peak_ram_mb": peak_ram_mb,
                "resumed_partial": bool(had_prior_ckpts),
                "n_confs_generated": int(res.total_generated),
                "n_confs_within_3kcal": count_conformers_within_window(energies, 3.0),
                "native_energy_hartree": float(res.min_energy_hartree) if res.min_energy_hartree is not None else None,
                "best_xyz": res.best_xyz_optimized,
                "error_message": None,
            }
        except Exception as err:
            stop_evt.set()
            monitor.join(timeout=2.0)
            with peak_lock:
                peak_ram_mb = round(max(peak_rss_box[0], _sample_tree_rss_mb(my_pid)), 1)
            return {
                "tool": variant,
                "tool_label": TOOL_LABELS[variant],
                "tool_version": energyinator.__version__,
                "status": "ERROR",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "peak_ram_mb": peak_ram_mb,
                "resumed_partial": bool(had_prior_ckpts),
                "n_confs_generated": None,
                "n_confs_within_3kcal": None,
                "native_energy_hartree": None,
                "best_xyz": None,
                "error_message": str(err),
            }


def run_crest_adapter(
    mol_spec: Dict[str, Any],
    pcfg: Dict[str, Any],
    threads: int,
    seed: int = 42,
    crest_bin: Optional[str] = None,
    aqme_python: Optional[str] = None,
    timeout_s: Optional[int] = None,
    scratch_base: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs CREST (GFN2-xTB) in an isolated temporary directory with monitoring."""
    resolved_bin = detect_crest_binary(crest_bin)
    if not resolved_bin:
        return {
            "tool": "crest_gfn2",
            "tool_label": TOOL_LABELS["crest_gfn2"],
            "tool_version": None,
            "status": "MISSING_TOOL",
            "elapsed_s": 0.0,
            "peak_ram_mb": 0.0,
            "n_confs_generated": None,
            "n_confs_within_3kcal": None,
            "native_energy_hartree": None,
            "best_xyz": None,
            "error_message": "CREST executable not found (pass --crest-bin or install in a 'crest' conda env).",
        }

    crest_ver = get_crest_version(resolved_bin)
    eff_timeout = timeout_s if timeout_s is not None else pcfg.get("timeout_s")
    tmp_parent = str(scratch_base) if scratch_base else None
    if tmp_parent:
        Path(tmp_parent).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"cmp_crest_{mol_spec['id']}_", dir=tmp_parent) as td:
        work_dir = Path(td)
        start_xyz = build_initial_xyz(mol_spec["smiles"], seed=seed)
        input_path = work_dir / "input.xyz"
        input_path.write_text(start_xyz, encoding="utf-8")

        cmd = [
            resolved_bin,
            str(input_path.name),
            "--gfn2",
            "-T",
            str(max(1, int(threads))),
            "--ewin",
            str(float(pcfg["ewin_kcal"])),
            "--chrg",
            "0",
            "--uhf",
            "0",
        ]
        if pcfg.get("crest_quick"):
            cmd.append("--quick")

        env = os.environ.copy()
        env["OMP_STACKSIZE"] = "2G"
        env["OMP_NUM_THREADS"] = f"{max(1, int(threads))},1"
        env["MKL_NUM_THREADS"] = "1"
        # Ensure xtb binary in the CREST environment is prioritized on PATH
        crest_dir = str(Path(resolved_bin).resolve().parent)
        env["PATH"] = crest_dir + os.pathsep + env.get("PATH", "")

        proc_res = _run_subprocess_monitored(cmd, cwd=work_dir, env=env, timeout_s=eff_timeout)
        status = proc_res["status"]

        best_xyz: Optional[str] = None
        native_e: Optional[float] = None
        n_total: Optional[int] = None
        n_win3: Optional[int] = None
        err_msg: Optional[str] = None

        if status == "OK":
            best_file = work_dir / "crest_best.xyz"
            confs_file = work_dir / "crest_conformers.xyz"
            if best_file.exists():
                best_xyz = best_file.read_text(encoding="utf-8")
                best_frames = parse_multi_xyz_energies(best_xyz)
                if best_frames and best_frames[0]["energy_hartree"] is not None:
                    native_e = best_frames[0]["energy_hartree"]
            if confs_file.exists():
                frames = parse_multi_xyz_energies(confs_file.read_text(encoding="utf-8"))
                n_total = len(frames)
                energies = [f["energy_hartree"] for f in frames if f["energy_hartree"] is not None]
                n_win3 = count_conformers_within_window(energies, 3.0)
                if native_e is None and energies:
                    native_e = min(energies)
                if best_xyz is None and frames:
                    best_xyz = frames[0]["xyz"]
            if best_xyz is None:
                status = "ERROR"
                err_msg = "CREST exited 0 but neither crest_best.xyz nor crest_conformers.xyz was produced."
        else:
            tail = (proc_res.get("stderr_tail") or proc_res.get("stdout_tail") or "").strip()
            err_msg = f"CREST ended with {status} (rc={proc_res['returncode']}). {tail[-300:]}"

        return {
            "tool": "crest_gfn2",
            "tool_label": TOOL_LABELS["crest_gfn2"],
            "tool_version": crest_ver,
            "status": status,
            "elapsed_s": proc_res["elapsed_s"],
            "peak_ram_mb": proc_res["peak_ram_mb"],
            "n_confs_generated": n_total,
            "n_confs_within_3kcal": n_win3,
            "native_energy_hartree": native_e,
            "best_xyz": best_xyz,
            "error_message": err_msg,
        }


def run_aqme_adapter(
    mol_spec: Dict[str, Any],
    pcfg: Dict[str, Any],
    threads: int,
    seed: int = 42,
    aqme_python: Optional[str] = None,
    timeout_s: Optional[int] = None,
    scratch_base: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs AQME CSEARCH (RDKit/MMFF94 backend) in an isolated directory."""
    resolved_py = detect_aqme_python(aqme_python)
    if not resolved_py:
        return {
            "tool": "aqme_rdkit",
            "tool_label": TOOL_LABELS["aqme_rdkit"],
            "tool_version": None,
            "status": "MISSING_TOOL",
            "elapsed_s": 0.0,
            "peak_ram_mb": 0.0,
            "n_confs_generated": None,
            "n_confs_within_3kcal": None,
            "native_energy_hartree": None,
            "best_xyz": None,
            "error_message": "AQME Python environment not found (pass --aqme-python or install in an 'aqme' conda env).",
        }

    aqme_ver = get_aqme_version(resolved_py)
    eff_timeout = timeout_s if timeout_s is not None else pcfg.get("timeout_s")
    tmp_parent = str(scratch_base) if scratch_base else None
    if tmp_parent:
        Path(tmp_parent).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"cmp_aqme_{mol_spec['id']}_", dir=tmp_parent) as td:
        work_dir = Path(td)
        runner_code = (
            "import json, glob\n"
            "from pathlib import Path\n"
            "from aqme.csearch import csearch\n"
            "from rdkit import Chem\n"
            "from rdkit.Chem import AllChem\n"
            f"csearch(smi={mol_spec['smiles']!r}, name={mol_spec['id']!r}, program='rdkit', "
            f"ewin_csearch={float(pcfg['ewin_kcal'])}, sample={int(pcfg['n_conformers'])}, "
            f"seed={int(seed)})\n"
            "sdfs = sorted(glob.glob('**/*.sdf', recursive=True))\n"
            "entries = []\n"
            "for sp in sdfs:\n"
            "    suppl = Chem.SDMolSupplier(sp, removeHs=False)\n"
            "    for m in suppl:\n"
            "        if m is None:\n"
            "            continue\n"
            "        e = None\n"
            "        props = m.GetPropsAsDict()\n"
            "        for key in ('Energy', 'energy', 'MMFF94_ENERGY', 'E_rel'):\n"
            "            if key in props:\n"
            "                try:\n"
            "                    e = float(props[key])\n"
            "                    break\n"
            "                except Exception:\n"
            "                    pass\n"
            "        if e is None and AllChem.MMFFHasAllMoleculeParams(m):\n"
            "            mp = AllChem.MMFFGetMoleculeProperties(m, mmffVariant='MMFF94')\n"
            "            ff = AllChem.MMFFGetMoleculeForceField(m, mp, confId=0)\n"
            "            if ff is not None:\n"
            "                e = float(ff.CalcEnergy())\n"
            "        entries.append({'energy_kcal': e, 'xyz': Chem.MolToXYZBlock(m)})\n"
            "Path('_aqme_parsed.json').write_text(json.dumps(entries), encoding='utf-8')\n"
        )
        cmd = [resolved_py, "-c", runner_code]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(max(1, int(threads)))
        proc_res = _run_subprocess_monitored(cmd, cwd=work_dir, env=env, timeout_s=eff_timeout)
        status = proc_res["status"]

        best_xyz: Optional[str] = None
        native_e: Optional[float] = None
        n_total: Optional[int] = None
        n_win3: Optional[int] = None
        err_msg: Optional[str] = None

        parsed_file = work_dir / "_aqme_parsed.json"
        if status == "OK" and parsed_file.exists():
            entries = json.loads(parsed_file.read_text(encoding="utf-8"))
            n_total = len(entries)
            with_e = [x for x in entries if x.get("energy_kcal") is not None]
            if with_e:
                with_e.sort(key=lambda x: x["energy_kcal"])
                e_min_kcal = float(with_e[0]["energy_kcal"])
                native_e = e_min_kcal / HARTREE_TO_KCALMOL
                best_xyz = with_e[0]["xyz"]
                n_win3 = sum(1 for x in with_e if (float(x["energy_kcal"]) - e_min_kcal) <= 3.0 + 1e-9)
            elif entries:
                best_xyz = entries[0]["xyz"]
            if best_xyz is None:
                status = "ERROR"
                err_msg = "AQME exited 0 but produced no conformers in SDF output."
        else:
            tail = (proc_res.get("stderr_tail") or proc_res.get("stdout_tail") or "").strip()
            err_msg = f"AQME ended with {status} (rc={proc_res['returncode']}). {tail[-300:]}"

        return {
            "tool": "aqme_rdkit",
            "tool_label": TOOL_LABELS["aqme_rdkit"],
            "tool_version": aqme_ver,
            "status": status,
            "elapsed_s": proc_res["elapsed_s"],
            "peak_ram_mb": proc_res["peak_ram_mb"],
            "n_confs_generated": n_total,
            "n_confs_within_3kcal": n_win3,
            "native_energy_hartree": native_e,
            "best_xyz": best_xyz,
            "error_message": err_msg,
        }


def evaluate_reference_dft(
    smiles: str,
    xyz_str: str,
    ref_method: str,
    ref_basis: str,
    threads: int,
    memory: str,
    dft_grid_preset: str,
    scratch_base: Optional[Path] = None,
) -> Optional[float]:
    """Evaluates a single-point Psi4 DFT reference energy on a conformer geometry."""
    from energyinator.quantum import close_psi4, run_psi4_calculation, setup_psi4

    tmp_parent = str(scratch_base) if scratch_base else None
    if tmp_parent:
        Path(tmp_parent).mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cmp_ref_", dir=tmp_parent) as td:
        setup_psi4(memory=memory, threads=int(threads), basis=ref_basis, scratch_dir=td)
        try:
            res = run_psi4_calculation(
                xyz_block=xyz_str,
                conf_id=0,
                charge=0,
                multiplicity=1,
                method=ref_method,
                basis=ref_basis,
                sp_only=True,
                smiles_label=smiles,
                dft_grid_preset=dft_grid_preset,
                allow_method_fallback=False,
            )
            if res is None or res.get("energy_hartree") is None:
                return None
            return float(res["energy_hartree"])
        finally:
            close_psi4()


def compute_relative_comparison_metrics(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Computes ``delta_e_vs_best_kcalmol`` and ``rmsd_vs_best_angstrom`` per molecule."""
    by_mol: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_mol.setdefault(rec["molecule_id"], []).append(rec)

    out: List[Dict[str, Any]] = []
    for mol_id, items in by_mol.items():
        # Prefer apples-to-apples reference DFT energy if available for at least one OK record
        ref_candidates = [
            r for r in items if r.get("status") == "OK" and r.get("ref_dft_energy_hartree") is not None
        ]
        if ref_candidates:
            best_rec = min(ref_candidates, key=lambda r: r["ref_dft_energy_hartree"])
            energy_key = "ref_dft_energy_hartree"
            best_e = best_rec[energy_key]
        else:
            native_candidates = [
                r for r in items if r.get("status") == "OK" and r.get("native_energy_hartree") is not None
            ]
            best_rec = min(native_candidates, key=lambda r: r["native_energy_hartree"]) if native_candidates else None
            energy_key = "native_energy_hartree"
            best_e = best_rec[energy_key] if best_rec else None

        best_xyz = best_rec.get("best_xyz") if best_rec else None
        for rec in items:
            enriched = dict(rec)
            e_val = rec.get(energy_key)
            if rec.get("status") == "OK" and best_e is not None and e_val is not None:
                enriched["delta_e_vs_best_kcalmol"] = round((float(e_val) - float(best_e)) * HARTREE_TO_KCALMOL, 4)
            else:
                enriched["delta_e_vs_best_kcalmol"] = None
            if rec.get("status") == "OK" and best_xyz and rec.get("best_xyz"):
                enriched["rmsd_vs_best_angstrom"] = _compute_min_rmsd(rec["smiles"], rec["best_xyz"], best_xyz)
            else:
                enriched["rmsd_vs_best_angstrom"] = None
            out.append(enriched)
    return out


def _fmt(val: Any, decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "-"
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return "-"


def generate_comparison_markdown(
    df: pd.DataFrame,
    preset: str,
    timestamp: str,
    ref_level: str,
) -> str:
    """Generates a publication-ready Markdown summary table for tool comparison."""
    lines = [
        f"# Multi-Software Conformational Benchmark ({preset.upper()} preset)",
        f"**Date:** {timestamp} &bull; **Reference DFT SP:** `{ref_level}`",
        "",
        "| Molecule | Tool | Status | Time (s) | Peak RSS (MB) | Confs (≤3 kcal/mol) | ΔE vs Best (kcal/mol) | RMSD vs Best (Å) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        n_win = "-" if pd.isna(r.get("n_confs_within_3kcal")) else str(int(r["n_confs_within_3kcal"]))
        lines.append(
            f"| **{r['molecule_name']}** | {r['tool_label']} | {r['status']} | "
            f"{_fmt(r.get('elapsed_s'), 1)} | {_fmt(r.get('peak_ram_mb'), 1)} | "
            f"{n_win} | {_fmt(r.get('delta_e_vs_best_kcalmol'), 3)} | {_fmt(r.get('rmsd_vs_best_angstrom'), 3)} |"
        )
    return "\n".join(lines) + "\n"


def generate_comparison_latex(df: pd.DataFrame, preset: str, ref_level: str) -> str:
    """Generates a clean booktabs LaTeX table for multi-software comparison."""
    ref_tex = ref_level.replace("_", "\\_")
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Comparison of conformational search workflows ({preset} preset; reference single-point level: {ref_tex}).}}",
        "\\label{tab:tool_comparison}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Molecule & Tool & Status & Time (s) & Peak RSS (MB) & Confs ($\\le 3$) & $\\Delta E_{\\text{best}}$ \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        mol_tex = str(r["molecule_name"]).replace("_", "\\_")
        tool_tex = str(r["tool_label"]).replace("_", "\\_")
        n_win = "-" if pd.isna(r.get("n_confs_within_3kcal")) else str(int(r["n_confs_within_3kcal"]))
        lines.append(
            f"{mol_tex} & {tool_tex} & {r['status']} & {_fmt(r.get('elapsed_s'), 1)} & "
            f"{_fmt(r.get('peak_ram_mb'), 1)} & {n_win} & {_fmt(r.get('delta_e_vs_best_kcalmol'), 3)} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    return "\n".join(lines) + "\n"


def run_comparison_benchmark(
    preset: str = "quick",
    tools: Optional[List[str]] = None,
    subset: Optional[List[str]] = None,
    output_dir: Optional[str] = None,
    threads: Optional[int] = None,
    workers: Optional[int] = None,
    memory: str = "4 GB",
    dft_grid_preset: str = "balanced",
    crest_bin: Optional[str] = None,
    aqme_python: Optional[str] = None,
    timeout_s: Optional[int] = None,
    ref_method: Optional[str] = None,
    ref_basis: Optional[str] = None,
    skip_ref_eval: bool = False,
    seed: int = 42,
    force: bool = False,
    reuse_ok_checkpoints: bool = False,
) -> pd.DataFrame:
    """Runs the resumable multi-software comparison benchmark."""
    topo = detect_cpu_topology()
    eff_threads = int(threads) if threads is not None else topo["recommended_threads"]
    pcfg = dict(COMPARISON_PRESETS[preset])
    eff_ref_method = ref_method or pcfg["ref_method"]
    eff_ref_basis = ref_basis or pcfg["ref_basis"]
    eff_timeout = timeout_s if timeout_s is not None else pcfg["timeout_s"]

    selected_tools = tools or ["energyinator_3tier", "energyinator_3tier_sp", "crest_gfn2"]
    for t in selected_tools:
        if t not in SUPPORTED_TOOLS:
            raise ValueError(f"Unsupported tool '{t}'. Choose from: {', '.join(SUPPORTED_TOOLS)}")

    molecules = get_speedup_molecules(preset=preset, subset=subset)
    out_path = Path(output_dir or f"benchmarks/results/compare_{preset}")
    ckpt_dir = out_path / "checkpoints" / "comparison"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scratch_base = out_path / "_scratch"
    scratch_base.mkdir(parents=True, exist_ok=True)

    ref_label = "skipped (native)" if skip_ref_eval else f"{eff_ref_method}/{eff_ref_basis}"
    print("=" * 76)
    print(
        f" MULTI-SOFTWARE BENCHMARK | preset={preset} | {len(molecules)} mols x {len(selected_tools)} tools "
        f"| threads={eff_threads} | ref={ref_label}"
    )
    print("=" * 76)

    raw_records: List[Dict[str, Any]] = []
    for mol_spec in molecules:
        for tool_name in selected_tools:
            sig = _config_signature({
                "preset": preset,
                "molecule_id": mol_spec["id"],
                "tool": tool_name,
                "threads": eff_threads,
                "workers": workers,
                "memory": memory,
                "grid": dft_grid_preset,
                "ref_method": eff_ref_method if not skip_ref_eval else None,
                "ref_basis": eff_ref_basis if not skip_ref_eval else None,
                "seed": seed,
            })
            ckpt_file = ckpt_dir / f"{mol_spec['id']}__{tool_name}.json"

            expected_ref_level = None if skip_ref_eval else f"{eff_ref_method}/{eff_ref_basis}"
            if ckpt_file.exists() and not force:
                with open(ckpt_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("config_signature") == sig:
                    print(
                        f"[CACHE] {mol_spec['name']:<12} | {TOOL_LABELS[tool_name]:<28} | "
                        f"{cached['status']:<12} | {cached['elapsed_s']:6.1f}s"
                    )
                    raw_records.append(cached)
                    continue
                if (
                    reuse_ok_checkpoints
                    and cached.get("status") == "OK"
                    and cached.get("molecule_id") == mol_spec["id"]
                    and cached.get("tool") == tool_name
                    and cached.get("ref_dft_level") == expected_ref_level
                ):
                    orig_meta = f"w={cached.get('workers_used')}, mem={cached.get('memory_budget')}"
                    print(
                        f"[CACHE*] {mol_spec['name']:<11} | {TOOL_LABELS[tool_name]:<28} | "
                        f"{cached['status']:<12} | {cached['elapsed_s']:6.1f}s ({orig_meta})"
                    )
                    raw_records.append(cached)
                    continue

            if tool_name == "crest_gfn2":
                res = run_crest_adapter(
                    mol_spec=mol_spec,
                    pcfg=pcfg,
                    threads=eff_threads,
                    seed=seed,
                    crest_bin=crest_bin,
                    timeout_s=eff_timeout,
                    scratch_base=scratch_base,
                )
            elif tool_name == "aqme_rdkit":
                res = run_aqme_adapter(
                    mol_spec=mol_spec,
                    pcfg=pcfg,
                    threads=eff_threads,
                    seed=seed,
                    aqme_python=aqme_python,
                    timeout_s=eff_timeout,
                    scratch_base=scratch_base,
                )
            else:
                work_dir = ckpt_dir / "energyinator_work" / f"{mol_spec['id']}__{tool_name}"
                res = run_energyinator_adapter(
                    mol_spec=mol_spec,
                    variant=tool_name,
                    pcfg=pcfg,
                    threads=eff_threads,
                    workers=workers,
                    memory=memory,
                    dft_grid_preset=dft_grid_preset,
                    seed=seed,
                    work_dir=work_dir,
                )

            ref_energy: Optional[float] = None
            if not skip_ref_eval and res["status"] == "OK" and res.get("best_xyz"):
                try:
                    ref_energy = evaluate_reference_dft(
                        smiles=mol_spec["smiles"],
                        xyz_str=res["best_xyz"],
                        ref_method=eff_ref_method,
                        ref_basis=eff_ref_basis,
                        threads=eff_threads,
                        memory=memory,
                        dft_grid_preset=dft_grid_preset,
                        scratch_base=scratch_base,
                    )
                except Exception as err:
                    res["error_message"] = f"Reference DFT SP failed: {err}"

            rec = {
                "config_signature": sig,
                "molecule_id": mol_spec["id"],
                "molecule_name": mol_spec["name"],
                "smiles": mol_spec["smiles"],
                "n_rotors": mol_spec["n_rotors"],
                "threads_used": eff_threads,
                "workers_used": workers,
                "memory_budget": memory,
                **res,
                "ref_dft_level": expected_ref_level,
                "ref_dft_energy_hartree": ref_energy,
            }
            with open(ckpt_file, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2)

            print(
                f"[RUN]   {mol_spec['name']:<12} | {rec['tool_label']:<28} | "
                f"{rec['status']:<12} | {rec['elapsed_s']:6.1f}s | RAM={rec['peak_ram_mb']:.0f}MB"
            )
            raw_records.append(rec)

    enriched = compute_relative_comparison_metrics(raw_records)
    # Strip large best_xyz payloads from CSV export while keeping them in JSON
    table_rows = [{k: v for k, v in r.items() if k not in ("best_xyz", "config_signature")} for r in enriched]
    df = pd.DataFrame(table_rows)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "comparison_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "preset": preset,
                "timestamp": timestamp,
                "cpu_topology": topo,
                "threads": eff_threads,
                "workers": workers,
                "memory": memory,
                "grid_preset": dft_grid_preset,
                "ref_level": ref_label,
                "results": table_rows,
            },
            f,
            indent=2,
        )
    df.to_csv(out_path / "comparison_results.csv", index=False)
    with open(out_path / "comparison_report.md", "w", encoding="utf-8") as f:
        f.write(generate_comparison_markdown(df, preset, timestamp, ref_label))
    with open(out_path / "comparison_table.tex", "w", encoding="utf-8") as f:
        f.write(generate_comparison_latex(df, preset, ref_label))

    shutil.rmtree(scratch_base, ignore_errors=True)
    print("-" * 76)
    print(f"Saved comparison reports to: {out_path}")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Energyinator Multi-Software Conformational Benchmark Harness")
    parser.add_argument("--preset", choices=["quick", "standard", "full"], default="quick")
    parser.add_argument(
        "--tools",
        type=str,
        default="energyinator_3tier,energyinator_3tier_sp,crest_gfn2",
        help=f"Comma-separated tool list ({', '.join(SUPPORTED_TOOLS)}).",
    )
    parser.add_argument("--molecules", type=str, default=None, help="Comma-separated subset of molecule IDs.")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--threads", type=int, default=default_physical_cores())
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--memory", type=str, default="4 GB")
    parser.add_argument("--grid-preset", choices=["fast", "balanced", "tight"], default="balanced")
    parser.add_argument("--crest-bin", type=str, default=None)
    parser.add_argument("--aqme-python", type=str, default=None)
    parser.add_argument("--timeout-s", type=int, default=None)
    parser.add_argument("--ref-method", type=str, default=None)
    parser.add_argument("--ref-basis", type=str, default=None)
    parser.add_argument("--skip-ref-eval", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--reuse-ok-checkpoints",
        action="store_true",
        help="Reuse existing OK checkpoints for matching molecule, tool, and reference DFT level even if workers/memory changed.",
    )
    args = parser.parse_args()

    tool_list = [t.strip() for t in args.tools.split(",") if t.strip()]
    mol_list = [m.strip() for m in args.molecules.split(",") if m.strip()] if args.molecules else None
    run_comparison_benchmark(
        preset=args.preset,
        tools=tool_list,
        subset=mol_list,
        output_dir=args.output_dir,
        threads=args.threads,
        workers=args.workers,
        memory=args.memory,
        dft_grid_preset=args.grid_preset,
        crest_bin=args.crest_bin,
        aqme_python=args.aqme_python,
        timeout_s=args.timeout_s,
        ref_method=args.ref_method,
        ref_basis=args.ref_basis,
        skip_ref_eval=args.skip_ref_eval,
        seed=args.seed,
        force=args.force,
        reuse_ok_checkpoints=args.reuse_ok_checkpoints,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
