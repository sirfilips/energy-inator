"""Calculation process runner managing CLI subprocess execution, real-time logging, and cancellation."""

import os
import re
import sys
import json
import subprocess
from datetime import datetime
from typing import Dict, Any
import streamlit as st
from energyinator.models import CalculationResult


def run_calculation_job(cfg: Dict[str, Any]):
    """Launches the CLI calculation in an isolated subprocess with live progress parsing and abort capability."""
    calc_mode = cfg.get("calc_mode", "search")
    direct_input_source = cfg.get("direct_input_source", "single")
    smiles = cfg["smiles"]

    if calc_mode == "direct" and direct_input_source == "list":
        entries = cfg.get("direct_smiles_entries") or []
        invalid_lines = cfg.get("direct_invalid_lines") or []
        if not entries:
            st.error("Please enter at least one valid SMILES in the conformer list before starting the calculation.")
            return
        if invalid_lines:
            st.warning(f"Warning: {len(invalid_lines)} invalid line(s) in the list will be ignored.")
    elif not smiles:
        st.error("Please enter a valid SMILES string before starting the calculation.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    script_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_output_dir = os.path.join(script_dir, "output", f"result_{timestamp}")
    os.makedirs(run_output_dir, exist_ok=True)

    cmd = [sys.executable, "-m", "energyinator.cli"]

    if calc_mode == "direct":
        cmd.append("--direct")
        if direct_input_source == "list":
            direct_list_path = os.path.join(run_output_dir, "direct_inputs.json")
            payload = [{"smiles": smi, "label": lbl} for smi, lbl in cfg["direct_smiles_entries"]]
            with open(direct_list_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            cmd.extend(["--direct-list-file", direct_list_path])
        else:
            single_lbl = (cfg.get("direct_single_label") or "").strip()
            if single_lbl:
                direct_list_path = os.path.join(run_output_dir, "direct_inputs.json")
                with open(direct_list_path, "w", encoding="utf-8") as f:
                    json.dump([{"smiles": smiles, "label": single_lbl}], f, indent=2)
                cmd.extend(["--direct-list-file", direct_list_path])
            else:
                cmd.append(smiles)

        if not cfg.get("direct_pre_opt_ff", True):
            cmd.append("--no-ff-opt")

        cmd.extend([
            "--ff", cfg["ff_choice"],
            "-m", cfg["method"],
            "-b", cfg["basis"],
            "-t", str(cfg["threads"]),
            "--memory", cfg["memory"],
            "--temp", str(cfg["temp_k"]),
            "-o", run_output_dir
        ])
    else:
        cmd.extend([
            smiles,
            "-n", str(cfg["n_confs"]),
            "-r", str(cfg["rmsd_thresh"]),
            "--post-dft-rmsd", str(cfg["post_rmsd"]),
            "--ff", cfg["ff_choice"],
            "-w", str(cfg["energy_window"] if cfg["enable_window"] else 0.0),
            "-m", cfg["method"],
            "-b", cfg["basis"],
            "-t", str(cfg["threads"]),
            "--memory", cfg["memory"],
            "--temp", str(cfg["temp_k"]),
            "-o", run_output_dir
        ])
        if cfg["limit_top_n"] and cfg["top_n_val"]:
            cmd.extend(["--top-n", str(int(cfg["top_n_val"]))])

    if cfg.get("use_xtb"):
        cmd.append("--use-xtb")
        if cfg.get("xtb_method"):
            cmd.extend(["--xtb-method", str(cfg["xtb_method"])])
        if not cfg.get("xtb_opt", True):
            cmd.append("--xtb-sp")
        if calc_mode != "direct":
            if cfg.get("xtb_window"):
                cmd.extend(["--xtb-window", str(cfg["xtb_window"])])
            if cfg.get("xtb_top_n"):
                cmd.extend(["--xtb-top-n", str(int(cfg["xtb_top_n"]))])
    if cfg.get("n_workers") is not None:
        cmd.extend(["--workers", str(int(cfg["n_workers"]))])
    if cfg.get("grid_preset"):
        cmd.extend(["--grid-preset", str(cfg["grid_preset"])])
    if cfg.get("use_sp_refinement") and not cfg.get("sp_only"):
        if cfg.get("sp_method"):
            cmd.extend(["--sp-method", str(cfg["sp_method"])])
        if cfg.get("sp_basis"):
            cmd.extend(["--sp-basis", str(cfg["sp_basis"])])
        if cfg.get("sp_solvent_val"):
            cmd.extend(["--sp-solvent", str(cfg["sp_solvent_val"])])
    if cfg["sp_only"]:
        cmd.append("--sp-only")
    if cfg["solvent_val"]:
        cmd.extend(["--solvent", cfg["solvent_val"]])
    if cfg["calc_freq"]:
        cmd.append("--frequencies")
        if cfg.get("freq_top_n") is not None:
            cmd.extend(["--freq-top-n", str(int(cfg["freq_top_n"]))])
    if cfg["override_charge"]:
        cmd.extend(["--charge", str(int(cfg["manual_charge"]))])
    if cfg["override_mult"]:
        cmd.extend(["--multiplicity", str(int(cfg["manual_mult"]))])

    prog_bar = st.progress(5, text="Initializing isolated quantum calculation process...")
    log_expander = st.expander("Execution Console (Live output)", expanded=True)
    with log_expander:
        log_box = st.empty()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env
    )
    st.session_state["active_proc"] = proc

    all_lines = []
    curr_pct = 5
    curr_text = "Initializing..."

    try:
        for line in iter(proc.stdout.readline, ''):
            all_lines.append(line)
            lower_line = line.lower()

            if "preparing initial 3d geometry" in lower_line:
                curr_pct = 20
                curr_text = "Preparing 3D geometry and Force Field evaluation..."
                prog_bar.progress(curr_pct, text=curr_text)

            elif "generating " in lower_line or "generated " in lower_line:
                curr_pct = 15
                curr_text = "Generating 3D conformers with ETKDGv3..."
                prog_bar.progress(curr_pct, text=curr_text)

            elif "optimizing conformers" in lower_line or "mmff" in lower_line or "uff" in lower_line:
                curr_pct = 25
                curr_text = f"Pre-optimizing with force field ({cfg['ff_choice'].upper()})..."
                prog_bar.progress(curr_pct, text=curr_text)

            elif "unique conformers selected" in lower_line or "energy window" in lower_line:
                curr_pct = 35
                curr_text = "Filtering by symmetry-aware RMSD and energy window..."
                prog_bar.progress(curr_pct, text=curr_text)

            elif "sp refinement progress:" in lower_line or "psi4 sp refine" in lower_line:
                match = re.search(r'\[(\d+)/(\d+)\]', line)
                if match:
                    step = int(match.group(1))
                    total = int(match.group(2))
                    pct = 75 + int((step / total) * 12)
                    curr_pct = min(87, max(curr_pct, pct))
                    curr_text = f"SP refinement ({str(cfg.get('sp_method', '')).upper()}/{cfg.get('sp_basis', '')}): conformer {step} of {total}..."
                    prog_bar.progress(curr_pct, text=curr_text)

            elif "frequencies progress:" in lower_line or "psi4 freq" in lower_line:
                match = re.search(r'\[(\d+)/(\d+)\]', line)
                if match:
                    step = int(match.group(1))
                    total = int(match.group(2))
                    pct = 89 + int((step / total) * 6)
                    curr_pct = min(95, max(curr_pct, pct))
                    curr_text = f"Harmonic frequencies: conformer {step} of {total}..."
                    prog_bar.progress(curr_pct, text=curr_text)

            elif "dft progress:" in lower_line or "psi4 quantum" in lower_line or "psi4 direct" in lower_line:
                match = re.search(r'\[(\d+)/(\d+)\]', line)
                if match:
                    step = int(match.group(1))
                    total = int(match.group(2))
                    pct = 35 + int((step / total) * 45)
                    curr_pct = min(85, max(curr_pct, pct))
                    curr_text = f"Psi4 quantum calculation ({cfg['method'].upper()}/{cfg['basis']}): conformer {step} of {total}..."
                    prog_bar.progress(curr_pct, text=curr_text)

            elif "post-dft deduplication" in lower_line or "collapsed conformers" in lower_line:
                curr_pct = 88
                curr_text = "Post-DFT geometric deduplication of collapsed minima..."
                prog_bar.progress(curr_pct, text=curr_text)

            elif "calculating vibrational frequencies" in lower_line or "vibrational frequencies" in lower_line:
                curr_pct = 92
                curr_text = "Computing vibrational frequencies and thermal corrections (Gibbs)..."
                prog_bar.progress(curr_pct, text=curr_text)

            elif "excel report" in lower_line or "exported successfully" in lower_line:
                curr_pct = 96
                curr_text = "Boltzmann thermodynamic analysis and data export..."
                prog_bar.progress(curr_pct, text=curr_text)

            log_box.code("".join(all_lines[-20:]), language="log")

        proc.stdout.close()
        ret_code = proc.wait()

        if ret_code == 0:
            prog_bar.progress(100, text="Calculation completed successfully!")
            json_file = os.path.join(run_output_dir, "result.json")
            if os.path.exists(json_file):
                res = CalculationResult.from_json(json_file)
                st.session_state.calc_result = res
                st.success(f"Calculation finished successfully in {res.elapsed_time:.1f} seconds.")
                st.rerun()
            else:
                st.error("Process finished, but 'result.json' was not found.")
        else:
            prog_bar.empty()
            st.error(f"Error during calculation execution (exit code: {ret_code}).")
            st.code("".join(all_lines), language="log")

    finally:
        st.session_state["active_proc"] = None


def stop_active_calculation():
    """Terminates any active calculation process and its spawned worker tree."""
    proc = st.session_state.get("active_proc")
    if proc is not None:
        try:
            try:
                import psutil
                parent = psutil.Process(proc.pid)
                children = parent.children(recursive=True)
                for child in children:
                    try:
                        child.terminate()
                    except Exception:
                        pass
                parent.terminate()
                _, alive = psutil.wait_procs(children + [parent], timeout=2.0)
                for p in alive:
                    try:
                        p.kill()
                    except Exception:
                        pass
            except Exception:
                proc.terminate()
                proc.kill()
            st.warning("Calculation stopped by user.")
        except Exception as e:
            st.error(f"Error while stopping calculation: {e}")
        st.session_state["active_proc"] = None
        st.rerun()
