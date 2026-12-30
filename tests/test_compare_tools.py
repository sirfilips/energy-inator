"""Offline unit tests for benchmarks.compare_tools (no live Psi4/CREST required)."""

from pathlib import Path

import pandas as pd

from benchmarks import compare_tools as ct
from energyinator.constants import HARTREE_TO_KCALMOL


SAMPLE_BUTANE_XYZ = """14
-10.12345678
C   0.000000   0.000000   0.000000
C   1.520000   0.000000   0.000000
C   2.040000   1.420000   0.000000
C   3.560000   1.420000   0.000000
H  -0.360000  -0.510000   0.890000
H  -0.360000  -0.510000  -0.890000
H  -0.360000   1.020000   0.000000
H   1.880000  -0.510000   0.890000
H   1.880000  -0.510000  -0.890000
H   1.680000   1.930000   0.890000
H   1.680000   1.930000  -0.890000
H   3.920000   0.910000   0.890000
H   3.920000   0.910000  -0.890000
H   3.920000   2.440000   0.000000
"""

SAMPLE_BUTANE_XYZ_2 = SAMPLE_BUTANE_XYZ.replace("-10.12345678", "-10.12000000")
SAMPLE_BUTANE_XYZ_3 = SAMPLE_BUTANE_XYZ.replace("-10.12345678", "-10.11000000")


def test_parse_multi_xyz_energies_and_window_count():
    multi = SAMPLE_BUTANE_XYZ + SAMPLE_BUTANE_XYZ_2 + SAMPLE_BUTANE_XYZ_3
    frames = ct.parse_multi_xyz_energies(multi)
    assert len(frames) == 3
    assert frames[0]["n_atoms"] == 14
    assert abs(frames[0]["energy_hartree"] - (-10.12345678)) < 1e-8
    assert abs(frames[1]["energy_hartree"] - (-10.12000000)) < 1e-8

    energies = [f["energy_hartree"] for f in frames]
    # (-10.120 - -10.12345678) * 627.509 = ~2.17 kcal/mol (<= 3.0)
    # (-10.110 - -10.12345678) * 627.509 = ~8.44 kcal/mol (> 3.0)
    assert ct.count_conformers_within_window(energies, window_kcalmol=3.0) == 2
    assert ct.count_conformers_within_window(energies, window_kcalmol=10.0) == 3
    assert ct.count_conformers_within_window([], window_kcalmol=3.0) == 0


def test_crest_adapter_missing_binary(monkeypatch):
    monkeypatch.setattr(ct, "detect_crest_binary", lambda explicit_path=None: None)
    mol_spec = {"id": "n_butane", "name": "n-Butane", "smiles": "CCCC", "n_rotors": 1}
    res = ct.run_crest_adapter(mol_spec, ct.COMPARISON_PRESETS["quick"], threads=2)
    assert res["status"] == "MISSING_TOOL"
    assert res["best_xyz"] is None


def test_crest_adapter_mocked_success(monkeypatch):
    monkeypatch.setattr(ct, "detect_crest_binary", lambda explicit_path=None: "/mock/bin/crest")
    monkeypatch.setattr(ct, "get_crest_version", lambda crest_bin: "3.0.2")

    def fake_run(cmd, cwd, env, timeout_s=None, poll_interval_s=0.25):
        assert "--gfn2" in cmd
        assert "--quick" in cmd
        assert env["OMP_STACKSIZE"] == "2G"
        (Path(cwd) / "crest_best.xyz").write_text(SAMPLE_BUTANE_XYZ, encoding="utf-8")
        (Path(cwd) / "crest_conformers.xyz").write_text(
            SAMPLE_BUTANE_XYZ + SAMPLE_BUTANE_XYZ_2, encoding="utf-8"
        )
        return {
            "status": "OK",
            "returncode": 0,
            "elapsed_s": 4.2,
            "peak_ram_mb": 128.5,
            "stdout_tail": "",
            "stderr_tail": "",
        }

    monkeypatch.setattr(ct, "_run_subprocess_monitored", fake_run)
    mol_spec = {"id": "n_butane", "name": "n-Butane", "smiles": "CCCC", "n_rotors": 1}
    res = ct.run_crest_adapter(mol_spec, ct.COMPARISON_PRESETS["quick"], threads=4)
    assert res["status"] == "OK"
    assert res["tool_version"] == "3.0.2"
    assert res["n_confs_generated"] == 2
    assert res["n_confs_within_3kcal"] == 2
    assert abs(res["native_energy_hartree"] - (-10.12345678)) < 1e-8
    assert res["peak_ram_mb"] == 128.5


def test_crest_adapter_mocked_timeout_and_oom(monkeypatch):
    monkeypatch.setattr(ct, "detect_crest_binary", lambda explicit_path=None: "/mock/bin/crest")
    monkeypatch.setattr(ct, "get_crest_version", lambda crest_bin: "3.0.2")
    mol_spec = {"id": "n_butane", "name": "n-Butane", "smiles": "CCCC", "n_rotors": 1}

    monkeypatch.setattr(
        ct,
        "_run_subprocess_monitored",
        lambda *a, **kw: {
            "status": "TIMEOUT",
            "returncode": -9,
            "elapsed_s": 300.0,
            "peak_ram_mb": 512.0,
            "stdout_tail": "",
            "stderr_tail": "timeout",
        },
    )
    res_to = ct.run_crest_adapter(mol_spec, ct.COMPARISON_PRESETS["quick"], threads=2)
    assert res_to["status"] == "TIMEOUT"
    assert res_to["error_message"] is not None

    monkeypatch.setattr(
        ct,
        "_run_subprocess_monitored",
        lambda *a, **kw: {
            "status": "OOM_KILLED",
            "returncode": 137,
            "elapsed_s": 22.0,
            "peak_ram_mb": 10240.0,
            "stdout_tail": "",
            "stderr_tail": "Killed",
        },
    )
    res_oom = ct.run_crest_adapter(mol_spec, ct.COMPARISON_PRESETS["quick"], threads=2)
    assert res_oom["status"] == "OOM_KILLED"
    assert res_oom["peak_ram_mb"] == 10240.0


def test_compute_relative_comparison_metrics_and_reports():
    e_best = -158.0
    e_alt = e_best + 0.5 / HARTREE_TO_KCALMOL
    records = [
        {
            "molecule_id": "n_butane",
            "molecule_name": "n-Butane",
            "smiles": "CCCC",
            "tool": "energyinator_3tier",
            "tool_label": "Energyinator (3-Tier)",
            "status": "OK",
            "elapsed_s": 12.3,
            "peak_ram_mb": 420.0,
            "n_confs_within_3kcal": 2,
            "native_energy_hartree": e_best,
            "ref_dft_energy_hartree": e_best,
            "best_xyz": SAMPLE_BUTANE_XYZ,
        },
        {
            "molecule_id": "n_butane",
            "molecule_name": "n-Butane",
            "smiles": "CCCC",
            "tool": "crest_gfn2",
            "tool_label": "CREST (GFN2-xTB)",
            "status": "OK",
            "elapsed_s": 4.1,
            "peak_ram_mb": 150.0,
            "n_confs_within_3kcal": 3,
            "native_energy_hartree": -10.12,
            "ref_dft_energy_hartree": e_alt,
            "best_xyz": SAMPLE_BUTANE_XYZ,
        },
        {
            "molecule_id": "n_butane",
            "molecule_name": "n-Butane",
            "smiles": "CCCC",
            "tool": "energyinator_2tier",
            "tool_label": "Energyinator (2-Tier)",
            "status": "TIMEOUT",
            "elapsed_s": 300.0,
            "peak_ram_mb": 800.0,
            "n_confs_within_3kcal": None,
            "native_energy_hartree": None,
            "ref_dft_energy_hartree": None,
            "best_xyz": None,
        },
    ]

    enriched = ct.compute_relative_comparison_metrics(records)
    by_tool = {r["tool"]: r for r in enriched}
    assert by_tool["energyinator_3tier"]["delta_e_vs_best_kcalmol"] == 0.0
    assert by_tool["energyinator_3tier"]["rmsd_vs_best_angstrom"] == 0.0
    assert abs(by_tool["crest_gfn2"]["delta_e_vs_best_kcalmol"] - 0.5) < 1e-2
    assert by_tool["energyinator_2tier"]["delta_e_vs_best_kcalmol"] is None

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "best_xyz"} for r in enriched])
    md = ct.generate_comparison_markdown(df, "quick", "2026-12-28 20:00:00", "b3lyp/3-21G")
    tex = ct.generate_comparison_latex(df, "quick", "b3lyp/3-21G")
    assert "nan" not in md.lower()
    assert "nan" not in tex.lower()
    assert "0.500" in md
    assert "TIMEOUT" in md
    assert "\\begin{table}" in tex


def test_reuse_ok_checkpoints_and_reject_failed_or_mismatched(tmp_path, monkeypatch):
    import json

    ckpt_dir = tmp_path / "checkpoints" / "comparison"
    ckpt_dir.mkdir(parents=True)

    # 1. Valid OK checkpoint from a previous worker/memory config
    (ckpt_dir / "n_pentane__crest_gfn2.json").write_text(json.dumps({
        "config_signature": "old_sig_1",
        "molecule_id": "n_pentane",
        "molecule_name": "n-Pentane",
        "smiles": "CCCCC",
        "n_rotors": 2,
        "tool": "crest_gfn2",
        "tool_label": "CREST (GFN2-xTB)",
        "tool_version": "3.0.2",
        "status": "OK",
        "elapsed_s": 100.0,
        "peak_ram_mb": 30.0,
        "n_confs_generated": 4,
        "n_confs_within_3kcal": 4,
        "native_energy_hartree": -16.8,
        "ref_dft_level": "b3lyp/3-21G",
        "ref_dft_energy_hartree": -196.7,
        "best_xyz": None,
        "workers_used": 4,
        "memory_budget": "6 GB",
        "error_message": None,
    }), encoding="utf-8")

    # 2. Failed checkpoint (must NOT be reused)
    (ckpt_dir / "n_hexane__crest_gfn2.json").write_text(json.dumps({
        "config_signature": "old_sig_2",
        "molecule_id": "n_hexane",
        "molecule_name": "n-Hexane",
        "smiles": "CCCCCC",
        "n_rotors": 3,
        "tool": "crest_gfn2",
        "tool_label": "CREST (GFN2-xTB)",
        "tool_version": "3.0.2",
        "status": "OOM_KILLED",
        "elapsed_s": 50.0,
        "peak_ram_mb": 8000.0,
        "ref_dft_level": "b3lyp/3-21G",
        "best_xyz": None,
    }), encoding="utf-8")

    # 3. Mismatched ref_dft_level checkpoint (must NOT be reused)
    (ckpt_dir / "n_pentane__energyinator_3tier.json").write_text(json.dumps({
        "config_signature": "old_sig_3",
        "molecule_id": "n_pentane",
        "molecule_name": "n-Pentane",
        "smiles": "CCCCC",
        "n_rotors": 2,
        "tool": "energyinator_3tier",
        "tool_label": "Energyinator (3-Tier)",
        "status": "OK",
        "elapsed_s": 90.0,
        "peak_ram_mb": 400.0,
        "ref_dft_level": "wb97x-d/def2-SVP",
        "best_xyz": None,
    }), encoding="utf-8")

    called = []

    def fake_crest(mol_spec, **kwargs):
        called.append(("crest", mol_spec["id"]))
        return {
            "tool": "crest_gfn2",
            "tool_label": "CREST (GFN2-xTB)",
            "tool_version": "3.0.2",
            "status": "OK",
            "elapsed_s": 12.0,
            "peak_ram_mb": 32.0,
            "n_confs_generated": 5,
            "n_confs_within_3kcal": 5,
            "native_energy_hartree": -19.9,
            "best_xyz": None,
            "error_message": None,
        }

    def fake_en(mol_spec, variant, **kwargs):
        called.append((variant, mol_spec["id"]))
        assert kwargs.get("work_dir") is not None
        return {
            "tool": variant,
            "tool_label": ct.TOOL_LABELS[variant],
            "tool_version": "1.2.1",
            "status": "OK",
            "elapsed_s": 15.0,
            "peak_ram_mb": 300.0,
            "resumed_partial": False,
            "n_confs_generated": 4,
            "n_confs_within_3kcal": 4,
            "native_energy_hartree": -196.7,
            "best_xyz": None,
            "error_message": None,
        }

    monkeypatch.setattr(ct, "run_crest_adapter", fake_crest)
    monkeypatch.setattr(ct, "run_energyinator_adapter", fake_en)

    df = ct.run_comparison_benchmark(
        preset="quick",
        tools=["crest_gfn2", "energyinator_3tier"],
        subset=["n_pentane", "n_hexane"],
        output_dir=str(tmp_path),
        threads=4,
        workers=2,
        memory="4 GB",
        reuse_ok_checkpoints=True,
    )
    assert ("crest", "n_pentane") not in called  # reused OK checkpoint
    assert ("crest", "n_hexane") in called  # re-ran OOM_KILLED
    assert ("energyinator_3tier", "n_pentane") in called  # re-ran mismatched ref_dft_level
    assert ("energyinator_3tier", "n_hexane") in called  # new run
    assert len(df) == 4
    row_cached = df[(df["molecule_id"] == "n_pentane") & (df["tool"] == "crest_gfn2")].iloc[0]
    assert row_cached["workers_used"] == 4
    row_new = df[(df["molecule_id"] == "n_hexane") & (df["tool"] == "energyinator_3tier")].iloc[0]
    assert row_new["workers_used"] == 2
    assert row_new["memory_budget"] == "4 GB"


def test_aqme_adapter_missing_and_mocked_success(monkeypatch):
    import json

    mol_spec = {"id": "n_butane", "name": "n-Butane", "smiles": "CCCC", "n_rotors": 1}
    monkeypatch.setattr(ct, "detect_aqme_python", lambda explicit_path=None: None)
    missing = ct.run_aqme_adapter(mol_spec, ct.COMPARISON_PRESETS["quick"], threads=2)
    assert missing["status"] == "MISSING_TOOL"

    monkeypatch.setattr(ct, "detect_aqme_python", lambda explicit_path=None: "/mock/aqme/python")
    monkeypatch.setattr(ct, "get_aqme_version", lambda py: "1.6.0")

    def fake_run(cmd, cwd, env, timeout_s=None, poll_interval_s=0.25):
        entries = [
            {"energy_kcal": -5.0, "xyz": SAMPLE_BUTANE_XYZ},
            {"energy_kcal": -3.5, "xyz": SAMPLE_BUTANE_XYZ_2},
            {"energy_kcal": 0.5, "xyz": SAMPLE_BUTANE_XYZ_3},
        ]
        (Path(cwd) / "_aqme_parsed.json").write_text(json.dumps(entries), encoding="utf-8")
        return {
            "status": "OK",
            "returncode": 0,
            "elapsed_s": 0.4,
            "peak_ram_mb": 95.0,
            "stdout_tail": "",
            "stderr_tail": "",
        }

    monkeypatch.setattr(ct, "_run_subprocess_monitored", fake_run)
    res = ct.run_aqme_adapter(mol_spec, ct.COMPARISON_PRESETS["quick"], threads=2)
    assert res["status"] == "OK"
    assert res["tool_version"] == "1.6.0"
    assert res["n_confs_generated"] == 3
    assert res["n_confs_within_3kcal"] == 2
    assert res["native_energy_hartree"] == (-5.0 / HARTREE_TO_KCALMOL)
    assert res["best_xyz"] == SAMPLE_BUTANE_XYZ
