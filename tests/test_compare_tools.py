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
