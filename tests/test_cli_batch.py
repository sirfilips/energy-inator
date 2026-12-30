"""Tests verifying CLI batch mode (-f/--input-file) forwards all v1.2+ flags."""

import sys
from unittest.mock import MagicMock

from energyinator import cli


def test_cli_batch_mode_forwards_all_v12_flags(tmp_path, monkeypatch):
    batch_file = tmp_path / "batch.smi"
    batch_file.write_text("# comment\nO\n\nC\n", encoding="utf-8")

    captured_configs = []

    def fake_run_pipeline(cfg):
        captured_configs.append(cfg)
        mock_res = MagicMock()
        mock_res.calculation_mode = "search"
        mock_res.smiles = cfg.smiles
        mock_res.formal_charge = 0
        mock_res.spin_multiplicity = 1
        mock_res.method = cfg.sp_refinement_method or cfg.psi4_method
        mock_res.basis = cfg.sp_refinement_basis or cfg.psi4_basis
        mock_res.opt_method = cfg.psi4_method if cfg.sp_refinement_method else None
        mock_res.opt_basis = cfg.psi4_basis if cfg.sp_refinement_basis else None
        mock_res.solvent = cfg.solvent
        mock_res.force_field = cfg.force_field
        mock_res.total_generated = 1
        mock_res.unique_ff = 1
        mock_res.calculated_dft = 1
        mock_res.unique_dft = 1
        mock_res.min_energy_hartree = -76.0
        mock_res.min_energy_kcalmol = -47690.0
        mock_res.min_energy_ev = -2068.0
        mock_res.max_energy_hartree = -76.0
        mock_res.max_energy_kcalmol = -47690.0
        mock_res.max_energy_ev = -2068.0
        mock_res.best_output_path = "dummy.xyz"
        mock_res.excel_path = None
        mock_res.elapsed_time = 0.1
        return mock_res

    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "energyinator",
            "-f",
            str(batch_file),
            "--workers",
            "2",
            "--grid-preset",
            "tight",
            "--geom-maxiter",
            "75",
            "--sp-method",
            "wb97x-d",
            "--sp-basis",
            "def2-SVP",
            "--sp-solvent",
            "water",
            "--no-checkpoint",
            "--freq-top-n",
            "0",
            "--frequencies",
        ],
    )

    cli.main()

    assert len(captured_configs) == 2
    assert [c.smiles for c in captured_configs] == ["O", "C"]
    for cfg in captured_configs:
        assert cfg.n_workers == 2
        assert cfg.dft_grid_preset == "tight"
        assert cfg.geom_maxiter == 75
        assert cfg.sp_refinement_method == "wb97x-d"
        assert cfg.sp_refinement_basis == "def2-SVP"
        assert cfg.sp_solvent == "water"
        assert cfg.enable_checkpoint is False
        assert cfg.freq_top_n == 0
        assert cfg.calc_frequencies is True
