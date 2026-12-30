"""Publication-ready Matplotlib figure generator (300 DPI PNG + vector PDF)."""

import argparse
import json
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402

from energyinator.geometry import find_rings  # noqa: E402
from energyinator.scan import run_ring_inversion_6  # noqa: E402

PALETTE = ["#2563eb", "#0d9488", "#d97706", "#dc2626", "#7c3aed"]


def _fmt_method_label(method_id: str) -> str:
    """Formats ASCII method names cleanly with Greek omega for publication plots."""
    return str(method_id).replace("wB97X-D", "$\\omega$B97X-D")


def plot_accuracy(results_dir: Path, fig_dir: Path) -> None:
    """Generates Fig 1: Parity plot and MAE/RMSE bar chart."""
    acc_file = results_dir / "accuracy_results.json"
    if not acc_file.exists():
        print(f"[SKIP] {acc_file} not found.")
        return

    with open(acc_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = [r for r in data["results"] if r["status"] == "OK" and r["delta_e_calc_kcalmol"] is not None]
    summary = [s for s in data["summary"] if s["n_valid"] > 0]
    if not results or not summary:
        print("[SKIP] No valid accuracy results to plot.")
        return

    methods = [s["method_id"] for s in summary]
    display_methods = [_fmt_method_label(m) for m in methods]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)

    # Panel A: Parity scatter
    refs_all = [r["delta_e_ref_kcalmol"] for r in results]
    calcs_all = [r["delta_e_calc_kcalmol"] for r in results]
    lo = min(0.0, min(refs_all + calcs_all) - 0.5)
    hi = max(refs_all + calcs_all) + 0.6

    ax1.plot([lo, hi], [lo, hi], "--", color="#64748b", linewidth=1.2, label="Identity (y = x)")
    ax1.fill_between([lo, hi], [lo - 0.5, hi - 0.5], [lo + 0.5, hi + 0.5], color="#cbd5e1", alpha=0.25, label="±0.5 kcal/mol")

    for idx, (m_id, m_lbl) in enumerate(zip(methods, display_methods)):
        pts = [r for r in results if r["method_id"] == m_id]
        ax1.scatter(
            [p["delta_e_ref_kcalmol"] for p in pts],
            [p["delta_e_calc_kcalmol"] for p in pts],
            s=52,
            color=PALETTE[idx % len(PALETTE)],
            edgecolor="white",
            linewidth=0.7,
            label=m_lbl,
            zorder=3,
        )

    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    ax1.set_xlabel("Reference $\\Delta E$ (kcal/mol)", fontsize=10.5)
    ax1.set_ylabel("Calculated $\\Delta E$ (kcal/mol)", fontsize=10.5)
    ax1.set_title("A. Conformational Energy Parity", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.2, loc="upper left", frameon=True)
    ax1.grid(alpha=0.25, linestyle=":")

    # Panel B: MAE & RMSE bar chart
    x = np.arange(len(methods))
    width = 0.36
    maes = [s["mae_kcalmol"] for s in summary]
    rmses = [s["rmse_kcalmol"] for s in summary]

    b1 = ax2.bar(x - width / 2, maes, width, label="MAE", color="#2563eb", alpha=0.92)
    b2 = ax2.bar(x + width / 2, rmses, width, label="RMSE", color="#0d9488", alpha=0.92)
    max_h = max(maes + rmses)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + max_h * 0.022,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )

    ax2.set_ylim(0, max_h * 1.18)
    ax2.set_xticks(x)
    ax2.set_xticklabels(display_methods, rotation=16, ha="right", fontsize=8.8)
    ax2.set_ylabel("Error (kcal/mol)", fontsize=10.5)
    ax2.set_title("B. MAE and RMSE vs Reference", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=9, frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig1_accuracy_parity_mae.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig1_accuracy_parity_mae.{{png,pdf}} to {fig_dir}")


def plot_speedup(results_dir: Path, fig_dir: Path) -> None:
    """Generates Fig 2: 2-tier vs 3-tier wall-clock time and DFT call reduction / speedup."""
    sp_file = results_dir / "speedup_results.json"
    if not sp_file.exists():
        print(f"[SKIP] {sp_file} not found.")
        return

    with open(sp_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("results", [])
    if not records:
        print("[SKIP] No speedup results to plot.")
        return

    names = [r["name"] for r in records]
    x = np.arange(len(names))
    t2 = [r["time_2tier_s"] for r in records]
    t3 = [r["time_3tier_s"] for r in records]
    speedups = [r["speedup"] for r in records]
    dft2 = [r["dft_calcs_2tier"] for r in records]
    dft3 = [r["dft_calcs_3tier"] for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=300)

    w = 0.36
    ax1.bar(x - w / 2, t2, w, label="2-Tier (MMFF94 → DFT)", color="#64748b")
    ax1.bar(x + w / 2, t3, w, label="3-Tier (MMFF94 → GFN2-xTB → DFT)", color="#2563eb")
    for idx, sp in enumerate(speedups):
        top = max(t2[idx], t3[idx])
        ax1.text(x[idx], top * 1.03, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    ax1.set_ylim(0, max(t2 + t3) * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Wall-clock time (s)", fontsize=10.5)
    ax1.set_title("A. Total Runtime (2-Tier vs 3-Tier)", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle=":")

    ax2.bar(x - w / 2, dft2, w, label="2-Tier DFT calls", color="#94a3b8")
    ax2.bar(x + w / 2, dft3, w, label="3-Tier DFT calls", color="#0d9488")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("Number of Psi4 DFT calculations", fontsize=10.5)
    ax2.set_title("B. DFT Evaluations Forwarded to Psi4", fontsize=11.5, fontweight="bold")
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax2.legend(fontsize=8.5, frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig2_speedup_ablation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig2_speedup_ablation.{{png,pdf}} to {fig_dir}")


def plot_ring_inversions(fig_dir: Path) -> None:
    """Generates Fig 3: Cremer-Pople ring inversion & pseudorotation profiles (Cyclohexane & Methylcyclohexane)."""
    systems = [
        ("Cyclohexane", "C1CCCCC1"),
        ("Methylcyclohexane", "CC1CCCCC1"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300, sharey=True)

    for ax, (title, smi) in zip(axes, systems):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        ring = find_rings(mol)[0]["atoms"]
        res = run_ring_inversion_6(
            smiles=smi,
            xyz_str="",
            ring_atoms=ring,
            n_steps_half=10,
            include_pseudorotation=True,
            engine="mmff94",
        )
        cx = res["coords_x"]
        dy = res["delta_kcalmol"]
        px = res["pseudo_x"]
        py = res["pseudo_delta_kcalmol"]

        ax.plot(cx, dy, "-o", markersize=3.5, linewidth=2.0, color="#db2777", label="Inversion (Chair → Half-Chair → Twist)")
        if px and py:
            ax.plot(px, py, "--s", markersize=3.2, linewidth=1.8, color="#0891b2", label="Pseudorotation (Twist ↔ Boat)")

        kp = res["key_points"]
        for k_name, lbl, offset in [
            ("chair1_idx", "Chair 1", (0, -14)),
            ("ts1_idx", "Half-Chair", (0, 8)),
            ("twist_idx", "Twist", (0, -15)),
            ("chair2_idx", "Chair 2", (0, -14)),
        ]:
            idx = kp.get(k_name)
            if idx is not None and dy[idx] is not None:
                ax.annotate(lbl, (cx[idx], dy[idx]), xytext=offset, textcoords="offset points", ha="center", fontsize=8.0, color="#0f172a")
        b_idx = kp.get("boat_idx")
        if b_idx is not None and px and py[b_idx] is not None:
            ax.annotate("Boat", (px[b_idx], py[b_idx]), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.0, color="#0e7490")

        ax.set_title(f"{title} (MMFF94)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Conformational Coordinate (°)", fontsize=10.5)
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    axes[0].set_ylabel("Relative $\\Delta E$ (kcal/mol)", fontsize=10.5)
    axes[0].set_ylim(-1.6, 15.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_ring_inversion_cremer_pople.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig3_ring_inversion_cremer_pople.{{png,pdf}} to {fig_dir}")


def plot_scaling(results_dir: Path, fig_dir: Path) -> None:
    """Generates Fig 4: Parallel & algorithmic scaling wall-clock runtime and speedup."""
    sc_file = results_dir / "scaling_results.json"
    if not sc_file.exists():
        print(f"[SKIP] {sc_file} not found.")
        return

    with open(sc_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("results", [])
    if not records:
        print("[SKIP] No scaling results to plot.")
        return

    df_mols = []
    for r in records:
        if r["molecule_name"] not in df_mols:
            df_mols.append(r["molecule_name"])

    topo = data.get("cpu_topology") or {}
    no_ht_distinction = (
        topo.get("physical_cores") is not None
        and topo.get("logical_threads") is not None
        and topo.get("physical_cores") == topo.get("logical_threads")
    )

    fig, axes = plt.subplots(1, len(df_mols), figsize=(5.8 * len(df_mols), 4.5), dpi=300, squeeze=False)
    for ax, mol_name in zip(axes[0], df_mols):
        sub = [r for r in records if r["molecule_name"] == mol_name]
        labels = []
        for r in sub:
            lbl = str(r["strategy_label"])
            if no_ht_distinction:
                lbl = lbl.replace("(HT, tight)", "(tight)").replace("(phys, balanced)", "(balanced)")
            labels.append(lbl)
        times = [r["elapsed_s"] for r in sub]
        speedups = [r["speedup_vs_legacy"] for r in sub]
        x = np.arange(len(labels))
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(labels))]

        bars = ax.bar(x, times, color=colors, alpha=0.92, width=0.58)
        for bar, sp in zip(bars, speedups):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(times) * 0.025,
                f"{sp:.2f}×",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#0f172a",
            )
        ax.set_ylim(0, max(times) * 1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.3)
        ax.set_ylabel("Wall-clock time (s)", fontsize=10.5)
        ax.set_title(f"Scaling: {mol_name}", fontsize=11.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig4_parallel_scaling.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig4_parallel_scaling.{{png,pdf}} to {fig_dir}")


def plot_tool_comparison(results_dir: Path, fig_dir: Path) -> None:
    """Generates Fig 5: Multi-software runtime and relative reference DFT energy comparison."""
    cmp_file = results_dir / "comparison_results.json"
    if not cmp_file.exists():
        print(f"[SKIP] {cmp_file} not found.")
        return

    with open(cmp_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = [r for r in data.get("results", []) if r.get("status") == "OK"]
    if not records:
        print("[SKIP] No OK comparison results to plot.")
        return

    mols: List[str] = []
    tools: List[str] = []
    for r in records:
        if r["molecule_name"] not in mols:
            mols.append(r["molecule_name"])
        if r["tool_label"] not in tools:
            tools.append(r["tool_label"])

    x = np.arange(len(mols))
    width = 0.78 / max(1, len(tools))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), dpi=300)

    max_delta = 0.0
    for idx, t_label in enumerate(tools):
        offset = (idx - (len(tools) - 1) / 2.0) * width
        times = []
        deltas = []
        for mol in mols:
            match = next((r for r in records if r["molecule_name"] == mol and r["tool_label"] == t_label), None)
            times.append(float(match["elapsed_s"]) if match and match.get("elapsed_s") is not None else 0.0)
            de = match.get("delta_e_vs_best_kcalmol") if match else None
            deltas.append(float(de) if de is not None else 0.0)
        if deltas:
            max_delta = max(max_delta, max(deltas))
        color = PALETTE[idx % len(PALETTE)]
        ax1.bar(x + offset, times, width, label=t_label, color=color, alpha=0.92)
        b2 = ax2.bar(x + offset, deltas, width, label=t_label, color=color, alpha=0.92)
        for bar, val in zip(b2, deltas):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(0.015, max_delta * 0.025),
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#0f172a",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(mols, rotation=15, ha="right", fontsize=9)
    ax1.set_ylabel("Wall-clock time (s)", fontsize=10.5)
    ax1.set_title("A. Total Runtime by Software", fontsize=11.5, fontweight="bold")
    ax1.legend(fontsize=8.0, frameon=True)
    ax1.grid(axis="y", alpha=0.25, linestyle=":")

    ax2.axhline(0.5, linestyle="--", color="#dc2626", linewidth=1.1, label="0.5 kcal/mol threshold")
    ax2.set_ylim(0, max(0.6, max_delta * 1.18))
    ax2.set_xticks(x)
    ax2.set_xticklabels(mols, rotation=15, ha="right", fontsize=9)
    ax2.set_ylabel("$\\Delta E_{\\mathrm{ref}}$ vs best minimum (kcal/mol)", fontsize=10.5)
    ax2.set_title("B. Global Minimum Recovery (Apples-to-Apples DFT)", fontsize=11.5, fontweight="bold")
    ax2.legend(fontsize=8.0, frameon=True)
    ax2.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig5_tool_comparison.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig5_tool_comparison.{{png,pdf}} to {fig_dir}")


def plot_case_studies(results_dir: Path, fig_dir: Path) -> None:
    """Generates Fig 6: Solvent-induced Gauche/Anti shift in 1,2-dichloroethane and case-study runtimes."""
    cs_file = results_dir / "case_studies_results.json"
    if not cs_file.exists():
        print(f"[SKIP] {cs_file} not found.")
        return

    with open(cs_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("results", [])
    if not records:
        print("[SKIP] No case study results to plot.")
        return

    dce = [r for r in records if str(r.get("case_id", "")).startswith("dce_")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)

    if dce:
        order = {"gas": 0, "water": 1, "dmso": 2}
        dce.sort(key=lambda r: order.get(str(r.get("solvent", "")), 9))
        labels = [str(r["solvent"]).upper() if r["solvent"] == "dmso" else str(r["solvent"]).capitalize() for r in dce]
        g_pops = [float(r.get("gauche_pop_pct") or 0.0) for r in dce]
        a_pops = [float(r.get("anti_pop_pct") or 0.0) for r in dce]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax1.bar(x - w / 2, a_pops, w, label="Anti (apolar)", color="#64748b", alpha=0.92)
        b2 = ax1.bar(x + w / 2, g_pops, w, label="Gauche (polar)", color="#2563eb", alpha=0.92)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 2.0,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    color="#0f172a",
                )
        ax1.set_ylim(0, 112)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=9.5)
        ax1.set_ylabel("Boltzmann Population (%)", fontsize=10.5)
        ax1.set_title("A. 1,2-Dichloroethane Solvent Shift (IEFPCM)", fontsize=11.0, fontweight="bold")
        ax1.legend(fontsize=8.2, frameon=True)
        ax1.grid(axis="y", alpha=0.25, linestyle=":")
    else:
        ax1.axis("off")

    names = [str(r["name"]).replace(" (3-Tier Opt//SP)", "").replace(" (UKS)", "\n(UKS)") for r in records]
    times = [float(r.get("elapsed_s") or 0.0) for r in records]
    x2 = np.arange(len(names))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(names))]
    bars2 = ax2.bar(x2, times, color=colors, alpha=0.92, width=0.58)
    for bar, t in zip(bars2, times):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            t + max(times) * 0.025,
            f"{t:.0f}s",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#0f172a",
        )
    ax2.set_ylim(0, max(times) * 1.18)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(names, rotation=22, ha="right", fontsize=7.8)
    ax2.set_ylabel("Wall-clock time (s)", fontsize=10.5)
    ax2.set_title("B. Case-Study Runtimes (ωB97X-D//B3LYP)", fontsize=11.0, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle=":")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig6_case_studies.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved fig6_case_studies.{{png,pdf}} to {fig_dir}")


def generate_all_figures(results_dir: str) -> None:
    rdir = Path(results_dir)
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_accuracy(rdir, fig_dir)
    plot_speedup(rdir, fig_dir)
    plot_ring_inversions(fig_dir)
    plot_scaling(rdir, fig_dir)
    plot_tool_comparison(rdir, fig_dir)
    plot_case_studies(rdir, fig_dir)


def main():
    parser = argparse.ArgumentParser(description="Generate publication figures from benchmark results.")
    parser.add_argument("--results-dir", type=str, default="benchmarks/results/quick")
    args = parser.parse_args()
    generate_all_figures(args.results_dir)


if __name__ == "__main__":
    sys.exit(main() or 0)
