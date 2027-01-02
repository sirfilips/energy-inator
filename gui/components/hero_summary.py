"""Hero Summary Dashboard Component providing a clean executive overview of calculation results."""

import streamlit as st
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, Descriptors
from energyinator.models import CalculationResult


def get_molecular_formula_and_weight(smiles: str):
    """Calculates chemical formula and molecular weight using RDKit."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            formula = rdMolDescriptors.CalcMolFormula(mol)
            mw = Descriptors.MolWt(mol)
            return formula, mw
    except Exception:
        pass
    return "N/A", 0.0


def render_hero_summary(res: CalculationResult):
    """Renders the executive summary card using native Streamlit containers and metrics."""
    is_direct = getattr(res, "calculation_mode", "search") == "direct"
    is_iso = getattr(res, "is_isomeric_set", True)
    formula, mw = get_molecular_formula_and_weight(res.smiles)

    best_conf = min(res.conformers, key=lambda c: c.dft_energy_hartree) if res.conformers else None
    ground_pop = f"{best_conf.boltzmann_pop:.1f}%" if (is_iso and best_conf and best_conf.boltzmann_pop is not None) else "N/A"
    ground_deg = best_conf.degeneracy if best_conf else 1
    delta_span = (res.max_energy_kcalmol - res.min_energy_kcalmol)

    ens_dip = getattr(res, "ensemble_dipole_debye", None)
    ens_gap = getattr(res, "ensemble_gap_ev", None)
    dipole_str = f"⟨μ⟩ = {ens_dip:.2f} D" if ens_dip is not None else (f"{best_conf.dipole_debye:.2f} D" if best_conf and best_conf.dipole_debye is not None else "-")
    gap_str = f"⟨Gap⟩ = {ens_gap:.2f} eV" if ens_gap is not None else (f"{best_conf.gap_ev:.2f} eV" if best_conf and best_conf.gap_ev is not None else "-")
    solv_label = res.solvent.capitalize() if res.solvent else "Gas / Vacuum"
    opt_solv = getattr(res, "opt_solvent", None)
    sp_solv = getattr(res, "sp_solvent", None)
    if opt_solv or sp_solv:
        if sp_solv and sp_solv != opt_solv:
            solv_label = f"Opt: {opt_solv or 'gas'} // SP: {sp_solv}"

    with st.container(border=True):
        if getattr(res, "solvent_fallback_occurred", False):
            st.warning(
                "PCMSolver failed on at least one conformer; gas-phase fallback occurred "
                "(check result.json / calculation_recipe.json)."
            )
        col_hdr1, col_hdr2 = st.columns([3, 2])
        if is_direct and not is_iso:
            title_txt = f"#### Direct Calculation Summary — {len(res.conformers)} distinct structures"
        elif is_direct:
            title_txt = f"#### Direct Calculation Summary — {formula} *(MW: {mw:.2f} g/mol)*"
        else:
            title_txt = f"#### Results Summary — {formula} *(MW: {mw:.2f} g/mol)*"
        col_hdr1.markdown(title_txt)
        col_hdr2.caption(f"**Level of theory:** {res.method.upper()}/{res.basis} &bull; **Environment:** {solv_label}")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric(
            label="Lowest Energy (E₀)" if is_direct else "Global Minimum (E₀)",
            value=f"{res.min_energy_hartree:.5f} Eh",
            delta=f"{res.min_energy_kcalmol:.1f} kcal/mol",
            delta_color="normal"
        )
        if is_direct:
            c2_label = "Evaluated Conformers"
            c2_val = f"{res.calculated_dft} / {res.total_generated}"
            c2_delta = "Single conformer" if len(res.conformers) == 1 else (f"ΔE: +{delta_span:.2f} kcal/mol" if is_iso else "Non-isomeric set")
        else:
            c2_label = "Unique Conformers"
            c2_val = f"{res.unique_dft} / {res.total_generated}"
            c2_delta = f"ΔE: +{delta_span:.2f} kcal/mol"
        c2.metric(label=c2_label, value=c2_val, delta=c2_delta, delta_color="off")

        c3.metric(
            label="Ground State Population" if is_iso else "Thermodynamic Comparison",
            value=ground_pop if is_iso else "Absolute",
            delta=f"Degeneracy g₀ = {ground_deg}" if is_iso else "Different formulas/charges",
            delta_color="off"
        )
        c4.metric(
            label="Electronic Frontier",
            value=gap_str,
            delta=f"Dipole: {dipole_str}",
            delta_color="off"
        )
        c5.metric(
            label="Elapsed Time",
            value=f"{res.elapsed_time:.1f} s",
            delta=f"FF: {res.force_field.upper()}",
            delta_color="off"
        )
