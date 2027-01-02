"""Tab 3: Energetic Spectrum, Boltzmann Distributions, Dipoles, and Frontier Orbitals."""

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from energyinator.constants import EV_TO_KCALMOL
from energyinator.models import CalculationResult
from energyinator.conformers import compute_pairwise_rmsd_matrix
from gui.styles import st_plotly_stretched


def render_tab_thermo(res: CalculationResult):
    """Renders Boltzmann population analysis, energy levels, dipole moments, and HOMO-LUMO diagrams."""
    is_iso = getattr(res, "is_isomeric_set", True)
    is_direct = getattr(res, "calculation_mode", "search") == "direct"
    calc_temp = getattr(res, "temperature_k", 298.15)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lowest Energy" if is_direct else "Global Minimum", f"{res.min_energy_hartree:.6f} Eh", f"{res.min_energy_kcalmol:.2f} kcal/mol")
    m2.metric("Highest-Energy State", f"{res.max_energy_hartree:.6f} Eh", f"+{res.max_energy_kcalmol - res.min_energy_kcalmol:.2f} kcal/mol")
    m3.metric("Calculated Conformers" if is_direct else "Unique DFT Conformers", f"{res.unique_dft} / {res.calculated_dft}")
    m4.metric("Elapsed Time", f"{res.elapsed_time:.1f} s")

    st.markdown("---")

    if is_iso:
        col_g1, col_g2 = st.columns([3, 2])

        df_chart = pd.DataFrame([{
            "Conformer": c.display_name,
            "Delta_E_kcalmol": c.delta_dft_kcalmol if c.delta_dft_kcalmol is not None else 0.0,
            "Delta_G_kcalmol": c.delta_gibbs_kcalmol if c.delta_gibbs_kcalmol is not None else (c.delta_dft_kcalmol or 0.0),
            "Boltzmann_Pop": c.boltzmann_pop if c.boltzmann_pop is not None else 100.0,
            "Energy Cluster Size": c.degeneracy
        } for c in res.conformers])

        use_gibbs_plot = bool(res.conformers) and all(c.delta_gibbs_kcalmol is not None for c in res.conformers)
        rel_col = "Delta_G_kcalmol" if use_gibbs_plot else "Delta_E_kcalmol"
        rel_label = "Delta G (kcal/mol)" if use_gibbs_plot else "Delta E (kcal/mol)"

        with col_g1:
            st.markdown(f"#### Relative Energy Spectrum ({'Delta G' if use_gibbs_plot else 'Delta E'})")
            fig_bar = px.bar(
                df_chart,
                x="Conformer",
                y=rel_col,
                color=rel_col,
                color_continuous_scale="Plasma",
                labels={rel_col: rel_label, "Boltzmann_Pop": "Population (%)"},
                hover_data={"Boltzmann_Pop": ":.2f%"},
                title="Free Energy Difference Relative to Ground State" if use_gibbs_plot else "Energy Difference Relative to Ground State"
            )
            fig_bar.update_layout(xaxis_title="Conformer", yaxis_title=rel_label)
            st_plotly_stretched(fig_bar)

        with col_g2:
            st.markdown(f"#### Boltzmann Distribution (T = {calc_temp:.1f} K)")
            fig_pie = px.pie(
                df_chart,
                names="Conformer",
                values="Boltzmann_Pop",
                hole=0.45,
                title="Equilibrium Mole Fractions"
            )
            st_plotly_stretched(fig_pie)

        # Ensemble-averaged Observables & Conformational Entropy Card
        ens_dip = getattr(res, "ensemble_dipole_debye", None)
        ens_gap = getattr(res, "ensemble_gap_ev", None)
        s_conf = getattr(res, "conformational_entropy_cal_mol_k", None)
        g_conf = getattr(res, "conformational_free_energy_kcalmol", None)

        st.markdown("---")
        st.markdown("#### Ensemble-Averaged Properties & Conformational Thermodynamics")
        st.caption("Macroscopic observable properties computed as Boltzmann-weighted averages across the full ensemble:")

        c_ens1, c_ens2, c_ens3, c_ens4 = st.columns(4)
        dip_label = "Mean Dipole ⟨μ⟩ (COM)" if getattr(res, "formal_charge", 0) != 0 else "Mean Dipole ⟨μ⟩"
        dip_help = (
            "Origin-dependent for charged species; evaluated at Psi4 center of mass."
            if getattr(res, "formal_charge", 0) != 0
            else None
        )
        c_ens1.metric(
            label=dip_label,
            value=f"{ens_dip:.2f} D" if ens_dip is not None else "-",
            delta=f"Ground: {res.conformers[0].dipole_debye:.2f} D" if (res.conformers and res.conformers[0].dipole_debye is not None) else None,
            delta_color="off",
            help=dip_help,
        )
        c_ens2.metric(
            label="Mean HOMO–LUMO Gap ⟨Gap⟩",
            value=f"{ens_gap:.2f} eV" if ens_gap is not None else "-",
            delta=f"Ground: {res.conformers[0].gap_ev:.2f} eV" if (res.conformers and res.conformers[0].gap_ev is not None) else None,
            delta_color="off"
        )
        c_ens3.metric(
            label="Conformational Entropy S_conf",
            value=f"{s_conf:.2f} cal/(mol*K)" if s_conf is not None else "-",
            help="Conformational mixing entropy of the ensemble: S_conf = -R * sum(p_i * ln(p_i / g_i))"
        )
        c_ens4.metric(
            label="Entropic Term (-T·S_conf)",
            value=f"{g_conf:.3f} kcal/mol" if g_conf is not None else "-",
            help=f"Entropic stabilization component of the conformational free energy at {calc_temp:.2f} K (full Delta G_conf = <Delta E> - T*S_conf)."
        )
    else:
        st.info(
            "The calculated structures have different molecular formulas, charges, or spin multiplicities (non-isomeric set). "
            "Absolute energies and individual electronic properties are shown instead of relative ΔE and Boltzmann populations."
        )
        df_abs = pd.DataFrame([{
            "Conformer": c.display_name,
            "Energy_Hartree": c.dft_energy_hartree,
            "Energy_kcalmol": c.dft_energy_kcalmol
        } for c in res.conformers])
        fig_abs = px.bar(
            df_abs,
            x="Conformer",
            y="Energy_Hartree",
            color="Energy_kcalmol",
            color_continuous_scale="Plasma",
            labels={"Energy_Hartree": "Total Energy (Hartree)", "Energy_kcalmol": "Energy (kcal/mol)"},
            title="Absolute Quantum Energies (Hartree)"
        )
        fig_abs.update_layout(xaxis_title="Structure", yaxis_title="Total Energy (Eh)")
        st_plotly_stretched(fig_abs)

    has_dipoles = any(c.dipole_debye is not None for c in res.conformers)
    if has_dipoles:
        st.markdown("---")
        st.markdown("#### Electric Dipole Moments (Molecular Polarity)")
        df_dip = pd.DataFrame([{
            "Conformer": c.display_name,
            "Dipole_Debye": c.dipole_debye if c.dipole_debye is not None else 0.0,
            "Color_Val": c.delta_dft_kcalmol if c.delta_dft_kcalmol is not None else c.dft_energy_kcalmol
        } for c in res.conformers])
        color_label = "Delta E (kcal/mol)" if is_iso else "Energy (kcal/mol)"
        fig_dip = px.bar(
            df_dip,
            x="Conformer",
            y="Dipole_Debye",
            color="Color_Val",
            color_continuous_scale="Plasma",
            labels={"Dipole_Debye": "Dipole Moment μ (Debye)", "Color_Val": color_label},
            title="Dipole Moment by Conformer (Debye)"
        )
        fig_dip.update_layout(xaxis_title="Conformer", yaxis_title="Dipole Moment (Debye)")
        st_plotly_stretched(fig_dip)

    # Conformational Diversity Matrix (Pairwise RMSD - only meaningful for identical connectivity)
    distinct_smiles = {c.smiles for c in res.conformers if c.smiles}
    if len(res.conformers) > 1 and is_iso and len(distinct_smiles) <= 1:
        st.markdown("---")
        st.markdown("#### Conformational Diversity Matrix (Pairwise RMSD)")
        st.caption("All-vs-all geometric similarity matrix accounting for symmetry permutations (GetBestRMS). Values in Ångström (Å):")

        rmsd_labels, rmsd_matrix = compute_pairwise_rmsd_matrix(res.smiles, res.conformers)
        if rmsd_labels and rmsd_matrix:
            fig_rmsd = px.imshow(
                rmsd_matrix,
                x=rmsd_labels,
                y=rmsd_labels,
                color_continuous_scale="Tealgrn",
                text_auto=".3f",
                labels=dict(color="RMSD (Å)"),
                title="RMSD Matrix Among Unique Conformers (Å)"
            )
            fig_rmsd.update_layout(xaxis_title="Conformer", yaxis_title="Conformer", height=420)
            st_plotly_stretched(fig_rmsd)

    # HOMO-LUMO diagram
    has_orbitals = any(c.homo_ev is not None and c.lumo_ev is not None for c in res.conformers)
    if has_orbitals:
        st.markdown("---")
        st.markdown("#### Frontier Electronic Structure (HOMO – LUMO)")
        st.caption("Frontier molecular orbital energy levels, HOMO–LUMO gap, and approximate conceptual DFT reactivity indices:")

        conf_hl_options = [c for c in res.conformers if c.homo_ev is not None and c.lumo_ev is not None]
        c_hl1, c_hl2 = st.columns([1.2, 2])
        with c_hl1:
            sel_hl_conf = st.selectbox(
                "Conformer to inspect:",
                conf_hl_options,
                format_func=lambda c: (
                    f"{c.display_name} (Delta E = {c.delta_dft_kcalmol:.2f} kcal/mol)"
                    if c.delta_dft_kcalmol is not None
                    else f"{c.display_name} (E = {c.dft_energy_hartree:.6f} Eh)"
                ),
                key="sel_hl_conf"
            )

            homo_val = sel_hl_conf.homo_ev
            lumo_val = sel_hl_conf.lumo_ev
            gap_val = sel_hl_conf.gap_ev if sel_hl_conf.gap_ev is not None else (lumo_val - homo_val)
            ip_approx = -homo_val
            ea_approx = -lumo_val
            hardness = gap_val / 2.0

            st.markdown(f"""
            <div class="info-card">
                <span class="metric-badge">HOMO: {homo_val:.2f} eV</span>
                <span class="metric-badge">LUMO: {lumo_val:.2f} eV</span>
                <span class="metric-badge">HOMO–LUMO Gap: {gap_val:.2f} eV</span>
                <br><br>
                <span class="metric-badge">Ionization Potential (IP): {ip_approx:.2f} eV</span>
                <span class="metric-badge">Electron Affinity (EA): {ea_approx:.2f} eV</span>
                <span class="metric-badge">Chemical Hardness (η): {hardness:.2f} eV</span>
            </div>
            """, unsafe_allow_html=True)

        with c_hl2:
            fig_hl = go.Figure()
            fig_hl.add_trace(go.Scatter(
                x=[-0.6, 0.6], y=[homo_val, homo_val],
                mode="lines",
                name="HOMO",
                line=dict(color="#06b6d4", width=5),
                hoverinfo="text",
                hovertext=f"HOMO: {homo_val:.3f} eV ({homo_val * EV_TO_KCALMOL:.1f} kcal/mol)"
            ))
            fig_hl.add_trace(go.Scatter(
                x=[-0.6, 0.6], y=[lumo_val, lumo_val],
                mode="lines",
                name="LUMO",
                line=dict(color="#f43f5e", width=5),
                hoverinfo="text",
                hovertext=f"LUMO: {lumo_val:.3f} eV ({lumo_val * EV_TO_KCALMOL:.1f} kcal/mol)"
            ))
            fig_hl.add_annotation(
                x=0.0, y=(homo_val + lumo_val) / 2.0,
                text=f"<b>ΔE Gap = {gap_val:.2f} eV</b><br>({gap_val * EV_TO_KCALMOL:.1f} kcal/mol)",
                showarrow=False,
                font=dict(size=12, color="#38bdf8")
            )
            fig_hl.add_annotation(
                x=0.62, y=homo_val,
                text=f"HOMO ({homo_val:.2f} eV)",
                showarrow=False,
                xanchor="left",
                font=dict(color="#06b6d4", size=11)
            )
            fig_hl.add_annotation(
                x=0.62, y=lumo_val,
                text=f"LUMO ({lumo_val:.2f} eV)",
                showarrow=False,
                xanchor="left",
                font=dict(color="#f43f5e", size=11)
            )
            margin_y = max(gap_val * 0.35, 1.5)
            fig_hl.update_layout(
                title=f"Frontier Orbital Energy Diagram — {sel_hl_conf.display_name}",
                xaxis=dict(showticklabels=False, range=[-1.0, 1.4], showgrid=False, zeroline=False),
                yaxis=dict(title="Orbital Energy (eV)", range=[homo_val - margin_y, lumo_val + margin_y]),
                height=320,
                showlegend=False
            )
            st_plotly_stretched(fig_hl)

        st.info("To inspect the 3D spatial shape of the quantum wavefunction lobes (&psi; > 0 in blue, &psi; < 0 in red) for HOMO, LUMO, and adjacent orbitals, open the **3D Structure & Geometry** tab and select an orbital in the dedicated panel.", icon=":material/view_in_ar:")
