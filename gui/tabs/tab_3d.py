"""Tab 1: 3D Molecular Structure Inspector & Geometric Measurements."""

import streamlit as st
from energyinator.models import CalculationResult, ConformerResult
from energyinator.quantum import generate_orbital_cube
from energyinator.geometry import parse_xyz, calc_distance, calc_angle, calc_dihedral
from gui.components.viewer3d import render_3d_mol, render_3d_mol_overlay


def render_tab_3d(res: CalculationResult):
    """Renders the 3D structure viewer, electronic properties, orbital isosurface, and geometry inspector."""
    col_ctrl, col_view = st.columns([1, 2])

    with col_ctrl:
        st.markdown("#### Conformer Selection")
        is_iso = getattr(res, "is_isomeric_set", True)
        min_conf = min(res.conformers, key=lambda x: x.dft_energy_hartree) if res.conformers else None
        conf_options = {}
        for c in res.conformers:
            if c.delta_dft_kcalmol is not None and c.boltzmann_pop is not None:
                label = f"{c.display_name}  |  Delta E = {c.delta_dft_kcalmol:.2f} kcal/mol  |  Pop = {c.boltzmann_pop:.1f}%"
            else:
                label = f"{c.display_name}  |  E = {c.dft_energy_hartree:.6f} Eh"
            if len(res.conformers) > 1 and min_conf is not None and c.conf_id == min_conf.conf_id:
                label += "  [Minimum]"
            conf_options[label] = c

        selected_label = st.selectbox("Active conformer:", list(conf_options.keys()))
        active_conf: ConformerResult = conf_options[selected_label]
        if active_conf.smiles:
            st.caption(f"**SMILES:** `{active_conf.smiles}`")

        # Electronic & Thermochemical properties
        st.markdown("#### Physical & Electronic Properties")
        if active_conf.dft_energy_hartree is not None:
            st.caption(f"**DFT Energy:** `{active_conf.dft_energy_hartree:.6f} Eh` ({active_conf.dft_energy_kcalmol:.2f} kcal/mol)")
        e1, e2 = st.columns(2)
        if active_conf.dipole_debye is not None:
            e1.metric("Dipole Moment (μ)", f"{active_conf.dipole_debye:.2f} D")
        if active_conf.gap_ev is not None:
            e2.metric("HOMO-LUMO Gap", f"{active_conf.gap_ev:.2f} eV")
        if active_conf.homo_ev is not None and active_conf.lumo_ev is not None:
            st.caption(f"**HOMO:** {active_conf.homo_ev:.2f} eV  |  **LUMO:** {active_conf.lumo_ev:.2f} eV")
        if getattr(active_conf, "spin_s2", None) is not None:
            st.caption(f"**Spin contamination ⟨S²⟩:** `{active_conf.spin_s2:.6f}`")

        if active_conf.gibbs_hartree is not None:
            st.markdown("---")
            st.markdown("#### Thermochemistry (Gibbs)")
            g1, g2 = st.columns(2)
            g1.metric("Gibbs Free Energy G", f"{active_conf.gibbs_hartree:.6f} Eh")
            if active_conf.delta_gibbs_kcalmol is not None:
                g2.metric("Relative Delta G", f"{active_conf.delta_gibbs_kcalmol:.2f} kcal/mol")
            if active_conf.zpve_hartree is not None:
                ent_str = f"{active_conf.entropy_cal_mol_k:.1f} cal/(mol*K)" if active_conf.entropy_cal_mol_k is not None else "N/A"
                st.caption(f"**ZPVE:** {active_conf.zpve_hartree:.6f} Eh  |  **Entropy:** {ent_str}")
            if active_conf.n_imaginary_freqs is not None:
                low_f = f"{active_conf.lowest_freq_cm1:.1f} cm⁻¹" if active_conf.lowest_freq_cm1 is not None else "N/A"
                if active_conf.n_imaginary_freqs == 0:
                    st.success(f"True local minimum (0 imaginary freqs, lowest: {low_f})")
                else:
                    st.warning(
                        f"Saddle point / non-minimum: {active_conf.n_imaginary_freqs} imaginary freq(s), "
                        f"lowest: {low_f}"
                    )

        st.markdown("---")
        st.markdown("#### Display Parameters")
        style_choice = st.selectbox(
            "3D rendering style:",
            ["ball_and_stick", "stick", "sphere", "wireframe"],
            format_func=lambda x: {
                "ball_and_stick": "Ball & Stick",
                "stick": "Stick",
                "sphere": "Spacefill / CPK (vdW Spheres)",
                "wireframe": "Wireframe"
            }[x]
        )
        surface_choice = st.selectbox(
            "Molecular surface:",
            ["None", "Van der Waals (VDW)", "Solvent-Accessible (SAS)"]
        )
        labels_on = st.checkbox("Show atom labels (C0, C1, H2...)", value=True)
        spin_on = st.checkbox("Auto-rotate", value=False)
        overlay_on = False
        if len(res.conformers) > 1 and is_iso:
            overlay_on = st.checkbox("Overlay on Global Minimum", value=False)

        st.markdown("---")
        st.markdown("#### 3D Molecular Orbital (Isosurface)")
        st.caption("Visualize the quantum wavefunction lobes &psi;(&mathbf{r}) computed with Psi4:")

        mo_choice = st.selectbox(
            "Molecular orbital:",
            ["None", "HOMO", "LUMO", "HOMO-1", "LUMO+1", "HOMO-2", "LUMO+2"],
            key="mo_orbital_choice"
        )

        cube_data_to_render = None
        mo_isoval = 0.03
        mo_opacity = 0.75

        if mo_choice != "None":
            conf_smiles = active_conf.smiles or res.smiles
            cube_q = active_conf.formal_charge if active_conf.formal_charge is not None else getattr(res, "formal_charge", 0)
            cube_m = active_conf.spin_multiplicity if active_conf.spin_multiplicity is not None else getattr(res, "spin_multiplicity", 1)
            cube_s = getattr(res, "solvent", None) or "gas"
            cube_cache_key = f"cube_{conf_smiles}_{active_conf.conf_id}_{mo_choice}_{res.method}_{res.basis}_{cube_q}_{cube_m}_{cube_s}"

            col_btn_calc, _ = st.columns([1.5, 1])
            calc_mo_btn = col_btn_calc.button(
                f"Compute {mo_choice} Isosurface",
                icon=":material/science:",
                type="primary",
                key=f"btn_calc_mo_{mo_choice}_{active_conf.conf_id}"
            )

            if calc_mo_btn and cube_cache_key not in st.session_state:
                with st.spinner(f"Computing wavefunction and 3D grid for {mo_choice} (Psi4)..."):
                    cube_info = generate_orbital_cube(
                        xyz_str=active_conf.xyz,
                        orbital_type=mo_choice,
                        method=res.method,
                        basis=res.basis,
                        charge=active_conf.formal_charge if active_conf.formal_charge is not None else getattr(res, "formal_charge", 0),
                        multiplicity=active_conf.spin_multiplicity if active_conf.spin_multiplicity is not None else getattr(res, "spin_multiplicity", 1),
                        solvent=getattr(res, "solvent", None)
                    )
                    if cube_info and cube_info.get("cube_data"):
                        st.session_state[cube_cache_key] = cube_info
                        st.success(f"{mo_choice} computed successfully.")
                    else:
                        st.error(f"Error while computing orbital {mo_choice} with Psi4.")

            if cube_cache_key in st.session_state:
                cached_cube = st.session_state[cube_cache_key]
                cube_data_to_render = cached_cube["cube_data"]

                orb_e_str = (
                    f"{cached_cube['orbital_energy_ev']:.3f} eV"
                    if cached_cube.get("orbital_energy_ev") is not None
                    else "N/A"
                )
                st.markdown(
                    f"""
                    <div style="background-color: #1e293b; border-radius: 8px; padding: 12px 16px; margin: 10px 0; border: 1px solid #334155; color: #f8fafc;">
                        <div style="font-size: 0.95rem; font-weight: 600; color: #ffffff; margin-bottom: 4px;">
                            {cached_cube['orbital_type']} (Molecular Orbital #{cached_cube['orbital_idx']})
                        </div>
                        <div style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">
                            Energy: <strong style="color: #38bdf8;">{orb_e_str}</strong> &bull; Method: <span style="color: #e2e8f0;">{cached_cube['method'].upper()}/{cached_cube['basis']}</span>
                        </div>
                        <div style="font-size: 0.85rem; display: flex; align-items: center; gap: 16px; flex-wrap: wrap;">
                            <span style="display: inline-flex; align-items: center; color: #93c5fd; font-weight: 500;">
                                <span style="display: inline-block; width: 13px; height: 13px; background: #2563eb; border-radius: 3px; margin-right: 6px; box-shadow: 0 0 4px #2563eb;"></span>
                                Positive lobe (&psi; &gt; 0)
                            </span>
                            <span style="display: inline-flex; align-items: center; color: #fca5a5; font-weight: 500;">
                                <span style="display: inline-block; width: 13px; height: 13px; background: #dc2626; border-radius: 3px; margin-right: 6px; box-shadow: 0 0 4px #dc2626;"></span>
                                Negative lobe (&psi; &lt; 0)
                            </span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                c_iso1, c_iso2 = st.columns(2)
                mo_isoval = c_iso1.slider("Density threshold (Isoval):", min_value=0.01, max_value=0.08, value=0.03, step=0.005, key="mo_slider_isoval")
                mo_opacity = c_iso2.slider("Surface opacity:", min_value=0.10, max_value=1.0, value=0.75, step=0.05, key="mo_slider_opacity")

        st.markdown("---")
        st.markdown("#### Geometry Inspector")
        st.caption("Measure bond distances, valence angles, and dihedrals directly on the calculated coordinates:")

        symbols, coords = parse_xyz(active_conf.xyz)
        num_atoms = len(symbols)
        atom_indices = list(range(num_atoms))
        atom_names = [f"{sym}{i}" for i, sym in enumerate(symbols)]

        measure_type = st.radio(
            "Geometric measurement:",
            ["Distance (2 atoms)", "Bond Angle (3 atoms)", "Dihedral Angle (4 atoms)"]
        )

        if measure_type == "Distance (2 atoms)":
            c1, c2 = st.columns(2)
            a1 = c1.selectbox("Atom 1", atom_indices, format_func=lambda i: atom_names[i], index=0, key="dist_a1")
            a2 = c2.selectbox("Atom 2", atom_indices, format_func=lambda i: atom_names[i], index=min(1, num_atoms-1), key="dist_a2")
            if a1 != a2:
                dist = calc_distance(coords[a1], coords[a2])
                st.metric(label=f"Distance {atom_names[a1]} - {atom_names[a2]}", value=f"{dist:.3f} Å")
            else:
                st.warning("Please select two distinct atoms.")

        elif measure_type == "Bond Angle (3 atoms)":
            c1, c2, c3 = st.columns(3)
            a1 = c1.selectbox("Atom 1", atom_indices, format_func=lambda i: atom_names[i], index=0, key="ang_a1")
            a2 = c2.selectbox("Vertex 2", atom_indices, format_func=lambda i: atom_names[i], index=min(1, num_atoms-1), key="ang_a2")
            a3 = c3.selectbox("Atom 3", atom_indices, format_func=lambda i: atom_names[i], index=min(2, num_atoms-1), key="ang_a3")
            if len({a1, a2, a3}) == 3:
                ang = calc_angle(coords[a1], coords[a2], coords[a3])
                st.metric(label=f"Angle {atom_names[a1]}-{atom_names[a2]}-{atom_names[a3]}", value=f"{ang:.2f}°")
            else:
                st.warning("Please select three distinct atoms.")

        else:  # Dihedral
            c1, c2, c3, c4 = st.columns(4)
            a1 = c1.selectbox("Atom 1", atom_indices, format_func=lambda i: atom_names[i], index=0, key="dih_a1")
            a2 = c2.selectbox("Atom 2", atom_indices, format_func=lambda i: atom_names[i], index=min(1, num_atoms-1), key="dih_a2")
            a3 = c3.selectbox("Atom 3", atom_indices, format_func=lambda i: atom_names[i], index=min(2, num_atoms-1), key="dih_a3")
            a4 = c4.selectbox("Atom 4", atom_indices, format_func=lambda i: atom_names[i], index=min(3, num_atoms-1), key="dih_a4")
            if len({a1, a2, a3, a4}) == 4:
                dihedral = calc_dihedral(coords[a1], coords[a2], coords[a3], coords[a4])
                st.metric(label=f"Dihedral {atom_names[a1]}-{atom_names[a2]}-{atom_names[a3]}-{atom_names[a4]}", value=f"{dihedral:.2f}°")
                st.caption(f"Absolute torsion angle: **{abs(dihedral):.2f}°**")
            else:
                st.warning("Please select four distinct atoms.")

    with col_view:
        if overlay_on and min_conf is not None and active_conf.conf_id != min_conf.conf_id:
            st.markdown(f"#### Overlaid 3D Structure — {active_conf.display_name} vs {min_conf.display_name}")
            st.caption(f"Semitransparent cyan: **Minimum ({min_conf.display_name})**  |  CPK colors: **Aligned {active_conf.display_name}**")
            render_3d_mol_overlay(min_conf.xyz, active_conf.xyz, height=620)
        else:
            title_suffix = f" with {mo_choice} Isosurface" if (cube_data_to_render and mo_choice != "None") else ""
            st.markdown(f"#### 3D Structure — {active_conf.display_name}{title_suffix}")
            st.caption("Controls: rotate (left click), zoom (scroll wheel), pan (right click).")
            render_3d_mol(
                active_conf.xyz,
                style=style_choice,
                show_labels=labels_on,
                spin=spin_on,
                surface_type=surface_choice,
                orbital_cube_data=cube_data_to_render,
                orbital_isoval=mo_isoval,
                orbital_opacity=mo_opacity,
                height=620
            )
