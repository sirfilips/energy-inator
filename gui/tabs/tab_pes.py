"""Tab 2: 1D and 2D Dihedral Torsional Scan (Potential Energy Surface)."""

import streamlit as st
import plotly.graph_objects as go

from energyinator.models import CalculationResult
from energyinator.scan import (
    run_dihedral_scan,
    run_2d_dihedral_scan,
    run_ring_inversion_6,
    run_generic_ring_scan,
)
from energyinator.geometry import (
    parse_xyz,
    find_rotatable_dihedrals,
    find_rings,
    mol_from_smiles_and_xyz,
)
from gui.components.viewer3d import render_interactive_pes_viewer, render_interactive_ring_viewer
from gui.styles import st_plotly_stretched


def render_tab_pes(res: CalculationResult):
    """Renders the Potential Energy Surface (PES) 1D, 2D, and Cyclic Ring Inversion interface."""
    pes_mode = st.radio(
        "Torsional Scan Type:",
        [
            "1D Scan (Single Dihedral)",
            "2D Map (Dihedral Pair / Ramachandran)",
            "Ring Inversion (Cyclic Systems)"
        ],
        horizontal=True
    )

    target_conf = res.conformers[0]
    if len(res.conformers) > 1 and getattr(res, "calculation_mode", "search") == "direct":
        target_conf = st.selectbox(
            "Reference structure for PES scan:",
            res.conformers,
            format_func=lambda c: f"{c.display_name} ({c.smiles or res.smiles})",
            key="tab_pes_target_conf"
        )

    target_smiles = target_conf.smiles or res.smiles
    target_xyz = target_conf.xyz
    target_charge = target_conf.formal_charge if target_conf.formal_charge is not None else res.formal_charge
    target_mult = target_conf.spin_multiplicity if target_conf.spin_multiplicity is not None else res.spin_multiplicity

    symbols_all, _ = parse_xyz(target_xyz)
    num_atoms_all = len(symbols_all)
    atom_indices_all = list(range(num_atoms_all))
    atom_names_all = [f"{sym}{i}" for i, sym in enumerate(symbols_all)]

    # Detect rotatable bonds and rings automatically with RDKit
    suggested_dihedrals = []
    detected_rings = []
    try:
        base_mol = mol_from_smiles_and_xyz(target_smiles, target_xyz)
        suggested_dihedrals = find_rotatable_dihedrals(base_mol)
        detected_rings = find_rings(base_mol)
    except Exception:
        pass

    if pes_mode == "1D Scan (Single Dihedral)":
        st.markdown("### 1D Torsional Scan (Potential Energy Surface)")
        st.caption("Compute the rotational energy barrier from 0° to 360° with optional geometric relaxation of adjacent degrees of freedom:")

        # Quick selection of rotatable bonds if detected
        if suggested_dihedrals:
            dih_opts = ["Manual atom selection"] + [d["label"] for d in suggested_dihedrals]
            sel_sugg = st.selectbox("Auto-detected rotatable bonds:", dih_opts, index=1 if len(dih_opts) > 1 else 0)
            if sel_sugg != "Manual atom selection":
                matching = next(d for d in suggested_dihedrals if d["label"] == sel_sugg)
                def_a1, def_a2, def_a3, def_a4 = matching["atoms"]
            else:
                def_a1, def_a2, def_a3, def_a4 = 0, min(1, num_atoms_all-1), min(2, num_atoms_all-1), min(3, num_atoms_all-1)
        else:
            def_a1, def_a2, def_a3, def_a4 = 0, min(1, num_atoms_all-1), min(2, num_atoms_all-1), min(3, num_atoms_all-1)

        cfg_col1, cfg_col2, cfg_col3, cfg_col4, cfg_col5, cfg_col6, cfg_col7 = st.columns([1, 1, 1, 1, 1, 1.2, 1.2])

        pes_a1 = cfg_col1.selectbox("Atom 1", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(def_a1, num_atoms_all-1), key="tab_pes_a1")
        pes_a2 = cfg_col2.selectbox("Atom 2", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(def_a2, num_atoms_all-1), key="tab_pes_a2")
        pes_a3 = cfg_col3.selectbox("Atom 3", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(def_a3, num_atoms_all-1), key="tab_pes_a3")
        pes_a4 = cfg_col4.selectbox("Atom 4", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(def_a4, num_atoms_all-1), key="tab_pes_a4")

        scan_res_choice = cfg_col5.selectbox("Resolution:", [15, 30, 10, 5], index=0, format_func=lambda x: f"{x}° ({360//x} pts)")
        scan_engine_choice = cfg_col6.selectbox("Energy method:", ["mmff94", "uff", "psi4"], format_func=lambda x: {"mmff94": "MMFF94", "uff": "UFF", "psi4": f"Psi4 ({res.method.upper()})"}[x])
        relaxed_choice = cfg_col7.checkbox("Relaxed Scan", value=True, help="Relaxes remaining bond lengths and angles to eliminate artificial steric clashes.")

        btn_run_pes = st.button("Compute 1D Rotational Barrier", icon=":material/query_stats:", type="primary", key="btn_run_pes_tab")
        pes_cache_key = f"pes_tab_{target_smiles}_{target_conf.conf_id}_{pes_a1}_{pes_a2}_{pes_a3}_{pes_a4}_{scan_engine_choice}_{scan_res_choice}_{relaxed_choice}"

        if btn_run_pes:
            if len({pes_a1, pes_a2, pes_a3, pes_a4}) != 4:
                st.error("Please select four distinct atoms to define the dihedral angle.")
            else:
                with st.spinner(f"Computing torsional potential energy surface with {scan_engine_choice.upper()}..."):
                    try:
                        pes_data = run_dihedral_scan(
                            smiles=target_smiles,
                            xyz_str=target_xyz,
                            atom_indices=(pes_a1, pes_a2, pes_a3, pes_a4),
                            step_deg=int(scan_res_choice),
                            engine=scan_engine_choice,
                            relaxed=relaxed_choice,
                            psi4_method=res.method,
                            psi4_basis=res.basis,
                            charge=target_charge,
                            multiplicity=target_mult,
                            solvent=res.solvent
                        )
                        st.session_state[pes_cache_key] = pes_data
                        st.success(f"Curve generated successfully. Torsional barrier: {pes_data['max_barrier_kcalmol']:.2f} kcal/mol")
                    except Exception as err:
                        st.error(f"Error during PES scan: {err}")

        if pes_cache_key in st.session_state:
            pes_result = st.session_state[pes_cache_key]
            st.markdown("---")
            st.caption("Hover over points on the curve (or use Play / the slider) to watch the dihedral rotate live in the 3D preview.")

            if "min_idx" in pes_result:
                min_idx = int(pes_result["min_idx"])
            elif pes_result.get("min_angle") in pes_result.get("angles", []):
                min_idx = pes_result["angles"].index(pes_result["min_angle"])
            else:
                min_idx = 0

            dih_label = f"{atom_names_all[pes_a1]}-{atom_names_all[pes_a2]}-{atom_names_all[pes_a3]}-{atom_names_all[pes_a4]}"
            render_interactive_pes_viewer(
                angles=pes_result["angles"],
                delta_kcalmol=pes_result["delta_kcalmol"],
                xyz_list=pes_result["xyz_list"],
                dihedral_atoms=(pes_a1, pes_a2, pes_a3, pes_a4),
                atom_names=atom_names_all,
                min_idx=min_idx,
                title=f"Torsional Potential Energy Curve — Dihedral {dih_label}",
                height=520
            )

            st.markdown(f"""
            <div class="info-card">
                <span class="metric-badge">Energy Minimum: {pes_result['min_angle']}°</span>
                <span class="metric-badge">Max Barrier: {pes_result['max_barrier_kcalmol']:.2f} kcal/mol</span>
                <span class="metric-badge">Mode: {'Relaxed' if pes_result.get('relaxed') else 'Rigid'}</span>
                <span class="metric-badge">Method: {scan_engine_choice.upper()}</span>
            </div>
            """, unsafe_allow_html=True)

    elif pes_mode == "2D Map (Dihedral Pair / Ramachandran)":
        # 2D Scan
        st.markdown("### 2D Conformational Map (Two-Dimensional PES Scan)")
        st.caption("Explore the 2D torsional energy surface for molecules with two coupled rotors:")

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.markdown("##### Dihedral 1 (X-Axis)")
            c1, c2, c3, c4 = st.columns(4)
            d1_a1 = c1.selectbox("A1", atom_indices_all, format_func=lambda i: atom_names_all[i], index=0, key="2d_d1_a1")
            d1_a2 = c2.selectbox("A2", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(1, num_atoms_all-1), key="2d_d1_a2")
            d1_a3 = c3.selectbox("A3", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(2, num_atoms_all-1), key="2d_d1_a3")
            d1_a4 = c4.selectbox("A4", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(3, num_atoms_all-1), key="2d_d1_a4")

        with col_d2:
            st.markdown("##### Dihedral 2 (Y-Axis)")
            c1, c2, c3, c4 = st.columns(4)
            d2_a1 = c1.selectbox("B1", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(1, num_atoms_all-1), key="2d_d2_a1")
            d2_a2 = c2.selectbox("B2", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(2, num_atoms_all-1), key="2d_d2_a2")
            d2_a3 = c3.selectbox("B3", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(3, num_atoms_all-1), key="2d_d2_a3")
            d2_a4 = c4.selectbox("B4", atom_indices_all, format_func=lambda i: atom_names_all[i], index=min(4, num_atoms_all-1), key="2d_d2_a4")

        c_step, c_eng, c_rel = st.columns([1, 1, 1])
        res_2d_choice = c_step.selectbox("Angular resolution:", [30, 45, 20], index=0, format_func=lambda x: f"{x}° ({(360//x)+1}x{(360//x)+1} pts)")
        eng_2d_choice = c_eng.selectbox("Force field:", ["mmff94", "uff"], index=0)
        rel_2d_choice = c_rel.checkbox("2D Relaxation", value=True)

        btn_run_2d = st.button("Compute 2D Conformational Map", icon=":material/grid_view:", type="primary", key="btn_run_2d")
        cache_2d_key = f"pes_2d_{target_smiles}_{target_conf.conf_id}_{d1_a1}_{d1_a2}_{d1_a3}_{d1_a4}_{d2_a1}_{d2_a2}_{d2_a3}_{d2_a4}_{eng_2d_choice}_{res_2d_choice}_{rel_2d_choice}"

        if btn_run_2d:
            if len({d1_a1, d1_a2, d1_a3, d1_a4}) != 4 or len({d2_a1, d2_a2, d2_a3, d2_a4}) != 4:
                st.error("Please select four distinct atoms for each dihedral.")
            else:
                with st.spinner("Computing optimized 2D grid..."):
                    try:
                        data_2d = run_2d_dihedral_scan(
                            smiles=target_smiles,
                            xyz_str=target_xyz,
                            dihedral_1=(d1_a1, d1_a2, d1_a3, d1_a4),
                            dihedral_2=(d2_a1, d2_a2, d2_a3, d2_a4),
                            step_deg=int(res_2d_choice),
                            engine=eng_2d_choice,
                            relaxed=rel_2d_choice
                        )
                        st.session_state[cache_2d_key] = data_2d
                        st.success(f"2D map generated. Maximum barrier: {data_2d['max_barrier_kcalmol']:.2f} kcal/mol")
                    except Exception as e:
                        st.error(f"Error computing 2D scan: {e}")

        if cache_2d_key in st.session_state:
            res_2d = st.session_state[cache_2d_key]
            st.markdown("---")

            col_map1, col_map2 = st.columns([3, 2])
            with col_map1:
                fig_contour = go.Figure(data=go.Contour(
                    z=res_2d["delta_z"],
                    x=res_2d["angles_2"],
                    y=res_2d["angles_1"],
                    colorscale="Turbo",
                    colorbar=dict(title="Delta E (kcal/mol)")
                ))
                fig_contour.update_layout(
                    title="2D Potential Energy Map — Dihedral 1 vs Dihedral 2",
                    xaxis_title=f"Dihedral 2 (°) [{atom_names_all[d2_a1]}-{atom_names_all[d2_a2]}-{atom_names_all[d2_a3]}-{atom_names_all[d2_a4]}]",
                    yaxis_title=f"Dihedral 1 (°) [{atom_names_all[d1_a1]}-{atom_names_all[d1_a2]}-{atom_names_all[d1_a3]}-{atom_names_all[d1_a4]}]",
                    height=540
                )
                st_plotly_stretched(fig_contour)

            with col_map2:
                fig_surf = go.Figure(data=[go.Surface(
                    z=res_2d["delta_z"],
                    x=res_2d["angles_2"],
                    y=res_2d["angles_1"],
                    colorscale="Turbo",
                    colorbar=dict(title="Delta E (kcal/mol)")
                )])
                fig_surf.update_layout(
                    title="3D Potential Energy Surface",
                    scene=dict(
                        xaxis_title="Dihedral 2 (°)",
                        yaxis_title="Dihedral 1 (°)",
                        zaxis_title="Delta E (kcal/mol)"
                    ),
                    height=540,
                    margin=dict(l=10, r=10, b=10, t=40)
                )
                st_plotly_stretched(fig_surf)

    else:
        # Cyclic Ring Inversion / Puckering
        st.markdown("### Ring Inversion & Puckering (Cyclic Molecules)")
        st.caption(
            "Conformational inversion analysis for 6-membered rings (Chair → Half-Chair → Twist ↔ Boat → Inverted Chair) "
            "and sequential endocyclic scans for rings of arbitrary size."
        )

        if not detected_rings:
            st.info("No rings (≥ 4 atoms) detected in the current molecule. Use the 1D or 2D scan for acyclic systems.")
            return

        ring_labels = [r["label"] for r in detected_rings]
        sel_ring_idx = st.selectbox(
            "Ring to analyze:",
            list(range(len(detected_rings))),
            format_func=lambda idx: ring_labels[idx],
            key="ring_pes_sel_ring"
        )
        sel_ring = detected_rings[sel_ring_idx]
        ring_atoms = sel_ring["atoms"]
        ring_size = sel_ring["size"]

        if sel_ring["is_aromatic"]:
            st.warning("The selected ring is aromatic and intrinsically planar/rigid: out-of-plane deformations will exhibit very high energy barriers.")

        if ring_size == 6:
            protocol_choice = st.radio(
                "Scan protocol for 6-membered ring:",
                [
                    "Inversion + Pseudorotation (Cremer-Pople — Chair / Half-Chair / Twist / Boat)",
                    "Generic Endocyclic Scan (Single Dihedral)"
                ],
                horizontal=True,
                key="ring6_protocol_radio"
            )
            use_cp6 = protocol_choice.startswith("Inversion + Pseudorotation")
        else:
            use_cp6 = False

        if use_cp6:
            c_r1, c_r2, c_r3 = st.columns([1.2, 1.4, 1.2])
            res_pts_choice = c_r1.selectbox(
                "Path resolution:",
                [10, 5, 15],
                index=0,
                format_func=lambda n: f"{2*n + 1} pts ({'Standard' if n == 10 else ('Fast' if n == 5 else 'High')})",
                key="ring6_n_steps_half"
            )
            include_pseudo = c_r2.checkbox(
                "Include Pseudorotation curve (Twist ↔ Boat)",
                value=True,
                key="ring6_include_pseudo"
            )
            ring_engine = c_r3.selectbox(
                "Energy method:",
                ["mmff94", "uff", "psi4"],
                format_func=lambda x: {"mmff94": "MMFF94", "uff": "UFF", "psi4": f"Psi4 ({res.method.upper()})"}[x],
                key="ring6_engine"
            )

            btn_run_ring = st.button("Compute Ring Inversion Profile", icon=":material/autorenew:", type="primary", key="btn_run_ring6")
            ring_cache_key = f"ring6_{target_smiles}_{target_conf.conf_id}_{ring_atoms}_{res_pts_choice}_{include_pseudo}_{ring_engine}"

            if btn_run_ring:
                with st.spinner(f"Computing 6-membered ring inversion with {ring_engine.upper()}..."):
                    try:
                        ring_data = run_ring_inversion_6(
                            smiles=target_smiles,
                            xyz_str=target_xyz,
                            ring_atoms=ring_atoms,
                            n_steps_half=int(res_pts_choice),
                            include_pseudorotation=include_pseudo,
                            engine=ring_engine,
                            psi4_method=res.method,
                            psi4_basis=res.basis,
                            charge=target_charge,
                            multiplicity=target_mult,
                            solvent=res.solvent
                        )
                        st.session_state[ring_cache_key] = ring_data
                        st.success(f"Inversion profile computed! Half-Chair barrier: {ring_data['max_barrier_kcalmol']:.2f} kcal/mol")
                    except Exception as e:
                        st.error(f"Error computing ring inversion: {e}")

            if ring_cache_key in st.session_state:
                r_res = st.session_state[ring_cache_key]
                st.markdown("---")
                st.caption("Hover over the solid magenta curve (inversion) or the dotted cyan curve (Twist ↔ Boat pseudorotation) to inspect the 3D ring conformation live.")

                kp = r_res.get("key_points", {})
                cx = r_res["coords_x"]
                dy = r_res["delta_kcalmol"]
                annots = []
                if kp:
                    for key_name, txt, ay_off, col in [
                        ("chair1_idx", "Chair 1", 26, "#10b981"),
                        ("ts1_idx", "Half-Chair", -28, "#ec4899"),
                        ("twist_idx", "Twist", 26, "#0ea5e9"),
                        ("ts2_idx", "Half-Chair", -28, "#ec4899"),
                        ("chair2_idx", "Chair 2", 26, "#10b981"),
                    ]:
                        idx_kp = kp.get(key_name)
                        if idx_kp is not None and 0 <= idx_kp < len(cx) and dy[idx_kp] is not None:
                            annots.append({
                                "x": cx[idx_kp],
                                "y": dy[idx_kp],
                                "text": f"{txt} ({dy[idx_kp]:.1f})",
                                "ay": ay_off,
                                "color": col
                            })
                    b_idx = kp.get("boat_idx")
                    px = r_res.get("pseudo_x") or []
                    py = r_res.get("pseudo_delta_kcalmol") or []
                    if b_idx is not None and 0 <= b_idx < len(px) and py[b_idx] is not None:
                        annots.append({
                            "x": px[b_idx],
                            "y": py[b_idx],
                            "text": f"Boat ({py[b_idx]:.1f})",
                            "ay": -28,
                            "color": "#06b6d4"
                        })

                render_interactive_ring_viewer(
                    coords_x=cx,
                    delta_kcalmol=dy,
                    xyz_list=r_res["xyz_list"],
                    ring_atoms=list(r_res["ring_atoms"]),
                    atom_names=atom_names_all,
                    min_idx=r_res.get("min_idx", 0),
                    title=f"Inversion & Pseudorotation Profile — {sel_ring['label']}",
                    x_axis_title="Conformational Coordinate (°)",
                    pseudo_x=r_res.get("pseudo_x"),
                    pseudo_delta_kcalmol=r_res.get("pseudo_delta_kcalmol"),
                    pseudo_xyz_list=r_res.get("pseudo_xyz_list"),
                    annotations=annots,
                    height=540
                )

                twist_str = f"{r_res['twist_delta_kcalmol']:.2f} kcal/mol" if r_res.get("twist_delta_kcalmol") is not None else "N/A"
                boat_str = f"+{r_res['boat_barrier_kcalmol']:.2f} kcal/mol" if r_res.get("boat_barrier_kcalmol") is not None else "N/A"
                st.markdown(f"""
                <div class="info-card">
                    <span class="metric-badge">Half-Chair Barrier (TS): {r_res['max_barrier_kcalmol']:.2f} kcal/mol</span>
                    <span class="metric-badge">Twist-Boat: {twist_str}</span>
                    <span class="metric-badge">Boat vs Twist Barrier: {boat_str}</span>
                    <span class="metric-badge">ΔE Chair 2 vs Chair 1: {r_res.get('chair_diff_kcalmol', 0.0):.2f} kcal/mol</span>
                    <span class="metric-badge">Method: {r_res['engine'].upper()}</span>
                </div>
                """, unsafe_allow_html=True)

        else:
            # Generic ring scan for arbitrary ring size (4, 5, 6, 7, 8+)
            torsion_labels = []
            for k in range(ring_size):
                a, b, c, d = ring_atoms[k], ring_atoms[(k + 1) % ring_size], ring_atoms[(k + 2) % ring_size], ring_atoms[(k + 3) % ring_size]
                torsion_labels.append(f"{atom_names_all[a]}-{atom_names_all[b]}-{atom_names_all[c]}-{atom_names_all[d]}")

            default_amp = 30 if ring_size == 4 else (40 if ring_size == 5 else (60 if ring_size == 6 else 70))
            c_g1, c_g2, c_g3, c_g4 = st.columns([2, 1, 1, 1.2])
            sel_tors_idx = c_g1.selectbox(
                "Driving endocyclic dihedral:",
                list(range(ring_size)),
                format_func=lambda k: torsion_labels[k],
                key="ring_gen_tors_idx"
            )
            max_amp = c_g2.number_input("Amplitude (±°):", min_value=15, max_value=90, value=default_amp, step=5, key="ring_gen_amp")
            gen_step = c_g3.selectbox("Step (°):", [10, 5, 15], index=0, key="ring_gen_step")
            gen_engine = c_g4.selectbox(
                "Energy method:",
                ["mmff94", "uff", "psi4"],
                format_func=lambda x: {"mmff94": "MMFF94", "uff": "UFF", "psi4": f"Psi4 ({res.method.upper()})"}[x],
                key="ring_gen_engine"
            )

            btn_run_gen = st.button("Compute Endocyclic Scan", icon=":material/autorenew:", type="primary", key="btn_run_ring_gen")
            gen_cache_key = f"ring_gen_{target_smiles}_{target_conf.conf_id}_{ring_atoms}_{sel_tors_idx}_{max_amp}_{gen_step}_{gen_engine}"

            if btn_run_gen:
                with st.spinner(f"Running sequential endocyclic scan on {ring_size}-membered ring ({gen_engine.upper()})..."):
                    try:
                        gen_data = run_generic_ring_scan(
                            smiles=target_smiles,
                            xyz_str=target_xyz,
                            ring_atoms=ring_atoms,
                            torsion_index=int(sel_tors_idx),
                            max_angle=int(max_amp),
                            step_deg=int(gen_step),
                            engine=gen_engine,
                            psi4_method=res.method,
                            psi4_basis=res.basis,
                            charge=target_charge,
                            multiplicity=target_mult,
                            solvent=res.solvent
                        )
                        st.session_state[gen_cache_key] = gen_data
                        st.success(f"Endocyclic scan completed! Maximum barrier: {gen_data['max_barrier_kcalmol']:.2f} kcal/mol")
                    except Exception as e:
                        st.error(f"Error during endocyclic scan: {e}")

            if gen_cache_key in st.session_state:
                g_res = st.session_state[gen_cache_key]
                st.markdown("---")
                st.caption("Hover over points on the curve to observe the ring deformation live in the 3D preview.")

                render_interactive_ring_viewer(
                    coords_x=g_res["coords_x"],
                    delta_kcalmol=g_res["delta_kcalmol"],
                    xyz_list=g_res["xyz_list"],
                    ring_atoms=list(g_res["ring_atoms"]),
                    atom_names=atom_names_all,
                    min_idx=g_res.get("min_idx", 0),
                    title=f"Endocyclic Scan ({torsion_labels[sel_tors_idx]})",
                    x_axis_title=f"Endocyclic Dihedral {torsion_labels[sel_tors_idx]} (°)",
                    height=520
                )

                st.markdown(f"""
                <div class="info-card">
                    <span class="metric-badge">Energy Minimum: {g_res['min_angle']}°</span>
                    <span class="metric-badge">Max Barrier: {g_res['max_barrier_kcalmol']:.2f} kcal/mol</span>
                    <span class="metric-badge">Ring Size: {ring_size} atoms</span>
                    <span class="metric-badge">Method: {g_res['engine'].upper()}</span>
                </div>
                """, unsafe_allow_html=True)
