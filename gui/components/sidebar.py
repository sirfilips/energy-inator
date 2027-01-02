"""Sidebar configuration panel with presets, molecular inputs, and parameters."""

import os
import streamlit as st
from gui.services.pubchem import fetch_pubchem_smiles
from gui.services.export import mol_file_to_smiles, mol_file_to_smiles_list
from energyinator.conformers import parse_smiles_list
from energyinator.models import CalculationResult
from energyinator.resources import detect_cpu_topology

PROFILES = {
    "3-Tier Hierarchical Workflow (GFN2-xTB + DFT)": {
        "n_confs": 50,
        "rmsd": 0.15,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 15.0,
        "use_xtb": True,
        "xtb_method": "gfn2",
        "xtb_opt": True,
        "xtb_window": 6.0,
        "xtb_top_n": 5,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "None / Gas Phase (Vacuum)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Advanced scientific workflow: 50 RDKit conformers -> MMFF94 pre-relax -> semiempirical GFN2-xTB refinement -> final DFT on top 5."
    },
    "Legacy Profile": {
        "n_confs": 50,
        "rmsd": 0.20,
        "post_rmsd": 0.0,
        "ff": "uff",
        "enable_window": False,
        "window": 0.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "None / Gas Phase (Vacuum)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Identical parameters to v1.0 for full reproducibility and comparability (B3LYP/6-31G(d), UFF)."
    },
    "Standard / Balanced": {
        "n_confs": 30,
        "rmsd": 0.20,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 10.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "None / Gas Phase (Vacuum)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Best accuracy/efficiency trade-off for organic compounds (B3LYP/6-31G(d), MMFF94, 10 kcal/mol window)."
    },
    "Aqueous Solvation (PCM)": {
        "n_confs": 30,
        "rmsd": 0.20,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 10.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "None / Gas Phase (Vacuum)",
        "use_sp_refinement": True,
        "sp_method": "wb97x-d",
        "sp_basis": "def2-SVP",
        "sp_solvent": "Water",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Recommended aqueous protocol: gas-phase B3LYP/6-31G(d) optimization followed by IEFPCM ωB97X-D/def2-SVP single-point refinement (avoids finite-difference PCM gradients)."
    },
    "High Precision (Dispersion-Corrected)": {
        "n_confs": 40,
        "rmsd": 0.15,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 12.0,
        "use_xtb": False,
        "method": "wb97x-d",
        "basis": "def2-SVP",
        "solvent": "None / Gas Phase (Vacuum)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Includes London dispersion correction for rings and non-covalent interactions (omegaB97X-D / def2-SVP)."
    },
    "Fast Screening (Single-Point)": {
        "n_confs": 15,
        "rmsd": 0.25,
        "post_rmsd": 0.0,
        "ff": "mmff94",
        "enable_window": True,
        "window": 8.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "3-21G",
        "solvent": "None / Gas Phase (Vacuum)",
        "sp_only": True,
        "calc_freq": False,
        "desc": "Rapid evaluation using Single-Point energy with a compact basis set."
    },
    "Custom": {
        "n_confs": 30,
        "rmsd": 0.20,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 10.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "None / Gas Phase (Vacuum)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Full manual configuration of all parameters."
    }
}

EXAMPLES = {
    "Custom": "",
    "Butane (Anti vs Gauche)": "CCCC",
    "Cyclohexane (Chair vs Boat)": "C1CCCCC1",
    "Biphenyl (Dihedral ~38°)": "c1ccccc1-c2ccccc2",
    "n-Hexane (Conformational Equilibria)": "CCCCCC",
    "Ethanol": "CCO",
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
}

DIRECT_LIST_EXAMPLES = {
    "Custom": "",
    "2-Butene (Trans vs Cis)": "C/C=C/C trans-2-butene\nC/C=C\\C cis-2-butene",
    "1,2-Dichloroethene (Trans vs Cis)": "Cl/C=C/Cl trans-1,2-dichloroethene\nCl/C=C\\Cl cis-1,2-dichloroethene",
    "Acetone Tautomers (Keto vs Enol)": "CC(=O)C acetone-keto\nCC(=C)O acetone-enol",
    "C4H10 Isomers (n-Butane vs Isobutane)": "CCCC n-butane\nCC(C)C isobutane"
}

SOLVENT_MAP = {
    "None / Gas Phase (Vacuum)": None,
    "Water": "water",
    "Chloroform": "chloroform",
    "DMSO (Dimethylsulfoxide)": "dmso",
    "Methanol": "methanol",
    "Toluene": "toluene",
    "Acetonitrile": "acetonitrile",
    "DCM (Dichloromethane)": "dcm"
}


def render_sidebar():
    """Renders the sidebar and returns configuration parameters dictionary."""
    if "pending_calc_mode_label" in st.session_state:
        st.session_state["calc_mode_radio"] = st.session_state.pop("pending_calc_mode_label")
    if "pending_direct_input_label" in st.session_state:
        st.session_state["direct_input_radio"] = st.session_state.pop("pending_direct_input_label")

    st.sidebar.markdown("### Calculation Mode")
    calc_mode_label = st.sidebar.radio(
        "Select workflow:",
        ["Conformational Search (Exploratory)", "Direct Calculation (Specific Conformers)"],
        key="calc_mode_radio",
        label_visibility="collapsed"
    )
    calc_mode = "direct" if "Direct" in calc_mode_label else "search"
    if calc_mode == "direct":
        st.sidebar.caption("*Direct quantitative calculation on one or more user-specified conformers/SMILES, without exploratory sampling.*")
    else:
        st.sidebar.caption("*Automatic conformational exploration (ETKDGv3 + FF + xTB/DFT) to discover energy minima.*")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Calculation Configuration")

    profile_choice = st.sidebar.selectbox("Calculation profile:", list(PROFILES.keys()), index=0)
    pref = PROFILES[profile_choice]
    st.sidebar.caption(f"*{pref['desc']}*")

    st.sidebar.markdown("---")

    direct_input_source = "single"
    direct_smiles_entries = []
    direct_invalid_lines = []
    direct_single_label = ""
    smiles_input = st.session_state.get("active_smiles", "CCCC")

    if calc_mode == "direct":
        direct_input_label = st.sidebar.radio(
            "Conformer input:",
            ["Single Conformer (SMILES / 2D Editor)", "Conformer List (SMILES)"],
            key="direct_input_radio"
        )
        direct_input_source = "list" if "List" in direct_input_label else "single"

    if calc_mode == "direct" and direct_input_source == "list":
        # Handle pending updates before instantiating the text_area widget
        if "pending_direct_list_example" in st.session_state:
            st.session_state["sel_direct_list_example"] = st.session_state.pop("pending_direct_list_example")
        elif "sel_direct_list_example" not in st.session_state:
            st.session_state["sel_direct_list_example"] = "Custom"

        if "direct_smiles_list_box" not in st.session_state:
            st.session_state["direct_smiles_list_box"] = DIRECT_LIST_EXAMPLES["2-Butene (Trans vs Cis)"]

        if "pending_direct_smiles_list" in st.session_state:
            st.session_state["direct_smiles_list_box"] = st.session_state.pop("pending_direct_smiles_list")

        if "pending_direct_smiles_append" in st.session_state:
            to_append = st.session_state.pop("pending_direct_smiles_append").strip()
            if to_append:
                existing = st.session_state.get("direct_smiles_list_box", "").strip()
                st.session_state["direct_smiles_list_box"] = f"{existing}\n{to_append}".strip() if existing else to_append

        sel_list_ex = st.sidebar.selectbox(
            "Conformer list examples:",
            list(DIRECT_LIST_EXAMPLES.keys()),
            key="sel_direct_list_example"
        )
        if sel_list_ex != "Custom":
            if st.session_state.get("prev_selected_direct_example") != sel_list_ex:
                st.session_state["prev_selected_direct_example"] = sel_list_ex
                st.session_state["pending_direct_smiles_list"] = DIRECT_LIST_EXAMPLES[sel_list_ex]
                st.rerun()

        with st.sidebar.expander("Import List from File (.smi, .txt, .sdf, .mol)", expanded=False):
            up_list_file = st.file_uploader(
                "Upload structure list:",
                type=["smi", "txt", "sdf", "mol"],
                key="direct_list_file_uploader"
            )
            if up_list_file is not None and st.session_state.get("last_uploaded_direct_list_file") != up_list_file.name:
                loaded_entries = mol_file_to_smiles_list(up_list_file.read(), up_list_file.name)
                if loaded_entries:
                    st.session_state["last_uploaded_direct_list_file"] = up_list_file.name
                    formatted = "\n".join(f"{s} {lbl}".strip() for s, lbl in loaded_entries)
                    st.session_state["pending_direct_smiles_list"] = formatted
                    st.session_state["pending_direct_list_example"] = "Custom"
                    st.session_state["prev_selected_direct_example"] = "Custom"
                    st.rerun()
                else:
                    st.error("No valid SMILES found in the uploaded file.")

        raw_list_text = st.sidebar.text_area(
            "SMILES list (one per line, optional label):",
            height=150,
            key="direct_smiles_list_box",
            placeholder="C/C=C/C trans-2-butene\nC/C=C\\C cis-2-butene",
            help="Enter one SMILES per line. You may add an optional label separated by a space or comma (e.g., 'C/C=C/C trans'). You can also draw in the 2D Editor and click 'Add to Conformer List'."
        )
        direct_smiles_entries, direct_invalid_lines = parse_smiles_list(raw_list_text)
        if direct_smiles_entries:
            st.sidebar.caption(f":green[**{len(direct_smiles_entries)} valid conformers ready**]")
            smiles_input = direct_smiles_entries[0][0]
            st.session_state["active_smiles"] = smiles_input
        else:
            st.sidebar.caption(":orange[**No valid SMILES entered.**]")
        if direct_invalid_lines:
            bad_rows = ", ".join(str(ln) for ln, _ in direct_invalid_lines[:5])
            st.sidebar.caption(f":red[Invalid SMILES lines: {bad_rows}]")

    else:
        # Example picker
        if "pending_example_selection" in st.session_state:
            st.session_state["sel_mol_example"] = st.session_state.pop("pending_example_selection")
        elif "sel_mol_example" not in st.session_state:
            st.session_state["sel_mol_example"] = "Custom"

        example_choice = st.sidebar.selectbox("Example molecules:", list(EXAMPLES.keys()), key="sel_mol_example")
        default_smiles = EXAMPLES[example_choice] if example_choice != "Custom" else "CCCC"

        if "active_smiles" not in st.session_state:
            st.session_state["active_smiles"] = default_smiles

        if example_choice != "Custom":
            if st.session_state.get("prev_selected_example") != example_choice:
                st.session_state["prev_selected_example"] = example_choice
                st.session_state["active_smiles"] = default_smiles
                st.session_state["last_ketcher_applied"] = default_smiles
                st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1

        # PubChem search
        with st.sidebar.expander("Find Molecule by Name (PubChem)", expanded=False):
            name_query = st.text_input("Common name:", placeholder="e.g., aspirin, paracetamol", key="input_pubchem_name")
            btn_search_pubchem = st.button("Search PubChem", icon=":material/search:", key="btn_pubchem")
            if btn_search_pubchem and name_query.strip():
                with st.spinner(f"Searching for '{name_query.strip()}'..."):
                    found_smi = fetch_pubchem_smiles(name_query.strip())
                if found_smi:
                    st.session_state["active_smiles"] = found_smi
                    st.session_state["last_ketcher_applied"] = found_smi
                    st.session_state["pending_example_selection"] = "Custom"
                    st.session_state["prev_selected_example"] = "Custom"
                    st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
                    st.session_state["pubchem_search_result"] = f"Found: {found_smi}"
                    st.rerun()
                else:
                    st.error(f"No results found for '{name_query}'.")

            if "pubchem_search_result" in st.session_state:
                st.success(st.session_state["pubchem_search_result"])

        # File upload
        with st.sidebar.expander("Import from File (.mol, .sdf, .smi)", expanded=False):
            up_file = st.file_uploader("Upload structure:", type=["mol", "sdf", "smi", "txt"], key="mol_file_uploader")
            if up_file is not None and st.session_state.get("last_uploaded_filename") != up_file.name:
                file_smi = mol_file_to_smiles(up_file.read(), up_file.name)
                if file_smi:
                    st.session_state["last_uploaded_filename"] = up_file.name
                    st.session_state["active_smiles"] = file_smi
                    st.session_state["last_ketcher_applied"] = file_smi
                    st.session_state["pending_example_selection"] = "Custom"
                    st.session_state["prev_selected_example"] = "Custom"
                    st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
                    st.success(f"Loaded: {file_smi}")
                    st.rerun()
                else:
                    st.error("Unable to convert the uploaded file into a valid molecule.")

        # Target SMILES input box
        if "smiles_input_box" not in st.session_state or st.session_state["smiles_input_box"] != st.session_state["active_smiles"]:
            st.session_state["smiles_input_box"] = st.session_state["active_smiles"]

        def on_smiles_change():
            st.session_state["active_smiles"] = st.session_state["smiles_input_box"]
            st.session_state["last_ketcher_applied"] = st.session_state["smiles_input_box"]

        smiles_input = st.sidebar.text_input(
            "Target SMILES string:",
            key="smiles_input_box",
            on_change=on_smiles_change
        )
        if calc_mode == "direct":
            direct_single_label = st.sidebar.text_input(
                "Conformer label (optional):",
                placeholder="e.g., conformer_A",
                key="direct_single_label_input"
            )

    # Archived sessions loader
    output_base = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "output")
    available_runs = []
    if os.path.isdir(output_base):
        for entry in sorted(os.listdir(output_base), reverse=True):
            full_dir = os.path.join(output_base, entry)
            if os.path.isdir(full_dir) and os.path.exists(os.path.join(full_dir, "result.json")):
                available_runs.append(entry)

    def on_load_archived_session():
        sel_run = st.session_state.get("sel_archived_run")
        if not sel_run:
            return
        jpath = os.path.join(output_base, sel_run, "result.json")
        try:
            loaded_res = CalculationResult.from_json(jpath)
            st.session_state.calc_result = loaded_res
            loaded_mode = getattr(loaded_res, "calculation_mode", "search")
            if loaded_mode == "direct":
                st.session_state["pending_calc_mode_label"] = "Direct Calculation (Specific Conformers)"
                if len(loaded_res.conformers) > 1:
                    st.session_state["pending_direct_input_label"] = "Conformer List (SMILES)"
                    st.session_state["pending_direct_smiles_list"] = "\n".join(
                        f"{(c.smiles or loaded_res.smiles)} {c.label or ''}".strip()
                        for c in loaded_res.conformers
                    )
                else:
                    st.session_state["pending_direct_input_label"] = "Single Conformer (SMILES / 2D Editor)"
            else:
                st.session_state["pending_calc_mode_label"] = "Conformational Search (Exploratory)"
            if loaded_res.smiles:
                st.session_state["active_smiles"] = loaded_res.smiles
                st.session_state["last_ketcher_applied"] = loaded_res.smiles
                st.session_state["pending_example_selection"] = "Custom"
                st.session_state["prev_selected_example"] = "Custom"
                st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
            if "pubchem_search_result" in st.session_state:
                del st.session_state["pubchem_search_result"]
            st.session_state["archived_session_msg"] = f"Loaded session: {sel_run}"
        except Exception as e:
            st.session_state["archived_session_err"] = f"Error loading session: {e}"

    if available_runs:
        with st.sidebar.expander("Archived Sessions", expanded=False):
            st.selectbox("Select run:", available_runs, key="sel_archived_run")
            st.button(
                "Load into Results",
                icon=":material/history:",
                key="btn_load_archived",
                on_click=on_load_archived_session
            )
            if "archived_session_msg" in st.session_state:
                st.success(st.session_state.pop("archived_session_msg"))
            if "archived_session_err" in st.session_state:
                st.error(st.session_state.pop("archived_session_err"))

    # Scientific Benchmark Suite
    with st.sidebar.expander("Scientific Validation & Benchmark", expanded=False):
        st.caption("Evaluate accuracy of the quantum/force-field protocol on known conformational equilibria with CCSD(T)/CBS literature data.")

        bench_opts = {
            "all": "All Systems (Full Suite)",
            "butane": "n-Butane (Steric Anti vs Gauche)",
            "ethylene_glycol": "1,2-Ethanediol (Intramolecular H-bond)",
            "cyclohexane": "Cyclohexane (Chair vs Twist-Boat)"
        }
        sel_bench_sys = st.selectbox(
            "System to benchmark:",
            options=list(bench_opts.keys()),
            format_func=lambda k: bench_opts[k],
            key="sel_bench_system_key"
        )

        use_active_setup = st.checkbox(
            "Use active app parameters",
            value=True,
            help="When enabled, runs the benchmark with the currently selected DFT method, basis set, and force field. Otherwise uses a fast preset (B3LYP/3-21G)."
        )

        btn_bench = st.button("Run Benchmark Validation", icon=":material/speed:", key="btn_run_benchmark", use_container_width=True)
        if btn_bench:
            with st.spinner("Running benchmark validation..."):
                from energyinator.benchmark import run_benchmark
                if use_active_setup:
                    cur_method = st.session_state.get(f"m_{profile_choice}", pref["method"])
                    cur_basis = st.session_state.get(f"b_{profile_choice}", pref["basis"])
                    cur_ff = st.session_state.get(f"ff_{profile_choice}", pref["ff"])
                    cur_solv = SOLVENT_MAP.get(st.session_state.get(f"s_{profile_choice}", pref.get("solvent", "None / Gas Phase (Vacuum)")))
                else:
                    cur_method = "b3lyp"
                    cur_basis = "3-21G"
                    cur_ff = "mmff94"
                    cur_solv = None

                target_list = [sel_bench_sys] if sel_bench_sys != "all" else None
                bench_data = run_benchmark(
                    systems=target_list,
                    method=cur_method,
                    basis=cur_basis,
                    force_field=cur_ff,
                    solvent=cur_solv,
                    sp_only=True
                )
                st.session_state["benchmark_results"] = bench_data
                st.success("Benchmark validation completed!")
                st.rerun()

        if "benchmark_results" in st.session_state:
            b_res = st.session_state["benchmark_results"]
            mae = b_res["mean_absolute_error_kcalmol"]

            st.markdown("---")
            st.markdown(f"**Setup:** `{b_res['method']}/{b_res['basis']}` ({b_res['solvent']})")
            mae_color = "green" if mae <= 0.5 else "orange"
            st.markdown(f"**MAE:** :{mae_color}[**{mae:.2f} kcal/mol**] &bull; Time: `{b_res['total_elapsed_s']} s`")

            # Display simplified table
            st.dataframe(b_res["df_display"], hide_index=True, use_container_width=True)

            with st.expander("Methodological Details & Citations", expanded=False):
                for _, row in b_res["df_results"].iterrows():
                    st.markdown(f"**{row['System']}**")
                    st.caption(f"**Process:** {row['Conformational_Process']}")
                    st.caption(f"**Reference:** {row['Literature_Citation']} ({row['Reference_Level']})")
                    st.caption(f"**Geometry:** {row['Geometric_Notes']}")
                    st.caption(f"**Significance:** {row['Scientific_Significance']}")
                    st.markdown("---")

            # Standardized and informative exports
            csv_data = b_res["csv_content"].encode('utf-8')
            st.download_button(
                "Export Benchmark Results (CSV)",
                data=csv_data,
                file_name=f"benchmark_report_{b_res['method'].lower()}_{b_res['basis']}.csv",
                mime="text/csv",
                icon=":material/download:",
                use_container_width=True
            )

            md_data = b_res["markdown_report"].encode('utf-8')
            st.download_button(
                "Export Methodological Report (Markdown)",
                data=md_data,
                file_name=f"benchmark_report_{b_res['method'].lower()}_{b_res['basis']}.md",
                mime="text/markdown",
                icon=":material/description:",
                use_container_width=True
            )

    st.sidebar.markdown("---")

    ff_list = ["mmff94", "mmff94s", "uff"]
    ff_idx = ff_list.index(pref["ff"]) if pref["ff"] in ff_list else 0

    method_list = ["b3lyp", "wb97x-d", "pbe", "hf", "mp2"]
    method_idx = method_list.index(pref["method"]) if pref["method"] in method_list else 0

    basis_list = ["6-31G(d)", "6-311+G(d,p)", "3-21G", "sto-3g", "def2-SVP", "def2-TZVP"]
    basis_idx = basis_list.index(pref["basis"]) if pref["basis"] in basis_list else 0

    solv_keys = list(SOLVENT_MAP.keys())
    solv_idx = solv_keys.index(pref.get("solvent", "None / Gas Phase (Vacuum)")) if pref.get("solvent") in solv_keys else 0

    # Conformational Sampling OR Direct 3D Preparation Parameters
    direct_pre_opt_ff = True
    n_confs = pref["n_confs"]
    rmsd_thresh = pref["rmsd"]
    post_rmsd = pref.get("post_rmsd", 0.15)
    enable_window = pref["enable_window"]
    energy_window = pref["window"] if pref["window"] > 0 else 10.0
    limit_top_n = False
    top_n_val = None

    if calc_mode == "direct":
        with st.sidebar.expander("3D Geometry Preparation (RDKit)", expanded=True):
            st.caption("Direct quantitative mode: each provided structure is embedded in 3D and evaluated without conformational sampling or discarding.")
            direct_pre_opt_ff = st.checkbox(
                "Pre-relax with Force Field",
                value=True,
                key=f"dir_ff_opt_{profile_choice}",
                help="Quickly relaxes the initial 3D geometry with the selected force field before running Psi4/xTB."
            )
            ff_choice = st.selectbox("Force field:", ff_list, index=ff_idx, key=f"ff_{profile_choice}")
    else:
        with st.sidebar.expander("Conformational Sampling (RDKit)", expanded=True):
            n_confs = st.slider("Generated conformers (ETKDGv3):", min_value=5, max_value=200, value=pref["n_confs"], step=5, key=f"nc_{profile_choice}")
            rmsd_thresh = st.number_input("Classical RMSD threshold (Å):", min_value=0.05, max_value=2.0, value=pref["rmsd"], step=0.05, key=f"rmsd_{profile_choice}")
            post_rmsd = st.number_input("Post-DFT deduplication (Å):", min_value=0.0, max_value=1.0, value=pref.get("post_rmsd", 0.15), step=0.05, help="Removes geometries that collapsed into the same quantum minimum.", key=f"p_rmsd_{profile_choice}")
            ff_choice = st.selectbox("Force field (pre-relaxation):", ff_list, index=ff_idx, key=f"ff_{profile_choice}")
            enable_window = st.checkbox("FF Energy Window filter", value=pref["enable_window"], key=f"ew_{profile_choice}")
            energy_window = st.slider("FF energy window (kcal/mol):", 1.0, 30.0, pref["window"] if pref["window"] > 0 else 10.0, 1.0, key=f"ew_val_{profile_choice}") if enable_window else 0.0
            limit_top_n = st.checkbox("Limit conformers sent to DFT", value=False)
            top_n_val = st.number_input("Max conformers for DFT:", min_value=1, max_value=50, value=10) if limit_top_n else None

    # Semiempirical Intermediate Screening Tier (GFN-xTB)
    from energyinator.xtb import is_xtb_available, get_xtb_version
    xtb_installed = is_xtb_available()

    with st.sidebar.expander("Semiempirical Intermediate Tier (GFN-xTB)", expanded=pref.get("use_xtb", False)):
        if xtb_installed:
            st.caption(f":green[**xTB Detected:**] {get_xtb_version()}")
        else:
            st.caption(":orange[**xTB not found.** Install via Conda to enable.]")

        use_xtb = st.checkbox(
            "Enable Semiempirical GFN-xTB Tier",
            value=pref.get("use_xtb", False) and xtb_installed,
            disabled=not xtb_installed,
            key=f"use_xtb_{profile_choice}",
            help="Runs a fast semiempirical tight-binding refinement before proceeding to Psi4 DFT."
        )

        xtb_method = "gfn2"
        xtb_opt = True
        xtb_window = 6.0
        xtb_top_n = None

        if use_xtb:
            xtb_method = st.selectbox(
                "xTB method:",
                ["gfn2", "gfn1", "gfnff"],
                index=0 if pref.get("xtb_method", "gfn2") == "gfn2" else (1 if pref.get("xtb_method") == "gfn1" else 2),
                format_func=lambda m: {"gfn2": "GFN2-xTB (Recommended standard)", "gfn1": "GFN1-xTB (Fast)", "gfnff": "GFN-FF (Advanced Force Field)"}[m],
                key=f"xtb_m_{profile_choice}"
            )
            xtb_opt = st.checkbox("Optimize geometries with xTB", value=pref.get("xtb_opt", True), key=f"xtb_opt_{profile_choice}")
            if calc_mode != "direct":
                xtb_window = st.slider("xTB energy window (kcal/mol):", 1.0, 20.0, float(pref.get("xtb_window", 6.0)), 0.5, key=f"xtb_win_{profile_choice}")
                limit_xtb_top = st.checkbox("Limit xTB conformers sent to DFT", value=pref.get("xtb_top_n") is not None, key=f"lim_xtb_{profile_choice}")
                if limit_xtb_top:
                    xtb_top_n = st.number_input("Max xTB conformers for DFT:", min_value=1, max_value=50, value=int(pref.get("xtb_top_n", 5)), key=f"xtb_top_{profile_choice}")

    # Quantum Chemistry Parameters
    cpu_topo = detect_cpu_topology()
    phys_cores = cpu_topo["physical_cores"]
    log_threads = cpu_topo["logical_threads"]
    max_w = max(1, phys_cores)
    worker_options = ["Auto"] + [str(i) for i in range(1, max_w + 1)]

    with st.sidebar.expander("Quantum Engine (Psi4)", expanded=True):
        method = st.selectbox("Quantum Method:", method_list, index=method_idx, key=f"m_{profile_choice}")
        basis = st.selectbox("Basis Set:", basis_list, index=basis_idx, key=f"b_{profile_choice}")
        solv_choice = st.selectbox("Implicit Solvation (PCM):", solv_keys, index=solv_idx, key=f"s_{profile_choice}")
        solvent_val = SOLVENT_MAP[solv_choice]
        st.caption(
            f"Detected CPU: **{phys_cores} physical cores** ({log_threads} logical threads). "
            "Physical cores recommended for DFT."
        )
        threads = st.number_input(
            "CPU Threads:",
            min_value=1,
            max_value=max(1, log_threads),
            value=cpu_topo["recommended_threads"],
        )
        worker_choice = st.selectbox(
            "Parallel Workers:",
            worker_options,
            index=0,
            help="Auto splits CPU cores and RAM across conformers concurrently (Windows-safe isolated scratch).",
        )
        n_workers = None if worker_choice == "Auto" else int(worker_choice)
        grid_preset = st.selectbox(
            "DFT Grid / Speed Preset:",
            ["balanced", "fast", "tight"],
            index=0,
            help="balanced: 75/302 pruned (QCHEM); fast: 50/194 pruned (GAU_LOOSE); tight: 75/302 unpruned (GAU_TIGHT).",
        )
        memory = st.selectbox("RAM Memory:", ["4 GB", "8 GB", "16 GB", "32 GB"], index=1)
        sp_only = st.checkbox("Single-Point only (skip geometry optimization)", value=pref["sp_only"], key=f"sp_{profile_choice}")
        use_sp_refinement = st.checkbox(
            "Single-Point Refinement (Opt // SP)",
            value=bool(pref.get("use_sp_refinement", False)),
            disabled=sp_only,
            key=f"use_sp_{profile_choice}",
            help="Run fast geometry optimization at the selected method/basis, then refine final energies with a higher-level single-point calculation.",
        )
        sp_method = pref.get("sp_method", "wb97x-d")
        sp_basis = pref.get("sp_basis", "def2-SVP")
        sp_solvent_val = None
        if use_sp_refinement and not sp_only:
            sp_methods = ["wb97x-d", "b3lyp", "pbe", "mp2"]
            sp_bases = ["def2-SVP", "def2-TZVP", "6-311+G(d,p)"]
            sp_method = st.selectbox(
                "SP Refinement Method:",
                sp_methods,
                index=sp_methods.index(sp_method) if sp_method in sp_methods else 0,
                key=f"sp_m_{profile_choice}",
            )
            sp_basis = st.selectbox(
                "SP Refinement Basis:",
                sp_bases,
                index=sp_bases.index(sp_basis) if sp_basis in sp_bases else 0,
                key=f"sp_b_{profile_choice}",
            )
            default_sp_solv = pref.get("sp_solvent", "Same as Opt")
            sp_solv_options = ["Same as Opt"] + list(SOLVENT_MAP.keys())
            sp_solv_idx = sp_solv_options.index(default_sp_solv) if default_sp_solv in sp_solv_options else 0
            sp_solv_choice = st.selectbox(
                "SP Refinement Solvent (IEFPCM):",
                sp_solv_options,
                index=sp_solv_idx,
                key=f"sp_s_{profile_choice}",
                help="Select a solvent here while keeping Opt in Gas Phase for fast analytic Opt(gas) // SP(IEFPCM).",
            )
            sp_solvent_val = (
                None
                if sp_solv_choice == "Same as Opt"
                else ("gas" if SOLVENT_MAP[sp_solv_choice] is None else SOLVENT_MAP[sp_solv_choice])
            )

    # Electronic and Thermodynamics
    with st.sidebar.expander("Electronic & Thermodynamic Parameters", expanded=False):
        temp_k = st.number_input("Boltzmann Temperature (K):", min_value=1.0, value=298.15, step=5.0)
        calc_freq = st.checkbox("Compute Thermochemistry (Gibbs Delta G, ZPVE)", value=pref.get("calc_freq", False), help="Runs vibrational frequency calculations on the lowest-energy conformer(s).")
        freq_top_n = 1
        if calc_freq:
            freq_top_n = st.number_input(
                "Conformers for frequencies (0 = all):",
                min_value=0,
                max_value=50,
                value=1,
                step=1,
                help="Set to 0 to compute harmonic frequencies on all unique conformers for full Gibbs-weighted Boltzmann populations.",
            )
        manual_charge = st.number_input("Manual formal charge:", value=0)
        override_charge = st.checkbox("Override formal charge", value=False)
        manual_mult = st.number_input("Manual spin multiplicity:", min_value=1, value=1)
        override_mult = st.checkbox("Override spin multiplicity", value=False)

    col_btn1, col_btn2 = st.sidebar.columns([2.5, 1])
    start_btn_label = "CALCULATE ENERGIES" if calc_mode == "direct" else "RUN CALCULATION"
    run_btn = col_btn1.button(start_btn_label, icon=":material/play_arrow:", type="primary", use_container_width=True)
    stop_calc = col_btn2.button("STOP", icon=":material/stop:", type="secondary", use_container_width=True, help="Stops the running calculation")

    return {
        "run": run_btn,
        "stop_calc": stop_calc,
        "calc_mode": calc_mode,
        "direct_input_source": direct_input_source,
        "direct_smiles_entries": direct_smiles_entries,
        "direct_invalid_lines": direct_invalid_lines,
        "direct_pre_opt_ff": direct_pre_opt_ff,
        "direct_single_label": direct_single_label,
        "profile_choice": profile_choice,
        "smiles": smiles_input.strip(),
        "n_confs": n_confs,
        "rmsd_thresh": rmsd_thresh,
        "post_rmsd": post_rmsd,
        "ff_choice": ff_choice,
        "enable_window": enable_window,
        "energy_window": energy_window,
        "limit_top_n": limit_top_n,
        "top_n_val": top_n_val,
        "use_xtb": use_xtb,
        "xtb_method": xtb_method,
        "xtb_opt": xtb_opt,
        "xtb_window": xtb_window,
        "xtb_top_n": xtb_top_n,
        "method": method,
        "basis": basis,
        "solv_choice": solv_choice,
        "solvent_val": solvent_val,
        "threads": threads,
        "n_workers": n_workers,
        "grid_preset": grid_preset,
        "memory": memory,
        "sp_only": sp_only,
        "use_sp_refinement": use_sp_refinement and not sp_only,
        "sp_method": sp_method,
        "sp_basis": sp_basis,
        "sp_solvent_val": sp_solvent_val,
        "temp_k": temp_k,
        "calc_freq": calc_freq,
        "freq_top_n": int(freq_top_n),
        "manual_charge": manual_charge,
        "override_charge": override_charge,
        "manual_mult": manual_mult,
        "override_mult": override_mult
    }
