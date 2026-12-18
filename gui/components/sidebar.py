"""Sidebar configuration panel with presets, molecular inputs, and parameters."""

import os
import streamlit as st
from gui.services.pubchem import fetch_pubchem_smiles
from gui.services.export import mol_file_to_smiles, mol_file_to_smiles_list
from energyinator.conformers import parse_smiles_list
from energyinator.models import CalculationResult

PROFILES = {
    "Workflow Gerarchico a 3 Livelli (GFN2-xTB + DFT)": {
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
        "solvent": "Nessuno / Gas (Vuoto)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Workflow scientifico avanzato: 50 conformeri RDKit -> pre-relax MMFF94 -> raffinamento quantistico semiempirico GFN2-xTB -> DFT finale su top 5."
    },
    "Profilo Legacy": {
        "n_confs": 50,
        "rmsd": 0.20,
        "post_rmsd": 0.0,
        "ff": "uff",
        "enable_window": False,
        "window": 0.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "Nessuno / Gas (Vuoto)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Parametri identici alla v1.0 per garantire riproducibilità e comparabilità totale (B3LYP/6-31G(d), UFF)."
    },
    "Standard / Bilanciato": {
        "n_confs": 30,
        "rmsd": 0.20,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 10.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "Nessuno / Gas (Vuoto)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Miglior rapporto accuratezza/efficienza per composti organici (B3LYP/6-31G(d), MMFF94, finestra 10 kcal/mol)."
    },
    "Solvatazione Acquosa (PCM)": {
        "n_confs": 30,
        "rmsd": 0.20,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 10.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "Acqua (Water)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Simulazione in ambiente acquoso con modello di continuo dielettrico IEFPCM."
    },
    "Alta Precisione (Dispersion-Corrected)": {
        "n_confs": 40,
        "rmsd": 0.15,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 12.0,
        "use_xtb": False,
        "method": "wb97x-d",
        "basis": "def2-SVP",
        "solvent": "Nessuno / Gas (Vuoto)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Inclusione di dispersione di London per anelli e interazioni non covalenti (omegaB97X-D / def2-SVP)."
    },
    "Screening Rapido (Single-Point)": {
        "n_confs": 15,
        "rmsd": 0.25,
        "post_rmsd": 0.0,
        "ff": "mmff94",
        "enable_window": True,
        "window": 8.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "3-21G",
        "solvent": "Nessuno / Gas (Vuoto)",
        "sp_only": True,
        "calc_freq": False,
        "desc": "Valutazione rapida con Single-Point e base compatta."
    },
    "Personalizzato": {
        "n_confs": 30,
        "rmsd": 0.20,
        "post_rmsd": 0.15,
        "ff": "mmff94",
        "enable_window": True,
        "window": 10.0,
        "use_xtb": False,
        "method": "b3lyp",
        "basis": "6-31G(d)",
        "solvent": "Nessuno / Gas (Vuoto)",
        "sp_only": False,
        "calc_freq": False,
        "desc": "Configurazione manuale libera di tutti i parametri."
    }
}

EXAMPLES = {
    "Personalizzato": "",
    "Butano (Anti vs Gauche)": "CCCC",
    "Cicloesano (Sedia vs Barca)": "C1CCCCC1",
    "Bifenile (Angolo Diedro ~38°)": "c1ccccc1-c2ccccc2",
    "n-Esano (Equilibri Conformazionali)": "CCCCCC",
    "Etanolo": "CCO",
    "Caffeina": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
}

DIRECT_LIST_EXAMPLES = {
    "Personalizzato": "",
    "2-Butene (Trans vs Cis)": "C/C=C/C trans-2-butene\nC/C=C\\C cis-2-butene",
    "1,2-Dicloroetene (Trans vs Cis)": "Cl/C=C/Cl trans-1,2-dicloroetene\nCl/C=C\\Cl cis-1,2-dicloroetene",
    "Tautomeri Acetone (Cheto vs Enolo)": "CC(=O)C acetone-cheto\nCC(=C)O acetone-enolo",
    "Isomeri C4H10 (n-Butano vs Isobutano)": "CCCC n-butano\nCC(C)C isobutano"
}

SOLVENT_MAP = {
    "Nessuno / Gas (Vuoto)": None,
    "Acqua (Water)": "water",
    "Cloroformio (Chloroform)": "chloroform",
    "DMSO (Dimethylsulfoxide)": "dmso",
    "Metanolo (Methanol)": "methanol",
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

    st.sidebar.markdown("### Modalità di Calcolo")
    calc_mode_label = st.sidebar.radio(
        "Seleziona flusso di lavoro:",
        ["Ricerca Conformazionale (Esplorativa)", "Calcolo Diretto (Conformeri Specifici)"],
        key="calc_mode_radio",
        label_visibility="collapsed"
    )
    calc_mode = "direct" if "Diretto" in calc_mode_label else "search"
    if calc_mode == "direct":
        st.sidebar.caption("*Calcolo quantitativo diretto su uno o più conformeri/SMILES specifici forniti da te, senza campionamento esplorativo.*")
    else:
        st.sidebar.caption("*Esplorazione conformazionale automatica (ETKDGv3 + FF + DFT) per scoprire i minimi energetici.*")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Configurazione Calcolo")

    profile_choice = st.sidebar.selectbox("Profilo di calcolo:", list(PROFILES.keys()), index=0)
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
            "Input conformeri:",
            ["Conformero Singolo (SMILES / Editor 2D)", "Lista di Conformeri (SMILES)"],
            key="direct_input_radio"
        )
        direct_input_source = "list" if "Lista" in direct_input_label else "single"

    if calc_mode == "direct" and direct_input_source == "list":
        # Handle pending updates before instantiating the text_area widget
        if "pending_direct_list_example" in st.session_state:
            st.session_state["sel_direct_list_example"] = st.session_state.pop("pending_direct_list_example")
        elif "sel_direct_list_example" not in st.session_state:
            st.session_state["sel_direct_list_example"] = "Personalizzato"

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
            "Esempi lista conformeri:",
            list(DIRECT_LIST_EXAMPLES.keys()),
            key="sel_direct_list_example"
        )
        if sel_list_ex != "Personalizzato":
            if st.session_state.get("prev_selected_direct_example") != sel_list_ex:
                st.session_state["prev_selected_direct_example"] = sel_list_ex
                st.session_state["pending_direct_smiles_list"] = DIRECT_LIST_EXAMPLES[sel_list_ex]
                st.rerun()

        with st.sidebar.expander("Importa Lista da File (.smi, .txt, .sdf, .mol)", expanded=False):
            up_list_file = st.file_uploader(
                "Carica lista strutture:",
                type=["smi", "txt", "sdf", "mol"],
                key="direct_list_file_uploader"
            )
            if up_list_file is not None and st.session_state.get("last_uploaded_direct_list_file") != up_list_file.name:
                loaded_entries = mol_file_to_smiles_list(up_list_file.read(), up_list_file.name)
                if loaded_entries:
                    st.session_state["last_uploaded_direct_list_file"] = up_list_file.name
                    formatted = "\n".join(f"{s} {l}".strip() for s, l in loaded_entries)
                    st.session_state["pending_direct_smiles_list"] = formatted
                    st.session_state["pending_direct_list_example"] = "Personalizzato"
                    st.session_state["prev_selected_direct_example"] = "Personalizzato"
                    st.rerun()
                else:
                    st.error("Nessuno SMILES valido trovato nel file caricato.")

        raw_list_text = st.sidebar.text_area(
            "Lista SMILES (uno per riga, etichetta opzionale):",
            height=150,
            key="direct_smiles_list_box",
            placeholder="C/C=C/C trans-2-butene\nC/C=C\\C cis-2-butene",
            help="Inserisci uno SMILES per riga. Puoi aggiungere un'etichetta separata da spazio o virgola (es. 'C/C=C/C trans'). Puoi anche disegnare nell'Editor 2D e cliccare 'Aggiungi alla Lista Conformeri'."
        )
        direct_smiles_entries, direct_invalid_lines = parse_smiles_list(raw_list_text)
        if direct_smiles_entries:
            st.sidebar.caption(f":green[**{len(direct_smiles_entries)} conformeri validi pronti**]")
            smiles_input = direct_smiles_entries[0][0]
            st.session_state["active_smiles"] = smiles_input
        else:
            st.sidebar.caption(":orange[**Nessuno SMILES valido inserito.**]")
        if direct_invalid_lines:
            bad_rows = ", ".join(str(ln) for ln, _ in direct_invalid_lines[:5])
            st.sidebar.caption(f":red[Righe SMILES non valide: {bad_rows}]")

    else:
        # Example picker
        if "pending_example_selection" in st.session_state:
            st.session_state["sel_mol_example"] = st.session_state.pop("pending_example_selection")
        elif "sel_mol_example" not in st.session_state:
            st.session_state["sel_mol_example"] = "Personalizzato"

        scelta_esempio = st.sidebar.selectbox("Esempi molecolari:", list(EXAMPLES.keys()), key="sel_mol_example")
        default_smiles = EXAMPLES[scelta_esempio] if scelta_esempio != "Personalizzato" else "CCCC"

        if "active_smiles" not in st.session_state:
            st.session_state["active_smiles"] = default_smiles

        if scelta_esempio != "Personalizzato":
            if st.session_state.get("prev_selected_example") != scelta_esempio:
                st.session_state["prev_selected_example"] = scelta_esempio
                st.session_state["active_smiles"] = default_smiles
                st.session_state["last_ketcher_applied"] = default_smiles
                st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1

        # PubChem search
        with st.sidebar.expander("Trova Molecola per Nome (PubChem)", expanded=False):
            nome_query = st.text_input("Nome comune:", placeholder="es. aspirina, paracetamolo", key="input_pubchem_name")
            btn_search_pubchem = st.button("Cerca su PubChem", icon=":material/search:", key="btn_pubchem")
            if btn_search_pubchem and nome_query.strip():
                with st.spinner(f"Ricerca in corso per '{nome_query.strip()}'..."):
                    found_smi = fetch_pubchem_smiles(nome_query.strip())
                if found_smi:
                    st.session_state["active_smiles"] = found_smi
                    st.session_state["last_ketcher_applied"] = found_smi
                    st.session_state["pending_example_selection"] = "Personalizzato"
                    st.session_state["prev_selected_example"] = "Personalizzato"
                    st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
                    st.session_state["pubchem_search_result"] = f"Trovato: {found_smi}"
                    st.rerun()
                else:
                    st.error(f"Nessun risultato trovato per '{nome_query}'.")

            if "pubchem_search_result" in st.session_state:
                st.success(st.session_state["pubchem_search_result"])

        # File upload
        with st.sidebar.expander("Importa da File (.mol, .sdf, .smi)", expanded=False):
            up_file = st.file_uploader("Carica struttura:", type=["mol", "sdf", "smi", "txt"], key="mol_file_uploader")
            if up_file is not None and st.session_state.get("last_uploaded_filename") != up_file.name:
                file_smi = mol_file_to_smiles(up_file.read(), up_file.name)
                if file_smi:
                    st.session_state["last_uploaded_filename"] = up_file.name
                    st.session_state["active_smiles"] = file_smi
                    st.session_state["last_ketcher_applied"] = file_smi
                    st.session_state["pending_example_selection"] = "Personalizzato"
                    st.session_state["prev_selected_example"] = "Personalizzato"
                    st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
                    st.success(f"Caricato: {file_smi}")
                    st.rerun()
                else:
                    st.error("Impossibile convertire il file in una molecola valida.")

        # Target SMILES input box
        if "smiles_input_box" not in st.session_state or st.session_state["smiles_input_box"] != st.session_state["active_smiles"]:
            st.session_state["smiles_input_box"] = st.session_state["active_smiles"]

        def on_smiles_change():
            st.session_state["active_smiles"] = st.session_state["smiles_input_box"]
            st.session_state["last_ketcher_applied"] = st.session_state["smiles_input_box"]

        smiles_input = st.sidebar.text_input(
            "Codice SMILES target:",
            key="smiles_input_box",
            on_change=on_smiles_change
        )
        if calc_mode == "direct":
            direct_single_label = st.sidebar.text_input(
                "Etichetta conformero (opzionale):",
                placeholder="es. conformero_A",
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
                st.session_state["pending_calc_mode_label"] = "Calcolo Diretto (Conformeri Specifici)"
                if len(loaded_res.conformers) > 1:
                    st.session_state["pending_direct_input_label"] = "Lista di Conformeri (SMILES)"
                    st.session_state["pending_direct_smiles_list"] = "\n".join(
                        f"{(c.smiles or loaded_res.smiles)} {c.label or ''}".strip()
                        for c in loaded_res.conformers
                    )
                else:
                    st.session_state["pending_direct_input_label"] = "Conformero Singolo (SMILES / Editor 2D)"
            else:
                st.session_state["pending_calc_mode_label"] = "Ricerca Conformazionale (Esplorativa)"
            if loaded_res.smiles:
                st.session_state["active_smiles"] = loaded_res.smiles
                st.session_state["last_ketcher_applied"] = loaded_res.smiles
                st.session_state["pending_example_selection"] = "Personalizzato"
                st.session_state["prev_selected_example"] = "Personalizzato"
                st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
            if "pubchem_search_result" in st.session_state:
                del st.session_state["pubchem_search_result"]
            st.session_state["archived_session_msg"] = f"Caricata sessione: {sel_run}"
        except Exception as e:
            st.session_state["archived_session_err"] = f"Errore caricamento sessione: {e}"

    if available_runs:
        with st.sidebar.expander("Sessioni Archiviate", expanded=False):
            st.selectbox("Seleziona esecuzione:", available_runs, key="sel_archived_run")
            st.button(
                "Carica nei Risultati",
                icon=":material/history:",
                key="btn_load_archived",
                on_click=on_load_archived_session
            )
            if "archived_session_msg" in st.session_state:
                st.success(st.session_state.pop("archived_session_msg"))
            if "archived_session_err" in st.session_state:
                st.error(st.session_state.pop("archived_session_err"))

    # Scientific Benchmark Suite
    with st.sidebar.expander("Validazione & Benchmark Scientifico", expanded=False):
        st.caption("Verifica l'accuratezza del protocollo quantistico/campo di forze su equilibri conformazionali noti con dati CCSD(T)/CBS di letteratura.")

        bench_opts = {
            "all": "Tutti i Sistemi (Suite Completa)",
            "butane": "n-Butano (Sterico Anti vs Gauche)",
            "ethylene_glycol": "1,2-Etandiolo (Legame H intramolecolare)",
            "cyclohexane": "Cicloesano (Sedia vs Barca)"
        }
        sel_bench_sys = st.selectbox(
            "Sistema da testare:",
            options=list(bench_opts.keys()),
            format_func=lambda k: bench_opts[k],
            key="sel_bench_system_key"
        )

        use_active_setup = st.checkbox(
            "Usa parametri attivi dell'app",
            value=True,
            help="Se attivo, esegue il benchmark col metodo DFT, la base e il campo di forze correnti. Se disattivato, usa un preset rapido (B3LYP/3-21G)."
        )

        btn_bench = st.button("Avvia Validazione Benchmark", icon=":material/speed:", key="btn_run_benchmark", use_container_width=True)
        if btn_bench:
            with st.spinner("Esecuzione validazione benchmark in corso..."):
                from energyinator.benchmark import run_benchmark
                if use_active_setup:
                    cur_method = st.session_state.get(f"m_{profile_choice}", pref["method"])
                    cur_basis = st.session_state.get(f"b_{profile_choice}", pref["basis"])
                    cur_ff = st.session_state.get(f"ff_{profile_choice}", pref["ff"])
                    cur_solv = SOLVENT_MAP.get(st.session_state.get(f"s_{profile_choice}", pref.get("solvent", "Nessuno / Gas (Vuoto)")))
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
                st.success("Validazione benchmark completata!")
                st.rerun()

        if "benchmark_results" in st.session_state:
            b_res = st.session_state["benchmark_results"]
            mae = b_res["mean_absolute_error_kcalmol"]

            st.markdown("---")
            st.markdown(f"**Setup:** `{b_res['method']}/{b_res['basis']}` ({b_res['solvent']})")
            mae_color = "green" if mae <= 0.5 else "orange"
            st.markdown(f"**MAE:** :{mae_color}[**{mae:.2f} kcal/mol**] &bull; Tempo: `{b_res['total_elapsed_s']} s`")

            # Display simplified table
            st.dataframe(b_res["df_display"], hide_index=True, use_container_width=True)

            with st.expander("Dettagli Metodologici & Citazioni", expanded=False):
                for _, row in b_res["df_results"].iterrows():
                    st.markdown(f"**{row['Sistema']}**")
                    st.caption(f"**Processo:** {row['Processo_Conformazionale']}")
                    st.caption(f"**Riferimento:** {row['Citazione_Letteratura']} ({row['Livello_Riferimento']})")
                    st.caption(f"**Geometria:** {row['Note_Geometriche']}")
                    st.caption(f"**Significato:** {row['Significato_Scientifico']}")
                    st.markdown("---")

            # Standardized and informative exports
            csv_data = b_res["csv_content"].encode('utf-8')
            st.download_button(
                "Esporta Risultati Benchmark (CSV)",
                data=csv_data,
                file_name=f"report_benchmark_{b_res['method'].lower()}_{b_res['basis']}.csv",
                mime="text/csv",
                icon=":material/download:",
                use_container_width=True
            )

            md_data = b_res["markdown_report"].encode('utf-8')
            st.download_button(
                "Esporta Relazione Metodologica (Markdown)",
                data=md_data,
                file_name=f"relazione_benchmark_{b_res['method'].lower()}_{b_res['basis']}.md",
                mime="text/markdown",
                icon=":material/description:",
                use_container_width=True
            )

    st.sidebar.markdown("---")

    ff_list = ["mmff94", "mmff94s", "uff"]
    ff_idx = ff_list.index(pref["ff"]) if pref["ff"] in ff_list else 0

    method_list = ["b3lyp", "wb97x-d", "pbe", "hf", "mp2"]
    method_idx = method_list.index(pref["method"]) if pref["method"] in method_list else 0

    basis_list = ["6-31G(d)", "6-311+G(d,p)", "3-21G", "sto-3g", "def2-SVP"]
    basis_idx = basis_list.index(pref["basis"]) if pref["basis"] in basis_list else 0

    solv_keys = list(SOLVENT_MAP.keys())
    solv_idx = solv_keys.index(pref.get("solvent", "Nessuno / Gas (Vuoto)")) if pref.get("solvent") in solv_keys else 0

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
        with st.sidebar.expander("Preparazione Geometria 3D (RDKit)", expanded=True):
            st.caption("Modalità quantitativa diretta: ogni struttura fornita viene convertita in 3D e valutata senza campionamento né scarto conformazionale.")
            direct_pre_opt_ff = st.checkbox(
                "Pre-rilassamento con Campo di Forze",
                value=True,
                key=f"dir_ff_opt_{profile_choice}",
                help="Rilassa rapidamente la geometria 3D iniziale con il campo di forze prima di eseguire Psi4/xTB."
            )
            ff_choice = st.selectbox("Campo di forze:", ff_list, index=ff_idx, key=f"ff_{profile_choice}")
    else:
        with st.sidebar.expander("Campionamento Conformazionale (RDKit)", expanded=True):
            n_confs = st.slider("Conformeri generati (ETKDGv3):", min_value=5, max_value=200, value=pref["n_confs"], step=5, key=f"nc_{profile_choice}")
            rmsd_thresh = st.number_input("Soglia RMSD classica (Å):", min_value=0.05, max_value=2.0, value=pref["rmsd"], step=0.05, key=f"rmsd_{profile_choice}")
            post_rmsd = st.number_input("Deduplicazione post-DFT (Å):", min_value=0.0, max_value=1.0, value=pref.get("post_rmsd", 0.15), step=0.05, help="Rimuove geometrie collassate nello stesso minimo quantistico.", key=f"p_rmsd_{profile_choice}")
            ff_choice = st.selectbox("Campo di forze (pre-rilassamento):", ff_list, index=ff_idx, key=f"ff_{profile_choice}")
            enable_window = st.checkbox("Filtro Energy Window FF", value=pref["enable_window"], key=f"ew_{profile_choice}")
            energy_window = st.slider("Finestra energetica FF (kcal/mol):", 1.0, 30.0, pref["window"] if pref["window"] > 0 else 10.0, 1.0, key=f"ew_val_{profile_choice}") if enable_window else 0.0
            limit_top_n = st.checkbox("Limita conformeri inviati a DFT", value=False)
            top_n_val = st.number_input("Max conformeri per DFT:", min_value=1, max_value=50, value=10) if limit_top_n else None

    # Semiempirical Intermediate Screening Tier (GFN-xTB)
    from energyinator.xtb import is_xtb_available, get_xtb_version
    xtb_installed = is_xtb_available()

    with st.sidebar.expander("Tier Intermedio Semiempirico (GFN-xTB)", expanded=pref.get("use_xtb", False)):
        if xtb_installed:
            st.caption(f":green[**xTB Rilevato:**] {get_xtb_version()}")
        else:
            st.caption(":orange[**xTB non trovato.** Installare tramite Conda per abilitare.]")

        use_xtb = st.checkbox(
            "Abilita Tier Semiempirico GFN-xTB",
            value=pref.get("use_xtb", False) and xtb_installed,
            disabled=not xtb_installed,
            key=f"use_xtb_{profile_choice}",
            help="Esegue un raffinamento quantistico semiempirico preliminare prima di procedere a Psi4 DFT."
        )

        xtb_method = "gfn2"
        xtb_opt = True
        xtb_window = 6.0
        xtb_top_n = None

        if use_xtb:
            xtb_method = st.selectbox(
                "Metodo xTB:",
                ["gfn2", "gfn1", "gfnff"],
                index=0 if pref.get("xtb_method", "gfn2") == "gfn2" else (1 if pref.get("xtb_method") == "gfn1" else 2),
                format_func=lambda m: {"gfn2": "GFN2-xTB (Standard raccomandato)", "gfn1": "GFN1-xTB (Rapido)", "gfnff": "GFN-FF (Campo di Forze Avanzato)"}[m],
                key=f"xtb_m_{profile_choice}"
            )
            xtb_opt = st.checkbox("Ottimizza geometrie con xTB", value=pref.get("xtb_opt", True), key=f"xtb_opt_{profile_choice}")
            if calc_mode != "direct":
                xtb_window = st.slider("Finestra energetica xTB (kcal/mol):", 1.0, 20.0, float(pref.get("xtb_window", 6.0)), 0.5, key=f"xtb_win_{profile_choice}")
                limit_xtb_top = st.checkbox("Limita conformeri xTB inviati a DFT", value=pref.get("xtb_top_n") is not None, key=f"lim_xtb_{profile_choice}")
                if limit_xtb_top:
                    xtb_top_n = st.number_input("Max conformeri xTB per DFT:", min_value=1, max_value=50, value=int(pref.get("xtb_top_n", 5)), key=f"xtb_top_{profile_choice}")

    # Quantum Chemistry Parameters
    with st.sidebar.expander("Motore Quantistico (Psi4)", expanded=True):
        method = st.selectbox("Metodo Quantistico:", method_list, index=method_idx, key=f"m_{profile_choice}")
        basis = st.selectbox("Basis Set:", basis_list, index=basis_idx, key=f"b_{profile_choice}")
        solv_choice = st.selectbox("Solvatazione Implicita (PCM):", solv_keys, index=solv_idx, key=f"s_{profile_choice}")
        solvent_val = SOLVENT_MAP[solv_choice]
        threads = st.number_input("Thread CPU:", min_value=1, max_value=os.cpu_count() or 8, value=min(8, os.cpu_count() or 4))
        memory = st.selectbox("Memoria RAM:", ["4 GB", "8 GB", "16 GB", "32 GB"], index=1)
        sp_only = st.checkbox("Solo Single-Point (senza ottimizzazione geometrica)", value=pref["sp_only"], key=f"sp_{profile_choice}")

    # Electronic and Thermodynamics
    with st.sidebar.expander("Parametri Elettronici e Termodinamici", expanded=False):
        temp_k = st.number_input("Temperatura Boltzmann (K):", value=298.15, step=5.0)
        calc_freq = st.checkbox("Calcola Termochimica (Gibbs Delta G, ZPVE)", value=pref.get("calc_freq", False), help="Esegue calcolo di frequenze vibrazionali sul ground state.")
        manual_charge = st.number_input("Carica formale manuale:", value=0)
        override_charge = st.checkbox("Forza carica manuale", value=False)
        manual_mult = st.number_input("Molteplicità di spin manuale:", min_value=1, value=1)
        override_mult = st.checkbox("Forza molteplicità manuale", value=False)

    col_btn1, col_btn2 = st.sidebar.columns([2.5, 1])
    start_btn_label = "CALCOLA ENERGIE" if calc_mode == "direct" else "AVVIA CALCOLO"
    avvia = col_btn1.button(start_btn_label, icon=":material/play_arrow:", type="primary", use_container_width=True)
    stop_calc = col_btn2.button("STOP", icon=":material/stop:", type="secondary", use_container_width=True, help="Interrompe il calcolo in corso")

    return {
        "avvia": avvia,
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
        "memory": memory,
        "sp_only": sp_only,
        "temp_k": temp_k,
        "calc_freq": calc_freq,
        "manual_charge": manual_charge,
        "override_charge": override_charge,
        "manual_mult": manual_mult,
        "override_mult": override_mult
    }

