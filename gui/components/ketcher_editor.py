"""Ketcher 2D Molecular Sketcher integration component."""

import streamlit as st
from rdkit import Chem
from rdkit.Chem import AllChem

try:
    from streamlit_ketcher import st_ketcher
    HAS_KETCHER = True
except ImportError:
    HAS_KETCHER = False


def smiles_to_2d_molblock(smiles: str) -> str:
    """Generates clean 2D coordinates and converts a SMILES string to MolBlock V2000 for Ketcher."""
    if not smiles or not smiles.strip():
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return ""
        AllChem.Compute2DCoords(mol)
        return Chem.MolToMolBlock(mol)
    except Exception:
        return ""


def mol_output_to_smiles(raw_output: str) -> str:
    """Converts Ketcher output (MolBlock or SMILES) to canonical SMILES."""
    if not raw_output or not raw_output.strip():
        return ""
    if "\n" not in raw_output:
        return raw_output.strip()
    try:
        mol = Chem.MolFromMolBlock(raw_output)
        if mol is not None:
            return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        pass
    return raw_output.strip()


def render_ketcher_editor(calc_mode: str = "search", direct_input_source: str = "single"):
    """Renders the Ketcher 2D molecular editor with synchronization controls."""
    is_direct_list = (calc_mode == "direct" and direct_input_source == "list")
    with st.expander("2D Molecular Editor (Ketcher)", expanded=False):
        if HAS_KETCHER:
            if is_direct_list:
                st.caption("Draw a conformer/structure and click **'Add to Conformer List'** to append it to the direct calculation list:")
            else:
                st.caption("Draw or edit the molecular structure, then click **'Apply Structure to Calculation'** to synchronize it:")

            current_target = st.session_state.get("active_smiles", "CCCC")
            ketcher_key = f"ketcher_canvas_{st.session_state.get('ketcher_version', 0)}"

            molblock_2d = smiles_to_2d_molblock(current_target)
            if molblock_2d:
                ketcher_val = molblock_2d
                mol_format = "MOLFILE"
            else:
                ketcher_val = current_target
                mol_format = "SMILES"

            ketcher_output = st_ketcher(value=ketcher_val, height=440, molecule_format=mol_format, key=ketcher_key)

            if is_direct_list:
                col_k1, col_k2 = st.columns([2.2, 2.8])
                list_label = col_k2.text_input(
                    "Optional label:",
                    placeholder="Optional label (e.g., E_isomer)",
                    key="ketcher_list_label",
                    label_visibility="collapsed"
                )
                btn_add_list = col_k1.button(
                    "Add to Conformer List",
                    icon=":material/playlist_add:",
                    type="primary",
                    key="btn_add_ketcher_to_list"
                )
                if btn_add_list:
                    new_smi = mol_output_to_smiles(ketcher_output) if ketcher_output else current_target
                    if new_smi:
                        lbl_clean = (list_label or "").strip()
                        entry_line = f"{new_smi} {lbl_clean}".strip()
                        st.session_state["pending_direct_smiles_append"] = entry_line
                        st.session_state["active_smiles"] = new_smi
                        st.session_state["last_ketcher_applied"] = new_smi
                        st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
                        st.rerun()
            else:
                col_k1, col_k2 = st.columns([1.8, 3])
                btn_apply_ketcher = col_k1.button(
                    "Apply Structure to Calculation",
                    icon=":material/check:",
                    type="primary",
                    key="btn_apply_ketcher"
                )

                if btn_apply_ketcher:
                    new_smi = mol_output_to_smiles(ketcher_output) if ketcher_output else current_target
                    if new_smi:
                        st.session_state["last_ketcher_applied"] = new_smi
                        st.session_state["active_smiles"] = new_smi
                        st.session_state["pending_example_selection"] = "Custom"
                        st.session_state["prev_selected_example"] = "Custom"
                        st.session_state["ketcher_version"] = st.session_state.get("ketcher_version", 0) + 1
                        st.rerun()
        else:
            st.info("Ketcher module not found. Install it with: pip install streamlit-ketcher")
