import os
import sys
import json
import argparse
import logging
from energyinator.config import CalculationConfig
from energyinator.conformers import parse_smiles_list
from energyinator.pipeline import run_pipeline

# Ensure console streams never crash with UnicodeEncodeError on Windows cp1252
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            try:
                _stream.reconfigure(errors="replace")
            except Exception:
                pass

# Initialize console logging
logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)


def parse_args():
    parser = argparse.ArgumentParser(
        prog="energyinator",
        description="Energyinator: Framework ibrido per campionamento conformazionale e chimica quantistica (RDKit + Psi4)."
    )
    parser.add_argument(
        "smiles",
        nargs="?",
        default=None,
        help="Stringa SMILES della molecola bersaglio (se omessa, verrà richiesta interattivamente)."
    )
    parser.add_argument(
        "-f", "--input-file",
        type=str,
        default=None,
        help="File contenente lista di stringhe SMILES per elaborazione batch (un SMILES per riga)."
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Calcola direttamente le energie degli SMILES/conformeri specifici forniti senza ricerca conformazionale esplorativa."
    )
    parser.add_argument(
        "--direct-list-file",
        type=str,
        default=None,
        help="File JSON o testo (.smi/.txt) contenente conformeri specifici (SMILES ed etichette opzionali) da valutare in modalità diretta."
    )
    parser.add_argument(
        "--no-ff-opt",
        action="store_true",
        help="In modalità diretta, salta il pre-rilassamento con Force Field (esegue solo embedding 3D iniziale)."
    )
    parser.add_argument(
        "-n", "--n-conformers",
        type=int,
        default=50,
        help="Numero di conformeri iniziali da generare con ETKDG (default: 50)."
    )
    parser.add_argument(
        "-r", "--rmsd-threshold",
        type=float,
        default=0.2,
        help="Soglia RMSD (in Å) per il filtraggio classico dei duplicati (default: 0.2)."
    )
    parser.add_argument(
        "--post-dft-rmsd",
        type=float,
        default=0.15,
        help="Soglia RMSD (in Å) post-DFT per deduplicare conformeri collassati (default: 0.15)."
    )
    parser.add_argument(
        "--ff",
        type=str,
        choices=["mmff94", "mmff94s", "uff"],
        default="mmff94",
        help="Campo di forze classico per il pre-rilassamento (default: mmff94)."
    )
    parser.add_argument(
        "-w", "--energy-window",
        type=float,
        default=10.0,
        help="Finestra energetica FF in kcal/mol: scarta conformeri ad alta tensione prima di Psi4 (default: 10.0, 0 per disattivare)."
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Numero massimo di conformeri unici da calcolare con Psi4 (default: calcola tutti quelli entro la finestra)."
    )
    parser.add_argument(
        "--use-xtb",
        action="store_true",
        help="Abilita il tier intermedio semiempirico GFN-xTB prima dei calcoli ab initio DFT."
    )
    parser.add_argument(
        "--xtb-method",
        type=str,
        default="gfn2",
        choices=["gfn2", "gfn1", "gfnff"],
        help="Metodo semiempirico xTB (default: gfn2; opzioni: gfn1, gfnff)."
    )
    parser.add_argument(
        "--xtb-sp",
        action="store_true",
        help="Esegue solo Single-Point con xTB invece dell'ottimizzazione di geometria."
    )
    parser.add_argument(
        "--xtb-window",
        type=float,
        default=6.0,
        help="Finestra energetica xTB in kcal/mol per filtrare i conformeri prima di Psi4 (default: 6.0)."
    )
    parser.add_argument(
        "--xtb-top-n",
        type=int,
        default=None,
        help="Numero massimo di conformeri xTB da inviare a Psi4."
    )
    parser.add_argument(
        "-m", "--method",
        type=str,
        default="b3lyp",
        help="Metodo quantomeccanico DFT / ab-initio per Psi4 (default: b3lyp; opzioni: wb97x-d, pbe, etc.)."
    )
    parser.add_argument(
        "-b", "--basis",
        type=str,
        default="6-31G(d)",
        help="Basis set per i calcoli quantistici Psi4 (default: 6-31G(d))."
    )
    parser.add_argument(
        "--solvent",
        type=str,
        default=None,
        help="Solvente implicito (modello PCM, es. water, chloroform, dmso, methanol, toluene)."
    )
    parser.add_argument(
        "--frequencies",
        action="store_true",
        help="Calcola frequenze vibrazionali e correzioni termiche (Gibbs, ZPVE, Entropia) sul ground state."
    )
    parser.add_argument(
        "-t", "--threads",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help=f"Numero di thread CPU per calcoli paralleli (default: {min(8, os.cpu_count() or 4)})."
    )
    parser.add_argument(
        "--memory",
        type=str,
        default="8 GB",
        help="Memoria RAM massima allocata a Psi4 (default: '8 GB')."
    )
    parser.add_argument(
        "--sp-only",
        action="store_true",
        help="Esegue solo calcolo Single Point invece dell'ottimizzazione completa di geometria."
    )
    parser.add_argument(
        "--charge",
        type=int,
        default=None,
        help="Forza una specifica carica formale (se non specificata, calcolata automaticamente da RDKit)."
    )
    parser.add_argument(
        "--multiplicity",
        type=int,
        default=None,
        help="Forza una specifica molteplicità di spin (se non specificata, calcolata automaticamente)."
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=298.15,
        help="Temperatura in Kelvin per la distribuzione di Boltzmann (default: 298.15 K)."
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default=None,
        help="Directory personalizzata dove salvare i file generati."
    )
    return parser.parse_args()


def print_summary(res):
    print("\n" + "=" * 65)
    if getattr(res, "calculation_mode", "search") == "direct":
        print(f"RISULTATI CALCOLO ENERGETICO DIRETTO ({res.calculated_dft} conformeri)")
    else:
        print(f"RISULTATI OTTIMIZZAZIONE QUANTISTICA PER: {res.smiles}")
    print("=" * 65)
    print(f"Stato: Carica = {res.formal_charge}, Molteplicità = {res.spin_multiplicity}")
    print(f"Livello teorico: {res.method.upper()} / {res.basis}")
    if res.solvent:
        print(f"Solvatazione (PCM): {res.solvent.capitalize()}")
    print(f"Campo di forza: {res.force_field.upper()}")
    if getattr(res, "calculation_mode", "search") == "direct":
        print(f"Conformeri richiesti: {res.total_generated} | Calcolati DFT: {res.calculated_dft}")
        print("-" * 65)
        for c in res.conformers:
            d_e_txt = f" | Delta E = {c.delta_dft_kcalmol:.2f} kcal/mol" if c.delta_dft_kcalmol is not None else ""
            pop_txt = f" | Pop = {c.boltzmann_pop:.1f}%" if c.boltzmann_pop is not None else ""
            print(f"  {c.display_name} ({c.smiles or res.smiles}): {c.dft_energy_hartree:.6f} Eh ({c.dft_energy_kcalmol:.2f} kcal/mol){d_e_txt}{pop_txt}")
    else:
        print(f"Conformeri generati: {res.total_generated} | Filtrati FF: {res.unique_ff} | Calcolati DFT: {res.calculated_dft} | Unici DFT: {res.unique_dft}")
    print("-" * 65)
    print(f"Energia MINIMA (Minimo globale):  {res.min_energy_hartree:.6f} Hartree")
    print(f"                             --> {res.min_energy_kcalmol:.2f} kcal/mol")
    print(f"                             --> {res.min_energy_ev:.2f} eV")
    print(f"Geometria minima salvata in:      {res.best_output_path}")
    print("-" * 65)
    print(f"Energia MASSIMA:                 {res.max_energy_hartree:.6f} Hartree")
    print(f"                             --> {res.max_energy_kcalmol:.2f} kcal/mol")
    print(f"                             --> {res.max_energy_ev:.2f} eV")
    print(f"Delta E max-min:                 {res.max_energy_kcalmol - res.min_energy_kcalmol:.2f} kcal/mol")
    print("-" * 65)
    if res.excel_path:
        print(f"Tabella completa Excel:          {res.excel_path}")
    print(f"Tempo totale impiegato:          {res.elapsed_time:.2f} secondi")
    print("=" * 65 + "\n")


def _load_direct_entries_from_file(filepath: str):
    """Loads direct-mode SMILES/label entries from a JSON or text (.smi/.txt) file."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File '{filepath}' non trovato.")
    if filepath.lower().endswith(".json"):
        with open(filepath, "r", encoding="utf-8") as f:
            raw = json.load(f)
        entries = []
        for item in raw:
            if isinstance(item, dict) and item.get("smiles"):
                entries.append((str(item["smiles"]).strip(), str(item.get("label", "")).strip()))
            elif isinstance(item, str) and item.strip():
                entries.append((item.strip(), ""))
        return entries, []
    with open(filepath, "r", encoding="utf-8") as f:
        return parse_smiles_list(f.read())


def main():
    args = parse_args()

    # Direct Conformer Energy mode (single SMILES or explicit list of conformers)
    if args.direct or args.direct_list_file:
        smiles_list = []
        labels_list = []

        source_file = args.direct_list_file or args.input_file
        if source_file:
            try:
                valid_entries, invalid_lines = _load_direct_entries_from_file(source_file)
            except Exception as e:
                print(f"Errore lettura lista conformeri: {e}")
                sys.exit(1)
            if invalid_lines:
                print(f"Attenzione: {len(invalid_lines)} righe non valide ignorate nella lista.")
            smiles_list = [s for s, _ in valid_entries]
            labels_list = [l for _, l in valid_entries]
        else:
            smiles = args.smiles
            if not smiles:
                smiles = input("Inserisci il codice SMILES del conformero: ").strip()
            if smiles:
                smiles_list = [smiles]
                labels_list = [""]

        if not smiles_list:
            print("Errore: Nessuno SMILES valido fornito per il calcolo diretto.")
            sys.exit(1)

        config = CalculationConfig(
            smiles=smiles_list[0],
            calculation_mode="direct",
            target_smiles_list=smiles_list,
            target_labels=labels_list,
            pre_optimize_ff=not args.no_ff_opt,
            force_field=args.ff,
            use_xtb=args.use_xtb,
            xtb_method=args.xtb_method,
            xtb_opt=not args.xtb_sp,
            psi4_memory=args.memory,
            psi4_threads=args.threads,
            psi4_method=args.method,
            psi4_basis=args.basis,
            sp_only=args.sp_only,
            solvent=args.solvent,
            calc_frequencies=args.frequencies,
            charge=args.charge,
            multiplicity=args.multiplicity,
            temperature_k=args.temp,
            output_dir=args.output_dir
        )
        try:
            res = run_pipeline(config)
            print_summary(res)
        except Exception as e:
            print(f"\nErrore durante il calcolo diretto: {e}")
            sys.exit(1)
        return
    
    # Process batch file if specified
    if args.input_file:
        if not os.path.isfile(args.input_file):
            print(f"Errore: File '{args.input_file}' non trovato.")
            sys.exit(1)
        with open(args.input_file, "r", encoding="utf-8") as f:
            smiles_list = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        
        print(f"Avvio elaborazione batch per {len(smiles_list)} molecole...")
        for idx, smi in enumerate(smiles_list, 1):
            print(f"\n[{idx}/{len(smiles_list)}] Elaborazione SMILES: {smi}")
            config = CalculationConfig(
                smiles=smi,
                n_conformers=args.n_conformers,
                rmsd_threshold=args.rmsd_threshold,
                post_dft_rmsd=args.post_dft_rmsd,
                force_field=args.ff,
                ff_energy_window=args.energy_window if args.energy_window > 0 else None,
                top_n=args.top_n,
                use_xtb=args.use_xtb,
                xtb_method=args.xtb_method,
                xtb_opt=not args.xtb_sp,
                xtb_energy_window=args.xtb_window if args.xtb_window > 0 else None,
                xtb_top_n=args.xtb_top_n,
                psi4_memory=args.memory,
                psi4_threads=args.threads,
                psi4_method=args.method,
                psi4_basis=args.basis,
                sp_only=args.sp_only,
                solvent=args.solvent,
                calc_frequencies=args.frequencies,
                charge=args.charge,
                multiplicity=args.multiplicity,
                temperature_k=args.temp,
                output_dir=args.output_dir
            )
            try:
                res = run_pipeline(config)
                print_summary(res)
            except Exception as e:
                print(f"Errore durante l'elaborazione di {smi}: {e}")
        return

    # Single molecule run
    smiles = args.smiles
    if not smiles:
        smiles = input("Inserisci il codice SMILES della molecola: ").strip()
        if not smiles:
            print("Errore: Nessun codice SMILES fornito.")
            sys.exit(1)

    config = CalculationConfig(
        smiles=smiles,
        n_conformers=args.n_conformers,
        rmsd_threshold=args.rmsd_threshold,
        post_dft_rmsd=args.post_dft_rmsd,
        force_field=args.ff,
        ff_energy_window=args.energy_window if args.energy_window > 0 else None,
        top_n=args.top_n,
        use_xtb=args.use_xtb,
        xtb_method=args.xtb_method,
        xtb_opt=not args.xtb_sp,
        xtb_energy_window=args.xtb_window if args.xtb_window > 0 else None,
        xtb_top_n=args.xtb_top_n,
        psi4_memory=args.memory,
        psi4_threads=args.threads,
        psi4_method=args.method,
        psi4_basis=args.basis,
        sp_only=args.sp_only,
        solvent=args.solvent,
        calc_frequencies=args.frequencies,
        charge=args.charge,
        multiplicity=args.multiplicity,
        temperature_k=args.temp,
        output_dir=args.output_dir
    )

    try:
        res = run_pipeline(config)
        print_summary(res)
    except Exception as e:
        print(f"\nErrore durante il calcolo: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
