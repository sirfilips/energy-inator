import logging
import re
from typing import List, Optional, Tuple, TYPE_CHECKING
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from energyinator.geometry import parse_xyz_coords

if TYPE_CHECKING:
    from energyinator.models import ConformerResult

logger = logging.getLogger("energyinator")


def _is_valid_smiles(smiles: str) -> bool:
    """Checks whether a string parses as a non-empty valid RDKit molecule."""
    s = (smiles or "").strip()
    if not s:
        return False
    try:
        mol = Chem.MolFromSmiles(s)
        return mol is not None and mol.GetNumAtoms() > 0
    except Exception:
        return False


def parse_smiles_list(raw_text: str) -> Tuple[List[Tuple[str, str]], List[Tuple[int, str]]]:
    """Parses a multi-line text containing SMILES strings with optional labels.

    Supported formats per non-empty, non-comment line:
      - SMILES
      - SMILES <whitespace> label
      - SMILES, label | SMILES; label | SMILES | label
      - label: SMILES | label, SMILES

    Returns:
        (valid_entries, invalid_lines) where valid_entries is a list of (smiles, label)
        and invalid_lines is a list of (line_number, raw_line).
    """
    valid_entries: List[Tuple[str, str]] = []
    invalid_lines: List[Tuple[int, str]] = []

    if not raw_text:
        return valid_entries, invalid_lines

    for line_no, raw_line in enumerate(raw_text.splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        parsed_entry: Optional[Tuple[str, str]] = None

        # 1. Exact single token SMILES (no spaces or delimiters)
        if not any(sep in stripped for sep in (" ", "\t", ",", ";", "|")):
            if _is_valid_smiles(stripped):
                parsed_entry = (stripped, "")
            elif ":" in stripped:
                left, right = [p.strip() for p in stripped.split(":", 1)]
                if not _is_valid_smiles(left) and _is_valid_smiles(right):
                    parsed_entry = (right, left)

        # 2. Explicit structured delimiters: |, ;, ,
        if parsed_entry is None:
            for sep in ("|", ";", ","):
                if sep in stripped:
                    left, right = [p.strip() for p in stripped.split(sep, 1)]
                    if _is_valid_smiles(left):
                        parsed_entry = (left, right)
                        break
                    if _is_valid_smiles(right):
                        parsed_entry = (right, left)
                        break

        # 3. Label: SMILES with spaces
        if parsed_entry is None and ":" in stripped:
            left, right = [p.strip() for p in stripped.split(":", 1)]
            if not _is_valid_smiles(left) and _is_valid_smiles(right):
                parsed_entry = (right, left)

        # 4. Whitespace-separated (.smi style: SMILES label)
        if parsed_entry is None:
            parts = re.split(r"\s+", stripped, maxsplit=1)
            if len(parts) == 2:
                left, right = parts[0].strip(), parts[1].strip()
                if _is_valid_smiles(left):
                    parsed_entry = (left, right)
                elif _is_valid_smiles(right):
                    parsed_entry = (right, left)
            elif len(parts) == 1 and _is_valid_smiles(parts[0]):
                parsed_entry = (parts[0], "")

        if parsed_entry is not None:
            valid_entries.append(parsed_entry)
        else:
            invalid_lines.append((line_no, stripped))

    return valid_entries, invalid_lines


def embed_single_conformer(mol: Chem.Mol, random_seed: int = 42) -> int:
    """Generates a single 3D conformer geometry for a molecule with explicit hydrogens."""
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    cid = AllChem.EmbedMolecule(mol, params)
    if cid == -1:
        logger.warning("Single ETKDGv3 embedding failed; retrying with useRandomCoords=True...")
        cid = AllChem.EmbedMolecule(mol, randomSeed=int(random_seed), useRandomCoords=True)
    if cid == -1:
        cid = AllChem.EmbedMolecule(mol)
    if cid == -1:
        raise ValueError("Unable to generate 3D geometry for the provided molecule.")
    return int(cid)


def prepare_molecule(smiles: str) -> Tuple[Chem.Mol, int, int]:
    """Parses a SMILES string, adds explicit hydrogens, and determines formal charge and spin multiplicity."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES or unable to parse molecule: '{smiles}'")

    mol = Chem.AddHs(mol)
    formal_charge = Chem.GetFormalCharge(mol)

    # Calculate spin multiplicity: 2 * S + 1 = total_radicals + 1 (assuming parallel radical spins)
    num_radicals = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    multiplicity = num_radicals + 1

    return mol, formal_charge, multiplicity


def generate_conformers_rdkit(
    mol: Chem.Mol,
    n_conformers: int = 50,
    rmsd_threshold: float = 0.2,
    random_seed: int = 42,
    num_threads: int = 0
) -> List[int]:
    """Generates initial 3D conformers using RDKit's ETKDGv3 algorithm with multithreading.

    Embedding-stage heavy-atom RMSD pruning is disabled (``pruneRmsThresh=-1.0``) so
    polar ``-OH``/``-NH2`` rotamers are preserved for force-field relaxation and subsequent
    all-atom symmetry-aware ``GetBestRMS`` deduplication in ``filter_conformers()``.
    The ``rmsd_threshold`` parameter is retained for API compatibility.
    """
    logger.info(
        f"Generating {n_conformers} conformers with ETKDGv3 algorithm "
        f"(heavy-atom embed pruning disabled; post-FF all-atom RMSD threshold: {rmsd_threshold} Å, seed: {random_seed})..."
    )

    eff_threads = max(0, int(num_threads))
    params = AllChem.ETKDGv3()
    params.pruneRmsThresh = -1.0
    params.randomSeed = int(random_seed)
    params.numThreads = eff_threads

    conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=int(n_conformers), params=params))

    # Fallback to standard EmbedMultipleConfs if ETKDGv3 fails on older/unusual geometries
    if not conf_ids:
        logger.warning("ETKDGv3 failed to generate conformers. Retrying with standard parameters...")
        conf_ids = list(AllChem.EmbedMultipleConfs(
            mol,
            numConfs=int(n_conformers),
            pruneRmsThresh=-1.0,
            randomSeed=int(random_seed),
            useExpTorsionAnglePrefs=True,
            useBasicKnowledge=True,
            numThreads=eff_threads
        ))

    if not conf_ids:
        raise ValueError("Unable to generate 3D conformers for the provided molecule.")

    logger.info(f"Generated {len(conf_ids)} initial conformers.")
    return conf_ids


def optimize_force_field(
    mol: Chem.Mol,
    conf_ids: List[int],
    force_field: str = "mmff94",
    num_threads: int = 0
) -> Tuple[List[Tuple[int, float]], str]:
    """Optimizes all conformers using MMFF94/MMFF94s or UFF.

    Falls back to UFF if MMFF parameters are missing for the molecule.
    Returns:
        List of tuples: (conf_id, ff_energy_kcal_mol)
        Effective force field name used
    """
    ff_choice = force_field.lower().strip()
    effective_ff = ff_choice
    results = []
    eff_threads = max(0, int(num_threads))

    use_mmff = ff_choice in ["mmff94", "mmff94s"]
    mmff_variant = "MMFF94s" if ff_choice == "mmff94s" else "MMFF94"

    if use_mmff:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            logger.info(f"Optimizing conformers with {mmff_variant} force field (multithreaded)...")
            try:
                # Parallel optimization across all conformers
                AllChem.MMFFOptimizeMoleculeConfs(mol, mmffVariant=mmff_variant, numThreads=eff_threads, maxIters=500)
                mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=mmff_variant)
                for cid in conf_ids:
                    ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=cid)
                    if ff is not None:
                        results.append((cid, ff.CalcEnergy()))
                    else:
                        logger.warning(f"Unable to calculate {mmff_variant} energy for conformer {cid}")
            except Exception as e:
                logger.warning(f"Error during {mmff_variant} optimization: {e}. Falling back to UFF.")
                results = []
                use_mmff = False
        else:
            logger.warning(f"Molecule lacks complete parameters for {mmff_variant}. Automatically falling back to UFF.")
            use_mmff = False

    if not use_mmff:
        effective_ff = "uff"
        logger.info("Optimizing conformers with Universal Force Field (UFF) (multithreaded)...")
        AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=eff_threads, maxIters=500)
        for cid in conf_ids:
            try:
                ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
                if ff is not None:
                    results.append((cid, ff.CalcEnergy()))
            except Exception as e:
                logger.warning(f"UFF calculation error for conformer {cid}: {e}")

    return results, effective_ff


def compute_single_ff_energy(
    mol: Chem.Mol,
    conf_id: int = 0,
    force_field: str = "mmff94",
    optimize: bool = True
) -> Tuple[float, str]:
    """Computes (and optionally optimizes) the Force Field energy for a single conformer."""
    ff_choice = force_field.lower().strip()

    if optimize:
        ff_results, effective_ff = optimize_force_field(mol, [conf_id], force_field=ff_choice)
        if ff_results:
            return float(ff_results[0][1]), effective_ff
        return 0.0, effective_ff

    use_mmff = ff_choice in ["mmff94", "mmff94s"]
    mmff_variant = "MMFF94s" if ff_choice == "mmff94s" else "MMFF94"

    if use_mmff and AllChem.MMFFHasAllMoleculeParams(mol):
        try:
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=mmff_variant)
            ff = AllChem.MMFFGetMoleculeForceField(mol, mmff_props, confId=conf_id)
            if ff is not None:
                return float(ff.CalcEnergy()), ff_choice
        except Exception as e:
            logger.warning(f"Single-point {mmff_variant} evaluation error: {e}. Falling back to UFF.")

    try:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)
        if ff is not None:
            return float(ff.CalcEnergy()), "uff"
    except Exception as e:
        logger.warning(f"Single-point UFF evaluation error: {e}")

    return 0.0, "uff"


def filter_conformers(
    mol: Chem.Mol,
    conf_energies: List[Tuple[int, float]],
    rmsd_threshold: float = 0.2,
    energy_window: Optional[float] = 10.0,
    top_n: Optional[int] = None
) -> List[Tuple[int, float, float]]:
    """Filters conformers by Force Field energy window, symmetrical RMSD, and optional top_n cutoff.

    Returns:
        List of tuples: (conf_id, ff_energy, delta_ff_kcalmol)
    """
    if not conf_energies:
        return []

    # Sort ascending by FF energy
    sorted_confs = sorted(conf_energies, key=lambda x: x[1])
    min_ff_energy = sorted_confs[0][1]

    # Step 1: Energy window filtering (discard conformers with high relative strain)
    filtered_by_window = []
    for conf_id, energy in sorted_confs:
        delta_ff = energy - min_ff_energy
        if energy_window is not None and energy_window > 0 and delta_ff > energy_window:
            continue
        filtered_by_window.append((conf_id, energy, delta_ff))

    logger.info(
        f"Conformers within FF energy window of {energy_window} kcal/mol: "
        f"{len(filtered_by_window)} / {len(conf_energies)}"
    )

    # Step 2: RMSD deduplication with molecular symmetry consideration
    unique_confs = []
    ref_ids = []

    for conf_id, energy, delta_ff in filtered_by_window:
        is_unique = True
        for ref_id in ref_ids:
            # GetBestRMS computes RMSD testing all automorphism permutations
            rms = AllChem.GetBestRMS(mol, mol, ref_id, conf_id)
            if rms < rmsd_threshold:
                is_unique = False
                break

        if is_unique:
            unique_confs.append((conf_id, energy, delta_ff))
            ref_ids.append(conf_id)

            if top_n is not None and len(unique_confs) >= top_n:
                logger.info(f"Reached top_n limit ({top_n}) of unique conformers to calculate.")
                break

    logger.info(f"Unique conformers selected for DFT calculation: {len(unique_confs)}")
    return unique_confs


def deduplicate_post_dft(
    base_mol: Chem.Mol,
    conformer_results: List["ConformerResult"],
    rmsd_threshold: float = 0.15
) -> List["ConformerResult"]:
    """Deduplicates conformers after quantum geometry optimization.

    If multiple starting structures collapsed into the same quantum potential energy well
    (RMSD < rmsd_threshold), keeps only the lowest-energy conformer and increments its
    collapsed_count (sampling duplicate counter — distinct from physical degeneracy g_i).
    """
    if rmsd_threshold <= 0 or len(conformer_results) <= 1:
        return conformer_results

    # Sort ascending by DFT energy (Hartree)
    sorted_confs = sorted(conformer_results, key=lambda c: c.dft_energy_hartree if c.dft_energy_hartree is not None else 1e9)

    # Build reference molecule containing conformers
    mol_work = Chem.Mol(base_mol)
    mol_work.RemoveAllConformers()

    valid_confs = []
    for c in sorted_confs:
        if not c.xyz_optimized:
            continue
        coords = parse_xyz_coords(c.xyz_optimized)
        if len(coords) != mol_work.GetNumAtoms():
            continue
        conf = Chem.Conformer(mol_work.GetNumAtoms())
        for idx, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(idx, Point3D(x, y, z))
        cid = mol_work.AddConformer(conf, assignId=True)
        valid_confs.append((c, cid))

    if not valid_confs:
        return conformer_results

    unique_results: List["ConformerResult"] = []
    accepted_cids: List[int] = []

    for c, cid in valid_confs:
        collapsed_match = None
        for ref_conf, ref_cid in zip(unique_results, accepted_cids):
            rms = AllChem.GetBestRMS(mol_work, mol_work, ref_cid, cid)
            if rms < rmsd_threshold:
                collapsed_match = ref_conf
                break

        if collapsed_match is not None:
            collapsed_match.collapsed_count += 1
            logger.info(
                f"Conformer {c.conf_id} collapsed into {collapsed_match.conf_id} "
                f"(RMSD: {rms:.3f} < {rmsd_threshold} Å). Collapsed duplicates: {collapsed_match.collapsed_count}."
            )
        else:
            unique_results.append(c)
            accepted_cids.append(cid)

    logger.info(f"Post-DFT deduplication: {len(unique_results)} unique conformers out of {len(valid_confs)} calculated.")
    return unique_results


def compute_pairwise_rmsd_matrix(
    smiles: str,
    conformer_results: List["ConformerResult"]
) -> Tuple[List[str], List[List[float]]]:
    """Computes the symmetry-aligned pairwise RMSD diversity matrix (all-vs-all) among unique conformers."""
    mol_base = Chem.MolFromSmiles(smiles)
    if mol_base is None:
        return [], []
    mol_work = Chem.AddHs(mol_base)
    mol_work.RemoveAllConformers()

    labels: List[str] = []
    cids: List[int] = []

    for c in conformer_results:
        if not c.xyz_optimized:
            continue
        coords = parse_xyz_coords(c.xyz_optimized)
        if len(coords) != mol_work.GetNumAtoms():
            continue
        conf = Chem.Conformer(mol_work.GetNumAtoms())
        for idx, (x, y, z) in enumerate(coords):
            conf.SetAtomPosition(idx, Point3D(x, y, z))
        cid = mol_work.AddConformer(conf, assignId=True)
        cids.append(cid)
        labels.append(c.display_name)

    n = len(cids)
    if n == 0:
        return [], []

    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            try:
                rms = AllChem.GetBestRMS(mol_work, mol_work, cids[i], cids[j])
            except Exception:
                rms = 0.0
            matrix[i][j] = round(rms, 3)
            matrix[j][i] = round(rms, 3)

    return labels, matrix
