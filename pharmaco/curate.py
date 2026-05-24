"""Stage 3 — decide which HET groups are genuine drug-like ligands.

A ``formula_weight > 100 Da`` search filter is weak: it admits buffers,
sugars and polyatomic ions. This stage collects every HET code present in
the downloaded structures, drops known crystallisation artifacts, then
confirms the rest against the wwPDB Chemical Component Dictionary (CCD) for
mass, component type and a reference SMILES used later for bond perception.
"""

import logging
import os

from .config import Config
from .data import NON_LIGAND_CODES
from .workspace import Workspace, http_get_json

log = logging.getLogger("pharmaco.curate")

_CHEMCOMP_API = "https://data.rcsb.org/rest/v1/core/chemcomp/{}"


def _het_codes(pdb_path):
    """Return the set of HETATM residue codes found in a PDB file."""
    codes = set()
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("HETATM"):
                code = line[17:20].strip()
                if code:
                    codes.add(code)
    return codes


def _ci_get(mapping, *keys):
    """Case-insensitive lookup of the first matching key in ``mapping``."""
    lowered = {k.lower(): v for k, v in mapping.items()}
    for key in keys:
        if key.lower() in lowered:
            return lowered[key.lower()]
    return None


def chemcomp_info(code):
    """Return ``{mw, smiles, type, heavy_atoms, name}`` for a CCD code."""
    data = http_get_json(_CHEMCOMP_API.format(code))
    if not data:
        return None
    chem = data.get("chem_comp", {})
    desc = data.get("rcsb_chem_comp_descriptor", {})
    info = data.get("rcsb_chem_comp_info", {})
    smiles = _ci_get(desc, "SMILES_stereo", "SMILES")
    return {
        "mw": chem.get("formula_weight"),
        "type": (chem.get("type") or "").upper(),
        "name": chem.get("name"),
        "smiles": smiles,
        "heavy_atoms": info.get("atom_count_heavy"),
    }


def run(ws: Workspace, cfg: Config):
    """Classify HET codes into accepted ligands and rejected artifacts."""
    structures = ws.require("fetch")["structures"]

    # Collect every HET code and how many structures it appears in.
    occurrence = {}
    for pdb_id, meta in structures.items():
        path = os.path.join(ws.path, meta["path"])
        for code in _het_codes(path):
            occurrence.setdefault(code, set()).add(pdb_id)

    ligands, rejected = {}, {}
    for code, entries in sorted(occurrence.items()):
        if code in NON_LIGAND_CODES:
            rejected[code] = "known artifact / ion / solvent"
            continue
        info = chemcomp_info(code)
        if info is None:
            rejected[code] = "no CCD record"
            continue
        mw = info["mw"]
        if mw is None or mw < cfg.curation.min_ligand_mw:
            rejected[code] = f"mass {mw} Da below {cfg.curation.min_ligand_mw}"
            continue
        heavy = info["heavy_atoms"]
        if heavy is not None and heavy < cfg.curation.min_heavy_atoms:
            rejected[code] = f"{heavy} heavy atoms below {cfg.curation.min_heavy_atoms}"
            continue
        if "NON-POLYMER" not in info["type"] and info["type"]:
            rejected[code] = f"component type {info['type']!r}"
            continue
        if not info["smiles"]:
            rejected[code] = "no reference SMILES in CCD"
            continue
        ligands[code] = {
            "mw": mw,
            "name": info["name"],
            "smiles": info["smiles"],
            "heavy_atoms": heavy,
            "n_structures": len(entries),
        }
        log.info("ligand %s — %s (%.1f Da, %d struct.)", code,
                 info["name"], mw, len(entries))

    if not ligands:
        raise RuntimeError(
            "No drug-like ligands survived curation. Loosen curation "
            "filters or check the target."
        )

    for code, reason in rejected.items():
        log.debug("rejected %s: %s", code, reason)

    result = {"ligands": ligands, "rejected": rejected}
    ws.set("curate", result)
    log.info(
        "curate: %d ligand code(s) accepted, %d rejected.",
        len(ligands),
        len(rejected),
    )
    return result
