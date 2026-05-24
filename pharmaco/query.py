"""Stage 1 — query the RCSB PDB for candidate structures.

Uses the RCSB *Search API* (via biotite) to find structures. The Search API
only returns identifiers; per-structure metadata (resolution, ligands) is
gathered later from the Data API in the fetch stage.
"""

import logging

from .config import Config
from .workspace import Workspace

log = logging.getLogger("pharmaco.query")


def _search_by_uniprot(uniprot, cfg: Config):
    """Return PDB entry IDs for ``uniprot`` matching the quality filters."""
    from biotite.database.rcsb import FieldQuery, search

    q = (
        FieldQuery(
            "rcsb_polymer_entity_container_identifiers."
            "reference_sequence_identifiers.database_accession",
            exact_match=uniprot,
        )
        & FieldQuery(
            "rcsb_polymer_entity_container_identifiers."
            "reference_sequence_identifiers.database_name",
            exact_match="UniProt",
        )
        & FieldQuery("exptl.method", exact_match=cfg.query.experimental_method)
        & FieldQuery(
            "rcsb_entry_info.resolution_combined",
            less_or_equal=cfg.query.max_resolution,
        )
        & FieldQuery(
            "chem_comp.formula_weight", greater=cfg.query.min_ligand_mw
        )
    )
    # `chem_comp.*` is a chemical attribute; restricting return_type to
    # "entry" still yields the parent entries that contain such a ligand.
    return sorted(set(search(q, return_type="entry")))


def run(ws: Workspace, cfg: Config):
    """Populate ``ws.manifest['query']`` with the candidate PDB id list."""
    target = ws.require("target")
    uniprot = target.get("uniprot")
    pdb_ids = list(target.get("pdb_ids") or [])

    if pdb_ids:
        log.info("Using %d explicitly supplied PDB id(s).", len(pdb_ids))
        source = "explicit"
    elif uniprot:
        log.info("Searching RCSB for UniProt %s ...", uniprot)
        pdb_ids = _search_by_uniprot(uniprot, cfg)
        source = "uniprot-search"
        log.info("RCSB returned %d candidate structure(s).", len(pdb_ids))
    else:
        raise ValueError("target needs either a UniProt id or a PDB id list.")

    pdb_ids = [p.upper() for p in pdb_ids]
    truncated = False
    if len(pdb_ids) > cfg.query.max_structures:
        log.warning(
            "Truncating %d structures to max_structures=%d.",
            len(pdb_ids),
            cfg.query.max_structures,
        )
        pdb_ids = pdb_ids[: cfg.query.max_structures]
        truncated = True

    if not pdb_ids:
        raise RuntimeError("No structures matched the query filters.")

    result = {
        "source": source,
        "pdb_ids": pdb_ids,
        "n_candidates": len(pdb_ids),
        "truncated": truncated,
    }
    ws.set("query", result)
    log.info("query: %d structure(s) selected.", len(pdb_ids))
    return result
