"""Stage 5 — separate binding sites by clustering ligand positions.

Ligands of the same protein can occupy different pockets (orthosteric vs.
allosteric). With every structure now in one frame, each ligand copy is
reduced to its centroid and DBSCAN groups the centroids into spatial
clusters — one cluster per pocket. The pipeline then keeps a single
cluster for the pharmacophore.

Note: this is purely geometric. Which cluster is "the" binding site is a
biological judgement; 'auto' picks the cluster nearest the reference
structure's own ligand, otherwise set ``sites.target_site`` explicitly.
"""

import logging
import os

import numpy as np

from .config import Config
from .workspace import Workspace

log = logging.getLogger("pharmaco.sites")


def _collect_instances(ws, ligand_codes):
    """Return one record per ligand copy across all aligned structures."""
    import MDAnalysis as mda
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

    aligned = ws.require("align")["aligned"]
    selection = "resname " + " ".join(ligand_codes)
    instances = []

    for pdb_id, meta in aligned.items():
        if meta.get("status") == "skipped":
            continue
        u = mda.Universe(os.path.join(ws.path, meta["path"]))
        ligands = u.select_atoms(selection)
        for res in ligands.residues:
            centroid = res.atoms.center_of_geometry()
            instances.append(
                {
                    "idx": len(instances),
                    "pdb_id": pdb_id,
                    "resname": res.resname,
                    "segid": str(res.segid),
                    "resid": int(res.resid),
                    "n_atoms": len(res.atoms),
                    "centroid": [round(float(c), 3) for c in centroid],
                }
            )
    return instances


def _select_target(instances, labels, reference, configured):
    """Choose which DBSCAN cluster becomes the pharmacophore site."""
    valid = sorted({int(l) for l in labels if l != -1})
    if not valid:
        raise RuntimeError(
            "DBSCAN found no ligand cluster — every ligand copy was treated "
            "as noise. Increase sites.dbscan_eps or check the alignment."
        )

    if configured != "auto":
        target = int(configured)
        if target not in valid:
            raise ValueError(f"target_site {target} is not a valid cluster.")
        return target

    # auto: prefer the cluster that the reference structure's ligand sits in.
    for inst, label in zip(instances, labels):
        if inst["pdb_id"] == reference and label != -1:
            log.info("auto-selected site from reference ligand in %s.", reference)
            return int(label)

    # fall back to the most populated cluster.
    counts = {c: int(np.sum(labels == c)) for c in valid}
    target = max(counts, key=counts.get)
    log.info("auto-selected the largest cluster (%d copies).", counts[target])
    return target


def run(ws: Workspace, cfg: Config):
    """Cluster ligand centroids and record the chosen binding site."""
    from sklearn.cluster import DBSCAN

    ligand_codes = list(ws.require("curate")["ligands"].keys())
    reference = ws.require("align")["reference"]

    instances = _collect_instances(ws, ligand_codes)
    if not instances:
        raise RuntimeError("No ligand copies found in the aligned structures.")
    if len(instances) == 1:
        log.warning("Only one ligand copy — clustering is trivial.")

    coords = np.array([i["centroid"] for i in instances])
    labels = DBSCAN(
        eps=cfg.sites.dbscan_eps,
        min_samples=cfg.sites.dbscan_min_samples,
    ).fit_predict(coords)

    target = _select_target(instances, labels, reference, cfg.sites.target_site)

    clusters = {}
    for inst, label in zip(instances, labels):
        inst["cluster"] = int(label)
        clusters.setdefault(int(label), []).append(inst["idx"])

    site_instances = clusters.get(target, [])
    log.info(
        "sites: %d cluster(s); site %d holds %d ligand copy(ies).",
        len([c for c in clusters if c != -1]),
        target,
        len(site_instances),
    )

    result = {
        "instances": instances,
        "n_clusters": len([c for c in clusters if c != -1]),
        "cluster_sizes": {str(c): len(v) for c, v in clusters.items()},
        "target_cluster": target,
        "site_instances": site_instances,
    }
    ws.set("sites", result)
    return result
