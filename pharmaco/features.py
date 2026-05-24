"""Stage 6 — extract 3D pharmacophore features from the ligands.

For each ligand copy the deposited coordinates are combined with the CCD
reference SMILES: PDB files carry no reliable bond orders, so
``AssignBondOrdersFromTemplate`` re-perceives them. RDKit's feature factory
then maps interaction points (donors, acceptors, aromatics, hydrophobes)
onto the real bound pose.

Features are extracted for *every* ligand copy, each point tagged with
whether its copy lies in the chosen site. The consensus stage uses the
in-site points; the validation stage uses the off-site points as decoys.
"""

import logging
import os

from .config import Config
from .workspace import Workspace

log = logging.getLogger("pharmaco.features")


def _feature_factory(fdef_setting):
    """Build an RDKit chemical-feature factory."""
    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    if fdef_setting in (None, "", "default"):
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    else:
        fdef = fdef_setting
    if not os.path.exists(fdef):
        raise FileNotFoundError(f"Feature definition file not found: {fdef}")
    return ChemicalFeatures.BuildFeatureFactory(fdef)


def _ligand_mol(pdb_path, smiles):
    """Load a ligand from PDB and re-assign bond orders from a SMILES template.

    Returns a sanitised RDKit mol (with the deposited 3D conformer), or
    ``None`` if perception fails (missing atoms, template mismatch, ...).
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    raw = Chem.MolFromPDBFile(pdb_path, sanitize=False, removeHs=True)
    template = Chem.MolFromSmiles(smiles)
    if raw is None or template is None:
        return None
    try:
        mol = AllChem.AssignBondOrdersFromTemplate(template, raw)
        Chem.SanitizeMol(mol)
    except (ValueError, RuntimeError):
        return None
    if mol.GetNumConformers() == 0:
        return None
    return mol


def _extract(inst, universes, ws, aligned, smiles, factory, families):
    """Return the pharmacophore feature points of one ligand copy, or None."""
    pdb_id = inst["pdb_id"]
    if pdb_id not in universes:
        from MDAnalysis import Universe

        universes[pdb_id] = Universe(
            os.path.join(ws.path, aligned[pdb_id]["path"])
        )
    sel = (
        f"resname {inst['resname']} and resid {inst['resid']} "
        f"and segid {inst['segid']}"
    )
    ag = universes[pdb_id].select_atoms(sel)
    if len(ag) == 0:
        return None
    lig_path = os.path.join(
        ws.ligands_dir, f"{pdb_id}_{inst['resname']}_{inst['resid']}.pdb"
    )
    ag.write(lig_path)

    mol = _ligand_mol(lig_path, smiles)
    if mol is None:
        return None

    points = []
    for feat in factory.GetFeaturesForMol(mol):
        family = feat.GetFamily()
        if family not in families:
            continue
        pos = feat.GetPos()
        points.append(
            {
                "family": family,
                "type": feat.GetType(),
                "pos": [round(pos.x, 3), round(pos.y, 3), round(pos.z, 3)],
                "instance_idx": inst["idx"],
                "pdb_id": pdb_id,
                "resname": inst["resname"],
            }
        )
    return points


def run(ws: Workspace, cfg: Config):
    """Collect pharmacophore feature points from every ligand copy."""
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

    sites = ws.require("sites")
    ligand_info = ws.require("curate")["ligands"]
    aligned = ws.require("align")["aligned"]
    site_set = set(sites["site_instances"])

    factory = _feature_factory(cfg.features.fdef)
    families = set(cfg.features.families)

    points = []
    n_site, n_decoy, n_failed = 0, 0, 0
    universes = {}

    for inst in sites["instances"]:
        in_site = inst["idx"] in site_set
        smiles = ligand_info.get(inst["resname"], {}).get("smiles")
        extracted = None
        if smiles:
            extracted = _extract(
                inst, universes, ws, aligned, smiles, factory, families
            )
        if extracted is None:
            log.warning(
                "feature perception failed for %s %s%d — skipped.",
                inst["pdb_id"], inst["resname"], inst["resid"],
            )
            n_failed += 1
            continue
        for p in extracted:
            p["in_site"] = in_site
        points.extend(extracted)
        if in_site:
            n_site += 1
        else:
            n_decoy += 1

    if n_site == 0:
        raise RuntimeError(
            "No site ligand yielded features — bond perception failed for "
            "all copies. Check the curated SMILES."
        )

    families_present = sorted({p["family"] for p in points})
    result = {
        "points": points,
        "n_points": len(points),
        "n_site_ligands": n_site,
        "n_decoy_ligands": n_decoy,
        "n_failed": n_failed,
        "families_present": families_present,
    }
    ws.set("features", result)
    log.info(
        "features: %d point(s); %d site ligand(s), %d off-site, %d failed; "
        "families: %s",
        len(points), n_site, n_decoy, n_failed, ", ".join(families_present),
    )
    return result
