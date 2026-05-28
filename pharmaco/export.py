"""Stage 9 — write the consensus pharmacophore in several formats.

Five artifacts are produced:
  * ``pharmacophore.json``        — plain, inspectable feature list
  * ``pharmacophore.pml``         — LigandScout-style pharmacophore XML
  * ``pharmacophore_pharm3d.pkl`` — pickled RDKit ``Pharmacophore`` object
  * ``view_pharmacophore.pml``    — PyMOL script — features in context of
                                    the reference protein and its pocket
  * ``reference.pdb``             — copy of the aligned reference structure,
                                    loaded by the PyMOL script
"""

import json
import logging
import os
import pickle
import shutil

from .config import Config
from .data import FAMILY_CODE, FAMILY_COLOR
from .workspace import Workspace

log = logging.getLogger("pharmaco.export")


def _write_json(features, meta, path):
    payload = {"meta": meta, "features": features}
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)


def _write_ligandscout(features, name, path):
    """Write a LigandScout-style pharmacophore XML.

    Directional features (donors/acceptors) are emitted as plain points:
    a ligand-ensemble consensus has no single bond vector, so only the
    interaction-point position is retained.
    """
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<pharmacophore name="{name}" pharmacophoreType="LIGAND_SCOUT">',
    ]
    for i, f in enumerate(features):
        code = FAMILY_CODE.get(f["family"], "H")
        lines.append(
            f'  <point name="{code}" featureId="{code.lower()}_{i}" '
            f'optional="false" disabled="false" weight="1.000" id="feature{i}">'
        )
        lines.append(
            f'    <position x3="{f["x"]:.4f}" y3="{f["y"]:.4f}" '
            f'z3="{f["z"]:.4f}" tolerance="{f["radius"]:.4f}"/>'
        )
        lines.append("  </point>")
    lines.append("</pharmacophore>")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_pharm3d(features, path):
    """Pickle an RDKit ``Pharmacophore`` built from the consensus features."""
    from rdkit.Chem import ChemicalFeatures
    from rdkit.Chem.Pharm3D import Pharmacophore
    from rdkit.Geometry import Point3D

    # FreeChemicalFeature(family, type, location). Mol-side feature factory
    # reports family="Acceptor" etc., so the pharmacophore must use the
    # same family names — the short code goes in the type slot.
    feats = [
        ChemicalFeatures.FreeChemicalFeature(
            f["family"],
            FAMILY_CODE.get(f["family"], "H"),
            Point3D(f["x"], f["y"], f["z"]),
        )
        for f in features
    ]
    pcophore = Pharmacophore.Pharmacophore(feats)
    with open(path, "wb") as fh:
        pickle.dump(pcophore, fh)


def _write_pymol(features, path, reference_basename=None):
    """Write a PyMOL command script showing features in the pocket context.

    If ``reference_basename`` is given, the script also loads that protein
    (sitting next to it in the output directory), draws it as cartoon, and
    highlights the binding-site residues — letting PyMOL compute the
    pocket from "any protein residue within 5 Å of a feature sphere".
    """
    lines = [
        "# pharmaco consensus pharmacophore",
        "# open with: pymol view_pharmacophore.pml",
        "bg_color white",
    ]
    if reference_basename:
        lines += [
            f"load {reference_basename}, ref",
            "hide everything, ref",
            "show cartoon, ref",
            "color grey80, ref",
        ]
    for i, f in enumerate(features):
        code = FAMILY_CODE.get(f["family"], "H")
        color = FAMILY_COLOR.get(f["family"], "grey")
        obj = f"phar_{code}_{i}"
        lines.append(
            f"pseudoatom {obj}, pos=[{f['x']:.3f}, {f['y']:.3f}, "
            f"{f['z']:.3f}], vdw={f['radius']:.3f}, color={color}, "
            f"label={code}"
        )
    lines += [
        "show spheres, phar_*",
        "set sphere_scale, 1.0, phar_*",
        "set sphere_transparency, 0.4, phar_*",
    ]
    if reference_basename:
        lines += [
            "select pocket, byres (ref and polymer within 5 of phar_*)",
            "show sticks, pocket and (not name N+C+O or resn PRO)",
            "color cyan, pocket and elem C",
            "hide sticks, hydro",
        ]
    lines += [
        "set label_size, 14",
        "zoom phar_*, 5",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def run(ws: Workspace, cfg: Config):
    """Export the consensus pharmacophore in all four formats."""
    consensus = ws.require("consensus")
    features = consensus["features"]
    target = ws.get("target", {})

    name = "pharmaco_" + (target.get("uniprot") or "consensus")
    meta = {
        "name": name,
        "uniprot": target.get("uniprot"),
        "n_features": len(features),
        "n_site_ligands": consensus["n_ligands"],
        "reference_structure": ws.get("align", {}).get("reference"),
        "consensus_method": consensus["method"],
    }
    val = ws.get("validate")
    if val:
        meta["validation"] = {
            "loo_mean_recovery": val.get("loo_mean_recovery"),
            "discrimination": val.get("discrimination"),
            "external_discrimination": val.get("external_discrimination"),
            "verdict": val.get("verdict"),
        }

    out = ws.output_dir
    paths = {
        "json": os.path.join(out, "pharmacophore.json"),
        "ligandscout_pml": os.path.join(out, "pharmacophore.pml"),
        "rdkit_pharm3d": os.path.join(out, "pharmacophore_pharm3d.pkl"),
        "pymol": os.path.join(out, "view_pharmacophore.pml"),
    }

    # Drop a copy of the reference structure next to the PyMOL script so
    # the script's `load reference.pdb` resolves wherever the user runs it.
    ref_basename = None
    reference = ws.get("align", {}).get("reference")
    if reference:
        src = ws.get("align")["aligned"].get(reference, {}).get("path")
        if src:
            ref_dest = os.path.join(out, "reference.pdb")
            shutil.copyfile(os.path.join(ws.path, src), ref_dest)
            paths["reference"] = ref_dest
            ref_basename = "reference.pdb"

    _write_json(features, meta, paths["json"])
    _write_ligandscout(features, name, paths["ligandscout_pml"])
    _write_pymol(features, paths["pymol"], reference_basename=ref_basename)
    try:
        _write_pharm3d(features, paths["rdkit_pharm3d"])
    except Exception as exc:  # non-fatal: the other three still land
        log.warning("RDKit Pharm3D export failed: %s", exc)
        paths.pop("rdkit_pharm3d")

    rel = {k: os.path.relpath(v, ws.path) for k, v in paths.items()}
    ws.set("export", {"files": rel})
    log.info("export: wrote %d file(s) to %s", len(rel), out)
    for k, v in rel.items():
        log.info("  %-16s %s", k, v)
    return {"files": rel}
