"""Virtual screening against a built consensus pharmacophore.

Post-pipeline: take a model that ``export`` produced and a compound
library (SDF / SMI / CSV) and rank the molecules by how well they fit.

For each molecule a 3D conformer is generated and asked to embed
satisfying the pharmacophore's pairwise distance bounds (RDKit Pharm3D).
A successful embed is then Kabsch-aligned onto the reference pharmacophore
feature positions and the matched-feature RMSD is reported.

Why we override the per-feature radii here:
the consensus radius reflects the *spread of the cluster of ligand-derived
points* that made the feature — not the screening tolerance. Summing two
radii for a pairwise distance bound (~3–5 Å) makes the constraints almost
trivially satisfiable. ``--tolerance`` sets a single, tighter per-feature
tolerance (default 1.5 Å) used only for the screening bounds; the actual
feature positions are unchanged.

Scoring:
  * **embed succeeded**       — score in [0.5, 1.0], scaled by family
                                coverage and the fit RMSD.
  * **all families present, no embed** — score = 0.3 × coverage.
  * **some families missing** — score = 0.1 × coverage.
"""

import csv
import json
import logging
import os
import time

import numpy as np

from .align import _kabsch
from .config import Config
from .data import FAMILY_CODE

log = logging.getLogger("pharmaco.screen")


# ----------------------------------------------------------------- model load
def load_model(workdir=None, model_path=None):
    """Load a consensus feature list from a workdir or a model JSON file."""
    if model_path:
        path = model_path
    elif workdir:
        path = os.path.join(workdir, "output", "pharmacophore.json")
    else:
        raise ValueError("Provide --workdir or --model.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pharmacophore model not found: {path}")
    with open(path) as fh:
        data = json.load(fh)
    return data.get("features", []), data.get("meta", {})


# ----------------------------------------------------------------- pharm3d
def _build_pcophore(features, tolerance):
    """Build an RDKit ``Pharmacophore`` with bounds derived from ``tolerance``.

    ``tolerance`` is the per-feature screening slack in Å (sums to give a
    pairwise distance bound of ``d ± 2·tolerance``).
    """
    from rdkit.Chem import ChemicalFeatures
    from rdkit.Chem.Pharm3D import Pharmacophore
    from rdkit.Geometry import Point3D

    # FreeChemicalFeature(family, type, location). Mol-side feature factory
    # reports family="Acceptor" etc., so the pharmacophore must use the
    # same family names; the short code goes in the type slot.
    feats = [
        ChemicalFeatures.FreeChemicalFeature(
            f["family"],
            FAMILY_CODE.get(f["family"], "H"),
            Point3D(f["x"], f["y"], f["z"]),
        )
        for f in features
    ]
    pcophore = Pharmacophore.Pharmacophore(feats)
    for i, fi in enumerate(features):
        for j in range(i + 1, len(features)):
            fj = features[j]
            d = float(
                np.linalg.norm(
                    np.array([fi["x"], fi["y"], fi["z"]])
                    - np.array([fj["x"], fj["y"], fj["z"]])
                )
            )
            pcophore.setLowerBound(i, j, max(0.0, d - 2 * tolerance))
            pcophore.setUpperBound(i, j, d + 2 * tolerance)
    return pcophore


# ----------------------------------------------------------------- library IO
def read_library(path):
    """Yield ``(mol, name)`` pairs from an SDF, SMI, or CSV file."""
    from rdkit import Chem

    ext = os.path.splitext(path)[1].lower()
    if ext == ".sdf":
        for mol in Chem.SDMolSupplier(path, removeHs=False):
            if mol is None:
                continue
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else None
            yield mol, name
    elif ext in (".smi", ".smiles", ".txt"):
        with open(path) as fh:
            for line in fh:
                parts = line.strip().split(None, 1)
                if not parts:
                    continue
                mol = Chem.MolFromSmiles(parts[0])
                if mol is not None:
                    yield mol, parts[1] if len(parts) > 1 else None
    elif ext == ".csv":
        with open(path) as fh:
            reader = csv.DictReader(fh)
            smi_key = name_key = None
            for row in reader:
                if smi_key is None:
                    smi_key = next(
                        (k for k in row if k.lower() in ("smiles", "canonical_smiles")),
                        None,
                    )
                    name_key = next(
                        (k for k in row if k.lower() in ("name", "id", "chembl_id")),
                        None,
                    )
                    if smi_key is None:
                        raise ValueError("CSV needs a 'smiles' column.")
                mol = Chem.MolFromSmiles(row[smi_key]) if row.get(smi_key) else None
                if mol is not None:
                    yield mol, row.get(name_key) if name_key else None
    else:
        raise ValueError(f"Unsupported library extension: {ext}")


# ----------------------------------------------------------------- scoring
def _family_coverage(mol, factory, families_needed):
    """Fraction of ``families_needed`` whose family appears in the molecule."""
    feats_present = {f.GetFamily() for f in factory.GetFeaturesForMol(mol)}
    return sum(1 for fam in families_needed if fam in feats_present) / len(families_needed)


def _aligned_rmsd(embedding, atom_match, pcophore):
    """Kabsch-align matched feature centroids onto the pharmacophore and
    return the residual RMSD — frame-invariant, unlike raw distances."""
    conf = embedding.GetConformer()
    mol_pts = np.array(
        [
            np.mean(
                [list(conf.GetAtomPosition(int(j))) for j in ids], axis=0
            )
            for ids in atom_match
        ]
    )
    pca_pts = np.array(
        [
            [pcophore.getFeature(i).GetPos().x,
             pcophore.getFeature(i).GetPos().y,
             pcophore.getFeature(i).GetPos().z]
            for i in range(len(atom_match))
        ]
    )
    if len(mol_pts) < 2:
        return 0.0
    R, mc, rc = _kabsch(mol_pts, pca_pts)
    moved = (R @ (mol_pts - mc).T).T + rc
    return float(np.sqrt(((moved - pca_pts) ** 2).sum(axis=1).mean()))


def _try_embed(mol, factory, pcophore):
    """Run match + embed. Returns ``(embed_ok, fit_rmsd, all_families_match)``."""
    from rdkit.Chem import AllChem
    from rdkit.Chem.Pharm3D import EmbedLib

    can_match, all_matches = EmbedLib.MatchPharmacophoreToMol(mol, factory, pcophore)
    if not can_match:
        return False, None, False
    try:
        failed, _, matched, _ = EmbedLib.MatchPharmacophore(
            all_matches,
            AllChem.GetMoleculeBoundsMatrix(mol),
            pcophore,
            useDownsampling=True,
            useDirs=False,
        )
    except Exception:
        return False, None, True
    if failed:
        return False, None, True
    atom_match = [list(x.GetAtomIds()) for x in matched]
    try:
        _, embeddings, _ = EmbedLib.EmbedPharmacophore(
            mol, atom_match, pcophore, count=1, silent=True,
        )
    except Exception:
        return False, None, True
    if not embeddings:
        return False, None, True
    return True, _aligned_rmsd(embeddings[0], atom_match, pcophore), True


def score_molecule(mol, factory, pcophore, full_families):
    """Score one molecule against the pharmacophore. Returns a dict."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors

    smiles = Chem.MolToSmiles(mol)
    mw = Descriptors.MolWt(mol)
    n_atoms = mol.GetNumHeavyAtoms()
    blank = {
        "smiles": smiles, "n_atoms": n_atoms, "mol_weight": round(mw, 1),
        "family_coverage": 0.0, "all_families_match": False,
        "embed_ok": False, "fit_rmsd": None, "score": 0.0,
    }
    try:
        m = Chem.AddHs(mol)
        if AllChem.EmbedMolecule(m, randomSeed=0xC0FFEE) < 0:
            return blank
    except Exception:
        return blank
    if m.GetNumConformers() == 0:
        return blank

    coverage = _family_coverage(m, factory, full_families)
    embed_ok, fit_rmsd, all_match = _try_embed(m, factory, pcophore)

    if embed_ok:
        # Penalise large residual fit RMSD; full credit at ≤1 Å, zero at ≥3 Å.
        quality = max(0.0, min(1.0, 1 - (fit_rmsd - 1.0) / 2.0))
        score = 0.5 + 0.5 * coverage * quality
    elif all_match:
        score = 0.3 * coverage
    else:
        score = 0.1 * coverage

    return {
        "smiles": smiles,
        "n_atoms": n_atoms,
        "mol_weight": round(mw, 1),
        "family_coverage": round(coverage, 3),
        "all_families_match": all_match,
        "embed_ok": embed_ok,
        "fit_rmsd": round(fit_rmsd, 3) if fit_rmsd is not None else None,
        "score": round(score, 3),
    }


# ----------------------------------------------------------------- runner
def _select_essential(features, support_threshold, min_spread=2.5,
                      target_count=4):
    """Pick a small, spatially diverse 'must-match' feature subset.

    **Farthest-first traversal**: seed with the highest-support feature
    above ``support_threshold``, then iteratively add the *most distant*
    remaining feature (any family). Stop at ``target_count`` or when the
    farthest candidate is closer than ``min_spread``. This naturally spans
    the pocket — without it, top-support points cluster in one region
    (e.g. an EGFR hinge), and pairwise constraints become trivial.
    """
    if not features:
        return []
    by_support = sorted(features, key=lambda f: -f.get("support_fraction", 0))
    seed = next(
        (f for f in by_support if f.get("support_fraction", 0) >= support_threshold),
        by_support[0],
    )
    chosen = [seed]
    pool = [f for f in features if f is not seed]

    def min_dist(f):
        return min(
            ((f["x"] - c["x"]) ** 2 + (f["y"] - c["y"]) ** 2
             + (f["z"] - c["z"]) ** 2) ** 0.5
            for c in chosen
        )

    while pool and len(chosen) < target_count:
        best = max(pool, key=min_dist)
        if min_dist(best) < min_spread:
            break
        chosen.append(best)
        pool.remove(best)
    return chosen


def run(library_path, features, output_csv, cfg: Config,
        limit=None, tolerance=1.5, essential_support=0.7, top=10):
    """Screen a library; write a ranked CSV; return the top-N rows."""
    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    fdef_path = cfg.features.fdef
    if fdef_path in (None, "", "default"):
        fdef_path = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(fdef_path)

    essential = _select_essential(features, essential_support)
    pcophore = _build_pcophore(essential, tolerance=tolerance)
    full_families = [f["family"] for f in essential]
    log.info(
        "screen: model has %d features, screening on %d essential "
        "(support >= %.2f, tolerance %.2f Å)",
        len(features), len(essential), essential_support, tolerance,
    )

    results = []
    started = time.time()
    for i, (mol, name) in enumerate(read_library(library_path), start=1):
        if limit and i > limit:
            break
        row = score_molecule(mol, factory, pcophore, full_families)
        row["name"] = name or f"mol_{i}"
        results.append(row)
        if i % 100 == 0:
            log.info("  scored %d molecules (%.1fs)", i, time.time() - started)

    results.sort(key=lambda r: -r["score"])
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    cols = ["rank", "name", "score", "embed_ok", "all_families_match",
            "family_coverage", "fit_rmsd", "mol_weight", "n_atoms", "smiles"]
    with open(output_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k) for k in cols})
    log.info("screen: wrote %d rows to %s (in %.1fs)",
             len(results), output_csv, time.time() - started)
    return results[:top]
