"""Stage 8 — validate the consensus pharmacophore.

Three complementary checks:

1. **Leave-one-out recovery** — for each site ligand, the consensus is
   rebuilt with that ligand's feature points removed, and the held-out
   ligand is scored against the rebuilt model.

2. **Off-site discrimination** — site ligands (actives) and off-site
   ligands found during site clustering are scored against the full model.
   The off-site ligands are "free" decoys but they're still the same
   drug-like inhibitors — a weak decoy set.

3. **External-decoy AUC** (optional) — if a real decoy library is
   configured (``validate.decoys_path`` or ``--decoys``), actives and
   decoys are scored *identically* with the same Pharm3D embedding logic
   ``screen`` uses, and a meaningful ROC AUC is reported.

A ligand's score for (1) and (2) is the fraction of consensus features it
satisfies geometrically. Scoring for (3) goes through random-conformer
embedding + pharmacophore fitting — the honest screening procedure.
"""

import logging
import os

import numpy as np

from .config import Config
from .consensus import build_consensus
from .workspace import Workspace

log = logging.getLogger("pharmaco.validate")


def _score_against(features, ligand_points):
    """Fraction of consensus ``features`` that ``ligand_points`` satisfies."""
    if not features:
        return 0.0
    by_family = {}
    for p in ligand_points:
        by_family.setdefault(p["family"], []).append(np.asarray(p["pos"]))
    matched = 0
    for f in features:
        candidates = by_family.get(f["family"])
        if not candidates:
            continue
        centre = np.array([f["x"], f["y"], f["z"]])
        if any(np.linalg.norm(c - centre) <= f["radius"] for c in candidates):
            matched += 1
    return matched / len(features)


def _verdict(loo, auc):
    """Plain-English summary of the two scores."""
    parts = []
    if loo >= 0.7:
        parts.append("strong self-consistency (LOO)")
    elif loo >= 0.5:
        parts.append("moderate self-consistency (LOO)")
    else:
        parts.append("weak self-consistency (LOO)")
    if auc is not None:
        if auc >= 0.75:
            parts.append("good active/decoy separation")
        elif auc >= 0.6:
            parts.append("moderate active/decoy separation")
        else:
            parts.append("weak active/decoy separation")
    return "; ".join(parts)


def _external_decoy_auc(ws, cfg, full_features):
    """Score actives vs decoys and return a discrimination dict, or ``None``.

    Actives default to the workspace's unique site-ligand SMILES. Set
    ``cfg.validate.actives_path`` to use an external actives library
    instead (e.g. DUD-E benchmarks).
    """
    import time

    decoys_path = cfg.validate.decoys_path
    if not decoys_path:
        return None
    if not os.path.exists(decoys_path):
        log.warning("validate: decoys file not found: %s", decoys_path)
        return None
    actives_path = cfg.validate.actives_path
    if actives_path and not os.path.exists(actives_path):
        log.warning("validate: actives file not found: %s", actives_path)
        return None

    from rdkit import Chem, RDConfig
    from rdkit.Chem import ChemicalFeatures

    from . import screen  # avoids a top-level import cycle

    # Build the same pcophore + factory the `screen` command would.
    fdef = cfg.features.fdef
    if fdef in (None, "", "default"):
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    factory = ChemicalFeatures.BuildFeatureFactory(fdef)
    essential = screen._select_essential(full_features, cfg.validate.essential_support)
    pcophore = screen._build_pcophore(essential, tolerance=cfg.validate.tolerance)
    families = [f["family"] for f in essential]

    def _score(mol):
        return screen.score_molecule(mol, factory, pcophore, families)["score"]

    # --- score actives ---
    active_scores = []
    started = time.time()
    if actives_path:
        log.info("validate: scoring actives from %s", actives_path)
        for i, (mol, _name) in enumerate(screen.read_library(actives_path), start=1):
            if cfg.validate.limit_actives and i > cfg.validate.limit_actives:
                break
            active_scores.append(_score(mol))
            if i % 100 == 0:
                log.info("  scored %d actives (%.0fs)", i, time.time() - started)
        active_source = actives_path
    else:
        sites = ws.require("sites")
        site_set = set(sites["site_instances"])
        ligand_info = ws.require("curate")["ligands"]
        active_codes = {
            inst["resname"] for inst in sites["instances"] if inst["idx"] in site_set
        }
        log.info("validate: scoring %d unique workspace actives", len(active_codes))
        for code in sorted(active_codes):
            smi = ligand_info.get(code, {}).get("smiles")
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                active_scores.append(_score(mol))
        active_source = "workspace site ligands"

    # --- score decoys ---
    decoy_scores = []
    decoy_started = time.time()
    log.info("validate: scoring decoys from %s", decoys_path)
    for i, (mol, _name) in enumerate(screen.read_library(decoys_path), start=1):
        if cfg.validate.limit_decoys and i > cfg.validate.limit_decoys:
            break
        decoy_scores.append(_score(mol))
        if i % 1000 == 0:
            log.info("  scored %d decoys (%.0fs)", i, time.time() - decoy_started)

    if not active_scores or not decoy_scores:
        return None

    auc = None
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(
            [1] * len(active_scores) + [0] * len(decoy_scores),
            active_scores + decoy_scores,
        ))
    except (ValueError, ImportError):
        pass

    return {
        "source": "external",
        "actives_source": active_source,
        "decoys_path": decoys_path,
        "n_actives": len(active_scores),
        "n_decoys": len(decoy_scores),
        "mean_active_score": round(float(np.mean(active_scores)), 3),
        "mean_decoy_score": round(float(np.mean(decoy_scores)), 3),
        "roc_auc": round(auc, 3) if auc is not None else None,
        "tolerance": cfg.validate.tolerance,
        "essential_support": cfg.validate.essential_support,
    }


def run(ws: Workspace, cfg: Config):
    """Score the consensus model and store the results on the manifest."""
    feature_data = ws.require("features")
    full_features = ws.require("consensus")["features"]
    n_site = feature_data["n_site_ligands"]

    site_by_lig, decoy_by_lig = {}, {}
    for p in feature_data["points"]:
        bucket = site_by_lig if p["in_site"] else decoy_by_lig
        bucket.setdefault(p["instance_idx"], []).append(p)

    # ---- leave-one-out recovery ---------------------------------------
    loo_scores = {}
    if n_site >= 2:
        site_points_all = [p for pts in site_by_lig.values() for p in pts]
        for idx, lig_pts in site_by_lig.items():
            held_out = [p for p in site_points_all if p["instance_idx"] != idx]
            loo_model = build_consensus(held_out, n_site - 1, cfg)
            loo_scores[idx] = _score_against(loo_model, lig_pts)
    loo_mean = (
        sum(loo_scores.values()) / len(loo_scores) if loo_scores else None
    )

    # ---- active vs. decoy AUC -----------------------------------------
    active_scores = [_score_against(full_features, pts)
                     for pts in site_by_lig.values()]
    decoy_scores = [_score_against(full_features, pts)
                    for pts in decoy_by_lig.values()]
    discrim = None
    if decoy_scores:
        auc = None
        try:
            from sklearn.metrics import roc_auc_score
            auc = float(roc_auc_score(
                [1] * len(active_scores) + [0] * len(decoy_scores),
                active_scores + decoy_scores,
            ))
        except (ValueError, ImportError):
            pass
        discrim = {
            "n_actives": len(active_scores),
            "n_decoys": len(decoy_scores),
            "mean_active_score": round(float(np.mean(active_scores)), 3),
            "mean_decoy_score": round(float(np.mean(decoy_scores)), 3),
            "roc_auc": round(auc, 3) if auc is not None else None,
        }

    # External-decoy AUC if a decoy library is configured.
    external = _external_decoy_auc(ws, cfg, full_features)

    # Verdict prefers the external AUC when available (more meaningful).
    auc_for_verdict = (
        external["roc_auc"] if external and external.get("roc_auc") is not None
        else (discrim["roc_auc"] if discrim else None)
    )
    verdict = _verdict(loo_mean if loo_mean is not None else 0.0, auc_for_verdict)

    result = {
        "loo_mean_recovery": round(loo_mean, 3) if loo_mean is not None else None,
        "loo_per_ligand": {str(k): round(v, 3) for k, v in loo_scores.items()},
        "discrimination": discrim,
        "external_discrimination": external,
        "verdict": verdict,
    }
    ws.set("validate", result)

    if loo_mean is not None:
        log.info("validate: LOO mean recovery %.2f over %d site ligand(s)",
                 loo_mean, len(loo_scores))
    else:
        log.info("validate: too few site ligands for leave-one-out.")
    if discrim:
        log.info(
            "validate: off-site actives %.2f vs decoys %.2f (%d / %d), AUC %s",
            discrim["mean_active_score"], discrim["mean_decoy_score"],
            discrim["n_actives"], discrim["n_decoys"],
            discrim["roc_auc"],
        )
    else:
        log.info("validate: no off-site ligands available for AUC.")
    if external:
        log.info(
            "validate: external actives %.2f vs decoys %.2f (%d / %d), AUC %s",
            external["mean_active_score"], external["mean_decoy_score"],
            external["n_actives"], external["n_decoys"],
            external["roc_auc"],
        )
    log.info("validate: %s", verdict)
    return result
