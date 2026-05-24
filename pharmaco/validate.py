"""Stage 8 — validate the consensus pharmacophore.

Two complementary checks, computed from the run's own data:

1. **Leave-one-out recovery.** For each site ligand, the consensus is
   rebuilt with that ligand's feature points removed, and the held-out
   ligand is scored against the rebuilt model. Honest self-consistency:
   does the model still describe a binder it never saw?

2. **Active-vs-decoy discrimination.** Site ligands (actives) and off-site
   ligands found during site clustering (decoys — same drug-like molecules,
   but bound elsewhere) are scored against the full model. ROC AUC
   summarises how cleanly the model separates them.

A ligand's score against a model is the fraction of consensus features
that the ligand satisfies — same family, within the feature's tolerance
radius.
"""

import logging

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

    verdict = _verdict(loo_mean if loo_mean is not None else 0.0,
                       discrim["roc_auc"] if discrim else None)

    result = {
        "loo_mean_recovery": round(loo_mean, 3) if loo_mean is not None else None,
        "loo_per_ligand": {str(k): round(v, 3) for k, v in loo_scores.items()},
        "discrimination": discrim,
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
            "validate: actives %.2f vs decoys %.2f (%d / %d), AUC %s",
            discrim["mean_active_score"], discrim["mean_decoy_score"],
            discrim["n_actives"], discrim["n_decoys"],
            discrim["roc_auc"],
        )
    else:
        log.info("validate: no off-site ligands available for AUC.")
    log.info("validate: %s", verdict)
    return result
