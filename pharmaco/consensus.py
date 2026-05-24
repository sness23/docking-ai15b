"""Stage 7 — reduce per-ligand features to a consensus pharmacophore.

Feature points from all site ligands are clustered *per family*. A cluster
becomes a consensus feature only if enough distinct ligands contribute to
it (``min_support_fraction``) — this discards positions seen in just one or
two ligands. Each surviving cluster yields a centroid and a tolerance
radius covering its members.

The default clustering is agglomerative with complete linkage and a
diameter cap: it produces compact, well-separated feature points. DBSCAN is
offered too but single-linkage *chains* dense feature points into one fuzzy
blob per family, which is not a usable screening pharmacophore.

``build_consensus`` is the pure, reusable core — the validation stage calls
it repeatedly to rebuild the model with one ligand left out.
"""

import logging

import numpy as np

from .config import Config
from .workspace import Workspace

log = logging.getLogger("pharmaco.consensus")


def _cluster(coords, cfg, n_ligands):
    """Return integer cluster labels for ``coords`` using the chosen method."""
    from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans

    if len(coords) == 1:
        return np.array([0])

    method = cfg.consensus.method
    if method == "kmeans":
        k = cfg.consensus.kmeans_k
        if k == "auto":
            # Heuristic: roughly one centroid per feature-per-ligand.
            k = max(1, round(len(coords) / max(n_ligands, 1)))
        k = min(int(k), len(coords))
        return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(coords)

    if method == "dbscan":
        return DBSCAN(
            eps=cfg.consensus.cluster_eps,
            min_samples=cfg.consensus.cluster_min_samples,
        ).fit_predict(coords)

    # Default: agglomerative with complete linkage capped at a diameter,
    # so each consensus feature stays a compact, well-separated point.
    return AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=cfg.consensus.cluster_diameter,
        linkage="complete",
    ).fit_predict(coords)


def build_consensus(points, n_ligands, cfg: Config):
    """Cluster feature ``points`` into a consensus feature list (pure)."""
    n_ligands = max(n_ligands, 1)
    min_support = cfg.consensus.min_support_fraction * n_ligands

    by_family = {}
    for p in points:
        by_family.setdefault(p["family"], []).append(p)

    consensus = []
    for family, fam_points in sorted(by_family.items()):
        coords = np.array([p["pos"] for p in fam_points])
        owners = np.array([p["instance_idx"] for p in fam_points])
        labels = _cluster(coords, cfg, n_ligands)

        for label in sorted(set(int(l) for l in labels)):
            if label == -1:  # DBSCAN noise
                continue
            mask = labels == label
            members = coords[mask]
            support = len(set(owners[mask].tolist()))
            if support < min_support:
                continue
            centroid = members.mean(axis=0)
            radius = max(
                float(np.linalg.norm(members - centroid, axis=1).max()),
                cfg.consensus.min_radius,
            )
            consensus.append(
                {
                    "family": family,
                    "x": round(float(centroid[0]), 3),
                    "y": round(float(centroid[1]), 3),
                    "z": round(float(centroid[2]), 3),
                    "radius": round(radius, 3),
                    "support": support,
                    "support_fraction": round(support / n_ligands, 3),
                    "n_points": int(mask.sum()),
                }
            )

    consensus.sort(key=lambda f: (f["family"], -f["support"]))
    return consensus


def run(ws: Workspace, cfg: Config):
    """Build the consensus feature list and store it on the manifest."""
    feature_data = ws.require("features")
    site_points = [p for p in feature_data["points"] if p["in_site"]]
    n_ligands = feature_data["n_site_ligands"]

    consensus = build_consensus(site_points, n_ligands, cfg)
    if not consensus:
        raise RuntimeError(
            "No feature reached the support threshold. Lower "
            "consensus.min_support_fraction or check feature extraction."
        )

    result = {
        "features": consensus,
        "n_features": len(consensus),
        "n_ligands": n_ligands,
        "method": cfg.consensus.method,
        "min_support_fraction": cfg.consensus.min_support_fraction,
    }
    ws.set("consensus", result)

    summary = ", ".join(
        f"{fam}:{sum(1 for c in consensus if c['family'] == fam)}"
        for fam in sorted({c["family"] for c in consensus})
    )
    log.info("consensus: %d feature(s) [%s]", len(consensus), summary)
    return result
