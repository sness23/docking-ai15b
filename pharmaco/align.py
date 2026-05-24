"""Stage 4 — superpose every structure onto a common reference frame.

The highest-resolution structure is the reference. Each other structure is
rigidly fitted to it. Two PDB entries of the same protein never share an
identical atom list — missing loops, tags, point mutations, and different
residue-numbering schemes — so CA atoms are matched by a pairwise
**sequence alignment** of the two chains (biotite), keeping only
identity-matched columns (every structure is the same protein).

The fit itself is a **robust core superposition**: an ordinary least-squares
fit is dominated by the most flexible regions (disordered tails, the
αC-helix, the activation loop), which can drag the rigid core — and the
ligand sitting in its pocket — out of register. So the fit is iterated,
rejecting CA outliers each round, until it locks onto the rigid core. The
whole structure (ligands included) is then moved by that transform.
"""

import logging
import os
from collections import Counter

import numpy as np

from .config import Config
from .workspace import Workspace

log = logging.getLogger("pharmaco.align")


def _pick_reference(structures):
    """Return the PDB id with the best (lowest) resolution."""
    def key(item):
        res = item[1].get("resolution")
        return res if res is not None else 999.0

    return min(structures.items(), key=key)[0]


def _one_letter(resname):
    """Three-letter residue code -> one-letter code ('X' if unknown)."""
    import biotite.sequence as seq

    try:
        return seq.ProteinSequence.convert_letter_3to1(resname)
    except KeyError:
        return "X"


def _ca_chain(universe):
    """Return the ordered CA atoms of the largest protein chain.

    Alternate-location duplicates (same resid) are collapsed to the first
    occurrence so the atom list matches the residue sequence one-to-one.
    """
    ca = universe.select_atoms("protein and name CA")
    if len(ca) == 0:
        return []
    main_seg = Counter(ca.segids).most_common(1)[0][0]
    seg_ca = ca[ca.segids == main_seg]
    atoms, seen = [], set()
    for atom in seg_ca:
        if atom.resid in seen:
            continue
        seen.add(atom.resid)
        atoms.append(atom)
    return atoms


def _matched_ca(ref_atoms, mob_atoms):
    """Match CA atoms between two chains via pairwise sequence alignment.

    Every structure here is the *same* protein, so genuine correspondences
    are identical residues; only identity-matched columns are kept. Forcing
    an alignment between non-homologous regions (e.g. ectodomain vs. kinase
    domain) yields near-random identity, which the caller rejects.

    Returns ``(ref_global_indices, mob_global_indices, identity_fraction)``.
    """
    import biotite.sequence as seq
    import biotite.sequence.align as balign

    ref_seq = seq.ProteinSequence("".join(_one_letter(a.resname) for a in ref_atoms))
    mob_seq = seq.ProteinSequence("".join(_one_letter(a.resname) for a in mob_atoms))
    matrix = balign.SubstitutionMatrix.std_protein_matrix()
    alignment = balign.align_optimal(
        ref_seq, mob_seq, matrix, gap_penalty=(-10, -1), terminal_penalty=False
    )[0]

    ref_idx, mob_idx = [], []
    n_columns = 0  # aligned columns with no gap on either side
    for r, m in alignment.trace:
        if r == -1 or m == -1:
            continue
        n_columns += 1
        if ref_atoms[r].resname == mob_atoms[m].resname:
            ref_idx.append(int(ref_atoms[r].ix))
            mob_idx.append(int(mob_atoms[m].ix))
    identity = len(ref_idx) / n_columns if n_columns else 0.0
    return ref_idx, mob_idx, identity


def _kabsch(mob, ref):
    """Optimal rigid transform mapping ``mob`` onto ``ref`` (paired Nx3).

    Returns ``(R, mob_centroid, ref_centroid)``; apply to any point as
    ``p -> R @ (p - mob_centroid) + ref_centroid``.
    """
    mob_c = mob.mean(axis=0)
    ref_c = ref.mean(axis=0)
    h = (mob - mob_c).T @ (ref - ref_c)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, mob_c, ref_c


def _superpose(mobile_u, ref_atoms, cfg):
    """Robustly fit ``mobile_u`` onto the reference.

    Returns ``(core_rmsd, n_core_atoms)`` or ``None`` if the structure is
    not a usable match.
    """
    mob_atoms = _ca_chain(mobile_u)
    if not mob_atoms:
        return None

    ref_idx, mob_idx, identity = _matched_ca(ref_atoms, mob_atoms)
    if identity < cfg.align.min_identity or len(ref_idx) < cfg.align.min_ca_atoms:
        return None

    ref_xyz = ref_atoms[0].universe.atoms[ref_idx].positions
    mob_xyz = mobile_u.atoms[mob_idx].positions

    # Iterative outlier rejection: each round drops CA pairs that deviate
    # well beyond the median, so the fit converges onto the rigid core.
    inliers = np.ones(len(ref_xyz), dtype=bool)
    for _ in range(5):
        R, mob_c, ref_c = _kabsch(mob_xyz[inliers], ref_xyz[inliers])
        moved = (R @ (mob_xyz - mob_c).T).T + ref_c
        dev = np.linalg.norm(moved - ref_xyz, axis=1)
        cutoff = max(2.0, 3.0 * np.median(dev[inliers]))
        keep = dev <= cutoff
        if keep.sum() < cfg.align.min_ca_atoms or np.array_equal(keep, inliers):
            break
        inliers = keep

    R, mob_c, ref_c = _kabsch(mob_xyz[inliers], ref_xyz[inliers])
    moved = (R @ (mob_xyz - mob_c).T).T + ref_c
    core_rmsd = float(
        np.sqrt((np.linalg.norm(moved[inliers] - ref_xyz[inliers], axis=1) ** 2).mean())
    )

    # Apply the final transform to the whole structure (ligands included).
    pos = mobile_u.atoms.positions
    mobile_u.atoms.positions = (R @ (pos - mob_c).T).T + ref_c
    return core_rmsd, int(inliers.sum())


def run(ws: Workspace, cfg: Config):
    """Align all structures and write them into ``aligned/``."""
    import MDAnalysis as mda
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning, module="MDAnalysis")

    structures = ws.require("fetch")["structures"]
    reference = _pick_reference(structures)
    log.info("reference structure: %s", reference)

    ref_u = mda.Universe(os.path.join(ws.path, structures[reference]["path"]))
    ref_atoms = _ca_chain(ref_u)
    if not ref_atoms:
        raise RuntimeError(f"Reference {reference} has no protein CA atoms.")

    aligned = {}
    ref_out = os.path.join(ws.aligned_dir, f"{reference}.pdb")
    ref_u.atoms.write(ref_out)
    aligned[reference] = {
        "path": os.path.relpath(ref_out, ws.path),
        "rmsd": 0.0,
        "n_ca": len(ref_atoms),
        "status": "reference",
        "flagged": False,
    }

    for pdb_id, meta in structures.items():
        if pdb_id == reference:
            continue
        try:
            u = mda.Universe(os.path.join(ws.path, meta["path"]))
            fit = _superpose(u, ref_atoms, cfg)
        except Exception as exc:
            log.warning("align %s failed: %s", pdb_id, exc)
            aligned[pdb_id] = {"status": "skipped", "reason": str(exc)}
            continue

        if fit is None:
            log.warning(
                "align %s skipped: not enough identity-matched CA atoms "
                "(non-homologous or distinct domain).",
                pdb_id,
            )
            aligned[pdb_id] = {
                "status": "skipped",
                "reason": "too few identity-matched CA",
            }
            continue

        rmsd, n_core = fit
        out = os.path.join(ws.aligned_dir, f"{pdb_id}.pdb")
        u.atoms.write(out)
        flagged = rmsd > cfg.align.rmsd_warn
        if flagged:
            log.warning("align %s: core CA RMSD %.2f Å exceeds warn threshold.",
                        pdb_id, rmsd)
        aligned[pdb_id] = {
            "path": os.path.relpath(out, ws.path),
            "rmsd": round(float(rmsd), 3),
            "n_ca": n_core,
            "status": "aligned",
            "flagged": flagged,
        }
        log.info("aligned %s — core CA RMSD %.2f Å (%d atoms)", pdb_id, rmsd, n_core)

    n_ok = sum(1 for a in aligned.values() if a["status"] != "skipped")
    result = {"reference": reference, "aligned": aligned, "n_aligned": n_ok}
    ws.set("align", result)
    log.info("align: %d/%d structure(s) in common frame.", n_ok, len(structures))
    return result
