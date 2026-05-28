# pharmaco

Build a **3D consensus pharmacophore model** from the PDB structures of a
target protein, using only free, open-source tools.

Given a UniProt accession (or an explicit list of PDB ids), pharmaco mines
the Protein Data Bank, aligns every structure into one frame, separates
binding sites, extracts pharmacophore features from the bound ligands, and
distills them into a consensus model ready for virtual screening.

## Pipeline

```
query → fetch → curate → align → sites → features → consensus → validate → export
```

| Stage | What it does | Tools |
|-------|--------------|-------|
| `query`     | Search RCSB for X-ray structures of the target (≤ 3.0 Å) | biotite Search API |
| `fetch`     | Download structures (PDB; mmCIF fallback) + resolution | biotite, RCSB Data API |
| `curate`    | Keep genuine drug-like ligands; drop ions/buffers/sugars | wwPDB CCD |
| `align`     | Sequence-aware, identity-gated, **outlier-rejecting** core fit | biotite + MDAnalysis |
| `sites`     | Cluster ligand positions to separate pockets | scikit-learn DBSCAN |
| `features`  | Re-perceive bond orders, extract donor/acceptor/aromatic/hydrophobe points | RDKit |
| `consensus` | Agglomerative per-family clustering, keep well-supported features | scikit-learn |
| `validate`  | Leave-one-out recovery + actives-vs-decoys ROC AUC | scikit-learn |
| `export`    | Write the model in 4 formats + a PyMOL view of the pocket | — |

Each stage reads and writes a shared `manifest.json` in the run directory,
so a run is fully inspectable and can be resumed at any stage.

## Install

The structural stack (RDKit, MDAnalysis, biotite) installs most reliably
from conda-forge:

```bash
conda env create -f environment.yml      # or: mamba env create -f environment.yml
conda activate pharmaco
```

This also `pip install -e .`, providing the `pharmaco` command.

## Usage

```bash
# Full pipeline from a UniProt accession
pharmaco run --uniprot P00533

# ... or from an explicit list of PDB ids
pharmaco run --pdb 1M17,2ITY,3W2S

# Run (or re-run) a single stage against an existing workspace
pharmaco query  --uniprot P00533
pharmaco align  --workdir runs/P00533
pharmaco export --workdir runs/P00533

# Use a tuned config
pharmaco run --uniprot P00533 --config my-config.yaml
```

Outputs land in `runs/<target>/output/`:

| File | Format |
|------|--------|
| `pharmacophore.json`        | Feature list + run metadata + validation summary |
| `pharmacophore.pml`         | LigandScout-style pharmacophore XML |
| `pharmacophore_pharm3d.pkl` | Pickled RDKit `Pharmacophore` object |
| `view_pharmacophore.pml`    | PyMOL view — features in the reference pocket context |
| `reference.pdb`             | Aligned reference structure (loaded by the PyMOL script) |

Open the PyMOL view with `pymol runs/<target>/output/view_pharmacophore.pml` to
see the pharmacophore spheres in the pocket, with binding-site residues as sticks.

## Virtual screening

Use a built model to score a compound library:

```bash
pharmaco screen mylib.smi --workdir runs/P00533 -o hits.csv
pharmaco screen mylib.sdf --model runs/P00533/output/pharmacophore.json --top 50
```

Library input may be SDF, SMI/SMILES (one SMILES + optional name per line), or
CSV with a `smiles` column. Output is a ranked CSV.

The screen builds a tight, spatially-spread subset of the consensus features
("must-match" subset, chosen by farthest-first traversal of high-support
features) and asks each library molecule's 3D conformer to embed satisfying
those features' pairwise distance bounds. Score is in [0, 1] — molecules
that successfully embed score ≥ 0.5; the rest rank by family coverage.

Tunable:
- `--tolerance` (default 1.5 Å) — per-feature screening slack
- `--essential` (default 0.7) — support_fraction threshold seeding the subset
- `--poses hits.sdf` — write top-K **aligned** poses; each pose's conformer
  sits in the pocket frame so you can inspect it in PyMOL:

  ```bash
  pharmaco screen mylib.smi --workdir runs/P00533 --poses hits.sdf --top 20
  pymol runs/P00533/output/view_pharmacophore.pml hits.sdf
  ```

## Validation with real decoys

`validate` reports leave-one-out recovery automatically. For a meaningful
**ROC AUC**, supply an external decoy library (DUD-E decoys, random ChEMBL
inactives, etc.):

```bash
pharmaco validate --workdir runs/P00533 --decoys path/to/decoys.smi
```

Actives (the unique site-ligand SMILES) and decoys are scored identically
with the same Pharm3D logic `screen` uses, so the AUC reflects what an
unbiased prospective screen would see. The result lands in the manifest as
`validate.external_discrimination` and in `pharmacophore.json` meta after
the next `export`.

For a published-benchmark comparison, point `--actives` and `--decoys` at
[DUD-E](https://dude.docking.org/) files:

```bash
pharmaco validate --workdir runs/P00533 \
  --actives /path/to/actives_final.ism \
  --decoys  /path/to/decoys_final.ism
```

### Benchmark: EGFR on DUD-E

Built consensus from 45 PDB-crystallised inhibitors (the `pharmaco run
--uniprot P00533` model), scored against DUD-E EGFR's 542 actives + 35,050
property-matched decoys:

| Metric | Value | Notes |
|--------|------:|-------|
| LOO self-recovery | 0.72 | model describes a binder it never saw |
| Off-site cluster AUC | 1.00 | inflated — off-site ligands sit in a geometrically incompatible pocket region |
| **DUD-E AUC** | **0.577** | property-matched decoys; modest but real discrimination |

Mean active score 0.38 vs decoy 0.35. This sits in the typical range for
ligand-based 3D pharmacophore methods on DUD-E kinase targets (≈ 0.55–0.7).
A purely consensus pharmacophore from crystal structures captures shared
features of crystallographic inhibitors but lacks the geometric specificity
to cleanly reject property-matched decoys — the well-known limitation that
motivates shape/electrostatic/ML-augmented scoring on top of pharmacophore
matching. Treat the model as a fast pre-filter, not a final scorer.

## Configuration

Copy `config.yaml`, edit thresholds (resolution cutoff, clustering radii,
support fraction, feature families), and pass it with `--config`.

## Caveats — read before trusting the model

These are intrinsic to ligand-based pharmacophore modeling, not bugs:

- **`sites` is geometric, not biological.** DBSCAN finds spatial clusters of
  ligands; it does not know which pocket is orthosteric. `target_site: auto`
  picks the cluster containing the reference structure's ligand — override
  with an explicit cluster id if that is wrong.
- **Resolution ≤ 3.0 Å still admits coordinate error.** Ligand positions in
  lower-resolution structures are less certain; feature positions inherit
  that error. Each consensus feature records its support count so you can
  judge reliability.
- **Bond perception can fail.** If the CCD SMILES does not match the
  deposited atoms (alt-locs, missing atoms), that ligand copy is skipped and
  logged rather than guessed.
- **Structures without a PDB-format file are skipped** (very large
  assemblies). The pipeline logs each skip.

## Tests

```bash
conda activate pharmaco
pytest
```

## Acknowledgement

The clustering and feature-extraction approach follows the open-source
[TeachOpenCADD talktorial T009](https://projects.volkamerlab.org/teachopencadd/talktorials/T009_compound_ensemble_pharmacophores.html)
(ligand-based ensemble pharmacophores); pharmaco adds robust RCSB querying,
ligand curation and sequence-aware alignment QC around that core.
