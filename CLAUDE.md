# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

`pharmaco` — a command-line pipeline that builds a 3D consensus
pharmacophore model from the PDB structures of a target protein. It is a
plain, scriptable CLI (no LLM), conda-managed.

## Architecture

The pipeline is 8 independent stages, run in order:

```
query → fetch → curate → align → sites → features → consensus → export
```

- One module per stage in `pharmaco/`, each exposing `run(ws, cfg)`.
- `pharmaco/pipeline.py` orchestrates; `pharmaco/cli.py` is the entry point.
- `pharmaco/workspace.py` — `Workspace` wraps a run directory and a
  `manifest.json`. Every stage reads prior results via `ws.require(<stage>)`
  and writes its own via `ws.set(<stage>, data)`. The manifest is the only
  inter-stage contract.
- `pharmaco/config.py` — typed, nested dataclasses loaded from `config.yaml`.
- `pharmaco/data.py` — static reference data (artifact HET codes, family
  colour/code maps).

## Conventions

- Stages must stay resumable: never assume an in-memory value from a prior
  stage; read it from the manifest.
- Heavy imports (rdkit, MDAnalysis, biotite, sklearn) are done **inside**
  functions, not at module top level, so `--help` and unit tests stay fast
  and import-light.
- Distances are always angstroms.
- A stage raises `RuntimeError`/`ValueError` with an actionable message on
  failure; `cli.main` turns those into a clean exit code 1.

## Commands

```bash
conda env create -f environment.yml && conda activate pharmaco
pharmaco run --uniprot P00533        # full pipeline
pharmaco <stage> --workdir runs/...  # single stage, resumes a run
pytest                               # unit tests (pure-Python logic)
```

## Testing notes

`tests/test_units.py` covers the pure-Python logic (config, curation
parsing, consensus clustering, exporters). The network stages
(query/fetch) and structural stages (align/features) are not unit-tested —
verify those with a real end-to-end run.
