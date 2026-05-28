"""Command-line interface for the pharmaco pipeline."""

import argparse
import logging
import os
import sys

from . import STAGES, __version__
from .config import Config
from .pipeline import run_pipeline, run_stage
from .workspace import Workspace

log = logging.getLogger("pharmaco")

# Stages that initialise a run from a target; the rest resume an existing one.
_INIT_STAGES = {"run", "query"}


def _build_parser():
    p = argparse.ArgumentParser(
        prog="pharmaco",
        description="Build a 3D consensus pharmacophore model from PDB data.",
    )
    p.add_argument("--version", action="version", version=f"pharmaco {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--workdir", help="run directory (default: runs/<target>)")
        sp.add_argument("--config", help="path to a config.yaml")
        sp.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    def add_target(sp):
        g = sp.add_mutually_exclusive_group(required=True)
        g.add_argument("--uniprot", help="UniProt accession to search the PDB for")
        g.add_argument("--pdb", help="comma-separated list of PDB ids to use directly")

    run_p = sub.add_parser("run", help="run the full pipeline end to end")
    add_target(run_p)
    add_common(run_p)

    query_p = sub.add_parser("query", help="stage 1: find candidate structures")
    add_target(query_p)
    add_common(query_p)

    for stage in ("fetch", "curate", "align", "sites", "features",
                  "consensus", "export"):
        sp = sub.add_parser(stage, help=f"stage: {stage} (resumes a run)")
        add_common(sp)

    val_p = sub.add_parser("validate", help="stage: validate (resumes a run)")
    add_common(val_p)
    val_p.add_argument("--decoys", help="path to SDF/SMI/CSV/ISM of decoys "
                       "for an external ROC AUC (overrides config)")
    val_p.add_argument("--actives", help="path to an external actives "
                       "library (e.g. DUD-E); replaces workspace actives")
    val_p.add_argument("--limit-actives", type=int, default=None,
                       help="cap on actives processed (default: all)")
    val_p.add_argument("--limit-decoys", type=int, default=None,
                       help="cap on decoys processed (default: all)")
    val_p.add_argument("--tolerance", type=float, default=None,
                       help="per-feature screening tolerance Å for the AUC "
                       "(overrides config)")
    val_p.add_argument("--essential", type=float, default=None,
                       help="support_fraction threshold for the must-match "
                       "feature subset (overrides config)")

    screen_p = sub.add_parser(
        "screen", help="score a compound library against an exported model"
    )
    screen_p.add_argument("library", help="SDF, SMI/SMILES, or CSV of compounds")
    g = screen_p.add_mutually_exclusive_group(required=True)
    g.add_argument("--workdir", help="run directory whose model to use")
    g.add_argument("--model", help="path to a pharmacophore.json")
    screen_p.add_argument("-o", "--output", help="CSV output path "
                          "(default: <library>.screen.csv)")
    screen_p.add_argument("--limit", type=int,
                          help="cap on number of molecules to process")
    screen_p.add_argument("--top", type=int, default=10,
                          help="print this many top hits (default: 10)")
    screen_p.add_argument("--tolerance", type=float, default=1.5,
                          help="per-feature screening tolerance in Å "
                          "(default: 1.5)")
    screen_p.add_argument("--essential", type=float, default=0.7,
                          help="support_fraction threshold defining the "
                          "must-match feature subset (default: 0.7)")
    screen_p.add_argument("--poses", help="write top-K aligned poses to "
                          "this SDF (open alongside reference.pdb in PyMOL)")
    screen_p.add_argument("--config", help="path to a config.yaml")
    screen_p.add_argument("-v", "--verbose", action="store_true",
                          help="debug logging")

    return p


def _resolve_workdir(args):
    if args.workdir:
        return args.workdir
    if getattr(args, "uniprot", None):
        return os.path.join("runs", args.uniprot)
    if getattr(args, "pdb", None):
        return os.path.join("runs", args.pdb.split(",")[0].strip().upper())
    return os.path.join("runs", "pharmaco")


def _target_from_args(args):
    if getattr(args, "uniprot", None):
        return {"uniprot": args.uniprot.strip()}
    return {"pdb_ids": [x.strip().upper() for x in args.pdb.split(",") if x.strip()]}


def _run_screen(args, cfg):
    """Handle the `screen` subcommand (no Workspace involved)."""
    from . import screen

    features, meta = screen.load_model(workdir=args.workdir, model_path=args.model)
    if not features:
        log.error("Model is empty — nothing to screen against.")
        return 1
    out = args.output or (os.path.splitext(args.library)[0] + ".screen.csv")
    log.info("screen: model has %d features from %s (target: %s)",
             len(features), meta.get("reference_structure"), meta.get("uniprot"))

    top = screen.run(
        args.library, features, out, cfg,
        limit=args.limit, tolerance=args.tolerance,
        essential_support=args.essential, top=args.top,
        poses_path=args.poses,
    )
    print(f"\nRanked output: {out}")
    print(f"Top {len(top)} hits:")
    print(f"  {'rank':>4}  {'score':>5}  {'fit':>5}  {'cov':>4}  embed  name")
    for r in top:
        fit = f"{r['fit_rmsd']:.2f}" if r["fit_rmsd"] is not None else "  - "
        embed = "yes" if r["embed_ok"] else "no "
        print(f"  {r['rank']:>4}  {r['score']:>5.2f}  {fit:>5}  "
              f"{r['family_coverage']:>4.2f}  {embed:>5}  {r['name']}")
    return 0


def main(argv=None):
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = Config.load(args.config)

    # CLI overrides for validate stage
    if args.command == "validate":
        if getattr(args, "decoys", None):
            cfg.validate.decoys_path = args.decoys
        if getattr(args, "actives", None):
            cfg.validate.actives_path = args.actives
        if getattr(args, "limit_actives", None) is not None:
            cfg.validate.limit_actives = args.limit_actives
        if getattr(args, "limit_decoys", None) is not None:
            cfg.validate.limit_decoys = args.limit_decoys
        if getattr(args, "tolerance", None) is not None:
            cfg.validate.tolerance = args.tolerance
        if getattr(args, "essential", None) is not None:
            cfg.validate.essential_support = args.essential

    if args.command == "screen":
        try:
            return _run_screen(args, cfg)
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            log.error("%s", exc)
            return 1

    ws = Workspace(_resolve_workdir(args))

    try:
        if args.command in _INIT_STAGES:
            ws.create()
            ws.set("target", _target_from_args(args))
            if args.command == "run":
                run_pipeline(ws, cfg)
            else:
                run_stage("query", ws, cfg)
        else:
            ws.load()
            run_stage(args.command, ws, cfg)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130

    if args.command in ("run", "export"):
        files = ws.get("export", {}).get("files", {})
        print(f"\nDone. Workspace: {ws.path}")
        for kind, rel in files.items():
            print(f"  {kind:16s} {os.path.join(ws.path, rel)}")
    else:
        print(f"\nStage '{args.command}' complete. Workspace: {ws.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
