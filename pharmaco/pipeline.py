"""Stage orchestration."""

import logging
import time

from . import (
    STAGES,
    align,
    consensus,
    curate,
    export,
    features,
    fetch,
    query,
    sites,
    validate,
)
from .config import Config
from .workspace import Workspace

log = logging.getLogger("pharmaco")

STAGE_FUNCS = {
    "query": query.run,
    "fetch": fetch.run,
    "curate": curate.run,
    "align": align.run,
    "sites": sites.run,
    "features": features.run,
    "consensus": consensus.run,
    "validate": validate.run,
    "export": export.run,
}


def run_stage(name, ws: Workspace, cfg: Config):
    """Run a single named stage."""
    if name not in STAGE_FUNCS:
        raise ValueError(f"Unknown stage: {name}")
    log.info("=== stage: %s ===", name)
    started = time.time()
    result = STAGE_FUNCS[name](ws, cfg)
    log.info("=== %s done in %.1fs ===", name, time.time() - started)
    return result


def run_pipeline(ws: Workspace, cfg: Config, stages=STAGES):
    """Run a sequence of stages, stopping at the first failure."""
    for name in stages:
        run_stage(name, ws, cfg)
    return ws
