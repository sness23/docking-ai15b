"""pharmaco — build a 3D consensus pharmacophore model from PDB structures.

The pipeline runs as a sequence of independent stages, each reading and
writing a shared workspace manifest so a run can be inspected or restarted
at any point:

    query -> fetch -> curate -> align -> sites -> features -> consensus
          -> validate -> export
"""

__version__ = "0.1.0"

STAGES = (
    "query",
    "fetch",
    "curate",
    "align",
    "sites",
    "features",
    "consensus",
    "validate",
    "export",
)
