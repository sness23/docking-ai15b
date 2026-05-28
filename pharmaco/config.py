"""Typed configuration loaded from a YAML file.

Note: this module deliberately avoids ``from __future__ import annotations``
so that ``dataclasses.fields(...).type`` yields real classes (not strings),
which ``_from_dict`` relies on to recurse into nested config sections.
"""

import os
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import yaml

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), os.pardir, "config.yaml")


@dataclass
class QueryConfig:
    experimental_method: str = "X-RAY DIFFRACTION"
    max_resolution: float = 3.0
    min_ligand_mw: float = 100.0
    max_structures: int = 60


@dataclass
class FetchConfig:
    format: str = "pdb"


@dataclass
class CurationConfig:
    min_heavy_atoms: int = 6
    min_ligand_mw: float = 100.0


@dataclass
class AlignConfig:
    rmsd_warn: float = 3.0
    min_ca_atoms: int = 30
    min_identity: float = 0.5


@dataclass
class SitesConfig:
    dbscan_eps: float = 8.0
    dbscan_min_samples: int = 2
    target_site: str | int = "auto"


@dataclass
class FeaturesConfig:
    fdef: str = "default"
    families: list[str] = field(
        default_factory=lambda: [
            "Donor",
            "Acceptor",
            "Aromatic",
            "Hydrophobe",
            "LumpedHydrophobe",
        ]
    )


@dataclass
class ValidateConfig:
    decoys_path: str | None = None
    actives_path: str | None = None
    limit_actives: int | None = None
    limit_decoys: int | None = None
    tolerance: float = 1.5
    essential_support: float = 0.7


@dataclass
class ConsensusConfig:
    method: str = "agglomerative"
    cluster_diameter: float = 4.0
    cluster_eps: float = 2.0
    cluster_min_samples: int = 2
    min_support_fraction: float = 0.5
    kmeans_k: str | int = "auto"
    min_radius: float = 1.0


@dataclass
class Config:
    query: QueryConfig = field(default_factory=QueryConfig)
    fetch: FetchConfig = field(default_factory=FetchConfig)
    curation: CurationConfig = field(default_factory=CurationConfig)
    align: AlignConfig = field(default_factory=AlignConfig)
    sites: SitesConfig = field(default_factory=SitesConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    consensus: ConsensusConfig = field(default_factory=ConsensusConfig)
    validate: ValidateConfig = field(default_factory=ValidateConfig)

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        """Load config from ``path``, falling back to the packaged default."""
        path = path or _DEFAULT_CONFIG
        data: dict[str, Any] = {}
        if os.path.exists(path):
            with open(path) as fh:
                data = yaml.safe_load(fh) or {}
        return _from_dict(cls, data)


def _from_dict(cls, data: dict[str, Any]):
    """Build a (possibly nested) dataclass from a plain dict, ignoring extras."""
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if is_dataclass(f.type) and isinstance(value, dict):
            kwargs[f.name] = _from_dict(f.type, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)
