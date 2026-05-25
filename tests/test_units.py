"""Unit tests for the pharmaco pipeline.

These cover the pure-Python logic (config, curation parsing, consensus
clustering, exporters). The network-bound stages (query/fetch) and the
structural stages (align/features) are exercised by end-to-end runs, not
here.
"""

import json
import os

import pytest

from pharmaco import consensus, curate, export, screen, validate
from pharmaco.config import Config
from pharmaco.data import NON_LIGAND_CODES
from pharmaco.sites import _select_target
from pharmaco.workspace import Workspace


# --------------------------------------------------------------------- config
def test_config_defaults():
    cfg = Config.load("/nonexistent/config.yaml")
    assert cfg.query.max_resolution == 3.0
    assert cfg.consensus.method == "agglomerative"
    assert "Donor" in cfg.features.families


def test_config_nested_override(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("query:\n  max_resolution: 2.0\nconsensus:\n  method: kmeans\n")
    cfg = Config.load(str(path))
    assert cfg.query.max_resolution == 2.0
    assert cfg.consensus.method == "kmeans"
    assert cfg.query.min_ligand_mw == 100.0  # untouched default


# ---------------------------------------------------------------------- data
def test_artifact_codes_present():
    for code in ("HOH", "GOL", "SO4", "NAG", "NA"):
        assert code in NON_LIGAND_CODES


# -------------------------------------------------------------------- curate
def test_het_codes_parsing(tmp_path):
    pdb = tmp_path / "x.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA A   1      0.000   0.000   0.000  1.00  0.00           C\n"
        "HETATM    2  C1  STI A 200      1.000   1.000   1.000  1.00  0.00           C\n"
        "HETATM    3  O   HOH A 300      5.000   5.000   5.000  1.00  0.00           O\n"
    )
    codes = curate._het_codes(str(pdb))
    assert codes == {"STI", "HOH"}


def test_ci_get():
    m = {"SMILES_stereo": "CCO", "InChI": "x"}
    assert curate._ci_get(m, "smiles_stereo") == "CCO"
    assert curate._ci_get(m, "smiles", "smiles_stereo") == "CCO"
    assert curate._ci_get(m, "missing") is None


# --------------------------------------------------------------------- sites
def test_select_target_explicit():
    instances = [{"pdb_id": "AAAA"}, {"pdb_id": "BBBB"}]
    labels = [0, 1]
    assert _select_target(instances, labels, "AAAA", 1) == 1


def test_select_target_auto_prefers_reference():
    instances = [{"pdb_id": "REF1"}, {"pdb_id": "OTH1"}, {"pdb_id": "OTH2"}]
    labels = [1, 0, 0]
    assert _select_target(instances, labels, "REF1", "auto") == 1


def test_select_target_auto_falls_back_to_largest():
    instances = [{"pdb_id": "X"}, {"pdb_id": "Y"}, {"pdb_id": "Z"}]
    labels = [0, 0, 1]
    assert _select_target(instances, labels, "REF", "auto") == 0


# ----------------------------------------------------------------- consensus
def _features_manifest(n_ligands=3):
    """Two spatially distinct Donor sites, each seen by every ligand."""
    points = []
    for lig in range(n_ligands):
        points.append({"family": "Donor", "pos": [0.0, 0.0, 0.1 * lig],
                        "instance_idx": lig, "in_site": True})
        points.append({"family": "Donor", "pos": [10.0, 10.0, 10.0 + 0.1 * lig],
                        "instance_idx": lig, "in_site": True})
    return {"points": points, "n_site_ligands": n_ligands}


def test_consensus_two_sites(tmp_path):
    ws = Workspace(str(tmp_path / "run")).create()
    ws.set("features", _features_manifest())
    result = consensus.run(ws, Config.load("/nonexistent"))
    assert result["n_features"] == 2
    for feat in result["features"]:
        assert feat["family"] == "Donor"
        assert feat["support"] == 3
        assert feat["radius"] >= 1.0


def test_consensus_drops_low_support(tmp_path):
    ws = Workspace(str(tmp_path / "run")).create()
    # one Donor seen by a single ligand out of five -> below 0.5 support
    manifest = {
        "points": [
            {"family": "Donor", "pos": [0, 0, 0], "instance_idx": 0,
             "in_site": True}
        ],
        "n_site_ligands": 5,
    }
    ws.set("features", manifest)
    with pytest.raises(RuntimeError):
        consensus.run(ws, Config.load("/nonexistent"))


# -------------------------------------------------------------------- export
def _consensus_features():
    return [
        {"family": "Donor", "x": 1.0, "y": 2.0, "z": 3.0, "radius": 1.5,
         "support": 3, "support_fraction": 1.0, "n_points": 3},
        {"family": "Aromatic", "x": 4.0, "y": 5.0, "z": 6.0, "radius": 1.2,
         "support": 2, "support_fraction": 0.66, "n_points": 2},
    ]


def test_export_json(tmp_path):
    path = tmp_path / "p.json"
    export._write_json(_consensus_features(), {"name": "t"}, str(path))
    data = json.loads(path.read_text())
    assert data["meta"]["name"] == "t"
    assert len(data["features"]) == 2


def test_export_ligandscout(tmp_path):
    path = tmp_path / "p.pml"
    export._write_ligandscout(_consensus_features(), "test", str(path))
    text = path.read_text()
    assert "<pharmacophore" in text and text.count("<point") == 2
    assert 'name="HBD"' in text and 'name="AR"' in text


def test_export_pymol(tmp_path):
    path = tmp_path / "v.pml"
    export._write_pymol(_consensus_features(), str(path))
    text = path.read_text()
    assert text.count("pseudoatom") == 2
    assert "color=blue" in text  # Donor
    # without a reference, no protein-loading commands
    assert "load " not in text
    assert "select pocket" not in text


def test_export_pymol_with_reference(tmp_path):
    path = tmp_path / "v.pml"
    export._write_pymol(_consensus_features(), str(path),
                        reference_basename="reference.pdb")
    text = path.read_text()
    assert "load reference.pdb" in text
    assert "show cartoon, ref" in text
    assert "select pocket" in text


# -------------------------------------------------------------------- validate
def _consensus_feature(family, x, y, z, r=1.5, support=3):
    return {"family": family, "x": x, "y": y, "z": z, "radius": r,
            "support": support, "support_fraction": 1.0, "n_points": 3}


def test_score_against_full_match():
    feats = [_consensus_feature("Donor", 0, 0, 0)]
    pts = [{"family": "Donor", "pos": [0.5, 0, 0]}]  # within 1.5 Å
    assert validate._score_against(feats, pts) == 1.0


def test_score_against_no_match_wrong_family():
    feats = [_consensus_feature("Donor", 0, 0, 0)]
    pts = [{"family": "Acceptor", "pos": [0, 0, 0]}]
    assert validate._score_against(feats, pts) == 0.0


def test_score_against_no_match_out_of_radius():
    feats = [_consensus_feature("Donor", 0, 0, 0, r=1.0)]
    pts = [{"family": "Donor", "pos": [5, 0, 0]}]
    assert validate._score_against(feats, pts) == 0.0


def test_score_against_partial():
    feats = [_consensus_feature("Donor", 0, 0, 0),
             _consensus_feature("Acceptor", 10, 0, 0)]
    pts = [{"family": "Donor", "pos": [0, 0, 0]}]  # matches feat 1, not 2
    assert validate._score_against(feats, pts) == 0.5


def test_external_decoy_auc_none_without_path(tmp_path):
    """No decoys configured -> the external AUC helper returns None."""
    ws = Workspace(str(tmp_path / "run")).create()
    cfg = Config.load("/nonexistent")
    # No decoys_path configured, no need to populate the rest of the manifest.
    assert validate._external_decoy_auc(ws, cfg, []) is None


def test_verdict_text():
    assert "strong" in validate._verdict(0.85, 0.9)
    assert "weak" in validate._verdict(0.3, 0.5)
    assert "moderate" in validate._verdict(0.6, 0.65)
    # AUC-less path still produces a verdict
    assert "self-consistency" in validate._verdict(0.7, None)


# ---------------------------------------------------------------------- screen
def _spread_feature_set():
    """A 3-feature model: two close, one distant (good spread-test fodder)."""
    return [
        {"family": "Acceptor", "x": 0, "y": 0, "z": 0, "radius": 1.5,
         "support_fraction": 1.0},
        {"family": "Aromatic", "x": 1, "y": 0, "z": 0, "radius": 1.5,
         "support_fraction": 0.9},  # 1 Å from feat 0
        {"family": "Hydrophobe", "x": 10, "y": 0, "z": 0, "radius": 1.5,
         "support_fraction": 0.5},  # 10 Å from feat 0
    ]


def test_essential_farthest_first_picks_distant_feature():
    chosen = screen._select_essential(_spread_feature_set(), 0.7,
                                       min_spread=2.5, target_count=2)
    families = {f["family"] for f in chosen}
    # Top-support is Acceptor; farthest-first should add Hydrophobe (10 Å),
    # not Aromatic (1 Å) — even though Aromatic has higher support.
    assert families == {"Acceptor", "Hydrophobe"}


def test_essential_stops_when_nothing_far_enough():
    feats = [
        {"family": "Acceptor", "x": 0, "y": 0, "z": 0, "radius": 1.5,
         "support_fraction": 1.0},
        {"family": "Donor", "x": 1, "y": 0, "z": 0, "radius": 1.5,
         "support_fraction": 0.8},  # only 1 Å
    ]
    chosen = screen._select_essential(feats, 0.7, min_spread=3.0,
                                       target_count=4)
    assert len(chosen) == 1


def test_load_model_from_path(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({
        "meta": {"name": "t"},
        "features": [{"family": "Donor", "x": 0, "y": 0, "z": 0,
                       "radius": 1.5, "support_fraction": 1.0}],
    }))
    feats, meta = screen.load_model(model_path=str(path))
    assert meta["name"] == "t" and len(feats) == 1


def test_load_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        screen.load_model(model_path=str(tmp_path / "nope.json"))


def test_read_library_smi(tmp_path):
    smi = tmp_path / "lib.smi"
    smi.write_text("CCO ethanol\nc1ccccc1 benzene\n")
    rows = list(screen.read_library(str(smi)))
    assert [r[1] for r in rows] == ["ethanol", "benzene"]


# ------------------------------------------------------------------ workspace
def test_workspace_roundtrip(tmp_path):
    ws = Workspace(str(tmp_path / "run")).create()
    ws.set("target", {"uniprot": "P00533"})
    reloaded = Workspace(str(tmp_path / "run")).load()
    assert reloaded.get("target")["uniprot"] == "P00533"


def test_workspace_require_missing(tmp_path):
    ws = Workspace(str(tmp_path / "run")).create()
    with pytest.raises(RuntimeError):
        ws.require("query")


def test_cli_parser_builds():
    from pharmaco.cli import _build_parser

    parser = _build_parser()
    args = parser.parse_args(["run", "--uniprot", "P00533"])
    assert args.command == "run" and args.uniprot == "P00533"
