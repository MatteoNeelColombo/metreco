"""The example configurations and the quickstart of ``examples/``."""
import logging
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from metreco.cli import main
from metreco.common.io.extraction_config import load_extraction_config
from metreco.common.io.listmode_hdf5 import read_listmode
from metreco.common.io.volume_io import load_volume
from metreco.compton.coresi import sensitivity as sensitivity_models
from metreco.compton.coresi.algorithm import Algorithm
from metreco.compton.coresi.main import resolve_config
from metreco.compton.coresi.single_layer_camera import (
    set_constants_path,
    setup_single_layer_cameras,
)
from metreco.pet.bench_geometry import _scanner as bench_scanner
from metreco.pet.reconstruction.config import ReconConfig
from metreco.simulation.campaign import _load_config as load_simulation_config

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
QUICKSTART = EXAMPLES / "quickstart"

FULL_SIZE = ["compton_osem.yaml", "extraction.yaml", "pet_osem.yaml",
             "pet_real_data.yaml", "simulation.yaml"]
QUICKSTART_CONFIGS = ["compton.yaml", "extraction.yaml", "pet.yaml"]
CONFIGS = ([EXAMPLES / name for name in FULL_SIZE]
           + [QUICKSTART / name for name in QUICKSTART_CONFIGS])


def _name(path):
    return str(path.relative_to(EXAMPLES))


def test_the_examples_are_these():
    assert sorted(EXAMPLES.glob("*.yaml")) == [EXAMPLES / name for name in FULL_SIZE]
    assert sorted(QUICKSTART.glob("*.yaml")) == [QUICKSTART / n for n in QUICKSTART_CONFIGS]


def _resolve_compton(path):
    return resolve_config(yaml.safe_load(path.read_text()), path)


@pytest.mark.parametrize("path", CONFIGS, ids=_name)
def test_every_example_loads_with_no_unknown_key(path, caplog):
    # every loader but the Compton one raises for an unknown key; that one warns
    if path.name.startswith("compton"):
        with caplog.at_level(logging.WARNING):
            _resolve_compton(path)
        assert "Unknown configuration key" not in caplog.text
    elif path.name.startswith("pet"):
        ReconConfig.from_yaml(path)
    elif path.name == "extraction.yaml":
        load_extraction_config(path)
    else:
        load_simulation_config(path)


def _keys(node):
    if isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            yield key
            yield from _keys(value)
    elif isinstance(node, yaml.SequenceNode):
        for value in node.value:
            yield from _keys(value)


@pytest.mark.parametrize("path", CONFIGS, ids=_name)
def test_every_key_in_an_example_has_a_comment(path):
    """A comment on the line of the key, or on the line above it."""
    text = path.read_text()
    lines = text.splitlines()
    bare = [f"line {key.start_mark.line + 1}: {key.value}"
            for key in _keys(yaml.compose(text))
            if "#" not in lines[key.start_mark.line]
            and not lines[max(key.start_mark.line - 1, 0)].lstrip().startswith("#")]
    assert not bare


def test_the_real_data_example_describes_the_two_head_bench():
    config = ReconConfig.from_yaml(EXAMPLES / "pet_real_data.yaml")
    bench = bench_scanner(config.n_doi_bins)
    for name in ("n_sectors", "scanner_radius_mm", "crystals_per_sector_trans",
                 "crystals_per_sector_axial"):
        assert getattr(config, name) == getattr(bench, name), name
    assert config.outer_sipm_layers == 1
    assert config.min_sector_gap == 6


def test_the_scanner_block_gives_the_cameras_of_the_reference_ring():
    reference = yaml.safe_load((ROOT / "tests" / "golden" / "compton.yaml").read_text())
    for path in (QUICKSTART / "compton.yaml", EXAMPLES / "compton_osem.yaml"):
        assert _resolve_compton(path)["cameras"] == reference["cameras"], path


def test_the_shipped_compton_sensitivity_belongs_to_the_quickstart():
    """Its provenance is what the quickstart configuration expects."""
    config = _resolve_compton(QUICKSTART / "compton.yaml")
    set_constants_path(config["_constants_path"])
    cameras = setup_single_layer_cameras(config["cameras"])
    E0 = config["data"]["E0"]
    reco = Algorithm(config["lm_algo"], config["volume"], cameras, config["data"],
                     E0, "cpu")
    expected = sensitivity_models.build_sensitivity_provenance(
        config["sensitivity"], config["data"], config["volume"], config["_constants"],
        E0, sm_model=reco._sm_model, cameras=cameras,
        algo_config=config["lm_algo"])

    path = QUICKSTART / config["lm_algo"]["sensitivity_file"]
    found = sensitivity_models.read_sensitivity_provenance(path)

    assert sensitivity_models.compare_sensitivity_provenance(expected, found) == []
    assert "code_revision" not in found and "created" not in found
    assert load_volume(path).shape == tuple(config["volume"]["n_voxels"])


def test_the_shipped_compton_listmode_has_the_stated_events():
    with h5py.File(QUICKSTART / "data" / "compton_listmode.h5", "r") as f:
        events = f["listmode"][:]
    data = yaml.safe_load((QUICKSTART / "compton.yaml").read_text())["data"]
    distance = np.linalg.norm(events[:, 0:3] - events[:, 4:7], axis=1)
    kept = (distance >= data["d_min"]) & (events[:, 3] <= data["E1_max"])

    assert len(events) == 50_000
    assert int(kept.sum()) == 4257


@pytest.fixture
def quickstart(tmp_path, monkeypatch):
    """A fresh copy of the quickstart folder, as the working directory."""
    folder = tmp_path / "quickstart"
    shutil.copytree(QUICKSTART, folder, ignore=shutil.ignore_patterns("outputs"))
    monkeypatch.chdir(folder)
    return folder


def _distance_of_the_maximum_mm(path, voxel_mm):
    image = load_volume(path)
    index = np.unravel_index(int(np.argmax(image)), image.shape)
    return float(np.linalg.norm(
        (np.array(index) - (np.array(image.shape) - 1) / 2) * np.array(voxel_mm)))


def test_quickstart_pet_from_raw_singles_to_an_image(quickstart):
    assert main(["extract", "-c", "extraction.yaml"]) == 0
    events = read_listmode("outputs/pet_listmode/raw_singles.h5")
    assert len(events["crystal_id_1"]) == 4547
    with h5py.File("outputs/compton_listmode/raw_singles_compton.h5", "r") as f:
        assert len(f["listmode"]) == 3870

    assert main(["pet", "reconstruct", "-c", "pet.yaml"]) == 0

    image = Path("outputs/pet/osem_it10_8ss.h5")
    config = ReconConfig.from_yaml("pet.yaml")
    # the source is at the centre
    assert _distance_of_the_maximum_mm(image, config.voxel_size_mm) <= 1.0
    assert main(["mip", str(image)]) == 0


def test_quickstart_compton_from_the_listmode_to_an_image(quickstart):
    assert main(["compton", "reconstruct", "-c", "compton.yaml", "--device", "cpu"]) == 0

    image = Path("outputs/compton/recon/compton_listmode/quickstart/iter.20.h5")
    assert _distance_of_the_maximum_mm(image, (2.0, 2.0, 2.0)) <= 2.0
    assert main(["mip", str(image)]) == 0
