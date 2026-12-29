"""Listmode and volume files are read back as they were written."""

from pathlib import Path

import h5py
import numpy as np

from metreco.cli import main
from metreco.common.io.coresi_listmode import CORESI_COLUMNS, write_coresi_listmode
from metreco.common.io.listmode_hdf5 import read_listmode, write_listmode
from metreco.common.io.volume_io import load_volume, save_volume
from metreco.common.visualization.mip import mip_along
from metreco.pet.sinogram import load_sinogram


def test_pet_listmode_round_trip(tmp_path):
    ids1 = np.array([0, 5, 12287], dtype=np.uint16)
    ids2 = np.array([6144, 7, 1], dtype=np.uint16)
    doi1 = np.array([0.0, 7.5, 19.9], dtype=np.float32)
    doi2 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    energy = np.array([511.0, 450.0, 560.0], dtype=np.float32)
    path = tmp_path / "pet.h5"

    write_listmode(path, ids1, ids2, doi1, doi2, energy, energy[::-1])
    data = read_listmode(path)

    for key, expected in [("crystal_id_1", ids1), ("crystal_id_2", ids2),
                          ("doi_1_mm", doi1), ("doi_2_mm", doi2),
                          ("energy_1_keV", energy), ("energy_2_keV", energy[::-1])]:
        np.testing.assert_array_equal(data[key], expected, err_msg=key)
    assert data["header"]["n_events"] == 3
    assert data["header"]["has_doi"]


def test_coresi_listmode_round_trip(tmp_path):
    events = {
        "truth_xyz_1": np.array([[100.0, 0.0, 0.0], [0.0, 101.0, 2.0]]),
        "truth_xyz_2": np.array([[108.0, 0.0, 1.0], [0.0, 110.0, 2.0]]),
        "energy_1_keV": np.array([200.0, 150.0]),
        "energy_2_keV": np.array([311.0, 361.0]),
        "rsector": np.array([0, 3]),
    }
    path = tmp_path / "cx.h5"

    assert write_coresi_listmode(path, events) == 2
    with h5py.File(path, "r") as f:
        data = f["listmode"][:]
        assert list(f.attrs["columns"]) == list(CORESI_COLUMNS)

    expected = np.column_stack([
        events["truth_xyz_1"], events["energy_1_keV"],
        events["truth_xyz_2"], events["energy_2_keV"], events["rsector"],
    ]).astype(np.float32)
    np.testing.assert_array_equal(data, expected)


def test_volume_round_trip(tmp_path):
    vol = np.random.default_rng(0).random((5, 6, 7)).astype(np.float32)
    path = save_volume(tmp_path / "vol", vol)
    assert path.suffix == ".h5"
    np.testing.assert_array_equal(load_volume(path), vol)


def test_mip_is_the_maximum_along_each_axis():
    vol = np.random.default_rng(1).random((3, 4, 5))
    for axis, shape in enumerate([(4, 5), (3, 5), (3, 4)]):
        projection = mip_along(vol, axis=axis)
        assert projection.shape == shape
        np.testing.assert_array_equal(projection, vol.max(axis=axis))


def test_sinogram_keeps_every_event(tmp_path):
    golden = Path(__file__).parent / "golden" / "pet_listmode.h5"
    n_events = len(read_listmode(golden)["crystal_id_1"])
    config = tmp_path / "sinogram.yaml"
    config.write_text("n_r: 8\nr_min_mm: -150\nr_max_mm: 150\nn_phi: 4\n"
                      "n_z: 4\nz_min_mm: -40\nz_max_mm: 40\n"
                      "n_dz: 4\ndz_min_mm: -80\ndz_max_mm: 80\n")
    out = tmp_path / "sinogram.h5"
    for extra in ([], ["--no-doi"]):
        assert main(["pet", "sinogram", "-c", str(config), "-i", str(golden),
                     "-o", str(out), *extra]) == 0
        sinogram, _, attrs = load_sinogram(out)
        assert n_events > 0 and sinogram.sum() == n_events
        assert attrs["n_events_total"] == n_events
        assert attrs["use_doi"] == (not extra)


def test_nema_lung_insert_with_half_height_zero_has_the_full_height():
    from metreco.simulation.ground_truth import make_ground_truth

    kwargs = {"lung_diameter_mm": 30.0, "lung_half_height_mm": 0.0,
              "sphere_diameters_mm": []}
    volume = make_ground_truth("nema", (41, 41, 13), (164.0, 164.0, 52.0), kwargs)
    assert volume[20, 20, 1:12].max() == 0.0
    assert volume[30, 20, 6] == 1.0
