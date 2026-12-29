"""Tests of the listmode and calibration tools: merge, truth listmode, Doppler fit, bench geometry."""

import awkward as ak
import h5py
import numpy as np
import pytest
import torch
import uproot

from metreco.compton import fit_doppler, merge, truth_listmode
from metreco.compton.doppler_kernel import load_default_calibration
from metreco.errors import ConfigError, NoEventsError
from metreco.pet import bench_geometry


# --- merge ------------------------------------------------------------------

def _write_run(path, first, n):
    with h5py.File(path, "w") as f:
        f.create_dataset("listmode", data=np.arange(first, first + 9 * n,
                                                    dtype=np.float32).reshape(n, 9))


def test_merge_keeps_every_event_in_file_order(tmp_path):
    _write_run(tmp_path / "run_01_compton.h5", 900, 3)
    _write_run(tmp_path / "run_00_compton.h5", 0, 2)
    out = tmp_path / "out" / "merged.h5"

    assert merge.merge_listmodes(tmp_path, out) == 5
    with h5py.File(out) as f:
        lm = f["listmode"][:]
        assert f.attrs["n_source_files"] == 2
        assert f.attrs["length_units"] == "mm"
    np.testing.assert_array_equal(lm[:, 0], [0, 9, 900, 909, 918])


def test_merge_honours_n_max(tmp_path):
    _write_run(tmp_path / "run_00_compton.h5", 0, 2)
    _write_run(tmp_path / "run_01_compton.h5", 900, 3)
    assert merge.merge_listmodes(tmp_path, tmp_path / "m.h5", n_max=3) == 3
    with h5py.File(tmp_path / "m.h5") as f:
        np.testing.assert_array_equal(f["listmode"][:, 0], [0, 9, 900])


def test_merge_without_input_files_is_an_error(tmp_path):
    with pytest.raises(NoEventsError, match="compton.h5"):
        merge.merge_listmodes(tmp_path, tmp_path / "m.h5")
    assert not (tmp_path / "m.h5").exists()


# --- truth listmode ---------------------------------------------------------

# One photon per event: list of (process, head, submodule, crystal, energy keV)
# in time order. At 511 keV the Compton edge is 340.7 keV and the window of
# E1 + E2 is [434.35, 587.65] keV; the selection test uses min_energy_keV=180.
def _pair(e1, e2, head_2=0, sub_2=0):
    return [("compt", 0, 0, 10, e1), ("phot", head_2, sub_2, 40, e2)]


# events 1 and 2 are accepted; each of the others breaks exactly one rule
PHOTONS = {
    1: _pair(200.0, 311.0),
    2: [("compt", 3, 1, 5, 200.0), ("compt", 3, 1, 90, 100.0), ("phot", 3, 1, 90, 161.0)],
    3: _pair(200.0, 311.0) + [("phot", 0, 0, 70, 20.0)],          # three crystals
    4: _pair(200.0, 311.0, sub_2=1),                              # two submodules
    5: [("phot", 0, 0, 10, 200.0), ("compt", 0, 0, 40, 311.0)],   # photoelectric first
    6: _pair(200.0, 311.0, head_2=1),                             # two sectors
    7: _pair(170.0, 330.0),                                       # E1 below the minimum
    8: _pair(300.0, 170.0),                                       # E2 below the minimum
    9: _pair(350.0, 200.0),                                       # E1 above the Compton edge
    10: _pair(200.0, 220.0),                                      # sum below the window
    11: _pair(300.0, 300.0),                                      # sum above the window
}


def _write_hits(path, photons=PHOTONS):
    cols = {name: [] for name in truth_listmode.HIT_BRANCHES}
    for event, hits in photons.items():
        for i, (process, head, sub, crystal, energy) in enumerate(hits):
            cols["EventID"].append(event)
            cols["TrackID"].append(1)
            cols["GlobalTime"].append(float(i))
            cols["ProcessDefinedStep"].append(process)
            for axis, value in zip("XYZ", (102.0 + i, 1.0 * event, 0.5 * i)):
                cols[f"PostPosition_{axis}"].append(value)
                cols[f"EventPosition_{axis}"].append(0.0)
            cols["TotalEnergyDeposit"].append(energy / 1000.0)
            cols["PreStepUniqueVolumeID"].append(
                f"crystal_rep_{crystal}-0_0_{head}_0_{sub}_{crystal}")
    arrays = {k: np.array(v) for k, v in cols.items()
              if k not in ("ProcessDefinedStep", "PreStepUniqueVolumeID")}
    for k in ("ProcessDefinedStep", "PreStepUniqueVolumeID"):
        arrays[k] = ak.Array(cols[k])
    with uproot.recreate(path) as f:
        f["Hits"] = arrays


def _accepted(out, name, companion="companion_t.npz"):
    """(event ids, listmode) of one output file."""
    with h5py.File(out / name) as f:
        lm = f["listmode"][:]
        index = f["companion_index"][:]
    return np.load(out / companion)["event_id"][index], lm


def test_truth_listmode_accepts_and_rejects(tmp_path):
    hits = tmp_path / "hits"
    hits.mkdir()
    _write_hits(hits / "run_00_hits.root")
    out = tmp_path / "out"

    result = truth_listmode.generate(hits, out, "t", variant=["truth", "snap"],
                                     companion=True, min_energy_keV=180.0, n_workers=1)

    assert sorted(p.name for p in out.iterdir()) == [
        "companion_t.npz", "compton_snap_t.h5", "compton_truth_t.h5"]
    assert result["listmodes"] == {out / "compton_truth_t.h5": 2,
                                   out / "compton_snap_t.h5": 2}
    assert result["companion"] == out / "companion_t.npz"
    ids, lm = _accepted(out, "compton_truth_t.h5")
    np.testing.assert_array_equal(ids, [1, 2])
    np.testing.assert_allclose(lm[:, 3], [200.0, 200.0])
    # the energy of the second crystal of event 2 is the sum of its two deposits
    np.testing.assert_allclose(lm[:, 7], [311.0, 261.0])
    np.testing.assert_allclose(lm[:, 0:3], [[102, 1, 0], [102, 2, 0]])
    np.testing.assert_array_equal(lm[:, 8], [0, 3])
    with h5py.File(out / "compton_truth_t.h5") as f:
        assert f.attrs["n_after_energy_gate"] == 2
        assert f.attrs["generator"] == "metreco compton truth-listmode"


def test_truth_listmode_selects_blurred_files_on_the_blurred_energy(tmp_path):
    # 20 events just below the E1 threshold and 20 just above it
    photons = {i: _pair(175.0 if i <= 20 else 185.0, 300.0) for i in range(1, 41)}
    hits = tmp_path / "hits"
    hits.mkdir()
    _write_hits(hits / "run_00_hits.root", photons)
    out = tmp_path / "out"

    truth_listmode.generate(hits, out, "t", variant="truth", companion=True,
                            energy_blur_keV=10.0, min_energy_keV=180.0, seed=5, n_workers=1)

    base, _ = _accepted(out, "compton_truth_t.h5")
    blurred, lm = _accepted(out, "compton_truth_eblur10_t.h5")
    np.testing.assert_array_equal(base, np.arange(21, 41))
    # the documented stream of the energy blur of run 0
    e1 = np.repeat([175.0, 185.0], 20) + np.random.default_rng(5 + 1_000_000).normal(0, 10.0, 40)
    expected = np.arange(1, 41)[e1 >= 180.0]
    np.testing.assert_array_equal(blurred, expected)
    np.testing.assert_allclose(lm[:, 3], e1[e1 >= 180.0], rtol=1e-6)
    assert set(expected) - set(base) and set(base) - set(expected)


def test_truth_listmode_leaves_no_file_behind_after_a_failure(tmp_path):
    hits = tmp_path / "hits"
    hits.mkdir()
    _write_hits(hits / "run_00_hits.root")
    (hits / "run_01_hits.root").write_bytes(b"not a ROOT file")
    out = tmp_path / "out"
    out.mkdir()
    (out / "compton_truth_t.h5").write_bytes(b"earlier result")

    with pytest.raises(Exception):
        truth_listmode.generate(hits, out, "t", companion=True, n_workers=1)

    assert [p.name for p in out.iterdir()] == ["compton_truth_t.h5"]
    assert (out / "compton_truth_t.h5").read_bytes() == b"earlier result"


def test_truth_listmode_without_accepted_events_is_an_error(tmp_path):
    hits = tmp_path / "hits"
    hits.mkdir()
    _write_hits(hits / "run_00_hits.root")
    with pytest.raises(NoEventsError, match="energy gate"):
        truth_listmode.generate(hits, tmp_path / "out", "t", min_energy_keV=1000.0,
                                n_workers=1)
    assert list((tmp_path / "out").iterdir()) == []


def test_truth_listmode_rejects_an_unknown_variant(tmp_path):
    with pytest.raises(ConfigError, match="snapped"):
        truth_listmode.generate(tmp_path, tmp_path / "out", "t", variant=["snapped"])


# --- Doppler fit ------------------------------------------------------------

SIGMA_RAD = np.array([0.01, 0.05])
WEIGHT = np.array([0.6, 0.4])


def _write_mixture(tmp_path, n=100_000):
    rng = np.random.default_rng(0)
    component = rng.choice(2, size=n, p=WEIGHT)
    arm_deg = np.rad2deg(rng.normal(0.0, SIGMA_RAD[component]))
    beta_deg = rng.uniform(40.0, 80.0, size=n)
    with h5py.File(tmp_path / "lm.h5", "w") as f:
        lm = np.zeros((n, 9), dtype=np.float32)
        lm[:, 3] = 150.0
        lm[:, 4] = 5.0
        f["listmode"] = lm
        f["companion_index"] = np.arange(n)
    np.savez(tmp_path / "companion.npz", arm_deg=arm_deg.astype(np.float32),
             beta_energy_deg=beta_deg.astype(np.float32))
    return tmp_path / "lm.h5", tmp_path / "companion.npz"


def test_fit_doppler_recovers_a_known_mixture(tmp_path):
    listmode, companion = _write_mixture(tmp_path)
    result = fit_doppler.fit(listmode, companion, tmp_path / "calib.npz", K=2,
                             poly_degree=1, n_bins=4, d_min=1.0, e1_max=200.0,
                             beta_range_deg=(40.0, 80.0))

    assert result["n_selected"] == 100_000
    calib = load_default_calibration(result["out"])
    sigma, k = calib.mixture_params(np.array([45.0, 60.0, 75.0]))
    # 25 000 events per bin give a statistical error of about 1 % on each width
    # and 0.005 on each weight; the bounds are about five times that.
    np.testing.assert_allclose(sigma, np.repeat(SIGMA_RAD[:, None], 3, 1), rtol=0.05)
    np.testing.assert_allclose(k, np.repeat(WEIGHT[:, None], 3, 1), atol=0.025)
    population = str(np.load(result["out"])["fit_population"][0])
    assert population == "lm.h5, d>=1.0 mm, E1<=200.0 keV"


def test_fit_doppler_with_too_few_events_is_an_error(tmp_path):
    listmode, companion = _write_mixture(tmp_path, n=1000)
    with pytest.raises(NoEventsError, match="too few events"):
        fit_doppler.fit(listmode, companion, tmp_path / "calib.npz")


def test_fit_doppler_needs_the_companion_index(tmp_path):
    with h5py.File(tmp_path / "lm.h5", "w") as f:
        f["listmode"] = np.zeros((10, 9), dtype=np.float32)
    with pytest.raises(ConfigError, match="companion_index"):
        fit_doppler.fit(tmp_path / "lm.h5", tmp_path / "none.npz", tmp_path / "c.npz")


# --- bench geometry ---------------------------------------------------------

def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _write_acquisition(directory, axis, start, sense, n=3000):
    """Coincidences of a point source on the plate, seen by two facing heads."""
    from metreco.common.geometry.scanner import build_crystal_positions
    from metreco.common.io.listmode_hdf5 import write_listmode

    cfg = bench_geometry._scanner(10)
    front = build_crystal_positions(cfg)
    per_sector = cfg.crystals_per_sector
    for plate in range(0, 360, 30):
        rng = np.random.default_rng(plate)
        source = axis + _rot(sense * plate) @ start          # head frame
        # head frame = scanner model turned back by the plate angle
        sector_1 = plate // 30
        sector_2 = (sector_1 + 6) % 12
        cid_1 = sector_1 * per_sector + rng.integers(0, per_sector, n)
        doi_1 = rng.uniform(0.0, 20.0, n)
        doi_2 = rng.uniform(0.0, 20.0, n)
        normal_1 = _rot(plate) @ [1.0, 0.0]
        p1 = front[cid_1, :2] + doi_1[:, None] * normal_1
        x = _rot(plate) @ source                             # model frame
        direction = x - p1
        # where the line through the source reaches the depth doi_2 of head 2
        t = (-(cfg.scanner_radius_mm - 10.0 + doi_2) - p1 @ normal_1) / (direction @ normal_1)
        p2 = p1 + t[:, None] * direction
        ids_2 = sector_2 * per_sector + np.arange(32)        # one row of crystals
        tangent = _rot(plate) @ [0.0, 1.0]
        column = np.abs((p2 @ tangent)[:, None] - front[ids_2, :2] @ tangent)
        seen = column.min(1) < 0.8
        cid_2 = ids_2[column.argmin(1)]
        cid_2 += (cid_1 % per_sector) // 32 * 32             # same axial row
        write_listmode(directory / f"arm_180_plate_{plate}.h5",
                       cid_1[seen], cid_2[seen], doi_1[seen], doi_2[seen],
                       energy_1_keV=np.full(seen.sum(), 511.0),
                       energy_2_keV=np.full(seen.sum(), 511.0), config=cfg)


@pytest.mark.parametrize("sense", [1, -1])
def test_locate_recovers_the_plate_axis_and_the_sense(tmp_path, sense):
    axis, start = np.array([-3.0, 1.5]), np.array([5.0, 2.0])
    _write_acquisition(tmp_path, axis, start, sense)

    result = bench_geometry.locate(tmp_path, min_events=1000)

    circle = result["circles"][180]
    np.testing.assert_allclose(circle["C"], axis, atol=0.2)
    assert circle["s"] == sense
    assert circle["radius_mm"] == pytest.approx(np.hypot(*start), abs=0.2)
    assert len(result["files"]) == 12
    np.testing.assert_allclose(result["files"][0]["source_mm"], axis + start, atol=0.3)


def test_locate_on_an_empty_directory_is_an_error(tmp_path):
    with pytest.raises(NoEventsError):
        bench_geometry.locate(tmp_path)


def test_correct_without_files_of_the_requested_arms_is_an_error(tmp_path):
    with pytest.raises(NoEventsError, match="no files"):
        bench_geometry.correct(tmp_path, C=(0.0, 0.0), s=1, out_dir=tmp_path / "o",
                      sens_out=tmp_path / "s.h5")
    assert not (tmp_path / "o").exists()


def test_correct_rejects_a_bad_sense(tmp_path):
    with pytest.raises(ConfigError, match="s must be"):
        bench_geometry.correct(tmp_path, C=(0.0, 0.0), s=0, out_dir=tmp_path / "o",
                      sens_out=tmp_path / "s.h5")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_correct_moves_events_and_sensitivity_to_the_plate_axis(tmp_path):
    # One position at plate 0: the plate frame is the head frame moved by -C, so
    # with C equal to two voxels the sensitivity is the same image, two voxels on.
    lm_dir = tmp_path / "lm"
    lm_dir.mkdir()
    _write_acquisition(lm_dir, np.zeros(2), np.array([5.0, 2.0]), 1, n=200)
    for f in lm_dir.glob("*.h5"):
        if f.name != "arm_180_plate_0.h5":
            f.unlink()
    images, endpoints = [], []
    for i, c in enumerate((0.0, 8.0)):
        result = bench_geometry.correct(
            lm_dir, C=(c, 0.0), s=1, out_dir=tmp_path / f"o{i}", sens_out=tmp_path / f"s{i}.h5",
            image_shape=(20, 20, 9), fov_mm=(80.0, 80.0, 36.0), fov_radius=100.0,
            fov_half_height=0.0, psf=0.0, doi_bins=2)
        with h5py.File(result["sensitivity"]) as f:
            images.append(f["volume"][:])
        with h5py.File(result["listmode"]) as f:
            endpoints.append(f["events/endpoint_1_xyz"][:])

    np.testing.assert_allclose(endpoints[0] - endpoints[1], [[8.0, 0.0, 0.0]] * len(endpoints[0]),
                               atol=1e-4)
    assert images[0].shape == (20, 20, 9) and images[0].min() >= 0
    assert images[0][10, 10, 4] > 0
    np.testing.assert_allclose(images[1][:-2], images[0][2:], rtol=1e-3,
                               atol=1e-5 * images[0].max())
