"""Compton reconstruction: configuration, packaged data, sensitivity and the
`metreco compton` commands.

The reference files of tests/golden were computed on the CPU with the compiled
projector. Differences are relative to the maximum of the reference volume.

Compiling the projector takes several seconds, so the tests run it uncompiled
(`no_compile`), except in `compiled_run`.
"""
import copy
import functools
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from metreco.cli import main
from metreco.compton import data as compton_data
from metreco.compton.coresi import sensitivity as sens
from metreco.compton.coresi import single_layer_camera
from metreco.compton.coresi import system_matrix_model
from metreco.compton.coresi.main import resolve_config
from metreco.compton.coresi.single_layer_camera import (
    constants_path, set_constants_path, setup_single_layer_cameras)
from metreco.compton.geometry import ring_cameras
from metreco.compton.doppler_kernel import load_default_calibration, resolve_calibration
from metreco.errors import ConfigError, DeviceError, MetrecoError, NoEventsError

DEFAULT_NAME = "doppler_mixture_k4_pipeline511_12mod.npz"

GOLDEN = Path(__file__).resolve().parent / "golden"

# Measured differences from the references: none for the compiled projector on the
# CPU, 2e-5 uncompiled; on a GPU 1e-4 (image) and 9.6e-5 (sensitivity).
CPU_TOL = 1e-4
GPU_RECO_TOL = 1e-3
GPU_SENS_TOL = 5e-4

# Run directory of the golden configuration: resuming looks it up by name.
RUN_DIR = ("21x21x13__osem-ss1-g1__fm-c0r2a-arm-trunc3.14__cut-arm0-dmin0-e1max0__ev-2e+03"
           "__dop-doppler_mixture_k4_pipeline511_12mod__ekern-beta__nopen__nobkg__notv"
           "__compton_sensitivity")


_HAS_CPP_COMPILER = system_matrix_model._has_cpp_compiler


@pytest.fixture(scope="module", autouse=True)
def no_compile():
    """Run the projector uncompiled on the CPU."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(system_matrix_model, "_has_cpp_compiler", lambda: False)
        yield


@functools.lru_cache
def _parsed(path):
    return yaml.safe_load(path.read_text())


def read_yaml(path):
    """A copy of a YAML file; parsing the constants takes long, so it is done once."""
    return copy.deepcopy(_parsed(path))


def _config(**data):
    return {"data": {"E0": 511, **data}, "cameras": {}}


def test_reconstruction_config_resolves_from_an_empty_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = resolve_config(_config(), tmp_path / "config.yaml")
    assert config["_constants_path"] == compton_data.constants_path()
    assert config["_constants"]["materials"]["LYSO"]["density"] == 7.10
    assert config["data"]["doppler_calib"] == str(
        compton_data.packaged_calibration(511))
    assert load_default_calibration(config["data"]["doppler_calib"]).E_source_keV == 511


def test_constants_next_to_the_config_win(tmp_path):
    local = read_yaml(compton_data.constants_path())
    local["avogadro"] = 1.0
    (tmp_path / "constants.yaml").write_text(yaml.safe_dump(local))
    config = resolve_config(_config(), tmp_path / "config.yaml")
    assert config["_constants_path"] == tmp_path / "constants.yaml"
    assert config["_constants"]["avogadro"] == 1.0


def test_keys_that_nothing_reads_do_not_change_a_camera(tmp_path):
    """A constants file of an older version has keys the package has dropped."""
    local = read_yaml(compton_data.constants_path())
    local.update(avogadro=6.0e23, m_e=511, r_e=2.8e-13)
    local["materials"]["LYSO"].update(eff=1.0, moll_mass=440.8)
    (tmp_path / "constants.yaml").write_text(yaml.safe_dump(local))
    records = []
    for path in (None, tmp_path / "constants.yaml"):
        set_constants_path(path)
        camera, = setup_single_layer_cameras({**ring_cameras(), "n_cameras": 1})
        records.append(sens.camera_record(camera))
    set_constants_path(None)
    assert records[0] == records[1]


def test_cameras_default_to_the_packaged_constants(tmp_path, monkeypatch):
    (tmp_path / "constants.yaml").write_text("avogadro: 1\n")
    monkeypatch.chdir(tmp_path)
    set_constants_path(None)
    assert constants_path() == compton_data.constants_path()


@pytest.mark.parametrize("E,name", [(511, "pipeline511"), (364.49, "k4_364_"), (661.7, "k4_662_"),
                                    (909.15, "k4_909_"), (1274.5, "k4_1274_")])
def test_each_energy_finds_its_calibration(E, name):
    path = compton_data.packaged_calibration(E)
    assert name in path.name and path.is_file()
    assert load_default_calibration(path).E_source_keV == pytest.approx(E, abs=0.5)


@pytest.mark.parametrize("E,same_as", [(364, 364.49), (662, 661.7), (909, 909.15), (1275, 1274.5)])
def test_rounded_line_energies_are_accepted(E, same_as):
    assert compton_data.packaged_calibration(E) == compton_data.packaged_calibration(same_as)


@pytest.mark.parametrize("E", [140, 500, 600, 1000, 2000])
def test_other_energies_have_no_calibration(E):
    assert compton_data.packaged_calibration(E) is None


def test_unknown_energy_points_to_fit_doppler():
    with pytest.raises(FileNotFoundError, match="metreco compton fit-doppler"):
        resolve_calibration(None, 140)


def test_missing_explicit_path_is_not_replaced(tmp_path):
    with pytest.raises(FileNotFoundError, match="metreco compton fit-doppler"):
        resolve_calibration(str(tmp_path / "nope.npz"), 511)


def test_missing_explicit_path_mentions_the_packaged_one(tmp_path):
    with pytest.raises(FileNotFoundError, match="[Rr]emov.*data.doppler_calib.*packaged"):
        resolve_calibration(str(tmp_path / "nope.npz"), 511)
    with pytest.raises(FileNotFoundError) as error:
        resolve_calibration(str(tmp_path / "nope.npz"), 140)
    assert "packaged" not in str(error.value)


def test_explicit_path_wins_over_the_packaged_one(tmp_path):
    mine = tmp_path / DEFAULT_NAME
    shutil.copy(compton_data.packaged_calibration(511), mine)
    assert resolve_calibration(str(mine), 511) == str(mine)


def test_cuts_different_from_the_fit_are_logged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolve_config(_config(E0=662, E1_max=250, d_min=10), tmp_path / "config.yaml")
    assert "366.34" in caplog.text and "250" in caplog.text


def test_cuts_equal_to_the_fit_do_not_warn(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolve_config(_config(E0=662, E1_max=366, d_min=10), tmp_path / "config.yaml")
    assert not caplog.records


def test_default_calibration_has_no_recorded_cuts_and_does_not_warn(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        resolve_config(_config(E1_max=250), tmp_path / "config.yaml")
    assert not caplog.records


def test_packaged_calibrations_record_their_cuts():
    cuts = {364.49: 147.95, 661.7: 366.34, 909.15: 573.01, 1274.5: 898.43}
    paths = {compton_data.packaged_calibration(E): e1 for E, e1 in cuts.items()}
    paths[compton_data.constants_path().parent
          / "doppler_mixture_k4_511_12mod_dmin10_e250.npz"] = 250.0
    for path, e1_max in paths.items():
        with np.load(path) as d:
            assert float(d["fit_d_min_mm"][0]) == 10.0
            assert float(d["fit_E1_max_keV"][0]) == e1_max
            assert ".h5" not in str(d["fit_population"][0])


# --- sensitivity provenance ------------------------------------------------

def _provenance(calib):
    constants = read_yaml(compton_data.constants_path())
    return sens.build_sensitivity_provenance(
        {"sub_E": 10}, {"E0": 511, "doppler_calib": str(calib)},
        {"n_voxels": [3, 3, 3], "volume_dimensions": [3.0, 3.0, 3.0]}, constants, 511)


def _sensitivity_file(tmp_path, provenance):
    path = tmp_path / "sensitivity.h5"
    sens.write_sensitivity_provenance(path, provenance)
    return sens.read_sensitivity_provenance(path)


def _calibration(folder, content=b"calibration"):
    folder.mkdir(exist_ok=True)
    path = folder / DEFAULT_NAME
    path.write_bytes(content)
    return path


def test_moved_calibration_still_matches_the_sensitivity(tmp_path):
    loaded = _sensitivity_file(tmp_path, _provenance(_calibration(tmp_path / "a")))
    assert len(loaded["doppler_calib_sha256"]) == 64
    moved = _provenance(_calibration(tmp_path / "b"))
    assert sens.compare_sensitivity_provenance(moved, loaded) == []


def test_a_file_with_a_code_revision_still_loads(tmp_path):
    """Sensitivity files of older versions record ``code_revision``."""
    expected = _provenance(_calibration(tmp_path / "a"))
    loaded = _sensitivity_file(tmp_path, expected)
    loaded["code_revision"] = "0123abc"
    assert sens.compare_sensitivity_provenance(expected, loaded) == []


def test_edited_calibration_is_refused(tmp_path):
    loaded = _sensitivity_file(tmp_path, _provenance(_calibration(tmp_path / "a")))
    edited = _provenance(_calibration(tmp_path / "b", b"another fit"))
    with pytest.raises(ValueError, match="doppler_calib_sha256"):
        sens.compare_sensitivity_provenance(edited, loaded)


def test_differently_named_calibration_is_refused(tmp_path):
    loaded = _sensitivity_file(tmp_path, _provenance(_calibration(tmp_path / "a")))
    other = tmp_path / "other.npz"
    other.write_bytes(b"calibration")
    with pytest.raises(ValueError, match="doppler_calib:"):
        sens.compare_sensitivity_provenance(_provenance(other), loaded)


def test_unhashable_calibration_is_logged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        assert _provenance(tmp_path / "gone.npz")["doppler_calib_sha256"] is None
    assert "gone.npz" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        _provenance("single_gauss")
    assert not caplog.records


def test_sensitivity_without_a_digest_is_compared_by_name(tmp_path, caplog):
    expected = _provenance(_calibration(tmp_path / "a"))
    old = {k: v for k, v in expected.items() if k != "doppler_calib_sha256"}
    loaded = _sensitivity_file(tmp_path, old)
    assert "doppler_calib_sha256" not in loaded
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        assert sens.compare_sensitivity_provenance(expected, loaded) == []
    warning, = caplog.records
    assert "cannot be checked" in warning.message and "doppler_calib_sha256" in warning.message


# --- reconstruction and sensitivity on the golden configuration --------------

def make_config(tmp_path, **sections):
    """The golden configuration with its outputs in ``tmp_path``.

    A keyword replaces a top-level key; a mapping is merged into the section, a
    value of ``None`` removes the section.
    """
    cfg = read_yaml(GOLDEN / "compton.yaml")
    cfg["log_dir"] = str(tmp_path / "logs")
    cfg["data"]["file_name"] = str(GOLDEN / "compton_listmode.h5")
    cfg["sensitivity"]["save_dir"] = str(tmp_path / "sens")
    cfg["lm_algo"]["sensitivity_file"] = str(GOLDEN / "compton_sensitivity.h5")
    cfg["lm_algo"]["save_dir"] = str(tmp_path / "recon")
    for name, value in sections.items():
        if value is None:
            del cfg[name]
        elif isinstance(value, dict):
            cfg.setdefault(name, {}).update(value)
        else:
            cfg[name] = value
    path = tmp_path / "compton.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def small(tmp_path, **sections):
    """The golden configuration on few events, for what does not need the references."""
    sections["data"] = {"n_events": 200, **sections.get("data", {})}
    return make_config(tmp_path, **sections)


def reconstruct(path, device="cpu", **kwargs):
    from metreco.compton.coresi.main import run

    run(path, device=device, **kwargs)


def cut(tmp_path, **data):
    """The golden configuration with cuts on the data only: the sensitivity keeps
    the acceptance of the golden file, so that its consistency check passes."""
    return make_config(tmp_path, data=data, sensitivity={"d_min": 0.0})


def volume(path):
    with h5py.File(path) as f:
        return f["volume"][:]


def image(tmp_path, iteration=2):
    found, = (tmp_path / "recon").rglob(f"iter.{iteration}.h5")
    return volume(found)


def difference(got, reference):
    return np.abs(got - reference).max() / np.abs(reference).max()


@pytest.fixture(scope="module")
def reference_run(tmp_path_factory):
    """One reconstruction of the golden configuration, shared by the tests."""
    tmp = tmp_path_factory.mktemp("reference")
    reconstruct(make_config(tmp))
    return tmp


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """One reconstruction of few events, shared by the tests."""
    tmp = tmp_path_factory.mktemp("small")
    reconstruct(small(tmp))
    return tmp


@pytest.fixture
def finished_run(tmp_path, small_run):
    """A private copy of the outputs of the small reconstruction, to run over."""
    shutil.copytree(small_run / "recon", tmp_path / "recon")
    return tmp_path


@pytest.fixture(scope="module")
def computed_sensitivity(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sensitivity")
    command = ["compton", "sensitivity", "-c", str(make_config(tmp)), "--device", "cpu"]
    assert main(command) == 0
    return tmp / "sens" / "compton_sensitivity.h5"


def test_reconstruction_matches_the_reference(reference_run):
    assert difference(image(reference_run), volume(GOLDEN / "compton_it3.h5")) <= CPU_TOL
    run_dir, = (reference_run / "recon" / "compton_listmode").iterdir()
    assert run_dir.name == RUN_DIR


def test_crystal_lattice_sensitivity_matches_the_reference(computed_sensitivity):
    got = volume(computed_sensitivity)
    assert difference(got, volume(GOLDEN / "compton_sensitivity.h5")) <= CPU_TOL
    assert not (computed_sensitivity.parents[1] / "recon").exists()


def test_gpu_reconstruction_matches_the_reference(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    reconstruct(make_config(tmp_path), device="cuda")
    assert difference(image(tmp_path), volume(GOLDEN / "compton_it3.h5")) <= GPU_RECO_TOL
    reconstruct(make_config(tmp_path), device="cuda", sensitivity_only=True)
    got = volume(tmp_path / "sens" / "compton_sensitivity.h5")
    assert difference(got, volume(GOLDEN / "compton_sensitivity.h5")) <= GPU_SENS_TOL


def test_scanner_block_reconstructs_like_the_camera_blocks(tmp_path, small_run):
    path = small(tmp_path, cameras=None,
                       scanner={"n_sectors": 12, "scanner_radius_mm": 110.0})
    assert main(["compton", "reconstruct", "-c", str(path), "--device", "cpu"]) == 0
    np.testing.assert_array_equal(image(tmp_path), image(small_run))


def test_default_forward_model_is_cos0_rho2_attenuated():
    from metreco.compton.coresi.single_layer_camera import setup_single_layer_cameras
    from metreco.compton.coresi.system_matrix_model import SM_Model
    from metreco.compton.geometry import ring_cameras

    cfg = read_yaml(GOLDEN / "compton.yaml")
    algo = dict(cfg["lm_algo"])
    del algo["forward_model"]
    model = SM_Model(algo, cfg["volume"], setup_single_layer_cameras(ring_cameras()), 511, "cpu")
    assert (model.cos_power, model.rho_power, model.first_hit_attenuation) == (0, 2, True)


def test_cuts_apply_before_n_events():
    from metreco.compton.coresi.Events import Events
    from metreco.compton.coresi.single_layer_camera import setup_single_layer_cameras
    from metreco.compton.geometry import ring_cameras

    constants = read_yaml(compton_data.constants_path())
    with h5py.File(GOLDEN / "compton_listmode.h5") as f:
        raw = f["listmode"][:]
    kept = raw[np.linalg.norm(raw[:, :3] - raw[:, 4:7], axis=1) >= 10.0]
    assert not np.array_equal(kept[:100], raw[:100])

    events = Events(str(GOLDEN / "compton_listmode.h5"), constants, "cpu",
                    setup_single_layer_cameras(ring_cameras()), 100, 511, data_d_min=10.0)
    assert events.n_events == 100
    np.testing.assert_array_equal(events.V1.reshape(100, 3).numpy(), kept[:100, :3])


def test_data_settings_reach_the_events(tmp_path, monkeypatch):
    from metreco.compton.coresi import main as entry

    seen = {}

    def spy(*args, **kwargs):
        seen.update(args=args, kwargs=kwargs)
        raise NoEventsError("seen")

    monkeypatch.setattr(entry, "Events", spy)
    path = make_config(tmp_path, data={
        "n_events": 1500, "E1_max": 300.0, "E1_min": 60.0, "n_subsample": 700,
        "d_min": 5.0, "ring_min": 2, "n_best": 900, "max_ARM_sigma": 0.3})
    with pytest.raises(NoEventsError, match="seen"):
        reconstruct(path, allow_sens_mismatch=True)
    assert seen["args"][0] == str(GOLDEN / "compton_listmode.h5")
    assert seen["args"][4:7] == (1500, 511, 0.3)
    assert {k: v for k, v in seen["kwargs"].items() if k != "data_doppler_calib"} == {
        "data_E1_max": 300.0, "data_E1_min": 60.0, "data_n_subsample": 700,
        "data_d_min": 5.0, "data_ring_min": 2, "data_n_best": 900}


def test_constants_next_to_the_config_reach_the_cameras(tmp_path, small_run):
    constants = read_yaml(compton_data.constants_path())
    constants["materials"]["LYSO"]["density"] *= 3
    (tmp_path / "constants.yaml").write_text(yaml.safe_dump(constants))
    reconstruct(small(tmp_path))
    assert difference(image(tmp_path), image(small_run)) > 10 * CPU_TOL


def test_mismatched_sensitivity_is_refused_and_can_be_overridden(tmp_path):
    path = small(tmp_path, resolutions={"sigma_E_keV": 20.0})
    command = ["compton", "reconstruct", "-c", str(path), "--device", "cpu"]
    with pytest.raises(ConfigError, match="resolutions.sigma_E_keV"):
        reconstruct(path)
    assert not (tmp_path / "recon").exists()
    assert main(command + ["--allow-sens-mismatch"]) == 0
    assert np.isfinite(image(tmp_path)).all()


@pytest.mark.parametrize("data", [{"d_min": 1e4}, {"max_ARM_sigma": 1e-9}])
def test_no_surviving_events_is_an_error(tmp_path, data):
    with pytest.raises(NoEventsError, match="No events survived"):
        reconstruct(cut(tmp_path, **data))
    assert not (tmp_path / "recon").exists()


@pytest.mark.parametrize("sensitivity", [{"d_min": 1e4}, {"lm_max_arm_sigma": 1e-9}])
def test_sensitivity_without_events_is_an_error(tmp_path, sensitivity):
    with pytest.raises(NoEventsError, match="sensitivity"):
        reconstruct(make_config(tmp_path, sensitivity=sensitivity), sensitivity_only=True)
    assert not (tmp_path / "sens" / "compton_sensitivity.h5").exists()


@pytest.mark.parametrize("model", ["crystal_lattice", "solid_angle", "solid_angle_maxim"])
def test_sensitivity_E1_min_is_refused_for_every_model(tmp_path, model):
    path = make_config(tmp_path, sensitivity={"sensitivity_model": model, "E1_min": 50})
    with pytest.raises(ConfigError, match="lm_min_e1_keV"):
        reconstruct(path, sensitivity_only=True)


@pytest.mark.parametrize("sections, message", [
    ({"data": {"E0": 700}, "resolutions": None}, "Doppler calibration"),
    ({"data": {"E0": 750, "doppler_calib": "single_gauss"}, "resolutions": None,
      "lm_algo": {"use_sensitivity": 0}},
     "resolutions.sigma_E_keV"),
    ({"lm_algo": {"energy_kernel": "nothing"}}, "energy_kernel"),
    ({"sensitivity": {"sensitivity_model": "nothing"}}, "nothing"),
    ({"volume": None}, "volume"),
])
def test_invalid_settings_raise_an_error_instead_of_exiting(tmp_path, sections, message):
    with pytest.raises((MetrecoError, FileNotFoundError), match=message):
        reconstruct(make_config(tmp_path, **sections),
                    sensitivity_only="sensitivity" in sections)


def test_unavailable_device_fails_before_anything_is_written(tmp_path):
    with pytest.raises(DeviceError):
        reconstruct(make_config(tmp_path), device="tpu")
    assert not (tmp_path / "logs").exists()


# --- the run directory -------------------------------------------------------

@pytest.mark.parametrize("first_iter", [0, 3])
def test_other_geometry_does_not_share_a_run_directory(finished_run, first_iter):
    before = image(finished_run)
    path = small(finished_run, cameras=None, scanner={"scanner_radius_mm": 120.0},
                       lm_algo={"first_iter": first_iter, "last_iter": max(2, first_iter)})
    with pytest.raises(ConfigError, match="cameras"):
        reconstruct(path, allow_sens_mismatch=True)
    np.testing.assert_array_equal(image(finished_run), before)
    assert not list((finished_run / "recon").rglob("iter.3.h5"))


def _record(tmp_path):
    record, = (tmp_path / "recon").rglob("run_config.yaml")
    return record


def _log(tmp_path):
    return "".join(p.read_text() for p in (tmp_path / "logs").glob("coresi_*.log"))


def _snapshot(folder):
    return {p.relative_to(folder): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("key", ["cameras", "resolved_inputs"])
def test_an_incomplete_record_keeps_the_old_run(finished_run, key):
    record = _record(finished_run)
    saved = yaml.safe_load(record.read_text())
    del saved[key]
    record.write_text(yaml.safe_dump(saved))
    before = _snapshot(finished_run / "recon")

    with pytest.raises(ConfigError, match=f"cannot be checked: {key}") as error:
        reconstruct(small(finished_run))
    message = str(error.value)
    assert "DIFFERENT" not in message and "<absent>" not in message
    assert len(message.splitlines()) <= 12
    assert "lm_algo.save_file" in str(error.value)
    assert _snapshot(finished_run / "recon") == before

    reconstruct(small(finished_run, lm_algo={"first_iter": 3, "last_iter": 3}))
    assert image(finished_run, 3).any()
    assert f"cannot be checked: {key}" in _log(finished_run)
    # What the earlier iterations read is not known, so it is not written as if it were.
    assert key not in yaml.safe_load(record.read_text())


def test_record_holds_what_was_used(reference_run):
    used = yaml.safe_load(_record(reference_run).read_text())["resolved_inputs"]
    assert used["resolutions"] == {"sigma_planar_mm": 0.462, "sigma_DOI_mm": 1.274,
                                   "sigma_E_keV": 12.0, "doppler_C_LSO": pytest.approx(
                                       used["resolutions"]["doppler_C_LSO"])}
    for name in ("constants", "doppler_calib", "sensitivity"):
        assert len(used[f"{name}_sha256"]) == 64


def _copied_calibration(tmp_path):
    path = tmp_path / DEFAULT_NAME
    shutil.copy(resolve_calibration(None, 511), path)
    return path


@pytest.mark.parametrize("changed", [
    "resolutions.sigma_E_keV", "resolutions.sigma_DOI_mm", "doppler_calib_sha256",
    "constants_sha256", "sensitivity_sha256",
])
def test_rerun_with_other_inputs_is_refused(tmp_path, changed):
    """The paths in the configuration are the same: only the values differ."""
    calibration = _copied_calibration(tmp_path)
    sensitivity = tmp_path / "compton_sensitivity.h5"
    shutil.copy(GOLDEN / "compton_sensitivity.h5", sensitivity)
    constants = tmp_path / "constants.yaml"
    shutil.copy(compton_data.constants_path(), constants)
    sections = dict(data={"doppler_calib": str(calibration)},
                    lm_algo={"sensitivity_file": str(sensitivity), "last_iter": 0})
    reconstruct(small(tmp_path, **sections), allow_sens_mismatch=True)
    before = _snapshot(tmp_path / "recon")

    if changed.startswith("resolutions."):
        sections["resolutions"] = {changed.split(".")[1]: 3.0}
    elif changed == "doppler_calib_sha256":
        with np.load(calibration) as f:
            arrays = dict(f)
        np.savez(calibration, note=1, **arrays)
    elif changed == "constants_sha256":
        constants.write_text(constants.read_text() + "\nunused_key: 1\n")
    else:
        with h5py.File(sensitivity, "r+") as f:
            f["volume"][...] = 2 * f["volume"][:]
    with pytest.raises(ConfigError, match=f"resolved_inputs.{changed}"):
        reconstruct(small(tmp_path, **sections), allow_sens_mismatch=True)
    assert _snapshot(tmp_path / "recon") == before


def test_identical_rerun_keeps_the_files_it_did_not_write(finished_run):
    run_dir = _record(finished_run).parent
    (run_dir / "my_notes.txt").write_text("keep")
    (run_dir / "iter.9.h5").write_bytes(b"an iteration of the old run")
    reconstruct(small(finished_run))
    assert (run_dir / "my_notes.txt").read_text() == "keep"
    assert not (run_dir / "iter.9.h5").exists()


def test_a_directory_without_a_record_is_refused_and_left_intact(tmp_path):
    run_dir = tmp_path / "recon" / "input" / "mine"
    run_dir.mkdir(parents=True)
    shutil.copy(GOLDEN / "compton_listmode.h5", run_dir / "input.h5")
    before = _snapshot(run_dir)
    path = small(tmp_path, data={"file_name": str(run_dir / "input.h5")},
                       lm_algo={"save_file": "mine"})
    with pytest.raises(ConfigError, match="input.h5"):
        reconstruct(path)
    assert _snapshot(run_dir) == before


def test_old_images_stay_when_the_first_projection_fails(finished_run, monkeypatch):
    before = _snapshot(finished_run / "recon")

    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(system_matrix_model.SM_Model, "SM_arm", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        reconstruct(small(finished_run))
    assert _snapshot(finished_run / "recon") == before


def test_an_image_that_is_not_finite_is_not_written(tmp_path):
    sensitivity = tmp_path / "nan" / "compton_sensitivity.h5"
    sensitivity.parent.mkdir()
    shutil.copy(GOLDEN / "compton_sensitivity.h5", sensitivity)
    with h5py.File(sensitivity, "r+") as f:
        f["volume"][...] = np.nan
    path = small(tmp_path, lm_algo={"sensitivity_file": str(sensitivity)})
    with pytest.raises(MetrecoError, match="not finite"):
        reconstruct(path)
    assert not [p for p in (tmp_path / "recon").rglob("*") if p.is_file()]


def test_a_sensitivity_that_is_not_finite_is_not_written(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(sens, "crystal_lattice",
                        lambda *args, **kwargs: torch.full((21, 21, 13), float("nan")))
    with pytest.raises(MetrecoError, match="not finite"):
        reconstruct(make_config(tmp_path), sensitivity_only=True)
    assert not (tmp_path / "sens" / "compton_sensitivity.h5").exists()


# --- resume ------------------------------------------------------------------

def test_resume_may_change_the_iterations(finished_run):
    reconstruct(small(finished_run,
                            lm_algo={"first_iter": 3, "last_iter": 4, "save_every": 2}))
    assert image(finished_run, 4).any()


@pytest.mark.parametrize("lm_algo, error", [
    ({"first_iter": 7, "last_iter": 7}, FileNotFoundError),     # no iteration 6
    ({"first_iter": 3, "last_iter": 3}, ConfigError),           # iteration 2 of other shape
])
def test_refused_resume_leaves_the_record(finished_run, lm_algo, error):
    if error is ConfigError:
        previous, = (finished_run / "recon").rglob("iter.2.h5")
        with h5py.File(previous, "w") as f:
            f["volume"] = np.ones((3, 3, 3), np.float32)
    before = _snapshot(finished_run / "recon")
    with pytest.raises(error):
        reconstruct(small(finished_run, lm_algo=lm_algo))
    assert _snapshot(finished_run / "recon") == before


def test_resume_into_a_named_directory_needs_the_same_settings(tmp_path):
    reconstruct(small(tmp_path, data={"d_min": 0.0}, sensitivity={"d_min": 0.0}), allow_sens_mismatch=True)
    named = {"save_file": "mine", "last_iter": 0}
    reconstruct(small(tmp_path, lm_algo=named))
    before = _snapshot(tmp_path / "recon")
    path = small(tmp_path, data={"n_events": 100},
                       lm_algo={**named, "first_iter": 1, "last_iter": 1})
    with pytest.raises(ConfigError, match="data.n_events"):
        reconstruct(path)
    assert _snapshot(tmp_path / "recon") == before


# --- writing a sensitivity file ----------------------------------------------

def test_an_equal_sensitivity_file_is_written_again(
        tmp_path, computed_sensitivity, monkeypatch):
    import torch

    shutil.copytree(computed_sensitivity.parent, tmp_path / "sens")
    path = tmp_path / "sens" / computed_sensitivity.name
    values = torch.from_numpy(volume(path))
    monkeypatch.setattr(sens, "crystal_lattice", lambda *args, **kwargs: 2 * values)
    reconstruct(make_config(tmp_path), sensitivity_only=True)
    np.testing.assert_array_equal(volume(path), 2 * values.numpy())


@pytest.mark.parametrize("sections, key", [
    ({"volume": {"mask_radius_mm": 18.0}}, "mask_radius_mm"),
    ({"lm_algo": {"arm_sigma_scale": 2.0}}, "projector.arm_sigma_scale"),
])
def test_a_different_sensitivity_file_is_not_overwritten(
        tmp_path, computed_sensitivity, monkeypatch, sections, key):
    shutil.copytree(computed_sensitivity.parent, tmp_path / "sens")
    path = tmp_path / "sens" / computed_sensitivity.name
    before = path.read_bytes()
    monkeypatch.setattr(sens, "crystal_lattice",
                        lambda *args, **kwargs: pytest.fail("computed before the check"))
    with pytest.raises(ConfigError, match=key) as error:
        reconstruct(make_config(tmp_path, **sections), sensitivity_only=True)
    assert str(path) in str(error.value) and "sensitivity.file_name" in str(error.value)
    assert path.read_bytes() == before


def test_reconstruction_checks_the_new_provenance_keys(tmp_path, computed_sensitivity):
    path = make_config(tmp_path, volume={"mask_radius_mm": 18.0},
                       lm_algo={"sensitivity_file": str(computed_sensitivity)})
    with pytest.raises(ConfigError, match="mask_radius_mm"):
        reconstruct(path)


@pytest.mark.parametrize("suffix", [".npy", ".pt", ".raw"])
def test_a_sensitivity_without_provenance_is_logged(tmp_path, suffix):
    import torch

    values = volume(GOLDEN / "compton_sensitivity.h5")
    path = tmp_path / f"sensitivity{suffix}"
    if suffix == ".npy":
        np.save(path, values)
    elif suffix == ".pt":
        torch.save(torch.from_numpy(values), path)
    else:
        values.astype(np.float64).tofile(path)
    reconstruct(small(tmp_path, lm_algo={"sensitivity_file": str(path), "last_iter": 0}))
    assert _log(tmp_path).count("cannot be checked") == 1


def test_missing_sensitivity_block_is_named_by_its_key(tmp_path):
    reconstruct(small(tmp_path, sensitivity=None, lm_algo={"last_iter": 0}))
    log = _log(tmp_path)
    assert "no 'sensitivity' block" in log and "init_sensitivity" not in log


# --- logging -----------------------------------------------------------------

def test_library_writes_the_log_file_and_leaves_logging_alone(tmp_path):
    loggers = [logging.getLogger(n) for n in (None, "CORESI", "metreco")]
    before = [(lg.level, list(lg.handlers)) for lg in loggers]
    reconstruct(small(tmp_path))
    assert [(lg.level, list(lg.handlers)) for lg in loggers] == before
    log, = (tmp_path / "logs").glob("coresi_*.log")
    assert "Iteration 2 done" in log.read_text()


def test_log_file_records_why_a_run_stopped(tmp_path):
    with pytest.raises(NoEventsError):
        reconstruct(cut(tmp_path, d_min=1e4))
    log, = (tmp_path / "logs").glob("coresi_*.log")
    assert "No events survived" in log.read_text()


# --- commands ----------------------------------------------------------------

@pytest.mark.parametrize(
    "command", ["sensitivity", "reconstruct", "merge", "truth-listmode", "fit-doppler"])
def test_command_help(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["compton", command, "--help"])
    assert exc.value.code == 0
    assert f"metreco compton {command}" in capsys.readouterr().out


@pytest.fixture(scope="module")
def uncompiled_run(tmp_path_factory):
    """A reconstruction by the command, in a process that finds no C++ compiler."""
    tmp = tmp_path_factory.mktemp("uncompiled")
    (tmp / "bin").mkdir()
    env = {k: v for k, v in os.environ.items() if k != "CXX"}
    env.update(PATH=str(tmp / "bin"), CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, "-m", "metreco", "compton", "reconstruct",
         "-c", str(small(tmp, lm_algo={"last_iter": 0})), "--device", "cpu"],
        capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    return tmp, result.stderr


def test_reconstruction_without_a_cpp_compiler(uncompiled_run):
    tmp, log = uncompiled_run
    assert " INFO - " in log  # the command logs to the terminal
    assert log.count("No working C++ compiler") == 1
    assert "Using algorithm SM_arm" in log
    assert image(tmp, 0).any()


@pytest.fixture(scope="module")
def compiled_run(tmp_path_factory):
    """The golden reconstruction with the compiled projector."""
    if not _HAS_CPP_COMPILER():
        pytest.skip("no C++ compiler")
    tmp = tmp_path_factory.mktemp("compiled")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(system_matrix_model, "_has_cpp_compiler", _HAS_CPP_COMPILER)
        reconstruct(make_config(tmp))
    return tmp


def test_compiled_projector_agrees_with_the_uncompiled_one(reference_run, compiled_run):
    assert difference(image(compiled_run), volume(GOLDEN / "compton_it3.h5")) <= CPU_TOL
    assert difference(image(reference_run), image(compiled_run)) <= CPU_TOL


def test_command_without_events_is_a_one_line_error(tmp_path, capsys):
    path = cut(tmp_path, d_min=1e4)
    assert main(["compton", "reconstruct", "-c", str(path), "--device", "cpu"]) == 2
    assert capsys.readouterr().err.strip().splitlines()[-1].startswith(
        "metreco: error: No events survived")


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "a: [unclosed"])
def test_unreadable_config_is_a_one_line_error(tmp_path, capsys, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    assert main(["compton", "reconstruct", "-c", str(path), "--device", "cpu"]) == 2
    line, = capsys.readouterr().err.strip().splitlines()
    assert line.startswith("metreco: error: ") and str(path) in line


def test_merge_keeps_every_event_in_order(tmp_path):
    rows = np.arange(45, dtype=np.float32).reshape(5, 9)
    for name, part in (("b_compton.h5", rows[3:]), ("a_compton.h5", rows[:3])):
        with h5py.File(tmp_path / name, "w") as f:
            f.create_dataset("listmode", data=part)
    out = tmp_path / "out" / "merged.h5"
    for extra, expected in (([], rows), (["--n-max", "4"], rows[:4])):
        assert main(["compton", "merge", str(tmp_path), "-o", str(out)] + extra) == 0
        with h5py.File(out) as f:
            np.testing.assert_array_equal(f["listmode"][:], expected)


def test_truth_listmode_passes_every_option(monkeypatch):
    from metreco.compton import truth_listmode

    seen = {}
    monkeypatch.setattr(truth_listmode, "generate", lambda *a, **k: seen.update(args=a, kw=k))
    assert main(["compton", "truth-listmode", "hits", "-o", "out", "--tag", "t",
                 "--variant", "snap", "--variant", "truth", "--companion",
                 "--energy-blur-keV", "5", "--e-source-keV", "662", "--n-runs", "2"]) == 0
    assert seen["args"] == (Path("hits"), Path("out"), "t")
    assert seen["kw"] == dict(
        variant=["snap", "truth"], companion=True, energy_blur_keV=5.0, doi_fwhm_mm=3.0,
        min_energy_keV=50.0, e_source_keV=662.0, photopeak_frac=0.15, seed=20260823,
        n_workers=20, n_runs=2, n_sectors=12, scanner_radius_mm=110.0)


def test_fit_doppler_passes_every_option(monkeypatch):
    from metreco.compton import fit_doppler

    seen = {}
    monkeypatch.setattr(fit_doppler, "fit", lambda *a, **k: seen.update(args=a, kw=k))
    assert main(["compton", "fit-doppler", "lm.h5", "companion.npz", "-o", "cal.npz",
                 "--K", "2", "--e1-max", "250", "--beta-range-deg", "20", "90"]) == 0
    assert seen["args"] == (Path("lm.h5"), Path("companion.npz"), Path("cal.npz"))
    assert seen["kw"] == dict(
        K=2, poly_degree=3, d_min=0.0, e1_max=250.0, e1_min=50.0,
        beta_range_deg=[20.0, 90.0], e_source_keV=511.0, n_bins=16, max_events=8_000_000,
        em_iter=400, seed=20260823)


# --- the energy resolution of a source line ----------------------------------

@pytest.mark.parametrize("E0", [511, 511.0])
def test_energy_resolution_override_ignores_the_spelling_of_E0(tmp_path, E0):
    config = resolve_config({**_config(E0=E0), "resolutions": {"sigma_E_keV": 12.0}},
                            tmp_path / "config.yaml")
    assert config["_constants"]["energy_resolutions"]["energy_511"]["sigma_E"] == 12.0
    assert "energy_511.0" not in config["_constants"]["energy_resolutions"]


def test_float_E0_reconstructs_like_the_integer_one(tmp_path, small_run):
    reconstruct(small(tmp_path, data={"E0": 511.0}))
    np.testing.assert_array_equal(image(tmp_path), image(small_run))


@pytest.mark.parametrize("settings, sensitivity_only", [
    ({}, False),                                  # checking the sensitivity file
    ({"lm_algo": {"use_sensitivity": 0}}, False),  # reading the events
    ({}, True),                                   # computing the sensitivity
])
@pytest.mark.parametrize("E0", [364.49, 661.7, 909.15, 1274.5])
def test_line_without_a_packaged_energy_resolution_says_what_to_set(
        tmp_path, E0, settings, sensitivity_only):
    path = make_config(tmp_path, data={"E0": E0}, resolutions=None, **settings)
    with pytest.raises(ConfigError, match="resolutions.sigma_E_keV") as error:
        reconstruct(path, sensitivity_only=sensitivity_only, allow_sens_mismatch=True)
    assert f"{E0} keV" in str(error.value)


def test_truth_listmode_workers_are_spawned_and_change_nothing(tmp_path, recwarn):
    from metreco.compton import truth_listmode
    from test_tools import _write_hits

    hits = tmp_path / "hits"
    hits.mkdir()
    for run_id in range(3):
        _write_hits(hits / f"run_{run_id:02d}_hits.root")
    for workers in (1, 2):
        truth_listmode.generate(hits, tmp_path / str(workers), "t", companion=True,
                                min_energy_keV=180.0, energy_blur_keV=5.0,
                                n_workers=workers)
    for one in sorted((tmp_path / "1").glob("*.h5")):
        with h5py.File(one) as a, h5py.File(tmp_path / "2" / one.name) as b:
            for name in a:
                np.testing.assert_array_equal(a[name][:], b[name][:])
    assert not [w for w in recwarn if "fork" in str(w.message)]


# --- the volume of the crystal_lattice sensitivity ---------------------------

@pytest.mark.parametrize("volume_keys, message", [
    ({"volume_centre": [2, 0, 0]}, "volume.volume_centre"),
    ({"volume_centre": [0, 2, 0]}, "volume.volume_centre"),
    ({"volume_centre": [0, 0, 2]}, "volume.volume_centre"),
    ({"n_voxels": [21, 19, 13], "volume_dimensions": [42.0, 38.0, 26.0]}, "volume.n_voxels"),
    ({"volume_dimensions": [42.0, 40.0, 26.0]}, "volume.volume_dimensions"),
])
def test_ring_sensitivity_refuses_a_volume_it_cannot_fold(tmp_path, volume_keys, message):
    with pytest.raises(ConfigError, match=message):
        reconstruct(make_config(tmp_path, volume=volume_keys), sensitivity_only=True)
    assert not (tmp_path / "sens" / "compton_sensitivity.h5").exists()


def _one_submodule():
    """A camera that is one submodule, in the place of sector 0."""
    from metreco.compton.geometry import ring_cameras

    cameras = ring_cameras()
    cameras["n_cameras"] = 1
    cameras["common_attributes"].update(n_submodules_per_side=1, size=[25.53, 25.53, 20.0])
    return {key: cameras[key] for key in ("n_cameras", "common_attributes", "position_0")}


def test_single_submodule_sensitivity_is_right_off_centre(tmp_path):
    """The same voxels, in a centred volume and as the corner of it, differ only
    by the overall normalisation."""
    values = {}
    for name, size, centre in (("large", 12, [0, 0, 0]), ("corner", 6, [6, -6, 6])):
        (tmp_path / name).mkdir()
        path = make_config(
            tmp_path / name, cameras=_one_submodule(),
            volume={"n_voxels": [size] * 3, "volume_dimensions": [2.0 * size] * 3,
                    "volume_centre": centre, "mask_radius_mm": 100.0})
        reconstruct(path, sensitivity_only=True)
        values[name] = volume(tmp_path / name / "sens" / "compton_sensitivity.h5")
    ratio = values["corner"] / values["large"][6:, :6, 6:]
    np.testing.assert_allclose(ratio, ratio.mean(), rtol=1e-4)


# --- the provenance of the solid-angle sensitivities -------------------------

def _solid_angle(model="solid_angle", E0=511, **sensitivity):
    constants = read_yaml(compton_data.constants_path())
    return sens.build_sensitivity_provenance(
        {"sensitivity_model": model, "sub_N": [2, 2, 2], "include_attenuation": True,
         **sensitivity}, {"E0": E0},
        {"n_voxels": [3, 3, 3], "volume_dimensions": [3.0, 3.0, 3.0]}, constants, E0)


@pytest.mark.parametrize("model", ["solid_angle", "solid_angle_maxim"])
@pytest.mark.parametrize("change, key", [
    ({"sub_N": [2, 2, 3]}, "sub_N"),
    ({"include_attenuation": False}, "include_attenuation"),
    ({"E0": 662}, "E0_keV"),
])
def test_solid_angle_provenance_refuses_other_settings(tmp_path, model, change, key):
    loaded = _sensitivity_file(tmp_path, _solid_angle(model))
    assert sens.compare_sensitivity_provenance(_solid_angle(model), loaded) == []
    with pytest.raises(ConfigError, match=f"solid_angle.{key}"):
        sens.compare_sensitivity_provenance(_solid_angle(model, **change), loaded)


def test_solid_angle_file_without_the_new_fields_loads_with_a_warning(tmp_path, caplog):
    old = _solid_angle()
    del old["solid_angle"]
    loaded = _sensitivity_file(tmp_path, old)
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        assert sens.compare_sensitivity_provenance(_solid_angle(), loaded) == []
    assert "cannot be checked" in caplog.text and "solid_angle.sub_N" in caplog.text


# --- the provenance keys of every model --------------------------------------

def _full_provenance(model="crystal_lattice", *, volume=None, cameras=None, algo=None,
                     E0=511):
    from metreco.compton.coresi.Events import energy_resolution_key
    from metreco.compton.coresi.single_layer_camera import setup_single_layer_cameras

    cfg = read_yaml(GOLDEN / "compton.yaml")
    if cameras is None:
        cameras = cfg["cameras"]
    constants = read_yaml(compton_data.constants_path())
    constants["energy_resolutions"].setdefault(energy_resolution_key(E0), {"sigma_E": 12.0})
    return sens.build_sensitivity_provenance(
        {**cfg["sensitivity"], "sensitivity_model": model, "sub_N": [2, 2, 2],
         "include_attenuation": True},
        {"E0": E0}, {**cfg["volume"], **(volume or {})},
        constants, E0,
        cameras=setup_single_layer_cameras(cameras),
        algo_config={**cfg["lm_algo"], **(algo or {})})


def _cameras(change):
    cameras = read_yaml(GOLDEN / "compton.yaml")["cameras"]
    change(cameras)
    return cameras


_CAMERA_CHANGES = {
    "cameras.center": lambda c: c["position_0"].update(center=[120.0, 0.0, 0.0]),
    "cameras.Ox": lambda c: c["position_0"].update(Ox=[0, 0, -1]),
    "cameras.Oy": lambda c: c["position_0"].update(Oy=[0, -1, 0]),
    "cameras.Oz": lambda c: c["position_0"].update(Oz=[1, 0, 0]),
    "cameras.number": lambda c: c.update(n_cameras=11),
    "cameras.size": lambda c: c["common_attributes"].update(size=[51.13, 51.13, 15.0]),
    "cameras.frame_origin": lambda c: c["common_attributes"].update(frame_origin=[1, 0, 0]),
    "cameras.material": lambda c: c["common_attributes"].update(material="LSO"),
}


def _assert_refused(tmp_path, model, changed, key):
    loaded = _sensitivity_file(tmp_path, _full_provenance(model))
    assert sens.compare_sensitivity_provenance(_full_provenance(model), loaded) == []
    with pytest.raises(ConfigError, match=rf"\b{key}:"):
        sens.compare_sensitivity_provenance(changed, loaded)


@pytest.mark.parametrize("model", ["crystal_lattice", "solid_angle", "solid_angle_maxim"])
def test_every_model_records_the_mask_radius(tmp_path, model):
    changed = _full_provenance(model, volume={"mask_radius_mm": 18.0})
    _assert_refused(tmp_path, model, changed, "mask_radius_mm")


def test_the_default_mask_radius_is_recorded_resolved():
    assert _full_provenance(volume={"mask_radius_mm": None})["mask_radius_mm"] == 20.0


@pytest.mark.parametrize("key", _CAMERA_CHANGES)
@pytest.mark.parametrize("model", ["crystal_lattice", "solid_angle"])
def test_every_model_records_the_cameras(tmp_path, model, key):
    changed = _full_provenance(model, cameras=_cameras(_CAMERA_CHANGES[key]))
    _assert_refused(tmp_path, model, changed, key)


@pytest.mark.parametrize("model, key", [("crystal_lattice", "E0_keV"),
                                        ("solid_angle", "solid_angle.E0_keV"),
                                        ("solid_angle_maxim", "solid_angle.E0_keV")])
def test_every_model_records_the_source_energy(tmp_path, model, key):
    loaded = _sensitivity_file(tmp_path, _full_provenance(model))
    with pytest.raises(ConfigError, match=rf"\b{key}:"):
        sens.compare_sensitivity_provenance(_full_provenance(model, E0=511.5), loaded)


@pytest.mark.parametrize("base, change, key", [
    ({}, {"cone_thickness": "par", "width_factor": 1.0, "n_sigma": 2.0}, "cone_thickness"),
    ({"cone_thickness": "par", "width_factor": 1.0, "n_sigma": 2.0}, {"n_sigma": 3.0},
     "n_sigma"),
    ({"cone_thickness": "par", "width_factor": 1.0, "n_sigma": 2.0}, {"width_factor": 2.0},
     "width_factor"),
    ({}, {"energy_kernel": "espace"}, "energy_kernel"),
    ({}, {"arm_sigma_scale": 2.0}, "arm_sigma_scale"),
    ({}, {"fixed_arm_sigma_deg": 3.0}, "fixed_arm_sigma_deg"),
    ({}, {"voxel_integration": True}, "voxel_integration"),
])
def test_crystal_lattice_records_the_projector(tmp_path, base, change, key):
    loaded = _sensitivity_file(tmp_path, _full_provenance(algo=base))
    with pytest.raises(ConfigError, match=rf"projector\.{key}:"):
        sens.compare_sensitivity_provenance(_full_provenance(algo={**base, **change}), loaded)


def test_a_file_without_the_new_keys_gives_one_warning(caplog, tmp_path):
    expected = _full_provenance()
    old = {k: v for k, v in expected.items()
           if k not in ("mask_radius_mm", "E0_keV", "cameras", "projector")}
    loaded = _sensitivity_file(tmp_path, old)
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        assert sens.compare_sensitivity_provenance(expected, loaded) == []
    warning, = caplog.records
    for key in ("mask_radius_mm", "E0_keV", "cameras.center", "projector.cone_thickness"):
        assert key in warning.message


# --- the resolved record -----------------------------------------------------

def _without(path, *keys):
    """Remove the keys ``section.name`` from a configuration file."""
    cfg = yaml.safe_load(path.read_text())
    for key in keys:
        section, name = key.split(".")
        cfg[section].pop(name, None)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


_DEFAULTED = ("lm_algo.gamma", "lm_algo.energy_kernel", "lm_algo.fixed_arm_sigma_deg",
              "data.d_min", "data.E1_max", "volume.mask_radius_mm")


@pytest.fixture(scope="module")
def defaulted_run(tmp_path_factory):
    """A named run of one iteration whose configuration leaves the defaults out."""
    tmp = tmp_path_factory.mktemp("defaulted")
    reconstruct(_without(small(tmp, lm_algo={"save_file": "mine", "last_iter": 0}),
                         *_DEFAULTED))
    return tmp


def _second(tmp_path, sections, **lm_algo):
    sections = {k: dict(v) for k, v in sections.items()}
    sections.setdefault("lm_algo", {}).update({"save_file": "mine", "last_iter": 0, **lm_algo})
    path = small(tmp_path, **sections)
    named = {f"{s}.{k}" for s, v in sections.items() for k in v}
    return _without(path, *[k for k in _DEFAULTED if k not in named])


@pytest.mark.parametrize("sections, key", [
    ({"lm_algo": {"gamma": 0.5}}, "lm_algo.gamma"),
    ({"volume": {"mask_radius_mm": 18.0}}, "volume.mask_radius_mm"),
    ({"data": {"d_min": 5.0}}, "data.d_min"),
    ({"data": {"E1_max": 300.0}}, "data.E1_max"),
    ({"data": {"n_subsample": 100}}, "data.n_subsample"),
    ({"lm_algo": {"energy_kernel": "espace"}}, "lm_algo.energy_kernel"),
    ({"lm_algo": {"penalty": "rdp", "beta": 0.1}}, "lm_algo.penalty"),
    ({"lm_algo": {"fixed_arm_sigma_deg": 3.0}}, "lm_algo.fixed_arm_sigma_deg"),
])
@pytest.mark.parametrize("first_iter", [0, 1])
def test_a_setting_that_appears_is_a_difference(
        tmp_path, defaulted_run, sections, key, first_iter):
    shutil.copytree(defaulted_run / "recon", tmp_path / "recon")
    before = _snapshot(tmp_path / "recon")
    path = _second(tmp_path, sections, first_iter=first_iter, last_iter=first_iter)
    with pytest.raises(ConfigError, match=key):
        reconstruct(path, allow_sens_mismatch=True)
    assert _snapshot(tmp_path / "recon") == before


@pytest.mark.parametrize("first_iter", [0, 1])
def test_a_default_written_out_is_no_difference(tmp_path, defaulted_run, first_iter):
    shutil.copytree(defaulted_run / "recon", tmp_path / "recon")
    written = {"lm_algo": {"gamma": 1, "energy_kernel": "beta", "fixed_arm_sigma_deg": 0},
               "data": {"d_min": 0, "E1_max": None}, "volume": {"mask_radius_mm": 20}}
    reconstruct(_second(tmp_path, written, first_iter=first_iter, last_iter=first_iter))
    assert "cannot be checked: lm_algo" not in _log(tmp_path)
    assert "cannot be checked: data" not in _log(tmp_path)


# --- files are compared by what they hold ------------------------------------

def _inputs(folder):
    folder.mkdir()
    shutil.copy(GOLDEN / "compton_listmode.h5", folder / "lm.h5")
    shutil.copy(GOLDEN / "compton_sensitivity.h5", folder / "compton_sensitivity.h5")
    return dict(
        data={"file_name": str(folder / "lm.h5"),
              "doppler_calib": str(_copied_calibration(folder))},
        lm_algo={"sensitivity_file": str(folder / "compton_sensitivity.h5"),
                 "save_file": "mine", "last_iter": 0})


@pytest.mark.parametrize("first_iter", [0, 1])
def test_moved_inputs_are_the_same_inputs(tmp_path, first_iter):
    reconstruct(small(tmp_path, **_inputs(tmp_path / "a")), allow_sens_mismatch=True)
    moved = _inputs(tmp_path / "b")
    moved["lm_algo"].update(first_iter=first_iter, last_iter=first_iter)
    reconstruct(small(tmp_path, **moved), allow_sens_mismatch=True)
    assert image(tmp_path, first_iter).any()


@pytest.mark.parametrize("change", ["last row", "rows"])
def test_another_list_mode_of_the_same_name_is_refused(tmp_path, change):
    sections = _inputs(tmp_path / "a")
    reconstruct(small(tmp_path, **sections), allow_sens_mismatch=True)
    with h5py.File(tmp_path / "a" / "lm.h5", "r+") as f:
        rows = f["listmode"][:]
        del f["listmode"]
        if change == "rows":
            rows = rows[:-1]
        else:
            rows[-1, 3] += 1
        f["listmode"] = rows
    with pytest.raises(ConfigError, match="resolved_inputs.listmode"):
        reconstruct(small(tmp_path, **sections), allow_sens_mismatch=True)


def test_messages_show_plain_values(finished_run):
    with pytest.raises(ConfigError) as error:
        reconstruct(small(finished_run, cameras=None, scanner={"scanner_radius_mm": 120.0},
                          resolutions={"sigma_E_keV": 20.0}), allow_sens_mismatch=True)
    message = str(error.value)
    assert "cameras.center: differs" in message
    assert "resolutions.sigma_E_keV: on disk 12.0, this run 20.0" in message
    assert not any(text in message for text in ("np.", "<absent>", "[", "array("))
    assert len(message.splitlines()) <= 12


@pytest.mark.parametrize("sections", [
    {"volume": {"mask_radius_mm": 18.0}}, {"sensitivity": {"sub_E": 30}}])
def test_the_refusal_to_overwrite_shows_plain_values(
        tmp_path, computed_sensitivity, sections):
    shutil.copytree(computed_sensitivity.parent, tmp_path / "sens")
    with pytest.raises(ConfigError) as error:
        reconstruct(make_config(tmp_path, **sections), sensitivity_only=True)
    assert not any(t in str(error.value) for t in ("np.", "<absent>", "array("))


def _lattice_provenance(tmp_path, name, content):
    (tmp_path / name).mkdir(exist_ok=True)
    path = tmp_path / name / "efficiency.npz"
    path.write_bytes(content)
    cfg = read_yaml(GOLDEN / "compton.yaml")
    return sens.build_sensitivity_provenance(
        {**cfg["sensitivity"], "selection_eff": str(path)}, {"E0": 511}, cfg["volume"],
        read_yaml(compton_data.constants_path()), 511)


def test_the_selection_efficiency_is_compared_by_content(tmp_path):
    loaded = _sensitivity_file(tmp_path, _lattice_provenance(tmp_path, "a", b"one"))
    moved = _lattice_provenance(tmp_path, "b", b"one")
    assert sens.compare_sensitivity_provenance(moved, loaded) == []
    with pytest.raises(ConfigError, match="selection_eff_sha256"):
        sens.compare_sensitivity_provenance(
            _lattice_provenance(tmp_path, "a", b"two"), loaded)


@pytest.mark.parametrize("key, column", [("density", None), ("attenuation_sha256", 4)])
def test_the_material_is_recorded_by_its_values(tmp_path, monkeypatch, key, column):
    loaded = _sensitivity_file(tmp_path, _full_provenance())
    constants = read_yaml(compton_data.constants_path())
    material = constants["materials"]["LYSO"]
    if column is None:
        material["density"] *= 1.1
    else:
        material["NIST"][5][column] *= 1.1
    (tmp_path / "constants.yaml").write_text(yaml.safe_dump(constants))
    monkeypatch.setattr(single_layer_camera, "_CONSTANTS_PATH", tmp_path / "constants.yaml")
    with pytest.raises(ConfigError, match=f"cameras.{key}"):
        sens.compare_sensitivity_provenance(_full_provenance(), loaded)


@pytest.mark.parametrize("field, shift, same", [
    ("center", 5e-4, True), ("center", 2e-3, False),
    ("Ox", 5e-7, True), ("Ox", 1e-5, False),
])
def test_camera_poses_are_compared_with_a_tolerance(tmp_path, field, shift, same):
    def change(c):
        c["position_0"][field] = [c["position_0"][field][0], shift,
                                  c["position_0"][field][2]]

    loaded = _sensitivity_file(tmp_path, _full_provenance())
    changed = _full_provenance(cameras=_cameras(change))
    if same:
        assert sens.compare_sensitivity_provenance(changed, loaded) == []
    else:
        with pytest.raises(ConfigError, match=f"cameras.{field}"):
            sens.compare_sensitivity_provenance(changed, loaded)


def test_the_scanner_block_is_the_same_run_as_the_camera_blocks(finished_run):
    reconstruct(small(finished_run, cameras=None,
                      scanner={"n_sectors": 12, "scanner_radius_mm": 110.0}))


def test_log_files_may_go_to_the_run_directory(tmp_path):
    run_dir = tmp_path / "recon" / "compton_listmode" / "mine"
    path = small(tmp_path, log_dir=str(run_dir),
                 lm_algo={"save_file": "mine", "last_iter": 0})
    reconstruct(path)
    assert (run_dir / "iter.0.h5").exists() and list(run_dir.glob("coresi_*.log"))


def _one_line(error, text):
    assert str(text) in str(error.value) and len(str(error.value).splitlines()) == 1


@pytest.mark.parametrize("text", ["cameras: [", "", "data: {}\n"])
def test_a_broken_run_record_is_a_one_line_error(finished_run, text):
    record = _record(finished_run)
    record.write_text(text)
    with pytest.raises(ConfigError) as error:
        reconstruct(small(finished_run))
    _one_line(error, record)


@pytest.mark.parametrize("content", ["text", "truncated"])
def test_a_broken_sensitivity_file_in_the_way_is_a_one_line_error(
        tmp_path, computed_sensitivity, content):
    path = tmp_path / "sens" / "compton_sensitivity.h5"
    path.parent.mkdir()
    path.write_bytes(b"not HDF5" if content == "text"
                     else computed_sensitivity.read_bytes()[:1000])
    with pytest.raises(ConfigError) as error:
        reconstruct(make_config(tmp_path), sensitivity_only=True)
    _one_line(error, path)


@pytest.mark.parametrize("key", ["crystal_pitch_mm", "n_crystals_per_submodule"])
def test_a_crystal_lattice_needs_its_crystals(tmp_path, key):
    cameras = read_yaml(GOLDEN / "compton.yaml")["cameras"]
    del cameras["common_attributes"][key]
    path = make_config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["cameras"] = cameras
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(ConfigError) as error:
        reconstruct(path, sensitivity_only=True)
    _one_line(error, f"cameras.common_attributes.{key}")


# --- the record is read once, and a resume adds nothing to it ----------------

def test_the_record_is_built_before_anything_is_deleted(tmp_path, monkeypatch):
    from metreco.compton.coresi.algorithm import Algorithm

    shutil.copy(GOLDEN / "compton_listmode.h5", tmp_path / "lm.h5")
    path = small(tmp_path, data={"file_name": str(tmp_path / "lm.h5")},
                 lm_algo={"last_iter": 0})
    reconstruct(path)
    create = Algorithm.create_save_dir

    def create_then_move(self):
        create(self)
        (tmp_path / "lm.h5").rename(tmp_path / "moved.h5")

    monkeypatch.setattr(Algorithm, "create_save_dir", create_then_move)
    reconstruct(path)
    assert image(tmp_path, 0).any()


def _lacks(record, key):
    """Whether the record lacks ``key``: a section, or a field of its cameras."""
    section, _, name = key.partition(".")
    if not name:
        return section not in record
    holders = record[section] if section == "cameras" else [record[section]]
    return all(name not in holder for holder in holders)


@pytest.mark.parametrize("key", [
    "cameras", "cameras.density", "cameras.attenuation_sha256",
    "resolved_inputs.listmode"])
def test_a_resume_does_not_add_what_the_record_lacked(finished_run, key):
    record = _record(finished_run)
    saved = yaml.safe_load(record.read_text())
    section, _, name = key.partition(".")
    if not name:
        del saved[section]
    else:
        for holder in saved[section] if section == "cameras" else [saved[section]]:
            del holder[name]
    record.write_text(yaml.safe_dump(saved))
    reconstruct(small(finished_run, lm_algo={"first_iter": 3, "last_iter": 3}))
    assert _lacks(yaml.safe_load(record.read_text()), key)
    assert f"cannot be checked: {key}" in _log(finished_run)


# --- messages ----------------------------------------------------------------

def test_the_refusal_says_the_file_does_not_record_a_key(tmp_path, computed_sensitivity):
    shutil.copytree(computed_sensitivity.parent, tmp_path / "sens")
    with h5py.File(tmp_path / "sens" / computed_sensitivity.name, "r+") as f:
        del f["provenance"].attrs["E0_keV"]
    with pytest.raises(ConfigError, match="E0_keV: the file does not record it"):
        reconstruct(make_config(tmp_path), sensitivity_only=True)


def test_an_unreadable_selection_efficiency_is_named(tmp_path, caplog):
    cfg = read_yaml(GOLDEN / "compton.yaml")
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        sens.build_sensitivity_provenance(
            {**cfg["sensitivity"], "selection_eff": str(tmp_path / "gone.npz")},
            {"E0": 511}, cfg["volume"], read_yaml(compton_data.constants_path()), 511)
    assert "selection efficiency" in caplog.text and "Doppler" not in caplog.text


def _named(tmp_path, defaulted_run, **lm_algo):
    """A copy of the named run, and a configuration that repeats it with changes."""
    shutil.copytree(defaulted_run / "recon", tmp_path / "recon")
    return _second(tmp_path, {"lm_algo": lm_algo})


def test_a_setting_inside_a_block_is_named(tmp_path, defaulted_run):
    path = _named(tmp_path, defaulted_run, background={"enabled": True, "fraction": 0.1})
    record = _record(tmp_path)
    saved = yaml.safe_load(record.read_text())
    saved["lm_algo"]["background"] = {"enabled": True, "fraction": 0.05}
    record.write_text(yaml.safe_dump(saved))
    with pytest.raises(ConfigError) as error:
        reconstruct(path)
    assert "lm_algo.background.fraction: on disk 0.05, this run 0.1" in str(error.value)
    assert "lm_algo.background: " not in str(error.value)


def test_the_command_separates_the_differences(tmp_path, defaulted_run, capsys):
    path = _named(tmp_path, defaulted_run, gamma=0.5, OSEM_n_subsets=2)
    assert main(["compton", "reconstruct", "-c", str(path), "--device", "cpu"]) == 2
    line = capsys.readouterr().err.strip().splitlines()[-1]
    assert ("lm_algo.OSEM_n_subsets: on disk 1, this run 2; "
            "lm_algo.gamma: on disk 1.0, this run 0.5.") in line


# --- every key of a configuration is compared, or left out for a reason -------

_NOT_RECORDED = {
    "lm_algo": {
        "algorithm": "mlem is OSEM with 1 subset, and the subsets are recorded",
        "OSEM_n_subsets": "recorded as OSEM_subset_schedule",
        "forward_model": "recorded as resolved_forward_model",
        "model": "old spelling of forward_model",
        "use_attenuation": "part of the old spelling of forward_model",
        "save_dir": "where the run is written",
        "save_file": "where the run is written",
        "doppler_calib": "only names the directory; data.doppler_calib sets the kernel",
    },
}


def test_every_known_key_is_recorded(reference_run):
    from metreco.compton.coresi.algorithm import _resolved_record
    from metreco.compton.coresi.main import KNOWN_KEYS

    record = yaml.safe_load(_record(reference_run).read_text())
    ml = {**record["lm_algo"], "background": {"enabled": True, "mode": "ml", "S0": 1.0}}
    blocks = _resolved_record({**record, "lm_algo": ml})["lm_algo"]["background"]
    recorded = {
        "data": record["data"], "volume": record["volume"], "lm_algo": record["lm_algo"],
        "lm_algo.background": blocks,
        "lm_algo.forward_model": record["resolved_forward_model"],
        "resolutions": record["resolved_inputs"]["resolutions"],
    }
    for section, keys in recorded.items():
        left_out = set(_NOT_RECORDED.get(section, {}))
        assert KNOWN_KEYS[section] - set(keys) == left_out, section


def test_text_files_are_opened_as_utf8():
    import ast

    import metreco.compton

    missing = []
    for path in Path(metreco.compton.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            text = name in ("read_text", "write_text")
            if name == "open" and isinstance(node.func, ast.Name):
                mode = node.args[1].value if len(node.args) > 1 else "r"
                text = "b" not in mode
            if text and "encoding" not in [k.arg for k in node.keywords]:
                missing.append(f"{path.name}:{node.lineno}")
    assert not missing


def test_the_keys_that_explain_the_others_come_first(tmp_path):
    loaded = _sensitivity_file(tmp_path, _full_provenance())
    cameras = _cameras(_CAMERA_CHANGES["cameras.size"])
    this_run = _full_provenance("solid_angle", cameras=cameras,
                                volume={"n_voxels": [7, 7, 5]})
    keys = [d[0] for d in sens.provenance_differences(this_run, loaded)]
    assert keys[0] == "sensitivity_model"
    geometry = [k for k in keys if k.startswith(("volume.", "mask_radius_mm",
                                                 "camera_geometry", "cameras."))]
    assert geometry and keys[1:1 + len(geometry)] == geometry
    assert geometry[0].startswith(("volume.", "mask_radius_mm"))
    rest = keys[1 + len(geometry):]
    assert len(keys) > 8 and rest == sorted(rest)
    with pytest.raises(ConfigError) as error:
        sens.compare_sensitivity_provenance(this_run, loaded)
    assert str(error.value).splitlines()[1].startswith("  sensitivity_model:")
