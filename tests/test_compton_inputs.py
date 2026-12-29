"""What `metreco compton` does with wrong configurations and input files, and with
options that the golden reconstruction does not use. The projector runs
uncompiled here."""
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

import metreco
from metreco.cli import main
from metreco.common.io.volume_io import load_volume
from metreco.compton import data as compton_data
from metreco.compton import doppler_kernel, fit_doppler
from metreco.compton.coresi import main as compton_main
from metreco.compton.coresi import sensitivity, single_layer_camera
from metreco.compton.coresi import system_matrix_model
from metreco.compton.coresi.main import run
from metreco.compton.geometry import ring_cameras
from metreco.compton.merge import merge_listmodes
from metreco.errors import ConfigError, DeviceError

GOLDEN = Path(__file__).resolve().parent / "golden"
DEL = object()  # a key that a test removes


@pytest.fixture(autouse=True)
def uncompiled(monkeypatch):
    monkeypatch.setattr(system_matrix_model, "_has_cpp_compiler", lambda: False)


def make_config(tmp_path, changes=None, small=True):
    """The golden configuration with its outputs in ``tmp_path``.

    ``changes`` maps dotted keys to values (``DEL`` removes the key). ``small``:
    few events and voxels, and no sensitivity file.
    """
    cfg = yaml.safe_load((GOLDEN / "compton.yaml").read_text())
    cfg["log_dir"] = str(tmp_path / "logs")
    cfg["data"]["file_name"] = str(GOLDEN / "compton_listmode.h5")
    cfg["sensitivity"]["save_dir"] = str(tmp_path / "sens")
    cfg["lm_algo"]["sensitivity_file"] = str(GOLDEN / "compton_sensitivity.h5")
    cfg["lm_algo"]["save_dir"] = str(tmp_path / "recon")
    if small:
        cfg["data"]["n_events"] = 100
        cfg["volume"].update(n_voxels=[7, 7, 5])
        cfg["lm_algo"].update(use_sensitivity=0, batch_size=100)
    for dotted, value in (changes or {}).items():
        *sections, key = dotted.split(".")
        node = cfg
        for section in sections:
            node = node[section]
        if value is DEL:
            del node[key]
        else:
            node[key] = value
    path = tmp_path / "compton.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def one_line_error(capsys, argv):
    """The message of a command that must end with exit code 2."""
    assert main(argv) == 2
    lines = [line for line in capsys.readouterr().err.splitlines()
             if line.startswith("metreco: error: ")]
    assert len(lines) == 1
    return lines[0]


def refused(capsys, path, command="reconstruct"):
    return one_line_error(capsys, ["compton", command, "-c", str(path), "--device", "cpu"])


def images(tmp_path):
    with h5py.File(next((tmp_path / "recon").rglob("iter.2.h5"))) as f:
        return f["volume"][:]


def write_listmode(path, rows, **datasets):
    with h5py.File(path, "w") as f:
        if rows is not None:
            f["listmode"] = rows
        for name, value in datasets.items():
            f[name] = value
    return str(path)


@pytest.fixture(scope="module")
def events():
    with h5py.File(GOLDEN / "compton_listmode.h5") as f:
        return f["listmode"][:100]


# --- the configuration -------------------------------------------------------

@pytest.mark.parametrize("key", [
    "data.E0", "data.n_events", "data.file_name", "data.max_ARM_sigma",
    "volume.volume_centre", "cameras.position_3", "lm_algo.cone_thickness",
    "lm_algo.batch_size", "lm_algo.save_every", "lm_algo.OSEM_n_subsets",
    "lm_algo.use_sensitivity", "lm_algo.forward_model.rho_power",
])
def test_missing_key_is_named_before_anything_is_written(tmp_path, capsys, key):
    line = refused(capsys, make_config(tmp_path, {key: DEL}))
    assert key in line and "missing" in line
    assert not (tmp_path / "logs").exists() and not (tmp_path / "recon").exists()


def test_sensitivity_file_is_needed_when_the_sensitivity_is_used(tmp_path, capsys):
    path = make_config(tmp_path, {"lm_algo.sensitivity_file": DEL}, small=False)
    assert "lm_algo.sensitivity_file" in refused(capsys, path)


@pytest.mark.parametrize("model, key", [
    ("crystal_lattice", "file_name"), ("crystal_lattice", "save_dir"),
    ("crystal_lattice", "sub_E"), ("solid_angle", "sub_N"),
    ("solid_angle", "include_attenuation"),
])
def test_missing_sensitivity_key_is_named_before_computing(tmp_path, capsys, model, key):
    changes = {"sensitivity.sensitivity_model": model}
    if model == "solid_angle":
        changes.update({"sensitivity.sub_N": [2, 2, 2], "sensitivity.include_attenuation": 1})
        del changes[f"sensitivity.{key}"]  # the golden file has neither
    else:
        changes[f"sensitivity.{key}"] = DEL
    assert f"sensitivity.{key}" in refused(capsys, make_config(tmp_path, changes), "sensitivity")
    assert not (tmp_path / "logs").exists() and not (tmp_path / "sens").exists()


@pytest.mark.parametrize("key, value, words", [
    ("data.E0", None, "a number"),
    ("data.E0", [511, 662], "a number"),
    ("data.n_events", "many", "an integer"),
    ("data.n_events", -5, "at least 1"),
    ("data.d_min", "x", "a number"),
    ("volume.n_voxels", [7, 7], "3 numbers"),
    ("lm_algo.cone_thickness", "xyz", "arm, par"),
    ("lm_algo.maximum_cone_thickness", "xyz", "a number"),
    ("lm_algo.batch_size", 0, "at least 1"),
    ("lm_algo.last_iter", -1, "at least 0"),
    ("lm_algo.proj_impl", "fast", "matmul, eager"),
    ("lm_algo.tv", "yes", "true or false"),
    ("lm_algo.penalty", "huber", "quadratic, rdp"),
    ("lm_algo.algorithm", "bsrem", "osem or mlem"),
    ("lm_algo.OSEM_subset_schedule", [[0]], "pairs"),
    ("lm_algo.OSEM_subset_schedule", [[2, 1]], "no entry for iteration 0"),
    ("lm_algo.background", {"enabled": True, "shape": "flat"}, "kernel_peak"),
    ("lm_algo.background", {"enabled": True, "mode": "ml"}, "background.S0"),
    ("cameras.common_attributes.material", "NaI", "LSO, LYSO"),
    ("resolutions.sigma_E_keV", [10], "a number"),
])
def test_wrong_value_is_named_before_anything_is_written(tmp_path, capsys, key, value, words):
    line = refused(capsys, make_config(tmp_path, {key: value}))
    assert key.split(".")[-1] in line and words in line and "compton.yaml" in line
    assert not (tmp_path / "logs").exists() and not (tmp_path / "recon").exists()


def test_mlem_is_one_subset(tmp_path, capsys, caplog):
    path = make_config(tmp_path, {"lm_algo.algorithm": "mlem", "lm_algo.OSEM_n_subsets": 4})
    assert "mlem is OSEM with 1 subset" in refused(capsys, path)
    with caplog.at_level(logging.INFO, logger="CORESI"):
        run(make_config(tmp_path, {"lm_algo.algorithm": "mlem"}), device="cpu")
    assert "MLEM: 1 subset(s) (MLEM = OSEM with 1 subset)" in caplog.text


def test_numbers_written_as_text_are_accepted(tmp_path):
    run(make_config(tmp_path, {"data.n_events": "1e2", "lm_algo.batch_size": "50"}),
        device="cpu")
    assert np.isfinite(images(tmp_path)).all()


def test_save_dir_of_the_sensitivity_must_be_a_directory(tmp_path, capsys):
    (tmp_path / "file").write_text("")
    path = make_config(tmp_path, {"sensitivity.save_dir": str(tmp_path / "file" / "s")})
    assert "sensitivity.save_dir" in refused(capsys, path, "sensitivity")


def test_arm_cut_on_the_data_only_is_reported_once(tmp_path, caplog):
    changes = {"data.max_ARM_sigma": 1.0, "lm_algo.use_sensitivity": 1,
               "sensitivity.lm_max_arm_sigma": DEL}
    path = make_config(tmp_path, changes)
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        from metreco.compton.coresi.main import resolve_config

        resolve_config(yaml.safe_load(path.read_text()), path)
        assert caplog.text.count("lm_max_arm_sigma") == 2  # one message, two mentions
        caplog.clear()
        config = yaml.safe_load(path.read_text())
        config["sensitivity"]["lm_max_arm_sigma"] = 1.0
        resolve_config(config, path)
    assert "lm_max_arm_sigma" not in caplog.text


# --- the input files ---------------------------------------------------------

def test_wrong_list_mode_is_named(tmp_path, capsys, events):
    wrong_sector = events.copy()
    wrong_sector[3, 8] = 12
    cases = {
        "pet.h5": (write_listmode(tmp_path / "pet.h5", None, p1=events[:, :3]),
                   "no 'listmode' dataset"),
        "narrow.h5": (write_listmode(tmp_path / "narrow.h5", events[:, :8]), "9 columns"),
        "sector.h5": (write_listmode(tmp_path / "sector.h5", wrong_sector), "0 to 11"),
        "text.h5": (str(tmp_path / "text.h5"), "cannot be read as HDF5"),
    }
    (tmp_path / "text.h5").write_text("not HDF5")
    for name, (path, words) in cases.items():
        line = refused(capsys, make_config(tmp_path, {"data.file_name": path}))
        assert name in line and words in line
    assert not (tmp_path / "recon").exists()


@pytest.mark.parametrize("changes, words", [
    ({"data.n_events": 3, "lm_algo.OSEM_n_subsets": 4}, "fewer than the 4 OSEM subsets"),
    ({"data.d_min": 1e4, "data.n_best": 5}, "No events survived"),
])
def test_too_few_events(tmp_path, capsys, changes, words):
    assert words in refused(capsys, make_config(tmp_path, changes))
    assert not (tmp_path / "recon").exists()


@pytest.mark.parametrize("name, words", [
    ("shape.h5", "volume.n_voxels"), ("shape.npy", "volume.n_voxels"),
    ("shape.raw", "volume.n_voxels"), ("text.h5", "cannot be read"),
])
def test_wrong_sensitivity_file_is_named(tmp_path, capsys, name, words):
    path = tmp_path / name
    if name == "shape.h5":
        write_listmode(path, None, volume=np.ones((3, 3, 3), np.float32))
    elif name == "shape.npy":
        np.save(path, np.ones((3, 3, 3), np.float32))
    else:
        path.write_bytes(b"not a volume")
    line = refused(capsys, make_config(
        tmp_path, {"lm_algo.use_sensitivity": 1, "lm_algo.sensitivity_file": str(path)}))
    assert name in line and words in line
    assert not (tmp_path / "recon").exists()


def test_checking_a_sensitivity_needs_the_angular_step(tmp_path, capsys):
    path = make_config(tmp_path, {"sensitivity.sub_E": DEL}, small=False)
    assert "sensitivity.sub_E" in refused(capsys, path)
    assert not (tmp_path / "recon").exists()


def test_wrong_doppler_calibration_is_named(tmp_path, capsys):
    np.savez(tmp_path / "other.npz", a=np.ones(3))
    (tmp_path / "text.npz").write_text("not an archive")
    for name in ("other.npz", "text.npz"):
        line = refused(capsys, make_config(
            tmp_path, {"data.doppler_calib": str(tmp_path / name)}))
        assert name in line and "alibration" in line


@pytest.fixture(scope="module")
def fit_input(tmp_path_factory):
    """A list mode and its companion table, enough for a small fit."""
    tmp = tmp_path_factory.mktemp("fit")
    rng = np.random.default_rng(1)
    n = 12_000
    rows = np.zeros((n, 9), np.float32)
    rows[:, 3], rows[:, 4] = 100, 30
    listmode = write_listmode(tmp / "lm.h5", rows, companion_index=np.arange(n))
    companion = tmp / "companion.npz"
    np.savez(companion, arm_deg=rng.normal(0, 3, n).astype(np.float32),
             beta_energy_deg=rng.uniform(30, 90, n).astype(np.float32))
    return listmode, str(companion)


def test_wrong_fit_doppler_input_is_named(tmp_path, capsys, fit_input, events):
    listmode, companion = fit_input
    np.savez(tmp_path / "keys.npz", a=np.ones(3))
    np.savez(tmp_path / "short.npz", arm_deg=np.ones(3), beta_energy_deg=np.ones(3))
    float_index = write_listmode(tmp_path / "index.h5", events,
                                 companion_index=np.ones(len(events)))
    for lm, table, words in (
            (companion, companion, "cannot be read as HDF5"),
            (listmode, listmode, "not a companion table"),
            (listmode, str(tmp_path / "keys.npz"), "not a companion table"),
            (listmode, str(tmp_path / "short.npz"), "do not belong together"),
            (float_index, companion, "one integer per event")):
        line = one_line_error(capsys, ["compton", "fit-doppler", lm, table,
                                       "-o", str(tmp_path / "cal.npz")])
        assert words in line
    assert not (tmp_path / "cal.npz").exists()


@pytest.mark.parametrize("e1_max", [None, 250.0])
def test_fit_doppler_records_its_cuts(tmp_path, caplog, fit_input, e1_max):
    out = tmp_path / "cal.npz"
    fit_doppler.fit(*fit_input, out, K=2, poly_degree=1, n_bins=2, em_iter=3,
                    beta_range_deg=(30, 90), e1_max=e1_max, d_min=5.0)
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        doppler_kernel.warn_if_cuts_differ(out, 5.0, e1_max)
        assert not caplog.records
        doppler_kernel.warn_if_cuts_differ(out, 5.0, 100.0)
        doppler_kernel.warn_if_cuts_differ(out, 0.0, e1_max)
    assert len(caplog.records) == 2


@pytest.mark.parametrize("output", ["all_compton.h5", "a_compton.h5", "link.h5"])
def test_merge_does_not_write_what_it_reads(tmp_path, events, output):
    source = Path(write_listmode(tmp_path / "a_compton.h5", events))
    (tmp_path / "link.h5").symlink_to(source)
    before = source.read_bytes()
    with pytest.raises(ConfigError, match="input"):
        merge_listmodes(tmp_path, tmp_path / output)
    assert source.read_bytes() == before and not (tmp_path / "all_compton.h5").exists()


def test_merge_does_not_read_an_earlier_merge(tmp_path, events):
    write_listmode(tmp_path / "a_compton.h5", events)
    merge_listmodes(tmp_path, tmp_path / "out" / "merged.h5")
    (tmp_path / "out" / "merged.h5").rename(tmp_path / "old_compton.h5")
    with pytest.raises(ConfigError, match="old_compton.h5 was written by an earlier merge"):
        merge_listmodes(tmp_path, tmp_path / "out" / "merged.h5")


def test_merge_names_the_wrong_input(tmp_path, capsys, events):
    write_listmode(tmp_path / "a_compton.h5", events[:, :8])
    line = one_line_error(capsys, ["compton", "merge", str(tmp_path),
                                   "-o", str(tmp_path / "out.h5")])
    assert "a_compton.h5" in line and "9 columns" in line


# --- the run -----------------------------------------------------------------

def test_a_kernel_that_cannot_be_built_is_run_uncompiled(caplog):
    calls = []

    def compiled(x):
        calls.append(x)
        raise RuntimeError("no compiler")

    def plain(x):
        return 2 * x

    line = system_matrix_model._uncompiled_on_failure(compiled, plain)
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        assert line(3) == 6 and line(4) == 8
    assert line.__name__ == "plain" and calls == [3]
    assert caplog.text.count("No working C++ compiler") == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_gpu_without_a_compiler(tmp_path, monkeypatch, caplog):
    def cannot_build(function, **kwargs):
        def line(*args):
            raise RuntimeError("no compiler")
        return line

    monkeypatch.setattr(torch, "compile", cannot_build)
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        run(make_config(tmp_path), device="cuda")
    assert np.isfinite(images(tmp_path)).all()
    assert "No working C++ compiler" in caplog.text


def test_importing_and_running_leave_autograd_on(tmp_path):
    path = make_config(tmp_path, small=False)
    code = f"""
import logging, sys, torch
from metreco.compton.coresi import main, system_matrix_model
assert torch.is_grad_enabled()
assert "matplotlib" not in sys.modules
assert not logging.getLogger("matplotlib").handlers
system_matrix_model._has_cpp_compiler = lambda: False
main.run({str(path)!r}, device="cpu")
assert torch.is_grad_enabled()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with h5py.File(GOLDEN / "compton_it3.h5") as f:
        reference = f["volume"][:]
    assert np.abs(images(tmp_path) - reference).max() <= 1e-4 * reference.max()


@pytest.mark.parametrize("algorithm, subsets", [("osem", 2), ("mlem", 1)])
def test_total_variation(tmp_path, algorithm, subsets):
    changes = {"lm_algo.algorithm": algorithm, "lm_algo.OSEM_n_subsets": subsets}
    run(make_config(tmp_path, changes), device="cpu")
    plain = images(tmp_path)
    (tmp_path / "tv").mkdir()
    changes.update({"lm_algo.tv": True, "lm_algo.alpha_tv": 0.1, "lm_algo.n_tv_iter": 5})
    run(make_config(tmp_path / "tv", changes), device="cpu")
    smoothed = images(tmp_path / "tv")
    assert np.isfinite(smoothed).all() and (smoothed >= 0).all()
    assert not np.array_equal(smoothed, plain)


def test_display_option_is_gone(capsys):
    with pytest.raises(SystemExit):
        main(["compton", "reconstruct", "-c", "x.yaml", "--display"])
    assert "unrecognized arguments: --display" in capsys.readouterr().err


def test_cameras_are_on_the_device_of_the_run(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    camera, = single_layer_camera.setup_single_layer_cameras(
        {**ring_cameras(), "n_cameras": 1}, "cpu")
    assert camera.device.type == camera.nist.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_solid_angle_on_the_cpu_of_a_gpu_machine(tmp_path):
    run(make_config(tmp_path, {
        "sensitivity.sensitivity_model": "solid_angle", "sensitivity.sub_N": [2, 2, 2],
        "sensitivity.include_attenuation": True, "volume.mask_radius_mm": None}),
        device="cpu", sensitivity_only=True)
    assert list((tmp_path / "sens").glob("*.h5"))


def test_missing_gpu_names_the_option(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(DeviceError, match="--device cpu"):
        run(make_config(tmp_path), device="cuda")


def test_run_leaves_the_constants_path(tmp_path):
    local = tmp_path / "constants.yaml"
    local.write_text(compton_data.constants_path().read_text())
    before = single_layer_camera.constants_path()
    run(make_config(tmp_path), device="cpu")
    assert single_layer_camera.constants_path() == before != local


@pytest.mark.parametrize("algorithm", ["osem", "mlem"])
def test_subsets_that_are_never_reached_do_not_count(tmp_path, algorithm):
    run(make_config(tmp_path, {"lm_algo.algorithm": algorithm,
                               "lm_algo.OSEM_subset_schedule": [[0, 1], [10, 500]]}),
        device="cpu")
    assert np.isfinite(images(tmp_path)).all()


def test_subsets_of_the_last_iteration_count(tmp_path, capsys):
    path = make_config(tmp_path, {"lm_algo.OSEM_subset_schedule": [[0, 1], [2, 500]]})
    assert "fewer than the 500 OSEM subsets" in refused(capsys, path)


def test_use_sensitivity_null_is_off(tmp_path):
    run(make_config(tmp_path, {"lm_algo.use_sensitivity": None,
                               "lm_algo.sensitivity_file": DEL}), device="cpu")
    assert np.isfinite(images(tmp_path)).all()


def test_switched_off_blocks_are_not_checked(tmp_path, caplog):
    background = {"enabled": False, "fraction": 0, "warmup_iters": None, "shape": "none",
                  "unknown": 1}
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        run(make_config(tmp_path, {
            "lm_algo.background": background,
            "sensitivity.second_hit": {"enabled": False, "solid_angle_power": -1}}),
            device="cpu")
    assert "lm_algo.background.unknown" in caplog.text
    assert np.isfinite(images(tmp_path)).all()


def test_negative_number_of_events_is_refused(tmp_path, capsys):
    assert "at least 1" in refused(capsys, make_config(tmp_path, {"data.n_events": -1}))


@pytest.mark.parametrize("cut", [None, 1.0])
def test_n_best_replaces_the_arm_cut(tmp_path, caplog, cut):
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        run(make_config(tmp_path, {
            "data.n_best": 50, "data.max_ARM_sigma": cut, "lm_algo.use_sensitivity": 1,
            "sensitivity.lm_max_arm_sigma": DEL, "volume.n_voxels": [21, 21, 13]}),
            device="cpu")
    assert "lm_max_arm_sigma" not in caplog.text
    assert np.isfinite(images(tmp_path)).all()


def test_no_arm_cut_given_without_n_best_is_refused(tmp_path, capsys):
    path = make_config(tmp_path, {"data.max_ARM_sigma": None})
    assert "data.max_ARM_sigma" in refused(capsys, path)


@pytest.mark.parametrize("error", [
    torch.cuda.OutOfMemoryError("CUDA out of memory"),
    RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"),
])
def test_out_of_memory_is_not_taken_for_a_missing_compiler(error):
    def compiled(x):
        raise error

    line = system_matrix_model._uncompiled_on_failure(compiled, lambda x: x)
    with pytest.raises(RuntimeError, match="out of memory"):
        line(1)


def test_the_fallback_says_why(caplog):
    def compiled(x):
        raise RuntimeError("g++: not found\nsecond line")

    line = system_matrix_model._uncompiled_on_failure(compiled, lambda x: x)
    with caplog.at_level(logging.WARNING, logger="CORESI"):
        assert line(1) == 1
    assert "RuntimeError: g++: not found" in caplog.text and "second line" not in caplog.text


def solid_angle_sensitivity(tmp_path, model, changes):
    return make_config(tmp_path, {
        "sensitivity.sensitivity_model": model, "sensitivity.sub_N": [2, 2, 2],
        "sensitivity.include_attenuation": True, "volume.mask_radius_mm": None, **changes})


@pytest.mark.parametrize("model", ["solid_angle", "solid_angle_maxim"])
@pytest.mark.parametrize("changes, words", [
    ({"volume.volume_centre": [10, 0, 0]}, "volume.volume_centre"),
    ({"volume.volume_centre": [0, -10, 0]}, "volume.volume_centre"),
    ({"volume.n_voxels": [7, 9, 5]}, "volume.n_voxels"),
])
def test_solid_angle_refuses_a_volume_its_rotation_gets_wrong(
        tmp_path, capsys, model, changes, words):
    path = solid_angle_sensitivity(tmp_path, model, changes)
    assert words in one_line_error(
        capsys, ["compton", "sensitivity", "-c", str(path), "--device", "cpu"])
    assert not list((tmp_path / "sens").glob("*"))


@pytest.mark.parametrize("changes", [
    {"volume.volume_centre": [0, 0, 8]},
    {"volume.volume_dimensions": [54.0, 42.0, 26.0], "volume.n_voxels": [9, 7, 5]},
    # one camera: nothing is rotated
    {"volume.volume_centre": [10, 0, 0], "cameras.n_cameras": 1},
])
def test_solid_angle_accepts_a_volume_it_computes_correctly(tmp_path, changes):
    run(solid_angle_sensitivity(tmp_path, "solid_angle_maxim", changes),
        device="cpu", sensitivity_only=True)
    assert list((tmp_path / "sens").glob("*.h5"))


def test_the_sensitivity_file_records_the_version_of_the_package(tmp_path, monkeypatch):
    path = solid_angle_sensitivity(tmp_path, "solid_angle_maxim", {})
    run(path, device="cpu", sensitivity_only=True)
    written, = (tmp_path / "sens").glob("*.h5")
    found = sensitivity.read_sensitivity_provenance(str(written))
    assert found["metreco_version"] == metreco.__version__
    assert "code_revision" not in found


@pytest.mark.parametrize("alpha", [DEL, 0.0])
def test_total_variation_needs_a_strength(tmp_path, capsys, alpha):
    path = make_config(tmp_path, {"lm_algo.tv": True, "lm_algo.alpha_tv": 0.1})
    config = yaml.safe_load(path.read_text())
    if alpha is DEL:
        del config["lm_algo"]["alpha_tv"]
    else:
        config["lm_algo"]["alpha_tv"] = alpha
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    assert "lm_algo.alpha_tv" in refused(capsys, path)
    assert not (tmp_path / "logs").exists() and not (tmp_path / "recon").exists()


def test_missing_sensitivity_file_names_the_command_before_the_events_are_read(
        tmp_path, capsys, monkeypatch):
    missing = tmp_path / "not_there.h5"
    path = make_config(tmp_path, {"lm_algo.use_sensitivity": 1,
                                  "lm_algo.sensitivity_file": str(missing)})

    def no_events(*args, **kwargs):
        raise AssertionError("the events were read")

    monkeypatch.setattr(compton_main, "Events", no_events)
    message = one_line_error(
        capsys, ["compton", "reconstruct", "-c", str(path), "--device", "cpu"])
    assert f"lm_algo.sensitivity_file {missing}" in message
    assert f"metreco compton sensitivity -c {path}" in message


def test_a_sensitivity_file_named_without_h5_is_loaded(tmp_path):
    shutil.copy(GOLDEN / "compton_sensitivity.h5", tmp_path / "lat_o.h5")
    images_of = {}
    for name in ("lat_o.h5", "lat_o"):
        folder = tmp_path / f"run_{name}"
        folder.mkdir()
        run(make_config(folder, {
            "data.n_events": 100, "lm_algo.last_iter": 0, "lm_algo.batch_size": 100,
            "lm_algo.sensitivity_file": str(tmp_path / name)}, small=False), device="cpu")
        image, = (folder / "recon").rglob("iter.0.h5")
        images_of[name] = load_volume(image)
    assert np.array_equal(images_of["lat_o"], images_of["lat_o.h5"])


MODELS = ["solid_angle", "solid_angle_maxim", "crystal_lattice"]


def sensitivity_config(tmp_path, model, changes):
    """42 x 42 mm and 2 mm voxels: the last voxel centres are 20 mm from the axis."""
    base = {"sensitivity.sensitivity_model": model, "volume.n_voxels": [21, 21, 3],
            "volume.mask_radius_mm": None}
    if model == "crystal_lattice":
        base.update({"sensitivity.sub_E": 60,
                     "sensitivity.lattice": {"n_depth": 1, "cry_stride": 8}})
    else:
        base.update({"sensitivity.sub_N": [2, 2, 2], "sensitivity.include_attenuation": True})
    return make_config(tmp_path, {**base, **changes})


def computed(path, tmp_path):
    run(path, device="cpu", sensitivity_only=True)
    return list((tmp_path / "sens").glob("*.h5"))


def not_computed(path, tmp_path, capsys):
    message = one_line_error(
        capsys, ["compton", "sensitivity", "-c", str(path), "--device", "cpu"])
    assert not list((tmp_path / "sens").glob("*"))
    return message


@pytest.mark.parametrize("model", MODELS)
def test_a_mask_that_the_rotation_cannot_fill_is_refused(tmp_path, capsys, model):
    message = not_computed(
        sensitivity_config(tmp_path, model, {"volume.mask_radius_mm": 21.0}),
        tmp_path, capsys)
    assert "volume.mask_radius_mm = 21" in message and "20 mm" in message


@pytest.mark.parametrize("model", MODELS)
def test_the_default_mask_is_accepted(tmp_path, model):
    assert computed(sensitivity_config(tmp_path, model, {}), tmp_path)


def test_one_camera_is_not_rotated_and_takes_any_mask(tmp_path):
    assert computed(sensitivity_config(tmp_path, "solid_angle_maxim", {
        "volume.mask_radius_mm": 30.0, "cameras.n_cameras": 1}), tmp_path)


def cameras_of(tmp_path, model, blocks):
    """A configuration whose ``position_k`` are ``blocks`` of the golden ring."""
    path = sensitivity_config(tmp_path, model, {})
    config = yaml.safe_load(path.read_text())
    cameras = config["cameras"]
    positions = [cameras.pop(f"position_{k}") for k in range(12)]
    cameras["n_cameras"] = len(blocks)
    for k, block in enumerate(blocks):
        cameras[f"position_{k}"] = (
            positions[block] if isinstance(block, int) else block(positions))
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def moved(positions):
    return {**positions[5], "center": [-86.6025, 53.0, 0]}


def mirrored(positions):
    """The same box as sector 6: only the direction of an edge is reversed."""
    return {**positions[6], "Oy": [0, 1, 0]}


@pytest.mark.parametrize("model", ["solid_angle", "solid_angle_maxim"])
@pytest.mark.parametrize("blocks", [[0, 3], [0, 6, 6], [0, 1, 2]])
def test_solid_angle_refuses_cameras_that_are_not_evenly_turned(
        tmp_path, capsys, model, blocks):
    message = not_computed(cameras_of(tmp_path, model, blocks), tmp_path, capsys)
    assert "cameras" in message and "turned by" in message


@pytest.mark.parametrize("blocks", [[0, 6], [3, 9], [0, mirrored], [0, 8, 4]])
def test_solid_angle_accepts_evenly_turned_cameras_in_any_order(tmp_path, blocks):
    assert computed(cameras_of(tmp_path, "solid_angle_maxim", blocks), tmp_path)


@pytest.mark.parametrize("blocks, words", [
    ([0, 1, 2, 3, 4, moved, 6, 7, 8, 9, 10, 11], "turned by"),
    ([0, 1, 2, 3, 4, 4, 6, 7, 8, 9, 10, 11], "turned by"),
    ([1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], "position_0"),
])
def test_crystal_lattice_refuses_a_ring_it_does_not_describe(
        tmp_path, capsys, blocks, words):
    message = not_computed(
        cameras_of(tmp_path, "crystal_lattice", blocks), tmp_path, capsys)
    assert words in message


def test_crystal_lattice_accepts_the_ring_in_another_order(tmp_path):
    assert computed(cameras_of(
        tmp_path, "crystal_lattice", [0, 7, 2, 3, 4, 5, 6, 1, 8, 9, 10, 11]), tmp_path)


@pytest.mark.parametrize("value", [".", "folder"])
@pytest.mark.parametrize("command, key", [
    ("reconstruct", "data.file_name"), ("reconstruct", "data.doppler_calib"),
    ("reconstruct", "sensitivity.doppler_calib"), ("reconstruct", "sensitivity.selection_eff"),
    ("reconstruct", "lm_algo.sensitivity_file"), ("sensitivity", "data.doppler_calib"),
    ("sensitivity", "sensitivity.doppler_calib"), ("sensitivity", "sensitivity.selection_eff"),
])
def test_a_directory_in_the_place_of_an_input_file(
        tmp_path, monkeypatch, capsys, command, key, value):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folder").mkdir()
    changes = {key: value, "lm_algo.use_sensitivity": 1}
    line = refused(capsys, make_config(tmp_path, changes, small=False), command)
    assert key in line and repr(value) in line and "is a directory" in line
    assert not (tmp_path / "recon").exists() and not (tmp_path / "sens").exists()


def named_sensitivity(tmp_path, written, stored=None, changes=None):
    """The golden reconstruction with its sensitivity copied to ``stored`` (by
    default ``written`` with .h5) and named ``written`` in the configuration."""
    shutil.copy(GOLDEN / "compton_sensitivity.h5", tmp_path / (stored or f"{written}.h5"))
    return make_config(tmp_path, {
        "data.n_events": 100, "lm_algo.last_iter": 0, "lm_algo.batch_size": 100,
        "lm_algo.sensitivity_file": str(tmp_path / written), **(changes or {})}, small=False)


@pytest.mark.parametrize("written, stored", [
    ("sens", "sens.h5"), ("sens_psf0.4", "sens_psf0.4.h5"), ("sens", "sens")])
def test_a_sensitivity_named_without_h5_is_checked(tmp_path, caplog, written, stored):
    path = named_sensitivity(tmp_path, written, stored)
    run(path, device="cpu")
    assert "provenance record" not in caplog.text
    record, = (tmp_path / "recon").rglob("run_config.yaml")
    assert yaml.safe_load(record.read_text())["lm_algo"]["sensitivity_file"] == str(
        tmp_path / stored)
    # the name of the run directory is made from the name as written
    assert record.parent.name.endswith(f"__{Path(written).stem}")


def test_a_mismatching_sensitivity_named_without_h5_is_refused(tmp_path, capsys):
    path = named_sensitivity(tmp_path, "sens", changes={"resolutions.sigma_E_keV": 11.0})
    assert "resolutions.sigma_E_keV" in refused(capsys, path)
    assert main(["compton", "reconstruct", "-c", str(path), "--device", "cpu",
                 "--allow-sens-mismatch"]) == 0


@pytest.mark.parametrize("old_record", [False, True])
def test_a_run_recorded_with_the_short_name_continues(tmp_path, old_record):
    path = named_sensitivity(tmp_path, "sens")
    run(path, device="cpu")
    record, = (tmp_path / "recon").rglob("run_config.yaml")
    stored = yaml.safe_load(record.read_text())
    stored["lm_algo"]["sensitivity_file"] = str(tmp_path / "sens")
    if old_record:  # no digest to compare the files by
        del stored["resolved_inputs"]
    record.write_text(yaml.safe_dump(stored))
    config = yaml.safe_load(path.read_text())
    if not old_record:
        run(path, device="cpu")
        record.write_text(yaml.safe_dump(stored))
    config["lm_algo"].update(first_iter=1, last_iter=1)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    run(path, device="cpu")
    assert (record.parent / "iter.1.h5").is_file()
