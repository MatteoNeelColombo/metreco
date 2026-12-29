"""PET: projector, device choice, sensitivity, reconstruction and the `metreco pet`
commands."""

import builtins
import re
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
import yaml

from metreco.cli import main
from metreco.common.device import resolve_device
from metreco.common.io.listmode_hdf5 import read_listmode, write_listmode
from metreco.common.io.volume_io import load_volume, load_volume_attrs, save_volume
from metreco.errors import BackendError, ConfigError, DeviceError, NoEventsError
from metreco.pet import commands
from metreco.pet.reconstruction.config import ReconConfig
from metreco.pet.reconstruction.osem import load_inputs
from metreco.pet.projector.endpoints import build_endpoints_doi
from metreco.pet.system.sensitivity import compute_sensitivity_ids, is_outer_sipm_crystal
from metreco.common.geometry.constants import ScannerConfig
from metreco.pet.projector.projector import (
    _gpu_is_visible,
    _joseph_back,
    _joseph_fwd,
    back_project,
    forward_project,
    projector_device,
    projector_version,
)


def _has_cuda():
    try:
        import parallelproj_core
    except ImportError:
        return False
    return bool(parallelproj_core.cuda_enabled) and torch.cuda.is_available()


GPU = [pytest.mark.gpu, pytest.mark.skipif(not _has_cuda(), reason="no CUDA GPU or CPU-only backend")]


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=GPU)])
def device(request):
    return request.param


def _grid(n, voxel, device):
    """Origin and voxel size of a centred cubic grid of n voxels per side."""
    voxsize = torch.full((3,), voxel, device=device)
    origin = torch.full((3,), (-n / 2 + 0.5) * voxel, device=device)
    return origin, voxsize


def _random_lors(n, radius, device):
    """n lines of response with both ends on a sphere around the image."""
    gen = torch.Generator().manual_seed(0)
    ends = torch.randn(2, n, 3, generator=gen)
    ends = radius * ends / ends.norm(dim=-1, keepdim=True)
    return ends[0].to(device), ends[1].to(device)


def test_axial_ray_through_uniform_image_gives_the_path_length(device):
    origin, voxsize = _grid(20, 2.0, device)
    ones = torch.ones((20, 20, 20), device=device)
    xstart = torch.tensor([[1.0, 1.0, -100.0]], device=device)
    xend = torch.tensor([[1.0, 1.0, 100.0]], device=device)
    fwd = forward_project(ones, xstart, xend, origin, voxsize)
    assert fwd.item() == pytest.approx(40.0, rel=1e-5)


def test_back_projection_is_the_adjoint_of_forward(device):
    origin, voxsize = _grid(20, 2.0, device)
    xstart, xend = _random_lors(500, 60.0, device)
    gen = torch.Generator().manual_seed(0)
    x = torch.rand((20, 20, 20), generator=gen).to(device)
    y = torch.rand(500, generator=gen).to(device)
    fwd = forward_project(x, xstart, xend, origin, voxsize)
    bck = back_project(y, xstart, xend, x.shape, origin, voxsize)
    assert float((fwd * y).sum()) > 0
    assert float((fwd * y).sum()) == pytest.approx(float((x * bck).sum()), rel=1e-4)


def test_one_hot_voxel_is_found_where_it_is(device):
    # non-cubic, anisotropic, off-centre grid: a shifted origin or swapped axes would
    # still give an adjoint pair, but not these values at these places
    shape = (7, 9, 11)
    voxsize = torch.tensor([1.0, 2.0, 3.0], device=device)
    origin = torch.tensor([10.0, -20.0, 5.0], device=device)
    i, j, k = 1, 6, 8
    image = torch.zeros(shape, device=device)
    image[i, j, k] = 1.0
    centre = origin + voxsize * torch.tensor([i, j, k], device=device)

    # one ray along each axis through the voxel centre, and one along x, 4 voxels aside
    half = 100.0 * torch.eye(3, device=device)
    aside = centre - torch.tensor([0.0, 4 * 2.0, 0.0], device=device)
    xstart = torch.cat([centre - half, (aside - half[0])[None]])
    xend = torch.cat([centre + half, (aside + half[0])[None]])

    fwd = forward_project(image, xstart, xend, origin, voxsize)
    torch.testing.assert_close(
        fwd, torch.tensor([1.0, 2.0, 3.0, 0.0], device=device), rtol=1e-5, atol=1e-4)

    # each ray puts its step length into every voxel of the line that it follows
    expected = torch.zeros(shape, device=device)
    expected[:, j, k] += 1.0
    expected[i, :, k] += 2.0
    expected[i, j, :] += 3.0
    expected[:, j - 4, k] += 1.0
    bck = back_project(torch.ones(4, device=device), xstart, xend, shape, origin, voxsize)
    torch.testing.assert_close(bck, expected, rtol=1e-5, atol=1e-4)


def test_zero_lors_give_zero_projection_and_zero_image(device):
    origin, voxsize = _grid(20, 2.0, device)
    x = torch.ones((20, 20, 20), device=device)
    empty = torch.zeros((0, 3), device=device)
    values = torch.zeros(0, device=device)
    assert forward_project(x, empty, empty, origin, voxsize).shape == (0,)
    assert back_project(values, empty, empty, x.shape, origin, voxsize).abs().sum() == 0
    # the kernel wrappers must not launch a kernel on an empty set of LORs
    assert _joseph_fwd(empty, empty, x, origin, voxsize).shape == (0,)
    assert _joseph_back(empty, empty, x.shape, origin, voxsize, values).abs().sum() == 0


def test_non_contiguous_and_double_inputs_are_accepted(device):
    origin, voxsize = _grid(20, 2.0, device)
    xstart, xend = _random_lors(50, 60.0, device)
    x = torch.rand((20, 20, 20), generator=torch.Generator().manual_seed(1)).to(device)
    expected = forward_project(x, xstart, xend, origin, voxsize)
    # a transposed view is not contiguous; DOI endpoints may arrive as float64
    view = x.permute(2, 1, 0).contiguous().permute(2, 1, 0)
    assert not view.is_contiguous()
    fwd = forward_project(view, xstart.double(), xend.double(), origin, voxsize)
    torch.testing.assert_close(fwd, expected)


def test_missing_backend_names_the_extra(monkeypatch):
    origin, voxsize = _grid(20, 2.0, "cpu")
    x = torch.ones((20, 20, 20))
    lor = torch.zeros((1, 3))
    monkeypatch.setitem(sys.modules, "parallelproj_core", None)
    with pytest.raises(BackendError, match=r"metreco\[cpu\]") as error:
        forward_project(x, lor, lor, origin, voxsize)
    assert "metreco[cuda13]" in str(error.value)
    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    with pytest.raises(BackendError, match=r"metreco\[cpu\]"):
        back_project(torch.ones(1), lor, lor, x.shape, origin, voxsize)


def test_broken_backend_keeps_the_text_of_the_import_error(monkeypatch):
    real_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name == "parallelproj_core":
            raise ImportError("libgomp.so.1: cannot open shared object file")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    with pytest.raises(BackendError, match="libgomp.so.1: cannot open") as error:
        projector_version()
    assert "pip install" not in str(error.value)
    assert "libgomp" in str(error.value.__cause__)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="no CUDA GPU or CPU-only backend")
def test_cuda_tensors_with_a_cpu_only_backend_name_the_cuda_extra(monkeypatch):
    origin, voxsize = _grid(20, 2.0, "cuda")
    x = torch.ones((20, 20, 20), device="cuda")
    lor = torch.zeros((1, 3), device="cuda")
    monkeypatch.setattr("parallelproj_core.cuda_enabled", 0)
    with pytest.raises(BackendError, match=r"metreco\[cuda13\]") as error:
        forward_project(x, lor, lor, origin, voxsize)
    assert "`device: cpu`" in str(error.value)
    assert "pip uninstall parallelproj-core`" in str(error.value)


def test_cuda_build_without_a_gpu_names_the_cpu_extra(monkeypatch):
    origin, voxsize = _grid(20, 2.0, "cpu")
    x = torch.ones((20, 20, 20))
    lor = torch.zeros((1, 3))
    monkeypatch.setattr("parallelproj_core.cuda_enabled", 1)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    _gpu_is_visible.cache_clear()
    try:
        with pytest.raises(BackendError, match=r'pip install "metreco\[cpu\]"') as error:
            forward_project(x, lor, lor, origin, voxsize)
    finally:
        _gpu_is_visible.cache_clear()
    assert "needs a GPU" in str(error.value)
    assert "PyTorch sees no GPU" in str(error.value)
    assert "pip uninstall parallelproj-core-cuda13" in str(error.value)
    assert "parallelproj-core-cuda12" in str(error.value)


def test_projector_version():
    import parallelproj_core

    assert projector_version() == f"parallelproj-core {parallelproj_core.__version__}"


def _devices(monkeypatch, cuda, mps):
    monkeypatch.setattr("torch.cuda.is_available", lambda: cuda)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: mps)


@pytest.mark.parametrize("cuda,mps,expected",
                         [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_auto_device_picks_cuda_then_mps_then_cpu(cuda, mps, expected, monkeypatch):
    _devices(monkeypatch, cuda, mps)
    assert resolve_device("auto") == expected


def test_available_devices_are_returned_as_they_are(monkeypatch):
    _devices(monkeypatch, True, True)
    assert [resolve_device(d) for d in ("cuda", "mps", "cpu")] == ["cuda", "mps", "cpu"]


def test_cuda_without_a_gpu_suggests_the_cpu(monkeypatch):
    _devices(monkeypatch, False, False)
    with pytest.raises(DeviceError, match="device: cpu"):
        resolve_device("cuda")


def test_mps_without_apple_gpu_suggests_the_cpu(monkeypatch):
    _devices(monkeypatch, True, False)
    with pytest.raises(DeviceError, match="device: cpu"):
        resolve_device("mps")


def test_unknown_device_names_the_valid_ones():
    with pytest.raises(DeviceError, match="auto.*cuda.*mps.*cpu"):
        resolve_device("gpu")


# --- sensitivity and reconstruction -------------------------------------------

GOLDEN = Path(__file__).parent / "golden"
EXAMPLE_RAW = Path(__file__).parent.parent / "examples/quickstart/data/raw_singles.root"


@pytest.fixture(autouse=True)
def _forget_the_gpu():
    """Tests that hide the GPU must not leave the answer cached."""
    _gpu_is_visible.cache_clear()
    yield
    _gpu_is_visible.cache_clear()


def _write_config(tmp_path, **changes):
    """The reference configuration with its paths made absolute, then ``changes``."""
    lm_dir = tmp_path / "listmode"
    if not lm_dir.exists():
        lm_dir.mkdir()
        shutil.copy(GOLDEN / "pet_listmode.h5", lm_dir)
    config = yaml.safe_load((GOLDEN / "pet.yaml").read_text())
    config.update(listmode_dir=str(lm_dir), output_dir=str(tmp_path / "recon"),
                  sensitivity_path=str(GOLDEN / "pet_sensitivity.h5"))
    config.update(changes)
    path = tmp_path / "pet.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _quick_config(tmp_path, **changes):
    """One OSEM iteration on 10 voxels per side, with a uniform sensitivity."""
    return _write_config(tmp_path, **{"image_shape": [10, 10, 10], "n_iterations": 1,
                                      "sensitivity_path": "uniform", **changes})


def _raw_dir(tmp_path):
    raw = tmp_path / "raw"
    if not raw.exists():
        raw.mkdir()
        shutil.copy(EXAMPLE_RAW, raw / "run00_raw_singles.root")
    return raw


def _assert_same_image(path, reference):
    image, expected = load_volume(path), load_volume(reference)
    support = expected > 1e-3 * expected.max()
    assert support.sum() > 100
    np.testing.assert_allclose(image[support], expected[support], rtol=1e-5)
    np.testing.assert_allclose(image, expected, rtol=0, atol=2e-3 * expected.max())


def test_osem_matches_the_reference(tmp_path):
    out = commands.reconstruct(_write_config(tmp_path))
    _assert_same_image(out / "osem_it02_4ss.h5", GOLDEN / "pet_it2.h5")
    assert (out / "config.yaml").read_bytes() == (tmp_path / "pet.yaml").read_bytes()
    assert (out / "sensitivity.h5").resolve() == (GOLDEN / "pet_sensitivity.h5").resolve()


def test_sensitivity_of_one_sector_pair_matches_the_reference(tmp_path):
    config = ReconConfig.from_yaml(_write_config(tmp_path))
    out = commands.compute_sensitivity(config, tmp_path / "pair", sector_pairs=[(0, 6)])
    _assert_same_image(out, GOLDEN / "pet_sens_pair_0_6.h5")
    attrs = load_volume_attrs(out)
    assert attrs["prov.sector_pairs"] == "0,6"
    assert attrs["prov.projector_norecheck"] == projector_version()


# a scanner with 768 crystals: enumerating its pairs takes no time
_TINY = {"crystals_per_sector_trans": 8, "crystals_per_sector_axial": 8,
         "outer_sipm_layers": 0}


def _tiny_listmode(tmp_path):
    """Events between opposite sectors of the ``_TINY`` scanner."""
    ids = np.arange(64)
    return _listmode(tmp_path, ids, ids + 6 * 64)


def _small_sensitivity(tmp_path, name, *options, **changes):
    """A sensitivity of few crystals (the SiPMs at the edges off), by command line."""
    changes = {"image_shape": [10, 10, 10], "outer_sipm_layers": 3, **changes}
    config = _write_config(tmp_path, **changes)
    out = tmp_path / name
    assert main(["pet", "sensitivity", "-c", str(config), "-o", str(out),
                 "--sector-pair", "0,6", *options]) == 0
    return load_volume(out), load_volume_attrs(out)


@pytest.fixture(scope="module")
def shared_sensitivity(tmp_path_factory):
    """``_small_sensitivity``, computed once for every set of options and keys.

    Returns the image, its attributes and the file.
    """
    computed = {}

    def get(options=(), **changes):
        key = (tuple(options), repr(sorted(changes.items())))
        if key not in computed:
            path = tmp_path_factory.mktemp("sensitivity")
            image, attrs = _small_sensitivity(path, "s.h5", *options, **changes)
            computed[key] = image, attrs, path / "s.h5"
        return computed[key]
    return get


def test_all_doi_bins_are_the_default_with_doi(tmp_path):
    default, attrs = _small_sensitivity(tmp_path, "default.h5", **_TINY)
    every, every_attrs = _small_sensitivity(tmp_path, "every.h5", "--all-doi-bins", **_TINY)
    one, one_attrs = _small_sensitivity(tmp_path, "one.h5", "--no-all-doi-bins", **_TINY)
    np.testing.assert_allclose(default, every, rtol=1e-5)
    assert not np.allclose(default, one, rtol=1e-2)
    for a, expected in ((attrs, True), (every_attrs, True), (one_attrs, False)):
        assert bool(a["all_doi_bins"]) is expected
        assert bool(a["prov.all_doi_bins_norecheck"]) is expected
    # the key of the configuration does the same, and the option wins over it
    _, attrs = _small_sensitivity(tmp_path, "key.h5", sens_all_doi_bins=False, **_TINY)
    assert not attrs["all_doi_bins"]
    _, attrs = _small_sensitivity(tmp_path, "won.h5", "--all-doi-bins",
                                  sens_all_doi_bins=False, **_TINY)
    assert attrs["all_doi_bins"]


def test_without_doi_there_is_one_depth(tmp_path):
    _, attrs = _small_sensitivity(tmp_path, "nodoi.h5", use_doi=False, **_TINY)
    assert not attrs["prov.all_doi_bins_norecheck"]
    assert attrs["prov.doi_blur_fwhm_mm_norecheck"] == 0


def test_a_new_sensitivity_is_accepted_without_warnings(tmp_path, capsys):
    # multiray with automatic spacing: the file must record the spacing used
    changes = dict(image_shape=[10, 10, 10], multiray=True, **_TINY)
    _small_sensitivity(tmp_path, "sens.h5", **changes)
    capsys.readouterr()
    commands.reconstruct(_write_config(tmp_path, sensitivity_path=str(tmp_path / "sens.h5"),
                                       listmode_dir=_tiny_listmode(tmp_path), **changes))
    out = capsys.readouterr().out
    assert "matches this reconstruction" in out
    assert "parallelproj 1" not in out


def test_source_type_is_accepted_and_writes_ground_truth(tmp_path):
    out = commands.reconstruct(_write_config(
        tmp_path, n_iterations=1, source_type="point",
        source_kwargs={"position_mm": [0, 0, 0]}))
    assert load_volume(out / "ground_truth.h5").sum() == 1


def test_variant_is_applied_and_recorded(tmp_path):
    config = _write_config(tmp_path, variants={"one": {"n_iterations": 1}})
    assert main(["pet", "reconstruct", "-c", str(config), "--variant", "one"]) == 0
    assert (tmp_path / "recon/variant.txt").read_text() == "one\n"
    assert [p.name for p in (tmp_path / "recon").glob("osem_*")] == ["osem_it01_4ss.h5"]


def test_reconstruction_can_be_run_again_from_its_own_output(tmp_path):
    out = commands.reconstruct(_write_config(tmp_path, n_iterations=1))
    saved = (out / "config.yaml").read_bytes()
    assert commands.reconstruct(out / "config.yaml") == out
    assert (out / "config.yaml").read_bytes() == saved


def test_mismatched_sensitivity_is_refused_and_can_be_overridden(tmp_path, capsys):
    config = _write_config(tmp_path, n_iterations=1, psf_sigma_mm=0.6)
    with pytest.raises(ConfigError, match="psf_sigma_mm"):
        commands.reconstruct(config)
    assert not (tmp_path / "recon").exists()
    assert main(["pet", "reconstruct", "-c", str(config), "--allow-sens-mismatch"]) == 0
    assert "proceeding" in capsys.readouterr().out


@pytest.mark.parametrize("projector,warns", [
    (None, True), ("parallelproj 1.10.1", True), ("parallelproj-core 3.1.0", False)])
def test_sensitivity_from_parallelproj_1_warns(projector, warns, tmp_path, capsys):
    sens = tmp_path / "sens.h5"
    shutil.copy(GOLDEN / "pet_sensitivity.h5", sens)
    with h5py.File(sens, "a") as f:
        f["volume"].attrs.pop("prov.projector_norecheck", None)
        if projector:
            f["volume"].attrs["prov.projector_norecheck"] = projector
    commands.reconstruct(_write_config(tmp_path, n_iterations=1, sensitivity_path=str(sens)))
    out = capsys.readouterr().out
    assert ("Recompute it with `metreco pet sensitivity" in out) is warns


def _previous_output(tmp_path):
    """An output directory from an earlier run; returns a check that it is intact."""
    old = tmp_path / "recon" / "old.h5"
    old.parent.mkdir()
    old.write_text("earlier result")

    def check():
        assert [p.name for p in old.parent.iterdir()] == ["old.h5"]
        assert old.read_text() == "earlier result"
    return check


def _no_gpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: False)


def test_cuda_without_a_gpu_fails_before_touching_the_output(tmp_path, monkeypatch):
    config = _write_config(tmp_path, device="cuda")
    check = _previous_output(tmp_path)
    _no_gpu(monkeypatch)
    with pytest.raises(DeviceError, match="device: cpu"):
        commands.reconstruct(config)
    check()


def test_cuda_projector_without_a_gpu_fails_before_touching_the_output(tmp_path, monkeypatch):
    config = _write_config(tmp_path, device="cpu")
    check = _previous_output(tmp_path)
    _no_gpu(monkeypatch)
    monkeypatch.setattr("parallelproj_core.cuda_enabled", 1)
    with pytest.raises(BackendError, match="needs a GPU"):
        commands.reconstruct(config)
    check()


def test_apple_gpu_is_refused_but_auto_takes_the_cpu(tmp_path, monkeypatch):
    _no_gpu(monkeypatch)
    monkeypatch.setattr("torch.backends.mps.is_available", lambda: True)
    monkeypatch.setattr("parallelproj_core.cuda_enabled", 0)
    with pytest.raises(DeviceError, match="MPS"):
        projector_device("mps")
    assert projector_device("auto") == "cpu"


def test_missing_sensitivity_keeps_the_previous_reconstruction(tmp_path, capsys):
    config = _write_config(tmp_path, sensitivity_path=str(tmp_path / "absent.h5"))
    check = _previous_output(tmp_path)
    assert main(["pet", "reconstruct", "-c", str(config)]) == 2
    assert "absent.h5" in capsys.readouterr().err
    check()


@pytest.mark.parametrize("changes,error,message", [
    ({"n_subset": 4}, ConfigError, "n_subset"),
    ({"listmode_dir": "nowhere"}, NoEventsError, "nowhere"),
    ({"sensitivity_path": ""}, ConfigError, "sensitivity_path is required"),
    ({"image_shape": [20, 20, 20]}, ConfigError, "shape"),
    ({"fov_radius_mm": 9.0}, ConfigError, "fov_radius_mm"),
    ({"randoms_path": "absent.npy"}, FileNotFoundError, "absent.npy"),
    ({"source_type": "cube"}, ConfigError, "cube"),
])
def test_a_failed_check_keeps_the_previous_reconstruction(changes, error, message, tmp_path):
    config = _write_config(tmp_path, **changes)
    check = _previous_output(tmp_path)
    with pytest.raises(error, match=message):
        commands.reconstruct(config)
    check()


@pytest.mark.parametrize("inside", ["sensitivity_path", "listmode_dir", "output_dir"])
def test_output_dir_holding_an_input_is_refused(inside, tmp_path, monkeypatch):
    out = tmp_path / "recon"
    out.mkdir()
    if inside == "sensitivity_path":
        value = out / "sens.h5"
        shutil.copy(GOLDEN / "pet_sensitivity.h5", value)
        config = _write_config(tmp_path, sensitivity_path=str(value))
    elif inside == "listmode_dir":
        value = out / "listmode"
        value.mkdir()
        shutil.copy(GOLDEN / "pet_listmode.h5", value)
        config = _write_config(tmp_path, listmode_dir=str(value))
    else:
        config = _write_config(tmp_path, output_dir=".")
        monkeypatch.chdir(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(ConfigError, match="deleted"):
        commands.reconstruct(config)
    assert sorted(tmp_path.rglob("*")) == before


def _listmode(tmp_path, ids1, ids2):
    """A listmode directory with one file of the given crystal pairs."""
    path = tmp_path / "events" / "lm.h5"
    path.parent.mkdir()
    ids1, ids2 = np.asarray(ids1, np.uint16), np.asarray(ids2, np.uint16)
    doi = np.full(len(ids1), 10.0, np.float32)
    if len(ids1):
        write_listmode(path, ids1, ids2, doi, doi)
    else:  # write_listmode cannot chunk an empty dataset
        with h5py.File(path, "w") as f:
            f.create_group("header")
            events = f.create_group("events")
            for name, data in (("crystal_id_1", ids1), ("crystal_id_2", ids2),
                               ("doi_1_mm", doi), ("doi_2_mm", doi)):
                events.create_dataset(name, data=data)
    return str(path.parent)


@pytest.mark.parametrize("case", ["empty_file", "all_filtered_by_gap"])
def test_no_events_is_an_error_and_writes_no_image(case, tmp_path):
    ids = [] if case == "empty_file" else [0, 1]  # neighbours in the same head
    config = _write_config(tmp_path, listmode_dir=_listmode(tmp_path, ids, ids[::-1]))
    check = _previous_output(tmp_path)
    with pytest.raises(NoEventsError):
        commands.reconstruct(config)
    check()


@pytest.mark.parametrize("algorithm", ["osem", "bsrem"])
def test_empty_subsets_contribute_nothing(algorithm, tmp_path):
    events = read_listmode(GOLDEN / "pet_listmode.h5")
    lm = _listmode(tmp_path, events["crystal_id_1"][:3], events["crystal_id_2"][:3])
    out = commands.reconstruct(_write_config(
        tmp_path, listmode_dir=lm, n_subsets=8, algorithm=algorithm,
        sensitivity_path="uniform"))
    image = load_volume(out / f"{algorithm}_it02_8ss.h5")
    assert np.isfinite(image).all() and image.max() > 0


# --- the output directory -----------------------------------------------------

def _tree(path):
    return {p.relative_to(path).as_posix(): p.read_bytes() if p.is_file() else None
            for p in sorted(path.rglob("*"))}


@pytest.mark.parametrize("value", [None, "", "missing"])
def test_output_dir_has_no_default(value, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    earlier = tmp_path / "data/pet/recons/run1"
    earlier.mkdir(parents=True)
    (earlier / "osem_it01_4ss.h5").write_text("earlier result")
    config = _write_config(tmp_path, output_dir=value)
    if value == "missing":
        raw = yaml.safe_load(config.read_text())
        del raw["output_dir"]
        config.write_text(yaml.safe_dump(raw))
    before = _tree(tmp_path)
    assert main(["pet", "reconstruct", "-c", str(config)]) == 2
    assert "output_dir is required" in capsys.readouterr().err
    assert _tree(tmp_path) == before


@pytest.mark.parametrize("content", [
    ["notes.txt"],
    ["sub/osem_it01_4ss.h5"],
    ["config.yaml"],                     # not the file being run
    ["osem_it01_4ss.h5"],
    ["config.yaml", "osem_it05_8ss.h5", "notes.txt"],  # an image copied next to a YAML
    ["config.yaml", "osem_it01_4ss.h5"],  # a run without the record
    [".metreco_run", "osem_it01_4ss.h5"],  # not a record of this command
])
def test_output_dir_without_a_record_is_not_touched(content, tmp_path):
    for name in content:
        path = tmp_path / "recon" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("keep")
    config = _quick_config(tmp_path)
    before = _tree(tmp_path)
    with pytest.raises(ConfigError, match=r"not written by this version.*Found: "):
        commands.reconstruct(config)
    assert _tree(tmp_path) == before


def test_a_configuration_that_was_never_run_is_not_replaced(tmp_path):
    out = tmp_path / "recon"
    out.mkdir()
    shutil.copy(_quick_config(tmp_path, n_iterations=2), out / "config.yaml")
    before = _tree(out)
    with pytest.raises(ConfigError, match="not written by this version"):
        commands.reconstruct(_quick_config(tmp_path))  # the same output_dir
    assert _tree(out) == before


@pytest.mark.parametrize("in_variant", [False, True])
def test_the_configuration_of_the_output_dir_can_be_run(in_variant, tmp_path):
    out = tmp_path / "recon"
    out.mkdir()
    changes, variant = {}, []
    if in_variant:  # output_dir is in the variant only
        changes = {"output_dir": "", "variants": {"a": {"output_dir": str(out)}}}
        variant = ["--variant", "a"]
    text = _quick_config(tmp_path, **changes).read_bytes()
    (out / "config.yaml").write_bytes(text)
    for _ in range(2):
        assert main(["pet", "reconstruct", "-c", str(out / "config.yaml"), *variant]) == 0
        assert (out / "config.yaml").read_bytes() == text


@pytest.mark.parametrize("changes", [
    {}, {"algorithm": "bsrem", "n_iterations": 3, "save_every": 2, "source_type": "point"}])
def test_the_record_lists_the_files_of_the_run(changes, tmp_path):
    out = commands.reconstruct(_quick_config(tmp_path, **changes))
    names = (out / ".metreco_run").read_text().splitlines()[1:]
    assert sorted([*names, ".metreco_run"]) == sorted(p.name for p in out.iterdir())


@pytest.mark.parametrize("first", [
    {"n_iterations": 3}, {"algorithm": "bsrem", "source_type": "point"}])
def test_a_rerun_leaves_no_file_of_the_earlier_run(first, tmp_path):
    out = commands.reconstruct(_quick_config(tmp_path, **first), variant=None)
    commands.reconstruct(_quick_config(tmp_path))
    assert sorted(p.name for p in out.iterdir()) == [".metreco_run", "config.yaml",
                                                     "osem_it01_4ss.h5"]


def test_a_rerun_keeps_what_the_earlier_run_did_not_write(tmp_path):
    config = _quick_config(tmp_path)
    out = commands.reconstruct(config)
    others = ["osem_it05_8ss.h5",  # an image of another run
              "variant.txt", "ground_truth.h5", "mip.png", "notes.json",
              "sub/osem_it01_4ss.h5"]
    for name in others:
        (out / name).parent.mkdir(exist_ok=True)
        (out / name).write_text("of the user")
    (out / "sensitivity.hdf5").symlink_to(GOLDEN / "pet_sensitivity.h5")
    before = _tree(out)
    commands.reconstruct(config)
    after = _tree(out)
    assert {n: after[n] for n in others} == {n: before[n] for n in others}
    assert (out / "sensitivity.hdf5").is_symlink()


@pytest.mark.parametrize("variant", [None, "a"])
def test_an_interrupted_run_can_be_run_again(variant, tmp_path, monkeypatch):
    config = _quick_config(tmp_path, variants={"a": {}}, source_type="point")

    def interrupt(**kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(commands.osem, "reconstruct", interrupt)
        with pytest.raises(KeyboardInterrupt):
            commands.reconstruct(config, variant=variant)
    out = tmp_path / "recon"
    assert not (out / "osem_it01_4ss.h5").exists()
    commands.reconstruct(config, variant=variant)
    assert (out / "osem_it01_4ss.h5").exists()


@pytest.mark.parametrize("name,kind", [
    ("osem_it02_4ss.h5", "file"), ("osem_it02_4ss.h5", "directory"),
    ("ground_truth.h5", "file"), ("variant.txt", "file"),
    ("config.yaml", "directory"), ("sensitivity.h5", "file"),
])
def test_a_file_that_the_run_would_write_and_did_not_is_kept(name, kind, tmp_path):
    out = commands.reconstruct(_quick_config(tmp_path))
    (out / name).unlink(missing_ok=True)
    if kind == "file":
        (out / name).write_text("of the user")
    else:
        (out / name / "inside").mkdir(parents=True)
    config = _write_config(  # writes every kind of file
        tmp_path, image_shape=[40, 40, 40], source_type="point", variants={"a": {}})
    before = _tree(out)
    with pytest.raises(ConfigError, match=rf"{re.escape(name)} is in the way"):
        commands.reconstruct(config, variant="a")
    assert _tree(out) == before


def test_a_file_in_the_place_of_the_sensitivity_link_is_refused(tmp_path):
    config = _write_config(tmp_path, n_iterations=1)
    out = commands.reconstruct(config)
    (out / "sensitivity.h5").unlink()
    (out / "sensitivity.h5").write_text("of the user")  # listed, but no link
    before = _tree(out)
    with pytest.raises(ConfigError, match="in the way"):
        commands.reconstruct(config)
    assert _tree(out) == before


def test_an_empty_output_dir_and_a_previous_run_are_replaced(tmp_path):
    out = tmp_path / "recon"
    out.mkdir()
    config = _quick_config(tmp_path, source_type="point", variants={"a": {}})
    for _ in range(2):  # the second run finds every kind of file of the first
        assert main(["pet", "reconstruct", "-c", str(config), "--variant", "a"]) == 0
    assert (out / "ground_truth.h5").exists() and (out / "variant.txt").exists()
    commands.reconstruct(_quick_config(tmp_path, algorithm="bsrem"))
    assert not (out / "osem_it01_4ss.h5").exists()
    assert not (out / "ground_truth.h5").exists()


def test_a_sensitivity_link_inside_output_dir_is_refused(tmp_path):
    out = commands.reconstruct(_quick_config(tmp_path))
    (out / "mine.h5").symlink_to(GOLDEN / "pet_sensitivity.h5")
    config = _write_config(tmp_path, n_iterations=1, sensitivity_path=str(out / "mine.h5"))
    before = _tree(out)
    with pytest.raises(ConfigError, match="inside output_dir"):
        commands.reconstruct(config)
    assert _tree(out) == before


def test_a_record_that_is_a_link_is_not_followed(tmp_path):
    out = commands.reconstruct(_quick_config(tmp_path))
    record = tmp_path / "elsewhere"
    (out / ".metreco_run").rename(record)
    (out / ".metreco_run").symlink_to(record)
    before = _tree(tmp_path)
    with pytest.raises(ConfigError, match="not written by this version"):
        commands.reconstruct(_quick_config(tmp_path))
    assert _tree(tmp_path) == before


def test_the_run_configuration_of_the_output_dir_stays_the_users(tmp_path):
    out = tmp_path / "recon"
    out.mkdir()
    text = _quick_config(tmp_path, n_iterations=2).read_bytes()
    (out / "config.yaml").write_bytes(text)
    for _ in range(2):  # a rerun of the file itself works
        commands.reconstruct(out / "config.yaml")
        assert "config.yaml" not in (out / ".metreco_run").read_text().splitlines()
    before = _tree(out)
    with pytest.raises(ConfigError, match="config.yaml is in the way"):
        commands.reconstruct(_quick_config(tmp_path))
    assert _tree(out) == before
    assert (out / "config.yaml").read_bytes() == text


def test_output_dir_that_is_a_link_is_refused(tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "recon").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ConfigError, match="symbolic link"):
        commands.reconstruct(_quick_config(tmp_path))


def test_a_directory_of_links_inside_output_dir_is_refused(tmp_path):
    links = tmp_path / "recon" / "listmode"
    links.mkdir(parents=True)
    (links / "lm.h5").symlink_to(GOLDEN / "pet_listmode.h5")
    with pytest.raises(ConfigError, match="inside output_dir"):
        commands.reconstruct(_quick_config(tmp_path, listmode_dir=str(links)))
    assert (links / "lm.h5").is_symlink()


def test_initial_image_inside_output_dir_is_kept_and_the_run_can_be_repeated(tmp_path):
    out = commands.reconstruct(_quick_config(tmp_path))
    first = load_volume(out / "osem_it01_4ss.h5")
    other = tmp_path / ".recon_init.h5"  # must not be overwritten
    other.write_text("of the user")
    config = _quick_config(tmp_path, init_image_path=str(out / "osem_it01_4ss.h5"))
    commands.reconstruct(config)
    second = load_volume(out / "osem_it01_4ss.h5")
    assert other.read_text() == "of the user"
    saved = yaml.safe_load((out / "config.yaml").read_text())
    kept = Path(saved["init_image_path"])
    assert kept.parent == tmp_path and kept != other
    np.testing.assert_array_equal(load_volume(kept), first)
    commands.reconstruct(out / "config.yaml")
    # two runs, so up to the noise of the threads of the projector
    np.testing.assert_allclose(load_volume(out / "osem_it01_4ss.h5"), second, rtol=1e-4,
                               atol=1e-6 * second.max())


@pytest.mark.parametrize("case,message", [
    ("outside", "crosses the image"),
    ("no voxel", "no voxel"),
    ("zero sensitivity", "zero everywhere"),
])
def test_an_input_that_gives_no_image_keeps_the_previous_one(case, message, tmp_path):
    out = commands.reconstruct(_quick_config(tmp_path))
    before = _tree(out)
    changes = {}
    if case == "outside":  # crystals of sectors 0 and 2: their lines miss the image
        changes["listmode_dir"] = _listmode(tmp_path, [0], [2 * 1024])
    elif case == "no voxel":
        changes["fov_radius_mm"] = 0.0
    else:
        save_volume(tmp_path / "zero.h5", np.zeros((10, 10, 10), np.float32))
        changes["sensitivity_path"] = str(tmp_path / "zero.h5")
    with pytest.raises((ConfigError, NoEventsError), match=message):
        commands.reconstruct(_quick_config(tmp_path, **changes))
    assert _tree(out) == before


# --- names, wrong inputs ------------------------------------------------------

def test_h5_is_appended_and_a_dot_in_a_name_is_not_a_suffix(tmp_path):
    for i, name in enumerate(["sens_psf0.4", "sens_psf0.6", "pet.yaml"]):
        path = save_volume(tmp_path / name, np.full((2, 2, 2), i, np.float32),
                           attrs={"i": i})
        assert path == tmp_path / (name + ".h5")
    for i, name in enumerate(["sens_psf0.4", "sens_psf0.6", "pet.yaml"]):
        assert load_volume(tmp_path / name)[0, 0, 0] == i
        assert load_volume_attrs(tmp_path / name)["i"] == i
    assert save_volume(tmp_path / "a.h5", np.zeros((2, 2, 2))) == tmp_path / "a.h5"


@pytest.mark.parametrize("name,expected", [
    ("sino_r0.5", "sino_r0.5.h5"), ("s.h5", "s.h5"), ("s.hdf5", "s.hdf5")])
def test_sinogram_output_name(name, expected, tmp_path):
    (tmp_path / "sino.yaml").write_text("n_r: 4\nn_phi: 4\nn_z: 2\nn_dz: 2\n")
    assert main(["pet", "sinogram", "-c", str(tmp_path / "sino.yaml"),
                 "-i", str(GOLDEN / "pet_listmode.h5"), "-o", str(tmp_path / name)]) == 0
    assert (tmp_path / expected).exists()


def _fails_with_one_line(argv, capsys, *texts):
    capsys.readouterr()
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1, err
    for text in texts:
        assert text in err


def _wrong_listmode(path, kind):
    path.parent.mkdir(exist_ok=True)
    if kind == "truncated":
        path.write_bytes((GOLDEN / "pet_listmode.h5").read_bytes()[:3000])
        return
    with h5py.File(path, "w") as f:
        if kind == "compton":
            f.create_dataset("listmode", data=np.zeros((3, 9)))
        else:
            f.create_dataset("volume", data=np.zeros((2, 2, 2)))


@pytest.mark.parametrize("kind", ["compton", "a volume", "truncated"])
@pytest.mark.parametrize("command", ["reconstruct", "sinogram", "randoms"])
def test_a_file_that_is_not_a_pet_listmode_is_named(command, kind, tmp_path, capsys):
    lm = tmp_path / "events" / "wrong.h5"
    _wrong_listmode(lm, kind)
    if command == "reconstruct":
        argv = ["-c", str(_quick_config(tmp_path, listmode_dir=str(lm.parent)))]
    elif command == "sinogram":
        (tmp_path / "sino.yaml").write_text("n_r: 4\n")
        argv = ["-c", str(tmp_path / "sino.yaml"), "-i", str(lm),
                "-o", str(tmp_path / "s.h5")]
    else:
        argv = ["--raw-dir", str(_raw_dir(tmp_path)), "--listmode-dir", str(lm.parent),
                "-o", str(tmp_path / "r.npy"), "--duration", "1"]
    _fails_with_one_line(["pet", command, *argv], capsys, "wrong.h5")
    assert not any((tmp_path / n).exists() for n in ("recon", "s.h5", "r.npy"))


@pytest.mark.parametrize("key", ["sensitivity_path", "init_image_path", "randoms_path"])
@pytest.mark.parametrize("kind", ["no volume", "corrupt npy", "truncated"])
def test_a_wrong_array_file_is_named(key, kind, tmp_path, capsys):
    if kind == "no volume":
        path = tmp_path / "wrong.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("other", data=np.zeros(3))
    elif kind == "corrupt npy":
        path = tmp_path / "wrong.npy"
        path.write_bytes(b"not an array")
    else:
        path = tmp_path / "wrong.h5"
        path.write_bytes((GOLDEN / "pet_sensitivity.h5").read_bytes()[:2000])
    config = _quick_config(tmp_path, **{key: str(path)})
    _fails_with_one_line(["pet", "reconstruct", "-c", str(config)], capsys, path.name)
    assert not (tmp_path / "recon").exists()


@pytest.mark.parametrize("source_type,kwargs", [
    ("point", {"position_mm": "centre"}), ("point", {"positon_mm": [0, 0, 0]}),
    ("point", [1]), ("cylinder", {"radius_mm": "wide"}), ("sphere_line", {"positions_mm": 3}),
    (["point"], {}),
])
def test_wrong_source_keys_are_named(source_type, kwargs, tmp_path, capsys):
    config = _quick_config(tmp_path, source_type=source_type, source_kwargs=kwargs)
    _fails_with_one_line(["pet", "reconstruct", "-c", str(config)], capsys, "pet.yaml",
                         "source")
    assert not (tmp_path / "recon").exists()


@pytest.mark.parametrize("command", ["reconstruct", "sinogram", "randoms"])
def test_crystal_ids_outside_the_scanner_are_refused(command, tmp_path, capsys):
    lm_dir = _listmode(tmp_path, [0], [12 * 1024])
    if command == "reconstruct":
        argv = ["-c", str(_quick_config(tmp_path, listmode_dir=lm_dir))]
    elif command == "sinogram":
        (tmp_path / "sino.yaml").write_text("n_r: 4\n")
        argv = ["-c", str(tmp_path / "sino.yaml"), "-i", lm_dir + "/lm.h5",
                "-o", str(tmp_path / "s.h5")]
    else:
        argv = ["--raw-dir", str(_raw_dir(tmp_path)), "--listmode-dir", lm_dir,
                "-o", str(tmp_path / "r.npy"), "--duration", "1"]
    _fails_with_one_line(["pet", command, *argv], capsys, "lm.h5", "12288")


@pytest.mark.parametrize("values", [np.zeros(3), np.zeros((4547, 1))])
def test_randoms_of_the_wrong_shape_are_refused(values, tmp_path):
    np.save(tmp_path / "r.npy", values)
    with pytest.raises(ConfigError, match=r"r\.npy"):
        commands.reconstruct(_quick_config(tmp_path, randoms_path=str(tmp_path / "r.npy")))
    assert not (tmp_path / "recon").exists()


def test_sinogram_does_not_write_over_its_input(tmp_path, capsys):
    lm = tmp_path / "lm.h5"
    shutil.copy(GOLDEN / "pet_listmode.h5", lm)
    (tmp_path / "sino.yaml").write_text("n_r: 4\n")
    _fails_with_one_line(["pet", "sinogram", "-c", str(tmp_path / "sino.yaml"),
                          "-i", str(lm), "-o", str(tmp_path / "lm")], capsys, "input")
    assert lm.read_bytes() == (GOLDEN / "pet_listmode.h5").read_bytes()


def test_files_with_and_without_end_points_stay_aligned(tmp_path):
    events = read_listmode(GOLDEN / "pet_listmode.h5")
    ids = [events[f"crystal_id_{i}"][:40] for i in (1, 2)]
    doi = [events[f"doi_{i}_mm"][:40] for i in (1, 2)]
    ends = [np.random.default_rng(i).uniform(-90, 90, (20, 3)).astype(np.float32)
            for i in (1, 2)]
    (tmp_path / "events").mkdir()
    write_listmode(tmp_path / "events/a.h5", ids[0][:20], ids[1][:20],
                   doi[0][:20], doi[1][:20])
    write_listmode(tmp_path / "events/b.h5", ids[0][20:], ids[1][20:],
                   doi[0][20:], doi[1][20:],
                   endpoint_1_xyz=ends[0], endpoint_2_xyz=ends[1])
    config = ReconConfig.from_yaml(
        _quick_config(tmp_path, listmode_dir=str(tmp_path / "events")))
    inputs = load_inputs(None, config)
    plain = build_endpoints_doi(*ids, *doi)
    for got, expected, end in zip((inputs.xstart, inputs.xend), plain, ends):
        np.testing.assert_array_equal(got[:20], expected[:20])
        np.testing.assert_array_equal(got[20:], end)


@pytest.mark.parametrize("bench", [False, True])
def test_sinogram_of_stored_end_points(bench, tmp_path, capsys):
    events = read_listmode(GOLDEN / "pet_listmode.h5")
    lm = tmp_path / "lm.h5"
    ends = np.zeros((50, 3), np.float32)
    write_listmode(lm, *(events[f"crystal_id_{i}"][:50] for i in (1, 2)),
                   *(events[f"doi_{i}_mm"][:50] for i in (1, 2)),
                   endpoint_1_xyz=ends, endpoint_2_xyz=ends + 1)
    if bench:
        with h5py.File(lm, "a") as f:
            f.attrs["bench_geometry"] = "corrected"
    (tmp_path / "sino.yaml").write_text("n_r: 4\nn_phi: 4\nn_z: 2\nn_dz: 2\n")
    argv = ["pet", "sinogram", "-c", str(tmp_path / "sino.yaml"), "-i", str(lm),
            "-o", str(tmp_path / "s.h5")]
    if bench:
        _fails_with_one_line(argv, capsys, "bench-geometry correct", "lm.h5")
        assert not (tmp_path / "s.h5").exists()
    else:
        assert main(argv) == 0
        assert "end points stored in the listmode are ignored" in capsys.readouterr().out


@pytest.mark.parametrize("bench", [False, True])
def test_stored_end_points_without_doi(bench, tmp_path, capsys):
    (tmp_path / "events").mkdir()
    lm = tmp_path / "events/lm.h5"
    events = read_listmode(GOLDEN / "pet_listmode.h5")
    n = 50
    ends = np.zeros((n, 3), np.float32)
    write_listmode(lm, *(events[f"crystal_id_{i}"][:n] for i in (1, 2)),
                   *(events[f"doi_{i}_mm"][:n] for i in (1, 2)),
                   endpoint_1_xyz=ends, endpoint_2_xyz=ends + 1)
    if bench:
        with h5py.File(lm, "a") as f:
            f.attrs["bench_geometry"] = "corrected"
    config = _quick_config(tmp_path, listmode_dir=str(lm.parent), use_doi=False)
    if bench:
        with pytest.raises(ConfigError, match="use_doi: true"):
            commands.reconstruct(config)
    else:
        commands.reconstruct(config)
        assert "end points stored in the listmode are ignored" in capsys.readouterr().out


@pytest.mark.parametrize("changes,count", [
    ({}, None), ({"max_sector_gap": 4}, "max_sector_gap"), ({"outer_sipm_layers": 1}, "outer")])
def test_events_outside_the_sensitivity_are_counted_and_kept(changes, count, tmp_path, capsys):
    events = read_listmode(GOLDEN / "pet_listmode.h5")
    out = commands.reconstruct(_quick_config(tmp_path, **changes))
    text = capsys.readouterr().out
    assert "After sector gap filter (>=2): 4,547 events" in text
    assert ("events are outside" in text) is bool(count)
    if count == "max_sector_gap":
        sector = [events[f"crystal_id_{i}"].astype(int) // 1024 for i in (1, 2)]
        gap = np.abs(sector[0] - sector[1])
        n = int((np.minimum(gap, 12 - gap) > 4).sum())
        assert f"{n:,} of 4,547 events are outside" in text
    assert (out / "osem_it01_4ss.h5").exists()


@pytest.mark.parametrize("changes,message", [
    ({"prior": "relative_difference"}, "algorithm osem ignores it"),
    ({"n_splits": 2}, "n_splits has no effect"),
])
def test_keys_without_effect_warn(changes, message, tmp_path, capsys):
    commands.reconstruct(_quick_config(tmp_path, **changes))
    assert message in capsys.readouterr().out


# --- sensitivity: warnings, variants, output ----------------------------------

@pytest.mark.parametrize("changes,names", [
    ({"sens_all_doi_bins": False}, "sens_all_doi_bins"),
    ({"sens_doi_blur_fwhm_mm": 3.0}, "sens_doi_blur_fwhm_mm"),
])
def test_other_sens_settings_warn_and_do_not_match(changes, names, tmp_path, capsys,
                                                   shared_sensitivity):
    sens = shared_sensitivity(**_TINY)[2]
    capsys.readouterr()
    commands.reconstruct(_quick_config(
        tmp_path, sensitivity_path=str(sens), listmode_dir=_tiny_listmode(tmp_path),
        **_TINY, **changes))
    out = capsys.readouterr().out
    assert names in out and "other settings" in out
    assert "matches this reconstruction" not in out


@pytest.mark.parametrize("args", [
    ["--interaction-depth", "7"], ["--interaction-depth", "10"]])
def test_interaction_depth_without_effect_warns(args, tmp_path, capsys):
    _small_sensitivity(tmp_path, "s.h5", *args, **_TINY)
    assert "has no effect" in capsys.readouterr().out


def test_sensitivity_takes_a_variant_and_the_advice_names_it(tmp_path):
    variants = {"wide": {"psf_sigma_mm": 0.8}}
    _, attrs = _small_sensitivity(tmp_path, "v.h5", "--variant", "wide", variants=variants,
                                  **_TINY)
    assert attrs["prov.psf_sigma_mm"] == 0.8
    config = _quick_config(tmp_path, sensitivity_path=str(tmp_path / "v.h5"),
                           variants=variants)
    with pytest.raises(ConfigError, match=r"sensitivity -c .*pet\.yaml -o"):
        commands.reconstruct(config)
    changed = _quick_config(tmp_path, sensitivity_path=str(tmp_path / "v.h5"),
                            variants={"x": {"psf_sigma_mm": 0.9}})
    with pytest.raises(ConfigError, match=r"pet\.yaml --variant x -o"):
        commands.reconstruct(changed, variant="x")


@pytest.mark.parametrize("output", ["taken.h5", "file/s.h5"])
def test_sensitivity_checks_the_output_before_computing(output, tmp_path, capsys):
    (tmp_path / "taken.h5").mkdir()
    (tmp_path / "file").write_text("")
    config = _write_config(tmp_path)
    capsys.readouterr()
    assert main(["pet", "sensitivity", "-c", str(config), "-o", str(tmp_path / output)]) == 2
    assert "Computing" not in capsys.readouterr().out


def test_sensitivity_chunk_size_must_be_positive(tmp_path, capsys):
    config = _write_config(tmp_path)
    _fails_with_one_line(["pet", "sensitivity", "-c", str(config), "-o",
                          str(tmp_path / "s.h5"), "--chunk-size", "0"], capsys, "chunk_size")


def test_bench_sensitivity_records_the_projector_and_the_advice(tmp_path, capsys):
    device = "cuda" if _has_cuda() else "cpu"
    assert main(_bench_args(tmp_path, "--device", device)) == 0
    sens = tmp_path / "sens.h5"
    assert load_volume_attrs(sens)["projector"] == projector_version()
    config = _quick_config(tmp_path, sensitivity_path=str(sens), image_shape=[8, 8, 4],
                           fov_mm=[32.0, 32.0, 16.0])
    capsys.readouterr()
    commands.reconstruct(config, allow_sens_mismatch=True)
    assert "parallelproj 1" not in capsys.readouterr().out
    with h5py.File(sens, "a") as f:
        del f["volume"].attrs["projector"]
    commands.reconstruct(config, allow_sens_mismatch=True)
    out = capsys.readouterr().out
    assert "Recompute it with `metreco pet bench-geometry correct`" in out


# --- every option reaches the result ------------------------------------------

@pytest.fixture
def one_thread():
    """The reference was computed on one thread; more of them add float noise."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_bsrem_with_prior_and_randoms_matches_the_reference(tmp_path, one_thread):
    np.save(tmp_path / "r.npy", np.load(GOLDEN / "pet_randoms.npz")["randoms"])
    out = commands.reconstruct(_quick_config(
        tmp_path, image_shape=[14, 14, 14], algorithm="bsrem", n_iterations=2,
        prior="relative_difference",
        psf_sigma_mm=1.0, prior_strength=0.3, prior_gamma=2.0, prior_delta=1e-5,
        randoms_path=str(tmp_path / "r.npy")))
    _assert_same_image(out / "bsrem_it02_4ss.h5", GOLDEN / "pet_bsrem.h5")


def _randoms(tmp_path, *options):
    listmode = tmp_path / "listmode"
    if not listmode.exists():
        listmode.mkdir()
        shutil.copy(GOLDEN / "pet_listmode.h5", listmode)
    out = tmp_path / "randoms.npy"
    assert main(["pet", "randoms", "--raw-dir", str(_raw_dir(tmp_path)),
                 "--listmode-dir", str(listmode), "-o", str(out), "--duration", "1e-6",
                 "--seed", "1", *options]) == 0
    return np.load(out)


_RANDOMS = ["--scale", "2.7", "--energy-resolution", "0.2"]


def test_randoms_match_the_reference(tmp_path):
    np.testing.assert_allclose(_randoms(tmp_path, *_RANDOMS),
                               np.load(GOLDEN / "pet_randoms.npz")["randoms"], rtol=1e-6)


@pytest.mark.parametrize("option", [
    ["--scale", "5"], ["--window", "3"], ["--energy-resolution", "0.3"],
    ["--energy-window", "480", "540"], ["--sc-energy-sigma", "60"],
    ["--sc-blur-law", "inverse_square"], ["--duration", "2e-6"], ["--seed", "2"],
])
def test_each_randoms_option_changes_the_result(option, tmp_path):
    assert not np.allclose(_randoms(tmp_path, *_RANDOMS, *option),
                           np.load(GOLDEN / "pet_randoms.npz")["randoms"], rtol=1e-4)


# Every case is compared with the same run without the option under test: the
# base has what the option needs to act.
@pytest.mark.parametrize("base,option", [
    ({}, {"psf_sigma_mm": 1.0}),
    ({}, {"use_doi": False}),
    ({"use_doi": False}, {"interaction_depth_mm": 3.0}),
    ({}, {"min_sector_gap": 6}),
    ({}, {"n_subsets": 2}),
    ({}, {"n_files": 1}),
    ({}, {"fov_radius_mm": 6.0}),
    ({}, {"fov_half_height_mm": 4.0}),
    ({}, {"multiray": True}),
    ({"multiray": True, "multiray_spacing_mm": 2.0}, {"multiray_n_per_side": 3}),
    ({"multiray": True}, {"multiray_spacing_mm": 2.0}),
    ({}, {"scanner_radius_mm": 115.0}),
    ({}, {"randoms_path": "randoms.npy"}),
    ({}, {"init_image_path": "init.h5"}),
    ({"algorithm": "bsrem", "prior": "relative_difference", "prior_strength": 0.3}, {}),
    ({"algorithm": "bsrem", "prior": "relative_difference", "prior_strength": 0.3},
     {"prior_strength": 0.6}),
    ({"algorithm": "bsrem", "prior": "relative_difference", "prior_strength": 0.3},
     {"prior_beta": 1.0}),
    ({"algorithm": "bsrem", "prior": "relative_difference", "prior_strength": 0.3},
     {"prior_gamma": 20.0}),
    ({"algorithm": "bsrem", "prior": "relative_difference", "prior_strength": 0.3},
     {"prior_delta": 10.0}),
])
def test_each_reconstruction_option_changes_the_result(base, option, tmp_path):
    np.save(tmp_path / "randoms.npy", np.full(2 * 4547, 0.5, np.float32))
    ramp = np.linspace(0.1, 10, 1000, dtype=np.float32).reshape(10, 10, 10)
    save_volume(tmp_path / "init.h5", ramp)
    for name in ("randoms_path", "init_image_path"):
        if name in option:
            option = {name: str(tmp_path / option[name])}
    if not option:  # the base itself: the prior against no prior
        option, base = dict(base), {"algorithm": "bsrem"}
    lm = tmp_path / "two"
    lm.mkdir()
    for name in ("a.h5", "b.h5"):
        shutil.copy(GOLDEN / "pet_listmode.h5", lm / name)
    images = []
    for i, changes in enumerate((base, {**base, **option})):
        changes = {"listmode_dir": str(lm), **changes}
        out = commands.reconstruct(_quick_config(tmp_path, **changes))
        algorithm = changes.get("algorithm", "osem")
        images.append(load_volume(next(out.glob(f"{algorithm}_it01_*ss.h5"))))
    assert not np.allclose(images[0], images[1], rtol=1e-3)


def test_randoms_stay_with_their_events_through_the_gap_filter(tmp_path):
    events = read_listmode(GOLDEN / "pet_listmode.h5")
    ids = [events[f"crystal_id_{i}"] for i in (1, 2)]
    doi = [events[f"doi_{i}_mm"] for i in (1, 2)]
    n = len(ids[0])
    randoms = np.random.default_rng(0).uniform(0, 2, n).astype(np.float32)
    # 500 events of neighbouring sectors, which the filter removes, come first
    bad = [np.zeros(500, np.uint16), np.full(500, 1024, np.uint16)]
    images = []
    for name, extra in (("plain", 0), ("mixed", 500)):
        (tmp_path / name).mkdir()
        write_listmode(tmp_path / name / "lm.h5",
                       *(np.concatenate([b[:extra], a]) for a, b in zip(ids, bad)),
                       *(np.concatenate([d[:extra], d]) for d in doi))
        np.save(tmp_path / f"{name}.npy",
                np.concatenate([np.full(extra, 50.0, np.float32), randoms]))
        out = commands.reconstruct(_quick_config(
            tmp_path, listmode_dir=str(tmp_path / name),
            randoms_path=str(tmp_path / f"{name}.npy")))
        images.append(load_volume(out / "osem_it01_4ss.h5"))
    # two runs, so up to the noise of the threads of the projector
    np.testing.assert_allclose(images[0], images[1], rtol=1e-4,
                               atol=1e-6 * images[0].max())


# the lines between sectors five apart pass 28 mm from the axis
_WIDE = {"fov_mm": [80.0, 80.0, 20.0], "fov_radius_mm": 38.0}


@pytest.mark.parametrize("base,option", [
    (["--multiray", "--multiray-spacing", "2"], ["--multiray-n", "3"]),
    ([], ["--multiray"]),
    (["--multiray"], ["--multiray-spacing", "2"]),
    ([], ["--doi-blur-fwhm", "20"]),
    (["--doi-blur-fwhm", "20"], ["--doi-blur-policy", "clip"]),
    (["--no-all-doi-bins"], ["--interaction-depth", "2"]),
    ([], ["--sector-pair", "0,5"]),
])
def test_each_sensitivity_option_changes_the_result(base, option, shared_sensitivity):
    changes = {**_TINY, **(_WIDE if "--sector-pair" in option else {})}
    one = shared_sensitivity(base, **changes)[0]
    two = shared_sensitivity([*base, *option], **changes)[0]
    assert not np.allclose(one, two, rtol=1e-3)


@pytest.mark.parametrize("option", [
    {"max_sector_gap": 5}, {"min_sector_gap": 6}, {"fov_radius_mm": 6.0},
    {"fov_half_height_mm": 4.0}, {"psf_sigma_mm": 1.0}, {"interaction_depth_mm": 2.0},
])
def test_each_sensitivity_key_changes_the_result(option, shared_sensitivity):
    base = {"sens_all_doi_bins": False} if "interaction_depth_mm" in option else {}
    base.update(_TINY)
    if "max_sector_gap" in option or "min_sector_gap" in option:
        base = {**_TINY, **_WIDE}
    one = shared_sensitivity(["--sector-pair", "0,5"], **base)[0]
    two = shared_sensitivity(["--sector-pair", "0,5"], **{**base, **option})[0]
    assert not np.allclose(one, two, rtol=1e-3)


# --- randoms, bench geometry, help --------------------------------------------

def test_randoms_runs_with_the_default_energy_window(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(EXAMPLE_RAW, raw / "run00_raw_singles.root")
    listmode = tmp_path / "listmode"
    listmode.mkdir()
    shutil.copy(GOLDEN / "pet_listmode.h5", listmode)
    out = tmp_path / "randoms.npy"
    assert main(["pet", "randoms", "--raw-dir", str(raw), "--listmode-dir", str(listmode),
                 "-o", str(out), "--duration", "1", "--seed", "1"]) == 0
    assert "Energy window" in capsys.readouterr().out
    randoms = np.load(out)
    assert len(randoms) == len(read_listmode(GOLDEN / "pet_listmode.h5")["crystal_id_1"])
    assert np.isfinite(randoms).all() and randoms.sum() > 0
    # and the reconstruction takes them
    commands.reconstruct(_write_config(tmp_path, n_iterations=1, randoms_path=str(out)))


def test_randoms_reads_the_files_that_extract_reads(tmp_path):
    # any *.root but the *_hits.root files, as `extract` does
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(EXAMPLE_RAW, raw / "run00.root")
    (raw / "run00_hits.root").write_text("not read")
    with_hits = _randoms(tmp_path, *_RANDOMS)
    np.testing.assert_allclose(with_hits, np.load(GOLDEN / "pet_randoms.npz")["randoms"],
                               rtol=1e-6)


@pytest.mark.parametrize("option,message", [
    (["--energy-window", "600", "400"], "energy window"),
    (["--window", "-1"], "window must not be negative"),
])
def test_randoms_refuses_wrong_values(option, message, tmp_path, capsys):
    listmode = tmp_path / "listmode"
    listmode.mkdir()
    shutil.copy(GOLDEN / "pet_listmode.h5", listmode)
    _fails_with_one_line(
        ["pet", "randoms", "--raw-dir", str(_raw_dir(tmp_path)), "--listmode-dir",
         str(listmode), "-o", str(tmp_path / "r.npy"), "--duration", "1", *option],
        capsys, message)
    assert not (tmp_path / "r.npy").exists()


def _bench_args(tmp_path, *extra):
    ids = [0, 6 * 512]  # sectors 0 and 6 (512 crystals each): the two heads at plate 0
    lm = tmp_path / "bench" / "plate_0.h5"
    lm.parent.mkdir()
    doi = np.full(2, 10.0, np.float32)
    write_listmode(lm, np.uint16(ids), np.uint16(ids[::-1]), doi, doi, doi, doi)
    return ["pet", "bench-geometry", "correct", str(lm.parent), "--C", "0", "0", "--s", "1",
            "--out-dir", str(tmp_path / "out"), "--sens-out", str(tmp_path / "sens.h5"),
            "--image-shape", "8", "8", "4", "--fov-mm", "32", "32", "16",
            "--outer", "3", "--doi-bins", "1", *extra]


@pytest.mark.parametrize("cuda_build", [0, 1])
def test_bench_correct_without_a_gpu_writes_nothing(cuda_build, tmp_path, monkeypatch, capsys):
    _no_gpu(monkeypatch)
    monkeypatch.setattr("parallelproj_core.cuda_enabled", cuda_build)
    args = _bench_args(tmp_path, *(["--device", "cpu"] if cuda_build else []))
    assert main(args) == 2
    assert ("needs a GPU" if cuda_build else "device: cpu") in capsys.readouterr().err
    assert not (tmp_path / "out").exists() and not (tmp_path / "sens.h5").exists()


def test_bench_correct_runs_with_the_chosen_device(tmp_path):
    device = "cuda" if _has_cuda() else "cpu"
    assert main(_bench_args(tmp_path, "--device", device)) == 0
    assert load_volume(tmp_path / "sens.h5").max() > 0
    assert (tmp_path / "out/corrected.h5").exists()


@pytest.mark.parametrize("kind", ["ids", "not a listmode"])
@pytest.mark.parametrize("action", ["locate", "correct"])
def test_bench_names_a_wrong_file(action, kind, tmp_path, capsys):
    args = _bench_args(tmp_path, "--device", "cuda" if _has_cuda() else "cpu")
    wrong = tmp_path / "bench" / "plate_30.h5"  # read after a good file
    if kind == "ids":
        ids = np.uint16([0, 6144])  # the bench scanner has 6144 crystals
        doi = np.full(2, 10.0, np.float32)
        write_listmode(wrong, ids, ids[::-1], doi, doi)
    else:
        with h5py.File(wrong, "w") as f:
            f.create_dataset("volume", data=np.zeros(3))
    if action == "locate":
        args = ["pet", "bench-geometry", "locate", str(wrong.parent)]
    _fails_with_one_line(args, capsys, "plate_30.h5")
    assert not (tmp_path / "out").exists() and not (tmp_path / "sens.h5").exists()


@pytest.mark.parametrize("damage", ["no doi", "scalar doi", "scalar ids", "no energy"])
@pytest.mark.parametrize("action", ["locate", "correct"])
def test_bench_names_a_listmode_with_missing_or_scalar_data(action, damage, tmp_path, capsys):
    if action == "locate" and damage == "no energy":
        pytest.skip("locate does not read the energies")
    args = _bench_args(tmp_path, "--device", "cuda" if _has_cuda() else "cpu")
    wrong = tmp_path / "bench" / "plate_30.h5"
    shutil.copy(tmp_path / "bench" / "plate_0.h5", wrong)
    with h5py.File(wrong, "a") as f:
        events = f["events"]
        if damage == "no doi":
            del events["doi_1_mm"], events["doi_2_mm"]
        elif damage == "no energy":
            del events["energy_1_keV"]
        else:
            for name in ("doi_1_mm",) if damage == "scalar doi" else ("crystal_id_1",):
                del events[name]
                events[name] = 3
    if action == "locate":
        args = ["pet", "bench-geometry", "locate", str(wrong.parent)]
    _fails_with_one_line(args, capsys, "plate_30.h5")
    assert not (tmp_path / "out").exists() and not (tmp_path / "sens.h5").exists()


@pytest.mark.parametrize("use_doi", [True, False])
@pytest.mark.parametrize("min_gap,max_gap,outer,sector_pairs", [
    (1, 0, 0, None), (2, 0, 0, None), (1, 1, 0, None), (1, 0, 1, None),
    (2, 0, 1, [(3, 0), (1, 3)]),
])
def test_sensitivity_pairs_are_those_of_a_plain_double_loop(min_gap, max_gap, outer,
                                                            sector_pairs, use_doi):
    config = ScannerConfig(n_sectors=4, crystals_per_sector_trans=16,
                           crystals_per_sector_axial=8, n_doi_bins=3)
    cpg = config.crystals_per_sector
    allowed = sector_pairs and {tuple(sorted(p)) for p in sector_pairs}
    off = is_outer_sipm_crystal(np.arange(config.n_crystals), config, outer)
    assert not off.all() and off.any() == bool(outer)
    expected = []
    for s1 in range(4):
        for s2 in range(s1 + 1, 4):
            gap = min(s2 - s1, 4 - (s2 - s1))
            if gap < min_gap or (max_gap and gap > max_gap):
                continue
            if allowed and (s1, s2) not in allowed:
                continue
            for c1 in range(s1 * cpg, (s1 + 1) * cpg):
                for c2 in range(s2 * cpg, (s2 + 1) * cpg):
                    if off[c1] or off[c2]:
                        continue
                    expected.append([c1 * 3 + 1, c2 * 3 + 1] if use_doi else [c1, c2])
    ids = compute_sensitivity_ids(config, min_sector_gap=min_gap, max_sector_gap=max_gap,
                                  outer_sipm_layers=outer, use_doi=use_doi,
                                  allowed_sector_pairs=sector_pairs)
    assert ids.dtype == torch.int64
    np.testing.assert_array_equal(ids.numpy(), np.array(expected))


def test_no_pair_left_is_an_empty_list_of_pairs():
    ids = compute_sensitivity_ids(ScannerConfig(n_sectors=4), min_sector_gap=3)
    assert ids.shape == (0, 2)


@pytest.mark.parametrize("radius,message", [(115.0, True), (110.0, False)])
def test_listmode_of_another_radius_warns_once(radius, message, tmp_path, capsys):
    events = read_listmode(GOLDEN / "pet_listmode.h5")
    (tmp_path / "events").mkdir()
    for name in ("a.h5", "b.h5"):
        write_listmode(tmp_path / "events" / name,
                       *(events[f"crystal_id_{i}"][:200] for i in (1, 2)),
                       *(events[f"doi_{i}_mm"][:200] for i in (1, 2)),
                       config=ScannerConfig(scanner_radius_mm=radius,
                                            crystals_per_sector_axial=32 if not message else 40))
    commands.reconstruct(_quick_config(tmp_path, listmode_dir=str(tmp_path / "events")))
    lines = [l for l in capsys.readouterr().out.splitlines() if "was written with" in l]
    if not message:
        assert lines == []
        return
    assert len(lines) == 2
    assert "a.h5" in lines[0] and "115" in lines[0] and "110" in lines[0]
    assert "15360" in lines[1] and "12288" in lines[1]


def test_listmode_without_scanner_entries_gives_no_warning(tmp_path, capsys):
    lm = tmp_path / "events" / "lm.h5"
    lm.parent.mkdir()
    shutil.copy(GOLDEN / "pet_listmode.h5", lm)
    with h5py.File(lm, "a") as f:
        del f["header"].attrs["scanner_radius_mm"], f["header"].attrs["n_crystals"]
    commands.reconstruct(_quick_config(tmp_path, listmode_dir=str(lm.parent),
                                       scanner_radius_mm=115.0))
    assert "was written with" not in capsys.readouterr().out


@pytest.mark.parametrize("key,command", [
    ("sensitivity_path", "metreco pet sensitivity -c "),
    ("randoms_path", "metreco pet randoms"),
    ("init_image_path", "metreco pet reconstruct"),
    ("listmode_dir", "metreco extract"),
])
def test_a_missing_input_is_named_before_the_events_are_read(key, command, tmp_path, capsys):
    config = _quick_config(tmp_path, **{key: str(tmp_path / "absent")})
    capsys.readouterr()
    assert main(["pet", "reconstruct", "-c", str(config)]) == 2
    out, err = capsys.readouterr()
    assert len(err.strip().splitlines()) == 1
    assert key in err and "absent" in err and command in err
    assert "Loaded" not in out
    assert not (tmp_path / "recon").exists()


def test_sinogram_names_a_missing_listmode(tmp_path, capsys):
    (tmp_path / "sino.yaml").write_text(
        f"listmode_path: {tmp_path / 'absent.h5'}\noutput_path: {tmp_path / 's.h5'}\n")
    _fails_with_one_line(["pet", "sinogram", "-c", str(tmp_path / "sino.yaml")], capsys,
                         "listmode_path", "absent.h5", "metreco extract")


@pytest.mark.parametrize("command", [
    ["sensitivity"], ["reconstruct"], ["randoms"], ["sinogram"], ["bench-geometry"],
    ["bench-geometry", "locate"], ["bench-geometry", "correct"]])
def test_pet_help_works_without_torch_and_takes_debug(command):
    code = ("import sys; sys.modules['torch'] = None\n"
            "from metreco.cli import main; sys.exit(main(sys.argv[1:]))")
    result = subprocess.run([sys.executable, "-c", code, "pet", *command, "--debug", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--debug" in result.stdout


@pytest.mark.parametrize("radius", [120.0, 110.0])
def test_sinogram_of_a_listmode_of_another_radius_warns(radius, tmp_path, capsys):
    (tmp_path / "sino.yaml").write_text(
        f"n_r: 4\nn_phi: 4\nn_z: 2\nn_dz: 2\nscanner_radius_mm: {radius}\n")
    assert main(["pet", "sinogram", "-c", str(tmp_path / "sino.yaml"),
                 "-i", str(GOLDEN / "pet_listmode.h5"), "-o", str(tmp_path / "s.h5")]) == 0
    lines = [l for l in capsys.readouterr().out.splitlines() if "was written with" in l]
    assert len(lines) == (radius != 110.0)
    if lines:
        assert "110" in lines[0] and "120" in lines[0]


@pytest.mark.parametrize("value", [".", "folder"])
@pytest.mark.parametrize("key", [
    "sensitivity_path", "randoms_path", "init_image_path", "listmode"])
def test_a_directory_in_the_place_of_an_input_file(key, value, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folder").mkdir()
    changes = {key: value}
    if key == "listmode":  # a directory that the listmodes' pattern matches
        value = "x.h5"
        (tmp_path / "events" / value).mkdir(parents=True)
        changes = {"listmode_dir": "events"}
    config = _quick_config(tmp_path, **changes)
    _fails_with_one_line(["pet", "reconstruct", "-c", str(config)], capsys, key, value,
                         "is a directory")
    assert not (tmp_path / "recon").exists()


@pytest.mark.parametrize("value", [".", "folder"])
def test_sinogram_of_a_directory(value, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folder").mkdir()
    (tmp_path / "sino.yaml").write_text(f"listmode_path: {value}\noutput_path: s.h5\n")
    _fails_with_one_line(["pet", "sinogram", "-c", "sino.yaml"], capsys, "listmode_path",
                         "is a directory")


@pytest.mark.parametrize("command", ["sensitivity", "sinogram", "randoms"])
def test_the_current_directory_as_output_is_refused(command, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    if command == "sensitivity":
        argv = ["-c", str(_quick_config(tmp_path))]
    elif command == "sinogram":
        (tmp_path / "sino.yaml").write_text("n_r: 4\n")
        argv = ["-c", "sino.yaml", "-i", str(GOLDEN / "pet_listmode.h5")]
    else:
        (tmp_path / "events").mkdir()
        shutil.copy(GOLDEN / "pet_listmode.h5", tmp_path / "events")
        argv = ["--raw-dir", str(_raw_dir(tmp_path)), "--listmode-dir", "events",
                "--duration", "1"]
    _fails_with_one_line(["pet", command, *argv, "-o", "."], capsys, "directory")
