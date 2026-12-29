"""Extraction of the PET and Compton listmodes from raw GATE singles."""

import dataclasses
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from metreco.common.io.extract import run_extraction
from metreco.common.io.extraction_config import extraction_config_template
from metreco.errors import ConfigError, NoEventsError

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
RAW = ROOT / "examples" / "quickstart" / "data" / "raw_singles.root"


def base_config():
    """The golden extraction config."""
    return yaml.safe_load((GOLDEN / "extraction.yaml").read_text())


def extract(out: Path, raws=("raw_singles.root",), n_workers=1, **sections):
    """Run the golden config into ``out``, with per-section overrides."""
    cfg = base_config()
    raw_dir = out / "raw"
    raw_dir.mkdir(parents=True)
    for name in raws:
        (raw_dir / name).symlink_to(RAW)
    cfg["io"] = {"raw_dir": str(raw_dir), "pet_out": str(out / "pet"),
                 "cx_out": str(out / "cx")}
    for section, values in sections.items():
        cfg[section] = ({**(cfg[section] or {}), **values}
                        if isinstance(values, dict) else values)
    path = out / "extraction.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return run_extraction(path, n_workers=n_workers)


def datasets(path: Path) -> dict:
    """Every dataset of an HDF5 file, by full name."""
    out = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda name, obj: out.__setitem__(name, obj[()])
                     if isinstance(obj, h5py.Dataset) else None)
    return out


def assert_same_datasets(got: Path, expected: Path):
    a, b = datasets(got), datasets(expected)
    assert a.keys() == b.keys()
    for name in a:
        assert a[name].dtype == b[name].dtype, name
        assert a[name].shape == b[name].shape, name
        assert a[name].tobytes() == b[name].tobytes(), name


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    out = tmp_path_factory.mktemp("reference")
    return out, extract(out)


def test_listmodes_and_counters_match_the_golden_files(reference):
    out, stats = reference
    assert_same_datasets(out / "pet" / "raw_singles.h5", GOLDEN / "pet_listmode.h5")
    assert_same_datasets(out / "cx" / "raw_singles_compton.h5",
                         GOLDEN / "compton_listmode.h5")
    expected = yaml.safe_load((GOLDEN / "stats.yaml").read_text())
    assert dataclasses.asdict(stats) == expected


def test_outputs_record_the_extraction_config(reference):
    out, _ = reference
    for path in (out / "pet" / "raw_singles.h5",
                 out / "cx" / "raw_singles_compton.h5"):
        with h5py.File(path, "r") as f:
            written = yaml.safe_load(f.attrs["extraction_config_yaml"])
            assert written["io"]["raw_dir"] == str(out / "raw")
            assert f.attrs["metreco_version"]
    assert (out / "pet" / "extraction.yaml").exists()
    assert (out / "cx" / "extraction.yaml").exists()


def test_depth_and_energy_do_not_depend_on_the_ic_method(reference, tmp_path):
    """Both are measured per single, before the events are classified."""
    out, _ = reference
    extract(tmp_path, policy={"ic_method": "sc_only"})
    full = datasets(out / "pet" / "raw_singles.h5")
    sc_only = datasets(tmp_path / "pet" / "raw_singles.h5")

    def rows(data):
        columns = [data[f"events/{k}"] for k in
                   ("crystal_id_1", "crystal_id_2", "doi_1_mm", "doi_2_mm",
                    "energy_1_keV", "energy_2_keV")]
        return set(zip(*(c.tolist() for c in columns)))

    # sc_only keeps the standard coincidences alone: each of them is in the full
    # listmode with the same depths and energies.
    assert 0 < len(rows(sc_only)) < len(rows(full))
    assert rows(sc_only) <= rows(full)


def test_two_crystal_rule_on_and_off(reference, tmp_path):
    _, strict = reference
    loose = extract(tmp_path, event={"only_two_crystals_in_submodule": False})
    assert base_config()["event"]["only_two_crystals_in_submodule"] is True
    assert loose.n_cx > strict.n_cx
    assert (loose.n_sc, loose.n_ic) == (strict.n_sc, strict.n_ic)


def test_two_workers_write_the_same_files_as_one(tmp_path):
    raws = ("a_raw_singles.root", "b_raw_singles.root")
    one = extract(tmp_path / "one", raws=raws)
    two = extract(tmp_path / "two", raws=raws, n_workers=2)
    assert one == two
    for name in ("pet/a.h5", "pet/b.h5", "cx/a_compton.h5", "cx/b_compton.h5"):
        assert_same_datasets(tmp_path / "two" / name, tmp_path / "one" / name)


@pytest.mark.parametrize("raws, message", [
    ((), "no .*root"),
    (("a.root", "a_raw_singles.root"), "same output"),
])
def test_unusable_raw_directory_is_a_config_error(tmp_path, raws, message):
    cfg = yaml.safe_load(extraction_config_template())
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for name in raws:
        (raw_dir / name).touch()
    cfg["io"]["raw_dir"] = str(raw_dir)
    path = tmp_path / "e.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match=message):
        run_extraction(path)


def test_invalid_extraction_config_is_a_config_error(tmp_path):
    cfg = yaml.safe_load(extraction_config_template())
    del cfg["noise"]["seed"]
    path = tmp_path / "e.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match=r"e\.yaml: missing key noise\.seed"):
        run_extraction(path)


def write_config(tmp_path, change):
    """The template with ``change(cfg)`` applied and an empty raw directory."""
    cfg = yaml.safe_load(extraction_config_template())
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(exist_ok=True)
    cfg["io"] = {"raw_dir": str(raw_dir), "pet_out": str(tmp_path / "pet"),
                 "cx_out": str(tmp_path / "cx")}
    change(cfg)
    path = tmp_path / "e.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("section", ["io", "scanner", "noise", "event", "policy",
                                     "advanced"])
@pytest.mark.parametrize("value", [[1, 2], "text", None])
def test_section_that_is_not_a_mapping(section, value, tmp_path):
    if section == "advanced" and value is None:
        pytest.skip("an empty advanced section means no override")
    path = write_config(tmp_path, lambda cfg: cfg.update({section: value}))
    with pytest.raises(ConfigError, match=rf"e\.yaml: {section} must be a mapping"):
        run_extraction(path)


@pytest.mark.parametrize("section, key, value", [
    ("noise", "timing_resolution_ns", "fast"), ("noise", "seed", 1.5),
    ("event", "coincidence_window_ns", [1]), ("event", "min_sector_gap", "two"),
    ("policy", "ic_accuracy", None), ("scanner", "n_sectors", "many"),
    ("io", "raw_dir", None),
])
def test_value_of_the_wrong_kind(section, key, value, tmp_path):
    path = write_config(tmp_path, lambda cfg: cfg[section].update({key: value}))
    with pytest.raises(ConfigError, match=rf"e\.yaml.*{section}\.{key}"):
        run_extraction(path)


def test_numbers_written_as_text_give_the_golden_listmodes(tmp_path):
    """PyYAML reads ``15e-1`` or ``511e0`` as text."""
    extract(tmp_path,
            noise={"timing_resolution_ns": "2e-1", "seed": "42"},
            event={"coincidence_window_ns": "15e-1", "E_i_keV": "511e0"},
            scanner={"n_sectors": "12"})
    assert_same_datasets(tmp_path / "pet" / "raw_singles.h5",
                         GOLDEN / "pet_listmode.h5")
    assert_same_datasets(tmp_path / "cx" / "raw_singles_compton.h5",
                         GOLDEN / "compton_listmode.h5")


def test_errors_of_the_code_are_not_reported_as_config_errors(tmp_path, monkeypatch):
    from metreco.common.io import extract as module

    def broken(path):
        raise TypeError("a bug")

    monkeypatch.setattr(module, "load_extraction_config", broken)
    with pytest.raises(TypeError, match="a bug"):
        run_extraction(write_config(tmp_path, lambda cfg: None))


def write_foreign_root(path):
    import uproot

    with uproot.recreate(path) as f:
        f["Other"] = {"a": np.arange(3)}


def write_root_without_branches(path):
    import uproot

    with uproot.recreate(path) as f:
        f["Singles"] = {"a": np.arange(3)}


@pytest.mark.parametrize("n_workers", [1, 2])
@pytest.mark.parametrize("make", [
    lambda p: p.write_text("not a root file"),
    lambda p: p.write_bytes(RAW.read_bytes()[:100_000]),
    write_foreign_root,
    write_root_without_branches,
])
def test_unusable_root_file_is_named_in_one_line(make, n_workers, tmp_path, capsys):
    from metreco.cli import main

    path = write_config(tmp_path, lambda cfg: None)
    make(tmp_path / "raw" / "bad.root")
    (tmp_path / "raw" / "good.root").symlink_to(RAW)
    rc = main(["extract", "-c", str(path), "--n-workers", str(n_workers)])
    err = capsys.readouterr().err.strip()
    assert rc == 2
    assert len(err.splitlines()) == 1 and "bad.root" in err, err


@pytest.mark.parametrize("target", ["a_file", "a_file/sub"])
def test_impossible_output_directory(target, tmp_path, capsys):
    from metreco.cli import main

    (tmp_path / "a_file").write_text("x")
    path = write_config(
        tmp_path, lambda cfg: cfg["io"].update(pet_out=str(tmp_path / target)))
    (tmp_path / "raw" / "good.root").symlink_to(RAW)
    rc = main(["extract", "-c", str(path)])
    err = capsys.readouterr().err.strip()
    assert rc == 2
    assert len(err.splitlines()) == 1 and "a_file" in err, err


@pytest.mark.parametrize("section, key, accepted", [
    ("policy", "ic_method", "centroid"),
    ("noise", "sc_blur_law", "gate_inverse_square"),
    ("policy", "doi_out_of_crystal", "truncate"),
    ("event", "only_two_crystals_in_submodule", "true"),
    ("policy", "include_double_ic", "true"),
    ("advanced", "cx_legacy_strict", "true"),
    ("advanced", "cx_truth_vertices", "false"),
])
@pytest.mark.parametrize("value", ["Fixed", ["fixed"]])
def test_value_outside_the_accepted_ones(section, key, accepted, value, tmp_path):
    path = write_config(
        tmp_path, lambda cfg: cfg.update({section: {**cfg[section], key: value}}))
    with pytest.raises(ConfigError) as exc:
        run_extraction(path)
    message = str(exc.value)
    for fragment in ("e.yaml", f"{section}.{key}", repr(value), accepted):
        assert fragment in message
    assert "\n" not in message


def test_every_accepted_value_is_one_the_processing_reads():
    """The loader's lists against the code that reads the values."""
    from metreco.common.io import coincidence_processor as cp
    from metreco.common.io.extraction_config import CHOICES

    one = np.array([1.0])
    rng = np.random.default_rng(0)

    def read_law(law):
        cp.sc_blur_sigma_keV(one, 0.12, law=law)

    def read_policy(policy):
        cp._measure_doi(one, one, 20.0, policy, rng)

    for read, key in ((read_law, "noise.sc_blur_law"),
                      (read_policy, "policy.doi_out_of_crystal")):
        for value in CHOICES[key]:
            read(value)
        with pytest.raises(ValueError):
            read("no_such_value")


@pytest.mark.parametrize("key", ["noise.sc_blur_law", "policy.doi_out_of_crystal",
                                 "policy.ic_method"])
def test_every_accepted_value_loads(key, tmp_path):
    from metreco.common.io.extraction_config import CHOICES, load_extraction_config

    section, name = key.split(".")
    for value in CHOICES[key]:
        path = write_config(tmp_path, lambda cfg: cfg[section].update({name: value}))
        load_extraction_config(path)


def test_template_gives_the_reference_extraction(tmp_path):
    from metreco.common.io.extraction_config import load_extraction_config

    template = yaml.safe_load(extraction_config_template())
    golden = base_config()
    assert template.keys() == golden.keys()
    for section in ("outputs", "scanner", "noise", "event", "policy", "advanced"):
        assert template[section] == golden[section], section
    assert template["name"] == "my_extraction"
    assert template["io"] == {
        "raw_dir": "data/raw/sim/my_sim",
        "pet_out": "data/pet/listmodes/sim/my_extraction",
        "cx_out": "data/compton/listmodes/sim/my_extraction",
    }

    path = tmp_path / "template.yaml"
    path.write_text(extraction_config_template())
    written = load_extraction_config(path)
    reference = load_extraction_config(GOLDEN / "extraction.yaml")
    assert written.coincidence == reference.coincidence
    assert written.scanner == reference.scanner


@pytest.mark.parametrize("key, target", [
    ("compton_e1_window_keV", "data.E1_min"),
    ("compton_min_distance_mm", "data.d_min"),
])
def test_reconstruction_cut_in_an_extraction_config(key, target, tmp_path):
    path = write_config(tmp_path, lambda cfg: cfg["event"].update({key: 1}))
    with pytest.raises(ConfigError, match=rf"event\.{key}.*{target}"):
        run_extraction(path)


# ---- listmodes of an earlier extraction -------------------------------------

def rerun(out, raws=("raw_singles.root",), outputs=None, **sections):
    """Extract again into the directories that :func:`extract` filled."""
    cfg = base_config()
    raw_dir = out / "raw2"
    raw_dir.mkdir(exist_ok=True)
    for path in raw_dir.iterdir():
        path.unlink()
    for name in raws:
        (raw_dir / name).symlink_to(RAW)
    cfg["io"] = {"raw_dir": str(raw_dir), "pet_out": str(out / "pet"),
                 "cx_out": str(out / "cx")}
    if outputs:
        cfg["outputs"] = outputs
    for section, values in sections.items():
        cfg[section] = {**(cfg[section] or {}), **values}
    path = out / "extraction2.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return run_extraction(path)


def listing(out):
    return {str(p.relative_to(out)): p.stat().st_mtime_ns
            for p in sorted(out.glob("*/*.h5"))}


def test_listmodes_of_other_raw_files_stop_the_extraction(tmp_path):
    extract(tmp_path, raws=("a.root", "b.root"))
    before = listing(tmp_path)
    with pytest.raises(ConfigError, match=r"b\.h5.*choose a new directory or remove"):
        rerun(tmp_path, raws=("a.root",))
    assert listing(tmp_path) == before


def test_a_foreign_listmode_in_cx_out_stops_the_extraction(tmp_path):
    (tmp_path / "cx").mkdir(parents=True)
    (tmp_path / "cx" / "merged.h5").touch()
    with pytest.raises(ConfigError, match=r"merged\.h5"):
        extract(tmp_path)
    assert not list((tmp_path / "pet").glob("*"))


def test_both_outputs_may_share_a_directory(tmp_path):
    cfg = yaml.safe_load(extraction_config_template())
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.root").symlink_to(RAW)
    cfg["io"] = {"raw_dir": str(tmp_path / "raw"), "pet_out": str(tmp_path / "lm"),
                 "cx_out": str(tmp_path / "lm")}
    path = tmp_path / "e.yaml"
    path.write_text(yaml.safe_dump(cfg))
    run_extraction(path)
    run_extraction(path)
    assert sorted(p.name for p in (tmp_path / "lm").glob("*.h5")) == [
        "a.h5", "a_compton.h5"]


def test_the_same_raw_files_are_replaced_and_counted(tmp_path, capsys):
    extract(tmp_path, raws=("a.root", "b.root"))
    capsys.readouterr()
    rerun(tmp_path, raws=("a.root", "b.root"))
    assert "Replacing 4 listmode file(s)" in capsys.readouterr().out


def test_no_events_is_an_error_and_leaves_no_old_listmode(tmp_path):
    extract(tmp_path)
    with pytest.raises(NoEventsError, match="no events"):
        rerun(tmp_path, event={"photopeak_halfwidth": 0})
    assert listing(tmp_path) == {}


def test_printed_cx_count_is_the_number_written(tmp_path, capsys):
    stats = extract(tmp_path)
    written = len(datasets(tmp_path / "cx" / "raw_singles_compton.h5")["listmode"])
    assert written < stats.n_cx
    out = capsys.readouterr().out
    assert f"+ {written:,} CX" in out
    assert f"CX (Compton):         {written:>12,}" in out


# ---- scanner and ranges -----------------------------------------------------

@pytest.mark.parametrize("scanner", [
    {"scanner_radius_mm": 111.0}, {"n_sectors": 10}, {"n_sectors": 14}])
def test_scanner_that_is_not_the_simulated_one(scanner, tmp_path):
    with pytest.raises(ConfigError) as exc:
        extract(tmp_path, scanner=scanner)
    message = str(exc.value)
    for fragment in ("raw_singles.root", "depths from", "scanner_radius_mm",
                     "n_sectors"):
        assert fragment in message
    assert listing(tmp_path) == {}


@pytest.mark.parametrize("section, key, value", [
    ("noise", "energy_resolution", -0.1), ("noise", "energy_resolution", 1.2),
    ("noise", "sc_energy_sigma_keV", -1), ("noise", "cluster_energy_sigma_keV", -1),
    ("noise", "timing_resolution_ns", -0.2), ("noise", "doi_fwhm_sc_mm", -3),
    ("noise", "doi_fwhm_cluster_mm", -3), ("noise", "seed", -1),
    ("event", "coincidence_window_ns", -1), ("event", "min_energy_keV", -50),
    ("event", "E_i_keV", 0), ("event", "photopeak_halfwidth", 15),
    ("event", "min_sector_gap", -1), ("policy", "ic_accuracy", 65),
    ("policy", "cx_vertex_order_accuracy", -0.5), ("scanner", "n_sectors", 0),
    ("scanner", "scanner_radius_mm", -110),
])
def test_value_out_of_range(section, key, value, tmp_path):
    path = write_config(tmp_path, lambda cfg: cfg[section].update({key: value}))
    with pytest.raises(ConfigError, match=rf"e\.yaml.*{section}\.{key} must"):
        run_extraction(path)


def test_percent_is_refused_with_the_fraction(tmp_path):
    path = write_config(
        tmp_path, lambda cfg: cfg["noise"].update(energy_resolution=12))
    with pytest.raises(ConfigError, match=r"a fraction, 0\.12 for 12 %"):
        run_extraction(path)


@pytest.mark.parametrize("outputs, energy, warns", [
    (["pet"], 662.0, True), (["pet", "cx"], 662.0, True),
    (["cx"], 662.0, False), (["pet"], 511.0, False)])
def test_pet_window_without_511_keV_warns(outputs, energy, warns, tmp_path, capsys):
    (tmp_path / "raw").mkdir()
    cfg_changes = {"E_i_keV": energy, "photopeak_halfwidth": 0.22}
    rerun(tmp_path, outputs=outputs, event=cfg_changes)
    err = capsys.readouterr().err
    assert ("warning" in err and "511 keV" in err) is warns


@pytest.mark.parametrize("n_workers", [0, -3])
def test_n_workers_below_one(n_workers, tmp_path):
    with pytest.raises(ConfigError, match="n-workers"):
        run_extraction(write_config(tmp_path, lambda cfg: None), n_workers=n_workers)


def test_yaml_is_read_as_utf8_whatever_the_locale(tmp_path):
    import os
    import subprocess
    import sys

    text = extraction_config_template().replace("my_extraction", "caf\u00e9", 1)
    path = tmp_path / "e.yaml"
    path.write_text(text, encoding="utf-8")
    code = ("import sys\n"
            "from metreco.common.io.extraction_config import load_extraction_config\n"
            "from metreco.common.io.yaml_config import load_yaml_mapping\n"
            "assert load_yaml_mapping(sys.argv[1])['name'] == 'caf\\u00e9'\n"
            "assert load_extraction_config(sys.argv[1]).name == 'caf\\u00e9'\n")
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0",
           "PYTHONCOERCECLOCALE": "0"}
    result = subprocess.run([sys.executable, "-c", code, str(path)], env=env,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_centroid_merge_weights_the_two_singles_by_their_energies():
    from metreco.common.geometry.constants import ScannerConfig
    from metreco.common.geometry.scanner import build_crystal_positions
    from metreco.common.io.coincidence_processor import _ic_centroid_merge

    config = ScannerConfig()
    positions = build_crystal_positions(config)
    angles = np.arange(config.n_sectors) * config.sector_angle_rad
    # two crystals of sector 0, four pitches apart along the axis
    crystals = np.array([0, 4 * config.crystals_per_sector_trans])
    merged, endpoint, centroid = _ic_centroid_merge(
        (0, 1), crystals, 100.0, 300.0, True, positions, np.cos(angles),
        np.sin(angles), config.crystals_per_sector, (4.0, 12.0))

    expected = 0.25 * positions[crystals[0]] + 0.75 * positions[crystals[1]]
    assert merged == 3 * config.crystals_per_sector_trans
    assert endpoint[2] == pytest.approx(expected[2])
    # weighted depth 10 mm along the radial direction of sector 0 (+x)
    assert endpoint[0] == pytest.approx(positions[merged][0] + 10.0)
    assert centroid[0] == pytest.approx(expected[0] + 10.0)


# ---- a failed extraction keeps the earlier listmodes ------------------------

def contents(out):
    """Name and bytes of every file in the two output directories."""
    return {str(p.relative_to(out)): p.read_bytes()
            for d in ("pet", "cx") for p in sorted((out / d).glob("*"))
            if p.name != "extraction.yaml"}


def second_config(out, raws, **changes):
    """A config over a new raw directory holding ``raws`` (name: bytes or None for
    the reference file), writing where :func:`extract` wrote."""
    cfg = base_config()
    raw_dir = out / "raw2"
    raw_dir.mkdir()
    for name, data in raws.items():
        if data is None:
            (raw_dir / name).symlink_to(RAW)
        else:
            (raw_dir / name).write_bytes(data)
    cfg["io"] = {"raw_dir": str(raw_dir), "pet_out": str(out / "pet"),
                 "cx_out": str(out / "cx")}
    for key, value in changes.items():
        cfg[key] = {**cfg[key], **value} if isinstance(value, dict) else value
    path = out / "second.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def run_cli(path, n_workers=1):
    from metreco.cli import main

    return main(["extract", "-c", str(path), "--n-workers", str(n_workers)])


def test_damaged_raw_file_keeps_its_listmodes(tmp_path, capsys):
    extract(tmp_path, raws=("a.root", "b.root"))
    before = contents(tmp_path)
    path = second_config(tmp_path, {"a.root": b"damaged", "b.root": None})
    assert run_cli(path) == 2
    assert contents(tmp_path) == before
    assert "a.root" in capsys.readouterr().err


def test_message_says_which_raw_files_were_updated(tmp_path, capsys):
    extract(tmp_path, raws=("a.root", "b.root", "c.root"))
    before = contents(tmp_path)
    path = second_config(tmp_path, {"a.root": None, "b.root": b"damaged",
                                    "c.root": None})
    assert run_cli(path) == 2
    after = contents(tmp_path)
    assert after.keys() == before.keys()
    assert [name for name in after if after[name] != before[name]] == [
        "pet/a.h5", "cx/a_compton.h5"]
    err = capsys.readouterr().err.strip()
    assert len(err.splitlines()) == 1
    assert "updated: a.root; not updated: b.root, c.root" in err


@pytest.mark.parametrize("n_workers", [1, 3])
def test_wrong_radius_keeps_the_listmodes(n_workers, tmp_path):
    raws = ("a.root", "b.root", "c.root")
    extract(tmp_path, raws=raws)
    before = contents(tmp_path)
    path = second_config(tmp_path, dict.fromkeys(raws),
                         scanner={"scanner_radius_mm": 111.0})
    assert run_cli(path, n_workers) == 2
    assert contents(tmp_path) == before


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_failed_write_keeps_the_listmodes(error, tmp_path, monkeypatch):
    from metreco.common.io import extract as module

    extract(tmp_path)
    before = contents(tmp_path)

    def half_written(path, *args, **kwargs):
        Path(path).write_bytes(b"half")
        raise error

    # the PET listmode is already written when the CX one fails
    monkeypatch.setattr(module, "write_coresi_listmode", half_written)
    path = second_config(tmp_path, {"raw_singles.root": None})
    assert run_cli(path) == (2 if isinstance(error, OSError) else 130)
    assert contents(tmp_path) == before


def files(directory):
    """Name and bytes of every file of ``directory``."""
    return {p.name: p.read_bytes() for p in directory.iterdir()}


@pytest.mark.parametrize("first, second", [("pet", "cx"), ("cx", "pet")])
def test_output_not_asked_for_is_left_alone(first, second, tmp_path, capsys):
    extract(tmp_path, outputs=[first])
    before = files(tmp_path / first)
    assert "extraction.yaml" in before and len(before) == 2
    path = second_config(tmp_path, {"raw_singles.root": None}, outputs=[second])
    assert run_cli(path) == 0
    assert files(tmp_path / first) == before
    assert len(files(tmp_path / second)) == 2
    assert "Replacing" not in capsys.readouterr().out


@pytest.mark.parametrize("kept, dropped", [("pet", "raw_singles_compton.h5"),
                                           ("cx", "raw_singles.h5")])
def test_output_not_asked_for_in_a_shared_directory_is_refused(
        kept, dropped, tmp_path, capsys):
    shared = tmp_path / "both"
    io = {"pet_out": str(shared), "cx_out": str(shared)}
    extract(tmp_path, io=io)
    before = files(shared)
    path = second_config(tmp_path, {"raw_singles.root": None}, outputs=[kept])
    cfg = yaml.safe_load(path.read_text())
    cfg["io"].update(io)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    capsys.readouterr()
    assert run_cli(path) == 2
    assert files(shared) == before
    captured = capsys.readouterr()
    assert "Processing" not in captured.out
    assert dropped in captured.err and "extraction.yaml" in captured.err
    assert "choose a new directory or remove them" in captured.err
