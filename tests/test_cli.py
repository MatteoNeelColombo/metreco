"""The package level and the `metreco` command line: imports without optional
packages, help, configuration errors and exit codes."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from metreco.cli import main

COMMANDS = ["simulate", "extract", "pet", "compton", "mip"]
CONFIG_COMMANDS = ["simulate", "extract"]

# Starting an interpreter costs seconds, so every case that needs modules to be
# missing shares one of two processes. A None entry in sys.modules makes
# ``import`` fail as if the package were not installed.

# Scanners whose heads overlap.
OVERLAPPING = {"sectors": "n_sectors: 14\n", "radius": "scanner_radius_mm: 60\n"}

# Runs several command lines where torch and opengate cannot be imported, and
# prints the exit code and the output of each as JSON.
BLOCKED = """
import contextlib, io, json, sys
sys.modules["torch"] = None
sys.modules["opengate"] = None
from metreco.cli import main
results = {}
for name, argv in json.loads(sys.argv[1]).items():
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exit:
            code = exit.code
        except BaseException:
            import traceback
            traceback.print_exc()
            code = "raised"
    results[name] = [code, out.getvalue(), err.getvalue()]
print(json.dumps(results))
"""


def run_python(code, *args, cwd=None):
    return subprocess.run([sys.executable, "-c", code, *args],
                          capture_output=True, text=True, cwd=cwd)


@pytest.fixture(scope="module")
def blocked(tmp_path_factory):
    """{case: (exit code, stdout, stderr)} of the command lines run without
    torch and opengate."""
    cwd = tmp_path_factory.mktemp("blocked")
    cases = {cmd: [cmd, "--help"] for cmd in COMMANDS}
    cases["top"] = ["--help"]
    cases["simulate run"] = ["simulate", "-c", str(write_sim_config(cwd))]
    cases["randoms help"] = ["pet", "randoms", "--help"]
    for name, extra in OVERLAPPING.items():
        (cwd / name).mkdir()
        cases[name] = ["simulate", "-c", str(write_sim_config(cwd / name, extra))]
    result = run_python(BLOCKED, json.dumps(cases), cwd=cwd)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def assert_one_line_error(rc, stderr, *fragments):
    assert rc == 2, stderr
    assert "Traceback" not in stderr
    lines = stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("metreco: error: "), stderr
    for fragment in fragments:
        assert fragment in lines[0]


def write_sim_config(tmp_path, extra=""):
    path = tmp_path / "sim.yaml"
    path.write_text("name: demo\nsource_type: point\nn_runs: 3\n" + extra)
    return path


@pytest.mark.parametrize("cmd", COMMANDS)
def test_help_works_without_torch_or_opengate(cmd, blocked):
    code, out, err = blocked[cmd]
    assert code == 0, err
    assert f"metreco {cmd}" in out


def test_help_lists_commands_in_pipeline_order(blocked):
    code, out, err = blocked["top"]
    assert code == 0, err
    order = ["simulate", "extract", "pet", "compton", "mip"]
    listed = [words[0] for words in map(str.split, out.splitlines())
              if words and words[0] in order]
    assert listed == [c for c in order if c in listed]
    assert set(COMMANDS) <= set(listed)


def test_python_dash_m_runs_the_command_line():
    result = subprocess.run([sys.executable, "-m", "metreco", "--help"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "simulate" in result.stdout


def test_help_names_the_options_for_existing_outputs(blocked):
    text = " ".join(blocked["simulate"][1].split())
    assert "--skip-existing" in text and "--overwrite" in text


@pytest.mark.parametrize("cmd", CONFIG_COMMANDS)
@pytest.mark.parametrize("text", ["", "- a\n- b\n", "just text"])
def test_config_that_is_not_a_mapping_is_a_one_line_error(cmd, text, tmp_path, capsys):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    rc = main([cmd, "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path))


@pytest.mark.parametrize("cmd", CONFIG_COMMANDS)
def test_missing_config_file_is_a_one_line_error(cmd, tmp_path, capsys):
    path = tmp_path / "absent.yaml"
    rc = main([cmd, "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path))


def test_debug_keeps_the_traceback(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["--debug", "simulate", "-c", str(tmp_path / "absent.yaml")])


def test_extract_needs_a_config_or_a_template_path(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["extract"])
    assert exc.value.code == 2
    assert "--write-template" in capsys.readouterr().err


def test_simulate_without_opengate_says_what_to_install(blocked):
    code, _, err = blocked["simulate run"]
    assert_one_line_error(code, err, 'pip install "metreco[sim]"')


def test_simulate_rejects_an_unknown_key(tmp_path, capsys):
    path = write_sim_config(tmp_path, "activity_Bq: 10\n")
    rc = main(["simulate", "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, "activity_Bq", str(path))


@pytest.mark.parametrize("missing", ["name", "source_type"])
def test_simulate_requires_name_and_source_type(missing, tmp_path, capsys):
    keys = {"name": "demo", "source_type": "point"}
    del keys[missing]
    path = tmp_path / "sim.yaml"
    path.write_text("".join(f"{k}: {v}\n" for k, v in keys.items()))
    rc = main(["simulate", "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, missing, str(path))


@pytest.fixture
def stub_simulations(tmp_path, monkeypatch):
    """Replace the simulation subprocess; run 1 fails, the others write a file."""
    from metreco.simulation import campaign

    executed = []

    class FakeChild:
        def __init__(self, cmd, **kwargs):
            run_id = int(cmd[-1].split("run_id=")[1].split(",")[0])
            executed.append(run_id)
            self.returncode, self.out, self.err = 1, "", "boom"
            if run_id != 1:
                out = tmp_path / f"run{run_id}.root"
                out.write_bytes(b"x")
                self.returncode, self.out, self.err = 0, f"Raw singles: {out}\n", ""

        def communicate(self):
            return self.out, self.err

        def poll(self):
            return self.returncode

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(campaign, "_require_opengate", lambda: None)
    monkeypatch.setattr(campaign.subprocess, "Popen", FakeChild)
    return executed


def test_failed_runs_give_a_nonzero_exit_code(stub_simulations, tmp_path, capsys):
    rc = main(["simulate", "-c", str(write_sim_config(tmp_path))])
    out = capsys.readouterr().out
    assert rc == 1
    assert sorted(stub_simulations) == [0, 1, 2]
    assert "FAILED: boom" in out
    assert "1 of 3" in out


def test_successful_campaign_returns_zero(stub_simulations, tmp_path):
    rc = main(["simulate", "-c", str(write_sim_config(tmp_path)), "--run-id", "2"])
    assert rc == 0
    assert stub_simulations == [2]


def test_skip_existing_runs_only_the_missing_outputs(stub_simulations, tmp_path):
    sim_dir = tmp_path / "data" / "raw" / "sim" / "demo"
    sim_dir.mkdir(parents=True)
    (sim_dir / "demo_01_raw_singles.root").write_bytes(b"x")
    path = write_sim_config(tmp_path)

    assert main(["simulate", "-c", str(path), "--skip-existing"]) == 0
    assert stub_simulations == [0, 2]



@pytest.mark.parametrize("existing", ["demo_01_raw_singles.root", "demo_01_hits.root"])
def test_existing_outputs_stop_the_campaign(existing, stub_simulations, tmp_path,
                                            capsys):
    sim_dir = tmp_path / "data" / "raw" / "sim" / "demo"
    sim_dir.mkdir(parents=True)
    (sim_dir / existing).write_bytes(b"old")
    (sim_dir / "demo_02_raw_singles.root").write_bytes(b"old")
    path = write_sim_config(tmp_path)

    rc = main(["simulate", "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, "2 of the 3 run(s)",
                          "--skip-existing", "--overwrite")
    assert stub_simulations == []

    # a run that has no output yet is not concerned
    assert main(["simulate", "-c", str(path), "--run-id", "0"]) == 0
    stub_simulations.clear()
    assert main(["simulate", "-c", str(path), "--overwrite"]) == 1
    assert stub_simulations == [0, 1, 2]


def test_skip_existing_and_overwrite_exclude_each_other(tmp_path, capsys):
    path = write_sim_config(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["simulate", "-c", str(path), "--skip-existing", "--overwrite"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


def test_write_template_does_not_replace_a_file(tmp_path, capsys):
    path = tmp_path / "mine.yaml"
    path.write_text("my settings\n")
    rc = main(["extract", "--write-template", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path), "exists")
    assert path.read_text() == "my settings\n"


def test_version(capsys):
    from metreco import __version__

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"metreco {__version__}"


@pytest.mark.parametrize("name", OVERLAPPING)
def test_overlapping_heads_are_refused_before_any_run(blocked, name):
    rc, _, err = blocked[name]
    assert_one_line_error(rc, err, f"{name}/", "modules overlap")


def test_name_that_is_not_text(stub_simulations, tmp_path, capsys):
    path = tmp_path / "sim.yaml"
    path.write_text("name: 2026\nsource_type: point\n")
    rc = main(["simulate", "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path), "name", "2026")
    assert stub_simulations == []


def test_runs_of_a_campaign_have_different_seeds(tmp_path, monkeypatch):
    from metreco.simulation import campaign

    commands = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(campaign, "_require_opengate", lambda: None)
    monkeypatch.setattr(campaign, "_run_jobs",
                        lambda jobs, n: commands.extend(c[-1] for _, c in jobs) or 0)
    path = write_sim_config(tmp_path, "seed: 100\n")
    assert main(["simulate", "-c", str(path)]) == 0
    seeds = [c.split("seed=")[1].split(",")[0] for c in commands]
    assert seeds == ["100", "101", "102"]


@pytest.mark.parametrize("option, value", [
    ("--n-angles", "0"), ("--fps", "0"), ("--cmap", "nonsense")])
def test_mip_option_out_of_range(option, value, tmp_path, capsys):
    vol = save_demo_volume(tmp_path / "vol.h5")
    rc = main(["mip", str(vol), "--rotating", "--device", "cpu", option, value])
    assert_one_line_error(rc, capsys.readouterr().err, option.lstrip("-"))
    assert not (tmp_path / "mip_vol.png").exists()


def test_extract_with_negative_workers(tmp_path, capsys):
    from metreco.common.io.extraction_config import extraction_config_template

    path = tmp_path / "e.yaml"
    path.write_text(extraction_config_template())
    rc = main(["extract", "-c", str(path), "--n-workers", "-3"])
    assert_one_line_error(rc, capsys.readouterr().err, "n-workers")


def test_randoms_help_says_which_raw_files_are_read(blocked):
    text = " ".join(blocked["randoms help"][1].split())
    assert "except *_hits.root" in text


def test_mip_writes_a_png_and_a_gif(tmp_path):
    import numpy as np
    from metreco.common.io.volume_io import save_volume

    vol = save_volume(tmp_path / "vol.h5", np.arange(64, dtype=np.float32).reshape(4, 4, 4))
    assert main(["mip", str(vol)]) == 0
    assert (tmp_path / "mip_vol.png").stat().st_size > 0

    out = tmp_path / "plots" / "two.png"
    assert main(["mip", str(vol), str(vol), "-o", str(out), "--rotating",
                 "--device", "cpu", "--n-angles", "4"]) == 0
    assert out.stat().st_size > 0
    assert out.with_suffix(".gif").stat().st_size > 0


def test_mip_rejects_a_missing_volume(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["mip", str(tmp_path / "absent.h5")])
    assert exc.value.code == 2
    assert "volume not found" in capsys.readouterr().err


def test_mip_rejects_a_volume_that_is_not_3d(tmp_path, capsys):
    import numpy as np
    from metreco.common.io.volume_io import save_volume

    vol = save_volume(tmp_path / "flat.h5", np.zeros((4, 4), dtype=np.float32))
    rc = main(["mip", str(vol)])
    assert_one_line_error(rc, capsys.readouterr().err, "3-D")


# The first child finishes at once, the others sleep until they are stopped. The
# sleep ends before the 30 s the tests wait for the children to appear, and after
# the 20 s within which a second Ctrl-C has to return.
CHILD_QUICK = "print('Raw singles: ' + __file__)"
CHILD_SLEEPS = "import time; time.sleep(25)"
CHILD_IGNORES_TERM = ("import signal, time; "
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                      "print('ready', flush=True); time.sleep(25)")


@pytest.fixture
def ctrl_c_raises():
    """SIGINT raises KeyboardInterrupt, however pytest was started.

    A process started with SIGINT ignored (a background job of a script) keeps
    ignoring it. Handlers can be set in the main thread only, where tests run.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize("child_code", [CHILD_SLEEPS, CHILD_IGNORES_TERM])
@pytest.mark.parametrize("n_parallel", [1, 2])
def test_ctrl_c_stops_the_campaign(n_parallel, child_code, ctrl_c_raises,
                                   tmp_path, monkeypatch, capsys):
    from metreco.simulation import campaign

    children = []
    real_popen = subprocess.Popen
    done = tmp_path / "done.root"
    done.write_bytes(b"x")

    def fake_popen(cmd, **kwargs):
        first = f"print('Raw singles: {done}')"
        child = real_popen([sys.executable, "-c",
                            first if not children else child_code], **kwargs)
        children.append(child)
        return child

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(campaign, "_require_opengate", lambda: None)
    monkeypatch.setattr(campaign.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(campaign, "TERMINATE_TIMEOUT_S", 0.5)

    main_thread = threading.get_ident()

    def interrupt():
        # Once the first run is over and n_parallel children are waiting.
        deadline = time.time() + 30
        while len(children) < 1 + n_parallel and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.5)
        signal.pthread_kill(main_thread, signal.SIGINT)

    sender = threading.Thread(target=interrupt)
    sender.start()
    path = write_sim_config(tmp_path, f"n_parallel: {n_parallel}\n")
    path.write_text(path.read_text().replace("n_runs: 3", "n_runs: 8"))
    rc = main(["simulate", "-c", str(path)])
    sender.join()

    assert rc == 130
    assert "1 of 8 run(s) finished" in capsys.readouterr().out
    assert len(children) == 1 + n_parallel
    for child in children:
        assert child.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(child.pid, 0)


def test_second_ctrl_c_still_reports_and_leaves_no_child(ctrl_c_raises, tmp_path,
                                                         monkeypatch, capsys):
    from metreco.simulation import campaign

    children = []
    real_popen = subprocess.Popen

    def fake_popen(cmd, **kwargs):
        child = real_popen([sys.executable, "-c", CHILD_IGNORES_TERM], **kwargs)
        children.append(child)
        return child

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(campaign, "_require_opengate", lambda: None)
    monkeypatch.setattr(campaign.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(campaign, "TERMINATE_TIMEOUT_S", 30.0)

    main_thread = threading.get_ident()

    def interrupt_twice():
        deadline = time.time() + 30
        while len(children) < 2 and time.time() < deadline:
            time.sleep(0.01)
        time.sleep(0.5)
        signal.pthread_kill(main_thread, signal.SIGINT)
        time.sleep(0.5)  # the clean-up is now waiting for the children
        signal.pthread_kill(main_thread, signal.SIGINT)

    sender = threading.Thread(target=interrupt_twice)
    sender.start()
    path = write_sim_config(tmp_path, "n_parallel: 2\n")
    start = time.time()
    rc = main(["simulate", "-c", str(path)])
    sender.join()

    assert rc == 130
    assert time.time() - start < 20
    assert "0 of 3 run(s) finished" in capsys.readouterr().out
    assert len(children) == 2
    for child in children:
        assert child.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(child.pid, 0)


def test_empty_source_kwargs_is_like_a_missing_key(tmp_path, monkeypatch):
    from metreco.simulation import campaign

    commands = []

    def record(jobs, n_parallel):
        commands.extend(cmd[-1] for _, cmd in jobs)
        return 0

    monkeypatch.setattr(campaign, "_require_opengate", lambda: None)
    monkeypatch.setattr(campaign, "_run_jobs", record)
    path = write_sim_config(tmp_path, "source_kwargs:\n")
    assert main(["simulate", "-c", str(path), "--run-id", "0"]) == 0
    assert "source_kwargs={}," in commands[0]


def test_unknown_source_type_is_a_config_error(stub_simulations, tmp_path, capsys):
    pytest.importorskip("opengate")
    path = tmp_path / "sim.yaml"
    path.write_text("name: demo\nsource_type: pointt\n")
    rc = main(["simulate", "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path), "source_type",
                          "'pointt'", "point_gamma")
    assert stub_simulations == []


@pytest.mark.parametrize("value", ["yes please", "[1]"])
def test_save_hits_that_is_not_a_boolean_is_a_config_error(value, stub_simulations,
                                                          tmp_path, capsys):
    path = write_sim_config(tmp_path, f"save_hits: '{value}'\n")
    rc = main(["simulate", "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path), "save_hits")
    assert stub_simulations == []


@pytest.mark.parametrize("value", ["true", "False", "'True'", "0", ""])
def test_save_hits_values_that_work_are_accepted(value, stub_simulations, tmp_path):
    path = write_sim_config(tmp_path, f"save_hits: {value}\n")
    assert main(["simulate", "-c", str(path), "--run-id", "0"]) == 0


def test_child_killed_by_a_signal_reports_the_return_code(stub_simulations,
                                                          monkeypatch):
    from metreco.simulation import campaign

    class Killed:
        returncode = -9

        def __init__(self, cmd, **kwargs):
            pass

        def communicate(self):
            return "", ""

        def poll(self):
            return self.returncode

    monkeypatch.setattr(campaign.subprocess, "Popen", Killed)
    _, ok, message = campaign.run_single((0, ["x"]))
    assert not ok
    assert "-9" in message and "SIGKILL" in message


@pytest.mark.parametrize("argv, extra", [
    (["--n-parallel", "0"], ""),
    (["--n-parallel", "-2"], ""),
    ([], "n_parallel: 0\n"),
])
def test_n_parallel_below_one_is_a_config_error(argv, extra, stub_simulations,
                                                tmp_path, capsys):
    path = write_sim_config(tmp_path, extra)
    rc = main(["simulate", "-c", str(path), *argv])
    assert_one_line_error(rc, capsys.readouterr().err, "n_parallel")
    assert stub_simulations == []


def test_numbers_that_yaml_reads_as_text_are_converted(stub_simulations, tmp_path,
                                                       capsys):
    path = write_sim_config(
        tmp_path, "activity_bq: 1e6\nduration_s: 5e-1\nseed: auto\n")
    assert main(["simulate", "-c", str(path), "--run-id", "0"]) == 0
    assert "1.0 MBq, Duration: 0.5s" in capsys.readouterr().out


@pytest.mark.parametrize("key, value", [
    ("activity_bq", "lots"), ("duration_s", "[1]"), ("n_runs", "two"),
    ("n_threads", "1.5"), ("n_sectors", "true"), ("scanner_radius_mm", "wide"),
    ("n_parallel", "all"), ("seed", "x"), ("activity_bq", ""),
])
def test_value_that_is_not_a_number_is_a_config_error(key, value, stub_simulations,
                                                      tmp_path, capsys):
    path = tmp_path / "sim.yaml"
    path.write_text(f"name: demo\nsource_type: point\n{key}: {value}\n")
    rc = main(["simulate", "-c", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path), key)
    assert stub_simulations == []


def test_debug_works_after_the_command_too(tmp_path):
    with pytest.raises(FileNotFoundError):
        main(["simulate", "-c", str(tmp_path / "absent.yaml"), "--debug"])


def save_demo_volume(path):
    import numpy as np
    from metreco.common.io.volume_io import save_volume

    return save_volume(path, np.ones((3, 3, 3), dtype=np.float32))


def make_bad_volume(kind, tmp_path):
    import h5py

    path = tmp_path / "bad.h5"
    if kind == "directory":
        path.mkdir()
    elif kind == "not hdf5":
        path.write_text("hello")
    elif kind == "no dataset":
        with h5py.File(path, "w") as f:
            f["other"] = [1]
    else:
        with h5py.File(path, "w") as f:
            f.create_group("volume")
    return path


@pytest.mark.parametrize("kind", ["directory", "not hdf5", "no dataset", "group"])
def test_mip_on_something_that_is_not_a_volume(kind, tmp_path, capsys):
    path = make_bad_volume(kind, tmp_path)
    rc = main(["mip", str(path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(path))


@pytest.mark.parametrize("output", ["a_file/out.png", "a_dir.png", "out.nonsense"])
def test_mip_to_an_impossible_output(output, tmp_path, capsys):
    vol = save_demo_volume(tmp_path / "vol.h5")
    (tmp_path / "a_file").write_text("x")
    (tmp_path / "a_dir.png").mkdir()
    rc = main(["mip", str(vol), "-o", str(tmp_path / output)])
    assert_one_line_error(rc, capsys.readouterr().err)


def test_write_template_on_a_directory(tmp_path, capsys):
    rc = main(["extract", "--write-template", str(tmp_path)])
    assert_one_line_error(rc, capsys.readouterr().err, str(tmp_path))


SIMULATION_NAMES = [
    "build_scanner",
    "add_point_source",
    "add_cylinder_source",
    "add_line_source",
    "add_nema_topi_source",
    "add_digitizer_chain",
    "build_and_run",
]

# With opengate blocked (torch available): imports the reconstruction modules,
# then asks for every simulation name, and prints what happened as JSON.
WITHOUT_OPENGATE = """
import json, sys, traceback
sys.modules["opengate"] = None
result = {"imports": None, "names": {}}
try:
    import metreco.simulation.ground_truth, metreco.pet.reconstruction.osem
    import metreco.compton.coresi.main, metreco.common.io.coincidence_processor
except BaseException:
    result["imports"] = traceback.format_exc()
import metreco.simulation
from metreco.errors import BackendError
for name in sys.argv[1:]:
    try:
        getattr(metreco.simulation, name)
        result["names"][name] = "no error"
    except BackendError as error:
        result["names"][name] = str(error)
    except BaseException:
        result["names"][name] = traceback.format_exc()
print(json.dumps(result))
"""


@pytest.fixture(scope="module")
def without_opengate():
    r = run_python(WITHOUT_OPENGATE, *SIMULATION_NAMES)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.splitlines()[-1])


def test_reconstruction_imports_without_opengate(without_opengate):
    assert without_opengate["imports"] is None, without_opengate["imports"]


@pytest.mark.parametrize("name", SIMULATION_NAMES)
def test_simulation_name_without_opengate_says_what_to_install(name, without_opengate):
    assert 'pip install "metreco[sim]"' in without_opengate["names"][name]


def test_unknown_simulation_name_is_an_attribute_error():
    import metreco.simulation

    with pytest.raises(AttributeError):
        metreco.simulation.no_such_name


@pytest.mark.parametrize("arguments", [[], ["--device", "cuda"]])
def test_mip_says_the_device_that_computes(arguments, tmp_path, capsys, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    vol = save_demo_volume(tmp_path / "vol.h5")
    assert main(["mip", str(vol), "--rotating", "--n-angles", "2", *arguments]) == 0
    assert "2 frames on cpu" in capsys.readouterr().out
