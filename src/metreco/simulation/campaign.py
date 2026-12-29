"""Run the Monte Carlo simulations described by a config file.

A campaign is ``n_runs`` independent simulations of one source. Each run is
executed in its own Python process (Geant4 cannot run twice in one process), so
that several can run in parallel and a crash loses only one of them.
"""

from __future__ import annotations

import importlib.util
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from metreco.common.geometry.constants import ScannerConfig
from metreco.common.io.yaml_config import as_number, check_keys, load_yaml_mapping
from metreco.compton.geometry import ring_cameras
from metreco.errors import BackendError, ConfigError

KNOWN_KEYS = (
    "name", "n_runs", "source_type", "source_kwargs", "activity_bq",
    "duration_s", "n_threads", "physics_list", "n_sectors",
    "scanner_radius_mm", "save_hits", "n_parallel", "seed",
)

# Digitization is done by the extraction step, not by GATE; these keys are
# accepted in simulation configs but do nothing.
LEGACY_DIGITIZER_KEYS = (
    "energy_resolution", "energy_window_keV", "timing_resolution_ns",
    "coincidence_window_ns", "doi_resolution_fwhm_mm", "multiples_policy",
    "save_raw_singles",
)


def _require_opengate() -> None:
    """Fail before any run is started if opengate is not installed."""
    try:
        found = importlib.util.find_spec("opengate") is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        raise BackendError(
            'the simulation needs opengate: pip install "metreco[sim]"')


# Time given to a simulation to end after SIGTERM, before it is killed.
TERMINATE_TIMEOUT_S = 10.0


class _Children:
    """The simulation processes of a campaign, so that they can all be stopped."""

    def __init__(self):
        self._lock = threading.Lock()
        self._running = set()
        self._stopped = False

    def run(self, cmd):
        """Run ``cmd``; return (returncode, stdout, stderr), None once stopped."""
        with self._lock:
            if self._stopped:
                return None
            child = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
            self._running.add(child)
        stdout, stderr = child.communicate()
        with self._lock:
            self._running.discard(child)
        return child.returncode, stdout, stderr

    def stop(self) -> None:
        """Start no more processes; terminate the running ones, then kill."""
        with self._lock:
            self._stopped = True
            running = list(self._running)
        try:
            for child in running:
                child.terminate()
            deadline = time.monotonic() + TERMINATE_TIMEOUT_S
            for child in running:
                try:
                    child.wait(max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    break
        finally:
            # Also reached on a second Ctrl-C; a further one does not leave
            # a child alive.
            while True:
                try:
                    for child in running:
                        if child.poll() is None:
                            child.kill()
                            child.wait()
                    break
                except KeyboardInterrupt:
                    continue


def run_single(args_tuple, children: _Children | None = None):
    """Run one simulation in a subprocess."""
    i, cmd = args_tuple
    result = (children or _Children()).run(cmd)
    if result is None:
        return i, False, "not started"
    returncode, stdout, stderr = result
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = "unknown signal"
        return i, False, (f"killed by {name} (return code {returncode}) "
                          f"{stderr[-500:]}").rstrip()
    if returncode != 0:
        return i, False, stderr[-500:] if stderr else "unknown error"

    # Report what the run actually produced: a run whose activity_bq * duration_s
    # is too small ends without error and writes no file.
    raw_path = None
    for line in stdout.splitlines():
        if line.startswith("Raw singles: "):
            raw_path = line.split("Raw singles: ", 1)[1].strip()
    if raw_path is None:
        return i, False, "run finished but printed no output path"
    p = Path(raw_path)
    if not p.exists():
        return i, False, f"output {raw_path} does not exist"
    size_mb = p.stat().st_size / 1e6
    return i, True, f"{p.name} ({size_mb:.1f} MB)"


def _source_types():
    """The source types that ``build_and_run`` knows; None without opengate,
    where no run can start anyway."""
    try:
        from metreco.simulation.run import SOURCE_FACTORIES
    except ImportError:
        return None
    return SOURCE_FACTORIES


_INTEGER_KEYS = ("n_runs", "n_threads", "n_sectors", "n_parallel", "seed")
_FLOAT_KEYS = ("activity_bq", "duration_s", "scanner_radius_mm")


def _load_config(config_path) -> dict:
    cfg = load_yaml_mapping(config_path)
    check_keys({k: v for k, v in cfg.items() if k not in LEGACY_DIGITIZER_KEYS},
               KNOWN_KEYS, str(config_path))
    for key in ("name", "source_type"):
        if key not in cfg:
            raise ConfigError(f"{config_path}: missing key {key}")
    if not isinstance(cfg["name"], str):
        raise ConfigError(
            f"{config_path}: name must be text, got {cfg['name']!r}: write it in quotes")
    # An empty source_kwargs is the same as none.
    if cfg.get("source_kwargs") is None:
        cfg.pop("source_kwargs", None)
    save_hits = cfg.get("save_hits")
    # It is copied into the code of the run, where only these spellings of a
    # switch work.
    if save_hits not in (None, True, False, "True", "False"):
        raise ConfigError(
            f"{config_path}: save_hits must be true or false, got {save_hits!r}")
    source_types = _source_types()
    if source_types is not None and cfg["source_type"] not in list(source_types):
        raise ConfigError(
            f"{config_path}: source_type: unknown value {cfg['source_type']!r}; "
            f"accepted: {', '.join(source_types)}")
    # "auto" is the same as no seed.
    if cfg.get("seed") in (None, "auto"):
        cfg.pop("seed", None)
    for key in _INTEGER_KEYS + _FLOAT_KEYS:
        if key in cfg:
            cfg[key] = as_number(cfg[key], str(config_path), key,
                                 integer=key in _INTEGER_KEYS)
    return cfg


def _run_jobs(jobs: list, n_parallel: int) -> int:
    """Run the jobs, at most ``n_parallel`` at a time; return how many failed.

    A job is handed to a thread only when one is free, so that after Ctrl-C
    nothing else starts; the running simulations are stopped and
    ``KeyboardInterrupt`` is raised again.
    """
    children = _Children()
    pending = deque(jobs)
    running = {}
    n_done = n_failed = 0
    with ThreadPoolExecutor(max_workers=n_parallel) as pool:
        try:
            while pending or running:
                while pending and len(running) < n_parallel:
                    job = pending.popleft()
                    if n_parallel == 1:
                        print(f"  Run {job[0]}...", end=" ", flush=True)
                    running[pool.submit(run_single, job, children)] = job[0]
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    i, ok, msg = future.result()
                    del running[future]
                    n_done += 1
                    n_failed += not ok
                    if n_parallel == 1:
                        print(msg if ok else f"FAILED: {msg}")
                    else:
                        print(f"  Run {i}: {msg}" if ok else f"  Run {i}: FAILED — {msg}")
        except KeyboardInterrupt:
            n_done += sum(future.done() for future in running)
            try:
                children.stop()
            finally:
                # Also printed if a second Ctrl-C cuts the clean-up short.
                print(f"\nInterrupted: {n_done} of {len(jobs)} run(s) finished "
                      f"({n_failed} failed); the running ones were stopped.")
            raise
        except BaseException:
            children.stop()
            raise
    return n_failed


def _check_ring(cfg: dict, config_path) -> None:
    """Refuse a ring whose heads overlap: GATE would simulate it without a word."""
    try:
        ring_cameras(cfg.get("n_sectors", ScannerConfig.n_sectors),
                     cfg.get("scanner_radius_mm", ScannerConfig.scanner_radius_mm),
                     ScannerConfig.crystal_thickness_mm)
    except ConfigError as error:
        raise ConfigError(f"{config_path}: {error}") from error


def run_campaign(config_path, *, run_id: int | None = None,
                 n_parallel: int | None = None, n_runs: int | None = None,
                 skip_existing: bool = False, overwrite: bool = False) -> int:
    """Run the simulations of ``config_path``; return how many of them failed.

    Outputs go to ``data/raw/sim/{name}/`` under the current directory. If some
    of the selected runs have outputs there, ``ConfigError`` is raised before
    anything starts, unless ``skip_existing`` (run the others only) or
    ``overwrite`` (run them all) is set.
    ``n_parallel`` and ``n_runs``, when given, override the config; ``run_id``
    selects a single run. On ``KeyboardInterrupt`` the running simulations are
    stopped, the queued ones are not started and the exception is raised again.
    """
    cfg = _load_config(config_path)
    _check_ring(cfg, config_path)

    name = cfg["name"]
    n_runs = n_runs if n_runs is not None else cfg.get("n_runs", 1)
    source_type = cfg["source_type"]
    source_kwargs = cfg.get("source_kwargs", {})
    activity_bq = cfg.get("activity_bq", 1_000_000)
    duration_s = cfg.get("duration_s", 1.0)
    n_threads = cfg.get("n_threads", 1)
    physics_list = cfg.get("physics_list", None)
    for legacy_key in LEGACY_DIGITIZER_KEYS:
        if legacy_key in cfg:
            print(f"  [note] '{legacy_key}' in sim config is ignored — digitization is done by 'metreco extract'.")

    # Scanner geometry overrides (default = standard 12-sector prototype)
    n_sectors = cfg.get("n_sectors", 12)
    scanner_radius_mm = cfg.get("scanner_radius_mm", 110.0)
    save_hits = cfg.get("save_hits", False)

    # Seed: absent -> "auto" (Geant4 draws one, and build_and_run records it).
    # An explicit int is offset by run_id, or the parallel runs of one config
    # would all replay the same events.
    seed_cfg = cfg.get("seed", None)

    # Determine which runs to execute
    if run_id is not None:
        run_ids = [run_id]
    else:
        run_ids = list(range(n_runs))

    sim_dir = Path("data") / "raw" / "sim" / name
    if not (skip_existing or overwrite):
        n_old = sum(any((sim_dir / f"{name}_{i:02d}_{kind}.root").exists()
                        for kind in ("raw_singles", "hits"))
                    for i in run_ids)
        if n_old:
            raise ConfigError(
                f"{n_old} of the {len(run_ids)} run(s) already have outputs in "
                f"{sim_dir}: use --skip-existing to run only those without "
                f"raw singles, or --overwrite to replace them")

    if skip_existing:
        run_ids = [i for i in run_ids if not (sim_dir / f"{name}_{i:02d}_raw_singles.root").exists()]
        if not run_ids:
            print(f"All runs already exist for '{name}', nothing to do.")
            return 0

    # An explicit n_parallel=1 must force sequential execution even if the
    # config asks for more, hence the test against None.
    n_parallel_cfg = cfg.get("n_parallel", 1)
    n_parallel = n_parallel_cfg if n_parallel is None else n_parallel
    if n_parallel < 1:
        raise ConfigError(
            f"{config_path}: n_parallel must be at least 1, got {n_parallel}")
    n_parallel = min(n_parallel, max(len(run_ids), 1))

    print(f"Simulation: {name}")
    print(f"  Scanner: n_sectors={n_sectors}, radius={scanner_radius_mm} mm")
    print(f"  Source: {source_type}")
    print(f"  Activity: {activity_bq/1e6:.1f} MBq, Duration: {duration_s}s")
    print("  Output: raw singles ROOT only (digitization is done by 'metreco extract').")
    if physics_list:
        print(f"  Physics list override: {physics_list}")
    print(f"  Seed: {'auto (drawn per run, recorded next to the ROOT)' if seed_cfg is None else f'{seed_cfg} + run_id'}")
    print(f"  Runs: {len(run_ids)}, parallel: {n_parallel}")
    print()

    if not run_ids:
        # Reported after the summary, so the config that produced no runs is
        # still visible.
        print(f"No runs to execute for '{name}'.")
        return 0

    _require_opengate()

    # Build commands
    jobs = []
    for i in run_ids:
        cmd = [
            sys.executable, "-c",
            f"""
from metreco.simulation import build_and_run
from metreco.common.geometry.constants import ScannerConfig
build_and_run(
    {name!r},
    run_id={i},
    source_type={source_type!r},
    source_kwargs={source_kwargs!r},
    activity_bq={activity_bq},
    duration_s={duration_s},
    n_threads={n_threads},
    physics_list={physics_list!r},
    config=ScannerConfig(n_sectors={n_sectors}, scanner_radius_mm={scanner_radius_mm}),
    save_hits={save_hits},
    seed={(seed_cfg + i) if seed_cfg is not None else "auto"!r},
)
""",
        ]
        jobs.append((i, cmd))

    n_failed = _run_jobs(jobs, n_parallel)

    if n_failed:
        print(f"\nDone: {n_failed} of {len(run_ids)} run(s) FAILED for '{name}'")
    else:
        print(f"\nDone: {len(run_ids)} run(s) for '{name}'")
    return n_failed
