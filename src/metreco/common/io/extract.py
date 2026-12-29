"""Extract PET and/or Compton (CX) listmodes from raw GATE singles.

The input files are raw: GATE applies no blur and no energy window. The output
is HDF5 listmode data with SC (standard), IC (inter-crystal) and CX (Compton)
events, exactly as described by one extraction config (schema in
:mod:`metreco.common.io.extraction_config`).
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import uproot
import yaml

from metreco.common.io.coincidence_processor import (
    ProcessingStats,
    process_raw_singles,
    raw_singles_stem,
)
from metreco.common.io.coresi_listmode import write_coresi_listmode
from metreco.common.io.extraction_config import (
    ExtractionConfigError,
    load_extraction_config,
)
from metreco.common.io.listmode_hdf5 import write_listmode
from metreco.common.io.yaml_config import load_yaml_mapping
from metreco.errors import ConfigError, MetrecoError, NoEventsError


def _stamp(path: Path, provenance: dict) -> None:
    """Stamp one written listmode h5 with the extraction config that made it.

    Neither writer (write_listmode, write_coresi_listmode) accepts arbitrary
    attrs, so this reopens the file right after the writer closes it. Both
    YAMLs go in as strings: h5py cannot serialise a nested dict, and a string
    round-trips losslessly through yaml.safe_load. Two entries because they
    answer different questions: extraction_config_yaml is the file exactly as
    written (what did the user ask for), extraction_config_resolved_yaml is
    the resolved CoincidenceConfig (what actually ran) — derived values like
    energy_window_keV and any advanced overrides are only recoverable from
    the latter.
    """
    with h5py.File(path, "a") as f:
        f.attrs["extraction_config_yaml"] = yaml.safe_dump(
            provenance["extraction_config"], sort_keys=False)
        f.attrs["extraction_config_resolved_yaml"] = yaml.safe_dump(
            provenance["extraction_config_resolved"], sort_keys=False)
        f.attrs["extraction_config_path"] = provenance["extraction_config_path"]
        f.attrs["metreco_version"] = provenance["metreco_version"]


def _raw_file_problem(path) -> str | None:
    """Why ``path`` cannot be read as raw singles, or None if it can."""
    try:
        with uproot.open(str(path)) as f:
            for name in ("Singles", "TimeBlurred", "Blurred", "spectrum"):
                if name in f:
                    data = f[name].arrays(library="np")
                    break
            else:
                return f"no singles tree, it holds {list(f.keys())}"
    except MemoryError:
        raise
    except Exception as error:  # uproot fails in many ways on a damaged file
        return " ".join(f"{type(error).__name__}: {error}".split())
    missing = [key for key in ("TotalEnergyDeposit", "GlobalTime",
                               "PreStepUniqueVolumeID") if key not in data]
    missing += [f"PostPosition_{axis}" for axis in "XY"
                if f"PostPosition_{axis}" not in data
                and f"PostPosition1_{axis}" not in data]
    return f"missing branch(es) {missing}" if missing else None


def _listmode_paths(stem, pet_out, cx_out) -> dict[str, Path]:
    """The listmode names of the raw file of stem ``stem``, per output.

    An output without a directory (None) has no entry.
    """
    paths = {}
    if pet_out is not None:
        paths["pet"] = Path(pet_out) / f"{stem}.h5"
    if cx_out is not None:
        paths["cx"] = Path(cx_out) / f"{stem}_compton.h5"
    return paths


def _check_output_dirs(listmodes: list[Path], directories) -> None:
    """Refuse a directory that holds listmodes this run will not write.

    Whatever reads the directory would take them together with the new ones, and
    the extraction.yaml written there would not describe them. They can be of
    other raw files or of an output that is not in ``outputs``.
    """
    written = {(path.parent.resolve(), path.name) for path in listmodes}
    for directory in directories:
        others = sorted(p.name for p in directory.glob("*.h5")
                        if (directory.resolve(), p.name) not in written)
        if others:
            names = ", ".join(others[:3]) + (", ..." if len(others) > 3 else "")
            raise ConfigError(
                f"{directory} holds {len(others)} listmode file(s) that this "
                f"extraction does not write ({names}), and its extraction.yaml "
                f"would not describe them: choose a new directory or remove them")


def _process_one(rf_path, coincidence_config, file_idx, scanner_config, outputs,
                 pet_out, cx_out, provenance):
    """Process one raw singles file. Runs in a worker process.

    ``pet_out`` and ``cx_out`` are None for an output that is not in
    ``outputs``. The listmodes of this raw file change only if the whole file
    succeeds, and then hold exactly what this call wrote.

    The classification always runs in full regardless of `outputs` — only
    which listmode(s) get written to disk depends on it. This is what keeps
    the CX stream byte-identical whether or not the PET one is written, and
    vice versa.
    """
    # Per-file seed so parallel runs are reproducible and independent
    config = dataclasses.replace(coincidence_config,
                                 seed=coincidence_config.seed + file_idx)

    paths = _listmode_paths(raw_singles_stem(Path(rf_path).name), pet_out, cx_out)
    t0 = time.time()
    try:
        events, stats = process_raw_singles(rf_path, config,
                                            scanner_config=scanner_config)
    except Exception as error:
        # Blame the file only if reading it fails; anything else is passed on.
        problem = _raw_file_problem(rf_path)
        if problem is None:
            raise
        raise MetrecoError(
            f"{rf_path}: not a usable raw-singles file: {problem}") from error
    t_process = time.time() - t0

    n_events = len(events["crystal_id_1"])
    n_cx_found = len(events["compton"]["crystal_id_1"]) if "compton" in events else 0
    n_cx = 0  # CX events written

    # Each listmode is written under a temporary name, which no reader of
    # listmodes matches, and renamed when all of them are complete.
    temporary = {kind: path.with_name(f"{path.name}.{os.getpid()}.tmp")
                 for kind, path in paths.items()}
    new = []  # outputs that have a new listmode
    t1 = time.time()
    try:
        if "pet" in outputs and n_events > 0:
            write_listmode(
                temporary["pet"],
                crystal_id_1=events["crystal_id_1"],
                crystal_id_2=events["crystal_id_2"],
                doi_1_mm=events.get("doi_1_mm"),
                doi_2_mm=events.get("doi_2_mm"),
                energy_1_keV=events["energy_1_keV"],
                energy_2_keV=events["energy_2_keV"],
                endpoint_1_xyz=events.get("endpoint_1_xyz"),
                endpoint_2_xyz=events.get("endpoint_2_xyz"),
                config=scanner_config,
            )
            _stamp(temporary["pet"], provenance)
            new.append("pet")

        if "cx" in outputs and n_cx_found > 0:
            n_cx = write_coresi_listmode(
                temporary["cx"], events["compton"], scanner_config,
                min_distance_mm=0.0,
            )
            if n_cx:
                _stamp(temporary["cx"], provenance)
                new.append("cx")

        for kind, path in paths.items():
            if kind in new:
                os.replace(temporary[kind], path)
            else:
                # A listmode of an earlier run must not survive.
                path.unlink(missing_ok=True)
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)
    t_write = time.time() - t1

    t_total = time.time() - t0
    return rf_path, stats, n_events, n_cx, t_process, t_write, t_total


def _find_raw_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        raise ConfigError(f"raw_dir does not exist: {raw_dir}")

    raw_files = sorted(
        p for p in raw_dir.glob("*.root") if not p.name.endswith("_hits.root")
    )
    if not raw_files:
        raise ConfigError(
            f"raw_dir exists but holds no matching *.root file "
            f"(excluding *_hits.root): {raw_dir}")

    # A raw_dir that mixes conventional (*_raw_singles.root) and
    # non-conventional (*.root) names can produce the same output stem twice;
    # one file would then silently overwrite the other's listmode instead of
    # failing loudly.
    stem_owner: dict[str, Path] = {}
    for rf in raw_files:
        stem = raw_singles_stem(rf.name)
        if stem in stem_owner:
            raise ConfigError(
                f"{stem_owner[stem].name} and {rf.name} both produce the same "
                f"output stem {stem!r} and would overwrite each other's "
                f"listmode: rename one of them.")
        stem_owner[stem] = rf
    return raw_files


def run_extraction(config_path, n_workers: int = 1) -> ProcessingStats:
    """Run the extraction described by ``config_path``.

    Each raw singles file of ``io.raw_dir`` gives one listmode per requested
    output; its listmodes of an earlier run are replaced when it succeeds and
    kept when it fails. Those of an output not in ``outputs`` are not touched.
    An error stops the run; if other files had succeeded, the message names the
    updated and the not updated ones. ``ConfigError`` if an output directory
    holds other listmodes, ``NoEventsError`` if no file gives any event. The
    result does not depend on ``n_workers``. Returns the counters summed over
    all files.

    With ``n_workers > 1`` the workers are new processes ("spawn"), so a script
    that calls this function must do it under ``if __name__ == "__main__":``.
    """
    if n_workers < 1:
        raise ConfigError(f"--n-workers (n_workers) must be at least 1, got {n_workers}")
    load_yaml_mapping(config_path)
    try:
        cfg = load_extraction_config(config_path)
    except ExtractionConfigError as error:
        raise ConfigError(f"{config_path}: {error}") from error

    print(f"Extraction: {cfg.name}")
    print(f"  Config:  {config_path}")
    print(f"  Raw:     {cfg.raw_dir}")
    print(f"  Outputs: {', '.join(cfg.outputs)}")
    print(f"  Photopeak window: {cfg.coincidence.energy_window_keV[0]:.2f}"
          f"-{cfg.coincidence.energy_window_keV[1]:.2f} keV")
    print(f"  CX vertex ordering: {cfg.coincidence.cx_order_accuracy}")
    print(f"  IC merge (PET): {cfg.coincidence.ic_method} @ "
          f"{cfg.coincidence.ic_accuracy}")
    if cfg.advanced:
        print("  *** THIS IS NOT THE STANDARD EXTRACTION ***")
        for k, v in sorted(cfg.advanced.items()):
            print(f"      advanced.{k} = {v}")
    print(f"  Workers: {n_workers}")
    print()

    lo, hi = cfg.coincidence.energy_window_keV
    if "pet" in cfg.outputs and not lo <= 511.0 <= hi:
        print(f"metreco: warning: the PET energy window {lo:.2f}-{hi:.2f} keV, "
              f"which follows from event.E_i_keV, does not contain 511 keV",
              file=sys.stderr)

    raw_files = _find_raw_files(cfg.raw_dir)
    listmodes = [path for rf in raw_files
                 for path in _listmode_paths(raw_singles_stem(rf.name), cfg.pet_out,
                                             cfg.cx_out).values()]
    _check_output_dirs(listmodes, [d for d in (cfg.pet_out, cfg.cx_out)
                                   if d is not None])

    print(f"Processing {len(raw_files)} raw singles files")
    n_old = sum(path.exists() for path in listmodes)
    if n_old:
        print(f"Replacing {n_old} listmode file(s) of an earlier extraction")
    print()

    if cfg.pet_out is not None:
        cfg.pet_out.mkdir(parents=True, exist_ok=True)
    if cfg.cx_out is not None:
        cfg.cx_out.mkdir(parents=True, exist_ok=True)

    total_stats = ProcessingStats()
    n_written = {"pet": 0, "cx": 0}
    t_total_start = time.time()

    n_workers = min(n_workers, len(raw_files))

    def _collect(result, parallel):
        rf_path, stats, n_events, n_cx, t_proc, t_wr, t_tot = result
        for field_name in vars(total_stats):
            setattr(total_stats, field_name,
                    getattr(total_stats, field_name) + getattr(stats, field_name))
        n_written["pet"] += n_events if "pet" in cfg.outputs else 0
        n_written["cx"] += n_cx
        name = Path(rf_path).name
        cx_str = f" + {n_cx:,} CX" if "cx" in cfg.outputs else ""
        if n_events > 0 or n_cx > 0:
            tail = f"[{t_tot:.1f}s]" if parallel else f"[{t_tot:.1f}s: process {t_proc:.1f}s, write {t_wr:.1f}s]"
            print(f"  {name}: {stats.n_sc:,} SC + {stats.n_ic:,} IC + "
                  f"{stats.n_double_ic:,} dIC{cx_str} = {n_events + n_cx:,} total  {tail}")
        else:
            print(f"  {name}: 0 events (process {t_proc:.1f}s)")

    jobs = [(str(rf), cfg.coincidence, i, cfg.scanner, cfg.outputs,
             cfg.pet_out, cfg.cx_out, cfg.provenance)
            for i, rf in enumerate(raw_files)]
    done = []  # raw files whose listmodes are those of this run
    try:
        if n_workers <= 1:
            for job in jobs:
                result = _process_one(*job)
                done.append(result[0])
                _collect(result, parallel=False)
        else:
            # "spawn": forking a process that has threads (torch, numpy) can
            # deadlock, and the default start method differs between Pythons.
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=n_workers,
                                     mp_context=context) as pool:
                futures = [pool.submit(_process_one, *job) for job in jobs]
                try:
                    for future in as_completed(futures):
                        _collect(future.result(), parallel=True)
                except BaseException:
                    # On an error or Ctrl-C do not start the files still queued;
                    # those already running finish.
                    pool.shutdown(cancel_futures=True)
                    done = [job[0] for job, f in zip(jobs, futures)
                            if not f.cancelled() and f.exception() is None]
                    raise
    except BaseException as error:
        if not done:
            raise
        updated, not_updated = (
            ", ".join(Path(job[0]).name for job in jobs if (job[0] in done) is which)
            or "none" for which in (True, False))
        report = f"updated: {updated}; not updated: {not_updated}"
        if isinstance(error, (MetrecoError, OSError)):
            kind = type(error) if isinstance(error, MetrecoError) else MetrecoError
            raise kind(f"{error} ({report})") from error
        print(f"metreco: {report}", file=sys.stderr)
        raise

    t_total = time.time() - t_total_start
    print(f"\n  Total processing time: {t_total:.1f}s ({len(raw_files)} files, {n_workers} workers)")
    print()
    total_stats.print_summary(
        cx_written=n_written["cx"] if "cx" in cfg.outputs else None)

    if not any(n_written.values()):
        raise NoEventsError(
            f"{config_path}: no events in any of the {len(raw_files)} raw singles "
            f"file(s), no listmode written")

    for out in (cfg.pet_out, cfg.cx_out):
        if out is not None:
            (out / "extraction.yaml").write_text(
                yaml.safe_dump(cfg.provenance["extraction_config"], sort_keys=False),
                encoding="utf-8")
    return total_stats
