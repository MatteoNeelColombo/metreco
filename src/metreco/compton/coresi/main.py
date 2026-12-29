# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-License-Identifier: MIT

import logging
import os
import re
import socket
import time
from contextlib import contextmanager
from pathlib import Path

# Reduce PyTorch CUDA-allocator fragmentation via expandable segments. MUST be
# set before torch initialises the CUDA allocator (i.e. before `import torch`),
# so it lives here at the entry point rather than in a shell/conda hook. Cuts
# reserved VRAM for the variable-size dense Compton cones; numerically
# identical. setdefault: a value already exported in the shell still wins.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

from metreco.compton.data import constants_path as packaged_constants_path
from metreco.compton.geometry import ring_cameras
from metreco.compton.coresi.single_layer_camera import (
    set_constants_path,
    setup_single_layer_cameras,
)
from metreco.compton.coresi import single_layer_camera
from metreco.compton.coresi import sensitivity as sensitivity_models
from metreco.compton.coresi.config_check import check_config, check_values, subset_counts
from metreco.compton.coresi.Events import Events, energy_resolution_key
from metreco.compton.coresi.algorithm import Algorithm
from metreco.compton.coresi.sensitivity import refuse_E1_min, resolve_sensitivity_model
from metreco.common.device import resolve_device
from metreco.common.io.volume_io import h5_path, load_volume
from metreco.common.io.yaml_config import load_yaml_mapping
from metreco.errors import ConfigError, NoEventsError

logger = logging.getLogger("CORESI")

# Every key of a Compton configuration that the code reads, by section ("" is the
# top level, position_N stands for position_0, position_1, ...). Any other key has
# no effect and is reported by resolve_config.
KNOWN_KEYS = {
    "": {"log_dir", "data", "scanner", "cameras", "volume", "sensitivity", "lm_algo",
         "resolutions"},
    "data": {"file_name", "E0", "n_events", "max_ARM_sigma", "doppler_calib", "n_best",
             "n_subsample", "d_min", "E1_max", "E1_min", "ring_min"},
    "scanner": {"n_sectors", "scanner_radius_mm", "crystal_length_mm"},
    "cameras": {"n_cameras", "common_attributes", "position_N"},
    "cameras.common_attributes": {
        "material", "size", "frame_origin", "crystal_pitch_mm",
        "n_crystals_per_submodule", "n_submodules_per_side"},
    "cameras.position_N": {"Ox", "Oy", "Oz", "center"},
    "volume": {"volume_dimensions", "n_voxels", "volume_centre", "mask_radius_mm"},
    "sensitivity": {
        "sensitivity_model", "sub_E", "sub_N", "include_attenuation", "chunk_size",
        "cos_power", "save_dir", "file_name", "d_min", "E1_max", "ring_min",
        "lm_max_arm_sigma", "lm_min_e1_keV", "doppler_calib", "selection_eff",
        "lattice", "second_hit"},
    "sensitivity.lattice": {"n_depth", "cry_stride", "angles_per_chunk"},
    "sensitivity.second_hit": {"enabled", "photoelectric", "solid_angle_power",
                               "path_attenuation"},
    "lm_algo": {
        "algorithm", "first_iter", "last_iter", "save_every", "OSEM_n_subsets",
        "OSEM_subset_schedule", "batch_size", "gamma", "proj_impl", "cone_thickness",
        "forward_model", "n_sigma", "width_factor", "maximum_cone_thickness",
        "voxel_integration", "arm_sigma_scale", "energy_kernel", "fixed_arm_sigma_deg",
        "use_sensitivity", "sensitivity_file", "save_dir", "save_file", "tv",
        "alpha_tv", "n_tv_iter", "penalty", "beta", "penalty_gamma", "penalty_epsilon",
        "penalty_relax", "penalty_precond", "background",
        # only labels the run directory; the kernel is chosen by data.doppler_calib
        "doppler_calib",
        # deprecated spelling of forward_model
        "model", "use_attenuation"},
    "lm_algo.forward_model": {"cos_power", "rho_power", "first_hit_attenuation"},
    "lm_algo.background": {"enabled", "mode", "fraction", "warmup_iters", "S0", "shape",
                           "gamma_scale", "max_ratio"},
    "resolutions": {"sigma_E_keV", "sigma_DOI_mm", "sigma_planar_mm", "doppler_C_LSO"},
}

# Accepted without a warning although nothing reads it: data_type states the
# list-mode format, which is always HDF5.
_IGNORED_KEYS = {"data": {"data_type"}}

# Keys that the code reads only to refuse them, with its own explanation.
_REFUSED_KEYS = {"lm_algo": {"sieve_sigma_mm"}, "sensitivity": {"E1_min"}}


def _warn_unknown_keys(node: dict, section: str = "", prefix: str = "") -> None:
    for key, value in node.items():
        name = str(key)
        if section == "cameras" and re.fullmatch(r"position_\d+", name):
            name = "position_N"
        path = f"{prefix}{key}"
        silent = _IGNORED_KEYS.get(section, set()) | _REFUSED_KEYS.get(section, set())
        if name not in KNOWN_KEYS[section] | silent:
            logger.warning(f"Unknown configuration key '{path}': it is ignored")
            continue
        child = f"{section}.{name}" if section else name
        # unknown keys of `scanner` are an error, see _expand_scanner
        if child in KNOWN_KEYS and child != "scanner" and isinstance(value, dict):
            _warn_unknown_keys(value, child, f"{path}.")


def _expand_scanner(config: dict) -> None:
    """Replace a `scanner:` block with the `cameras` block it stands for."""
    if "scanner" not in config:
        if "cameras" not in config:
            raise ConfigError("The configuration needs a 'scanner' or a 'cameras' block")
        return
    if "cameras" in config:
        raise ConfigError("Give either 'scanner' or 'cameras' in the configuration, not both")
    scanner = config.pop("scanner")
    if scanner is None:
        scanner = {}
    if not isinstance(scanner, dict):
        raise ConfigError(f"'scanner' must be a mapping, got {scanner!r}")
    unknown = [str(k) for k in scanner if k not in KNOWN_KEYS["scanner"]]
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in 'scanner': {', '.join(unknown)}. Valid keys: "
            f"{', '.join(sorted(KNOWN_KEYS['scanner']))}")
    config["cameras"] = ring_cameras(**scanner)


def _warn_one_sided_arm_cut(config: dict) -> None:
    """Say so when the data are cut on sigma_arm and the sensitivity is not."""
    sens = config.get("sensitivity")
    cut = config["data"].get("max_ARM_sigma")
    if config["data"].get("n_best"):
        return  # the events are chosen by n_best and max_ARM_sigma is not used
    if (sens and cut and "lm_max_arm_sigma" not in sens
            and resolve_sensitivity_model(sens) == "crystal_lattice"
            and (config.get("lm_algo") or {}).get("use_sensitivity", 1)):
        logger.warning(
            f"data.max_ARM_sigma = {cut:g} cuts the events, but "
            "sensitivity.lm_max_arm_sigma is absent: the crystal_lattice sensitivity is "
            "computed without that cut. Set sensitivity.lm_max_arm_sigma to the same "
            "value and compute the sensitivity again.")


def resolve_config(raw: dict, config_path: Path) -> dict:
    """Resolve a loaded CORESI YAML config into what the reconstruction needs.

    Pure: no file logging, no directory creation, no GPU touched. `config_path`
    is used only to locate a `constants.yaml` sitting next to it. Returns the
    resolved `config` dict; `constants` (also resolved here) is stashed at
    `config["_constants"]` and the path it was loaded from at
    `config["_constants_path"]`, so callers (currently only `run()`) don't have
    to re-derive them. Underscore-prefixed: internal scratch for `run()`, not
    part of the YAML-serializable config surface (constants_path is a `Path`
    and has no YAML representer; constants is the whole constants.yaml file
    inlined). If this dict is ever dumped back to disk (e.g. as run
    provenance), these two keys must not go with it.

    A `scanner:` block is replaced by the `cameras` block it describes, and
    keys that nothing reads are reported (see KNOWN_KEYS); inside `scanner:`
    they are an error.

    Resolution order:
    1. load constants.yaml (next to config_path, else the packaged one)
    2. apply the config's `resolutions:` overrides onto constants
    3. resolve `doppler_calib` ONCE and write it back into config["data"], so the
       reconstruction and the crystal_lattice sensitivity (which both read it from
       there) cannot diverge.
    """
    config = raw
    check_values(config, config_path)
    _warn_unknown_keys(config)
    _expand_scanner(config)
    # Refused for every sensitivity model, and before any of them runs.
    refuse_E1_min(config.get("sensitivity") or {})

    # Constants = FIXED physics (m_e, r_e, NIST materials, default resolutions).
    # A constants.yaml next to the config replaces the packaged one.
    const_path = config_path.parent / "constants.yaml"
    if not const_path.exists():
        const_path = packaged_constants_path()
    constants = load_yaml_mapping(const_path)

    # Per-reco resolution sigmas live in the config's `resolutions:` block and
    # OVERRIDE the constants.yaml values, so that file does not have to be copied
    # and edited. Without the block the constants.yaml values are used.
    #   resolutions:
    #     sigma_E_keV: 10.0      # flat per-single energy sigma (at the scatter deposit)
    #     sigma_DOI_mm: 0.01
    #     sigma_planar_mm: 0.462
    #     doppler_C_LSO: 0.02294 # sigma of the Compton profile (Doppler floor)
    res = config.get("resolutions") or {}
    if res:
        E0 = config["data"]["E0"]
        elist = E0 if isinstance(E0, (list, tuple)) else [E0]
        if "sigma_E_keV" in res:
            er = constants.setdefault("energy_resolutions", {})
            for e in elist:
                er.setdefault(energy_resolution_key(e), {})["sigma_E"] = float(res["sigma_E_keV"])
        sr = constants.setdefault("spatial_resolutions", {})
        if "sigma_DOI_mm" in res:
            sr["sigma_DOI"] = float(res["sigma_DOI_mm"])
        if "sigma_planar_mm" in res:
            sr["sigma_planar"] = float(res["sigma_planar_mm"])
        if "doppler_C_LSO" in res:
            constants.setdefault("doppler_broadening", {})["C_LSO"] = float(res["doppler_C_LSO"])

    # Doppler kernel: resolve ONCE and write the result back into the config, so the
    # reconstruction (Events below) and the crystal_lattice sensitivity (which reads the
    # same key through algorithm.py) cannot end up with different kernels. Missing file
    # raises instead of falling back to the single Gaussian — see doppler_kernel.
    from metreco.compton.doppler_kernel import resolve_calibration, warn_if_cuts_differ

    calib = resolve_calibration(config["data"].get("doppler_calib"), config["data"]["E0"])
    config["data"]["doppler_calib"] = calib
    if calib:
        warn_if_cuts_differ(calib, config["data"].get("d_min"), config["data"].get("E1_max"))
    _warn_one_sided_arm_cut(config)

    config["_constants"] = constants
    config["_constants_path"] = const_path
    return config


_LOG_FORMAT = "[%(asctime)s] %(filename)s:%(lineno)d %(levelname)s - %(message)s"


@contextmanager
def _log_file(log_dir: Path, verbose: bool):
    """Copy the log messages of metreco to a new file in ``log_dir``.

    Only the metreco loggers are touched, and only until the block ends: what
    the root logger does is the business of the calling program.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    job_name = os.environ.get("PBS_JOBID", "local")
    handler = logging.FileHandler(
        log_dir / f"coresi_{job_name}_{int(time.time())}.log", mode="w")
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    loggers = [logging.getLogger("CORESI"), logging.getLogger("metreco")]
    levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.addHandler(handler)
        lg.setLevel(logging.DEBUG if verbose else logging.INFO)
    try:
        yield
    except Exception as error:
        # To the file only: the caller reports the exception itself.
        handler.handle(logger.makeRecord(
            logger.name, logging.ERROR, __file__, 0, f"Stopped: {error}", None, None))
        raise
    finally:
        for lg, level in zip(loggers, levels):
            lg.removeHandler(handler)
            lg.setLevel(level)
        handler.close()


def run(
    config_path,
    *,
    device: str = "auto",
    sensitivity_only: bool = False,
    allow_sens_mismatch: bool = False,
    verbose: bool = False,
) -> None:
    """Reconstruct a Compton list mode, or compute the sensitivity, from a configuration.

    Parameters
    ----------
    config_path : path
        YAML configuration file. Relative paths inside it are relative to the
        current directory.
    device : str
        "auto", "cuda", "mps" or "cpu" (see ``resolve_device``).
    sensitivity_only : bool
        Compute and save the sensitivity of the ``sensitivity`` block, then stop.
    allow_sens_mismatch : bool
        Use a sensitivity file made with other physics or geometry than this run
        (a warning is logged) instead of refusing it.
    verbose : bool
        Log debug messages too.

    Raises
    ------
    FileNotFoundError
        The configuration file or an input file does not exist.
    MetrecoError
        Invalid configuration (``ConfigError``), unavailable device
        (``DeviceError``) or no events (``NoEventsError``).

    A log file is written to the ``log_dir`` of the configuration.
    """
    config_path = Path(config_path)
    raw_config = load_yaml_mapping(config_path)
    check_config(raw_config, config_path, sensitivity_only)
    device = resolve_device(
        device, "pass device='cpu' or 'auto' (command line: --device cpu)")

    constants_before = single_layer_camera._CONSTANTS_PATH
    try:
        with _log_file(Path(raw_config["log_dir"]), verbose):
            _run(config_path, raw_config, device, sensitivity_only, allow_sens_mismatch)
    finally:
        set_constants_path(constants_before)


def _check_sensitivity_file(
        path: str, shape: tuple, config_sens: dict | None, config_path: Path) -> str:
    """Read the sensitivity file once, before the reconstruction needs it.

    Returns the file that is read: ``path``, or ``path`` with ``.h5`` appended
    for a volume named without the suffix it was saved with.
    """
    if (not Path(path).is_file() and h5_path(path).is_file()
            and Path(path).suffix not in (".raw", ".pt", ".pth")):
        path = str(h5_path(path))
    suffix = Path(path).suffix
    if not Path(path).exists():
        raise FileNotFoundError(
            f"lm_algo.sensitivity_file {path}: no such file. Compute it with "
            f"`metreco compton sensitivity -c {config_path}`, which writes "
            "sensitivity.file_name in sensitivity.save_dir.")
    try:
        if suffix == ".raw":
            found = (Path(path).stat().st_size // 8,)
            shape_wanted = (int(np.prod(shape)),)
        elif suffix in (".pt", ".pth"):
            found = tuple(torch.load(path, map_location="cpu", weights_only=True).shape)
            shape_wanted = shape
        else:
            found = load_volume(path).shape
            shape_wanted = shape
        provenance = (sensitivity_models.read_sensitivity_provenance(path)
                      if suffix not in (".raw", ".pt", ".pth", ".npy") else None)
    except FileNotFoundError:
        raise
    except Exception as error:
        raise ConfigError(
            f"lm_algo.sensitivity_file {path}: cannot be read as a sensitivity volume: "
            f"{type(error).__name__}: {error}") from error
    if found != shape_wanted:
        raise ConfigError(
            f"lm_algo.sensitivity_file {path}: holds {found} values, volume.n_voxels "
            f"gives {shape_wanted}")
    # the check of the provenance needs the angular step of this configuration
    if (provenance is not None and config_sens
            and resolve_sensitivity_model(config_sens) == "crystal_lattice"
            and "sub_E" not in config_sens):
        raise ConfigError(
            f"missing key(s): sensitivity.sub_E (needed to check {path} against this run)")
    return path


@torch.no_grad()
def _run(config_path, raw_config, device, sensitivity_only, allow_sens_mismatch):
    config = resolve_config(raw_config, config_path)
    constants = config["_constants"]
    const_path = config["_constants_path"]
    res = config.get("resolutions") or {}

    if device == "cuda":
        device_info = f"CUDA GPU: {torch.cuda.get_device_name(0)}"
    elif device == "mps":
        device_info = "Apple Silicon GPU (MPS)"
    else:
        device_info = f"CPU ({os.cpu_count()} cores available)"
    logger.info(f"Using device: {device_info}")

    logger.info(f"Running on {socket.gethostname()}")
    logger.info(f"Read configuration file {config_path}")
    logger.info(f"Constants from {const_path}")
    if res:
        logger.info(f"Applied config resolution overrides: {res}")

    # Point the cameras at the constants file resolve_config found.
    set_constants_path(const_path)
    cameras = setup_single_layer_cameras(config["cameras"], device)

    logger.info(f"Doppler kernel: {config['data']['doppler_calib'] or 'single Gaussian (explicit)'}")

    if not sensitivity_only:
        algorithm = str(config["lm_algo"].get("algorithm", "osem")).upper()
        subsets = subset_counts(config["lm_algo"])
        counts = " then ".join(str(n) for n in subsets)
        note = " (MLEM = OSEM with 1 subset)" if max(subsets) == 1 else ""
        logger.info(f"lm_algo.algorithm {algorithm}: {counts} subset(s){note}")

    reco = Algorithm(
        config["lm_algo"],
        config["volume"],
        cameras,
        config["data"],
        config["data"]["E0"],
        device,
    )

    if sensitivity_only:
        reco.compute_sensitivity(
            constants,
            config["data"]["E0"],
            config["volume"],
            cameras,
            config["sensitivity"],
            device,
        )
        return

    if config["lm_algo"]["use_sensitivity"]:
        # From here on the configuration names the file that is read; the name of
        # the run directory is still made from the name as written.
        reco.sensitivity_name = config["lm_algo"]["sensitivity_file"]
        config["lm_algo"]["sensitivity_file"] = _check_sensitivity_file(
            reco.sensitivity_name,
            tuple(int(n) for n in config["volume"]["n_voxels"]), config.get("sensitivity"),
            config_path)

    reco.init_sensitivity(
        config.get("sensitivity"), constants, allow_mismatch=allow_sens_mismatch,
    )

    events = Events(config["data"]["file_name"],
                    constants,
                    device,
                    cameras,
                    config["data"]["n_events"],
                    config["data"]["E0"],
                    config["data"]["max_ARM_sigma"],
                    data_doppler_calib=config["data"].get("doppler_calib"),
                    data_n_best=config["data"].get("n_best"),
                    data_n_subsample=config["data"].get("n_subsample"),
                    data_d_min=config["data"].get("d_min"),
                    data_E1_max=config["data"].get("E1_max"),
                    data_E1_min=config["data"].get("E1_min"),
                    data_ring_min=config["data"].get("ring_min"))

    # Events itself tolerates an empty batch (a sensitivity generator streams
    # chunks and the sigma_arm cut empties the high-beta ones systematically).
    # Having nothing left to reconstruct, however, is an error.
    if events.n_events == 0:
        raise NoEventsError(
            "No events survived the cuts: nothing to reconstruct. Check "
            "data.max_ARM_sigma, data.d_min, data.E1_max and data.n_events "
            f"against {config['data']['file_name']}.")

    subsets = max(subset_counts(config["lm_algo"]))
    if events.n_events < subsets:
        raise ConfigError(
            f"Only {events.n_events} event(s) survive the cuts, fewer than the {subsets} "
            "OSEM subsets: lower lm_algo.OSEM_n_subsets or loosen the cuts of data.")

    reco.run_OSEM(events)
