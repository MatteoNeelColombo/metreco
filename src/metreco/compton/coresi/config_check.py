"""Checks of a Compton configuration, made before anything is computed.

``check_values`` looks at the keys that are present, ``check_config`` also at the
keys that a run cannot do without. Both raise ``ConfigError`` with one line that
names the file, the key, what was found and what is accepted. Text that spells a
number (PyYAML reads ``1e6`` as text) is replaced by the number.
"""

import os
from pathlib import Path

from metreco.common.io.yaml_config import as_number
from metreco.compton.coresi.algorithm import _penalty_kind
from metreco.compton.coresi.sensitivity import refuse_E1_min
from metreco.errors import ConfigError

SENSITIVITY_MODELS = ("crystal_lattice", "solid_angle", "solid_angle_maxim")


def _number(integer=False, at_least=None, above=None, below=None, null=False):
    def rule(value, where, key):
        if value is None and null:
            return value
        number = as_number(value, where, key, integer=integer)
        for bad, limit, words in (
                (at_least is not None and number < at_least, at_least, "at least"),
                (above is not None and number <= above, above, "greater than"),
                (below is not None and number >= below, below, "less than")):
            if bad:
                raise ConfigError(f"{where}: {key} must be {words} {limit}, got {value!r}")
        return number
    return rule


def _numbers(**kwargs):
    """A list of three numbers."""
    item = _number(**kwargs)

    def rule(value, where, key):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ConfigError(f"{where}: {key} must be a list of 3 numbers, got {value!r}")
        return [item(v, where, f"{key}[{i}]") for i, v in enumerate(value)]
    return rule


def _flag(null=False):
    def rule(value, where, key):
        if value is None and null:
            return value
        if not isinstance(value, (bool, int)) or value not in (0, 1):
            raise ConfigError(f"{where}: {key} must be true or false, got {value!r}")
        return value
    return rule


def _text(null=False, choices=None):
    def rule(value, where, key):
        if value is None and null:
            return value
        if not isinstance(value, (str, os.PathLike)):
            raise ConfigError(f"{where}: {key} must be a text, got {value!r}")
        if choices and value not in choices:
            raise ConfigError(
                f"{where}: {key} must be one of {', '.join(choices)}, got {value!r}")
        return value
    return rule


def _penalty(value, where, key):
    if value and str(value).lower() != "none" and _penalty_kind(value) is None:
        raise ConfigError(
            f"{where}: {key} must be quadratic, rdp or null, got {value!r}")
    return value


_CUT = _number(at_least=0, null=True)

_RULES = {
    "data": {
        "file_name": _text(), "E0": _number(above=0),
        "n_events": _number(integer=True, at_least=1, null=True),
        "max_ARM_sigma": _number(at_least=0, null=True), "doppler_calib": _text(null=True),
        "n_best": _number(integer=True, at_least=0, null=True),
        "n_subsample": _number(integer=True, at_least=0, null=True),
        "d_min": _CUT, "E1_max": _CUT, "E1_min": _CUT,
        "ring_min": _number(integer=True, at_least=0, null=True)},
    "cameras": {"n_cameras": _number(integer=True, at_least=1)},
    "cameras.common_attributes": {
        "material": _text(choices=("LSO", "LYSO")), "size": _numbers(above=0),
        "frame_origin": _numbers(), "crystal_pitch_mm": _number(above=0),
        "n_crystals_per_submodule": _number(integer=True, at_least=1),
        "n_submodules_per_side": _number(integer=True, at_least=1)},
    "cameras.position_N": {
        "Ox": _numbers(), "Oy": _numbers(), "Oz": _numbers(), "center": _numbers()},
    "volume": {
        "volume_dimensions": _numbers(above=0), "n_voxels": _numbers(integer=True, at_least=1),
        "volume_centre": _numbers(), "mask_radius_mm": _number(above=0, null=True)},
    "sensitivity": {
        "sensitivity_model": _text(), "sub_E": _number(above=0),
        "sub_N": _numbers(integer=True, at_least=1), "include_attenuation": _flag(),
        "chunk_size": _number(integer=True, at_least=1),
        "cos_power": _number(integer=True, at_least=0), "save_dir": _text(),
        "file_name": _text(null=True), "d_min": _CUT, "E1_max": _CUT,
        "ring_min": _number(integer=True, at_least=0, null=True),
        "lm_max_arm_sigma": _number(at_least=0), "lm_min_e1_keV": _CUT,
        "doppler_calib": _text(null=True), "selection_eff": _text(null=True)},
    "sensitivity.lattice": {
        "n_depth": _number(integer=True, at_least=1),
        "cry_stride": _number(integer=True, at_least=1),
        "angles_per_chunk": _number(integer=True, at_least=1)},
    "sensitivity.second_hit": {
        "enabled": _flag(null=True), "photoelectric": _flag(), "path_attenuation": _flag(),
        "solid_angle_power": _number(at_least=0)},
    "lm_algo": {
        "algorithm": _text(), "first_iter": _number(integer=True, at_least=0),
        "last_iter": _number(integer=True, at_least=0),
        "save_every": _number(integer=True, at_least=1),
        "OSEM_n_subsets": _number(integer=True, at_least=1),
        "batch_size": _number(integer=True, at_least=1), "gamma": _number(above=0),
        "proj_impl": _text(choices=("matmul", "eager")),
        "cone_thickness": _text(choices=("arm", "par")),
        "n_sigma": _number(above=0, null=True), "width_factor": _number(above=0, null=True),
        "maximum_cone_thickness": _number(above=0, null=True),
        "voxel_integration": _flag(null=True),
        "arm_sigma_scale": _number(above=0, null=True),
        "energy_kernel": _text(), "fixed_arm_sigma_deg": _number(at_least=0),
        "use_attenuation": _flag(null=True), "use_sensitivity": _flag(null=True),
        "sensitivity_file": _text(null=True), "save_dir": _text(),
        "save_file": _text(null=True), "tv": _flag(null=True),
        "alpha_tv": _number(at_least=0), "n_tv_iter": _number(integer=True, at_least=0),
        "penalty": _penalty, "beta": _number(at_least=0),
        "penalty_gamma": _number(at_least=0), "penalty_epsilon": _number(at_least=0),
        "penalty_relax": _number(at_least=0), "penalty_precond": _flag(null=True)},
    "lm_algo.forward_model": {
        "cos_power": _number(integer=True, at_least=0),
        "rho_power": _number(integer=True, at_least=0),
        "first_hit_attenuation": _flag()},
    "lm_algo.background": {
        "enabled": _flag(null=True), "mode": _text(choices=("fraction", "ml")),
        "fraction": _number(above=0, below=1),
        "warmup_iters": _number(integer=True, at_least=0),
        "S0": _number(above=0, null=True),
        "shape": _text(choices=("const", "kernel_peak", "mix_k_wide")),
        "gamma_scale": _number(at_least=0), "max_ratio": _number(at_least=1)},
    "resolutions": {
        "sigma_E_keV": _number(at_least=0), "sigma_DOI_mm": _number(at_least=0),
        "sigma_planar_mm": _number(at_least=0), "doppler_C_LSO": _number(at_least=0)},
}

# Blocks with an `enabled` key, and whether they are on without it. Of a block
# that is switched off nothing else is read, so nothing else is checked.
_ENABLED_BY_DEFAULT = {"sensitivity.second_hit": True, "lm_algo.background": False}

# Sections that may be left empty (`key:` with nothing after it).
_MAY_BE_NULL = {"sensitivity", "sensitivity.lattice", "sensitivity.second_hit",
                "lm_algo.background", "resolutions"}


def _check_section(node, section: str, where: str, path: str) -> None:
    if node is None and section in _MAY_BE_NULL:
        return
    if not isinstance(node, dict):
        raise ConfigError(f"{where}: {path} must be a mapping, got {node!r}")
    rules = _RULES[section]
    if section in _ENABLED_BY_DEFAULT:
        enabled = node.get("enabled", _ENABLED_BY_DEFAULT[section])
        if "enabled" in node:
            rules["enabled"](enabled, where, f"{path}.enabled")
        if not enabled:
            return
    for key in node:
        if key in rules:
            node[key] = rules[key](node[key], where, f"{path}.{key}")


def check_values(config: dict, where) -> None:
    """Check type and range of every key of ``config`` that is present."""
    where = str(where)
    for section in _RULES:
        name, _, child = section.partition(".")
        node = config.get(name)
        if node is None:
            continue
        if not child:
            _check_section(node, section, where, section)
            continue
        if not isinstance(node, dict):
            continue  # reported with the section itself
        if child == "position_N":
            for key in node:
                if str(key).startswith("position_"):
                    _check_section(node[key], section, where, f"{name}.{key}")
        elif child in node:
            _check_section(node[child], section, where, section)

    data = config.get("data")
    if data is not None and "E0" not in data:
        raise ConfigError(f"{where}: missing key(s): data.E0")

    algo = config.get("lm_algo") or {}
    if "forward_model" in algo:
        keys = ("cos_power", "rho_power", "first_hit_attenuation")
        given = algo["forward_model"]
        if not isinstance(given, dict):
            raise ConfigError(
                f"{where}: lm_algo.forward_model must be a mapping with the keys "
                f"{', '.join(keys)}, got {given!r}")
        missing = [f"lm_algo.forward_model.{k}" for k in keys if k not in given]
        if missing:
            raise ConfigError(f"{where}: missing key(s): {', '.join(missing)}")


def subset_counts(algo: dict) -> list[int]:
    """The numbers of subsets of the iterations first_iter to last_iter, in order.

    An entry of the schedule that the run never reaches does not count.
    """
    schedule = algo.get("OSEM_subset_schedule")
    if schedule is None:
        return [algo["OSEM_n_subsets"]]
    schedule = sorted(schedule, key=lambda entry: entry[0])
    first, last = algo["first_iter"], algo["last_iter"]
    changes = [first] + sorted({it for it, _ in schedule if first < it <= last})
    return [next(n for it, n in reversed(schedule) if i >= it) for i in changes]


def _check_schedule(algo: dict, where: str) -> None:
    schedule = algo.get("OSEM_subset_schedule")
    if schedule is None:
        return
    key = "lm_algo.OSEM_subset_schedule"
    error = ConfigError(
        f"{where}: {key} must be a list of [first iteration, number of subsets] pairs, "
        f"got {schedule!r}")
    if not isinstance(schedule, list) or not schedule:
        raise error
    pairs = []
    for entry in schedule:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise error
        pairs.append([_number(integer=True, at_least=0)(entry[0], where, key),
                      _number(integer=True, at_least=1)(entry[1], where, key)])
    algo["OSEM_subset_schedule"] = pairs
    if min(it for it, _ in pairs) > algo["first_iter"]:
        raise ConfigError(
            f"{where}: {key} has no entry for iteration {algo['first_iter']} "
            "(lm_algo.first_iter)")


def _check_writable(save_dir, where: str) -> None:
    """The directory of the sensitivity exists or can be made, without making it."""
    path = Path(save_dir).absolute()
    while not path.exists():
        path = path.parent
    if not path.is_dir() or not os.access(path, os.W_OK):
        raise ConfigError(
            f"{where}: sensitivity.save_dir {str(save_dir)!r} is not a directory that "
            "can be written to")


def _check_input_files(config: dict, where: str, sensitivity_only: bool) -> None:
    """Refuse a directory where a file is to be read."""
    algo = config["lm_algo"]
    keys = [("data", "doppler_calib"), ("sensitivity", "doppler_calib"),
            ("sensitivity", "selection_eff")]
    if not sensitivity_only:
        keys.append(("data", "file_name"))
        if algo.get("use_sensitivity"):
            keys.append(("lm_algo", "sensitivity_file"))
    for section, key in keys:
        value = (config.get(section) or {}).get(key)
        # "single_gauss" is a word that data.doppler_calib takes, not a path
        if value and str(value).strip().lower() != "single_gauss" and Path(value).is_dir():
            raise ConfigError(
                f"{where}: {section}.{key} {str(value)!r} is a directory, not a file")


def check_config(config: dict, config_path, sensitivity_only: bool) -> None:
    """Refuse a configuration that the run could not finish with."""
    where = str(config_path)
    missing = []

    def need(node, path, *keys):
        for key in keys:
            if key not in node:
                missing.append(f"{path}{key}")

    def fail():
        if missing:
            raise ConfigError(f"{where}: missing key(s): {', '.join(missing)}")

    needed = ["log_dir", "data", "volume", "lm_algo"]
    if sensitivity_only:
        needed.append("sensitivity")
    missing += [key for key in needed if config.get(key) is None]
    fail()
    _text()(config["log_dir"], where, "log_dir")
    check_values(config, where)

    data, volume, algo = config["data"], config["volume"], config["lm_algo"]
    sens = config.get("sensitivity") or {}
    refuse_E1_min(sens)  # says which key to use, so before any missing one
    need(data, "data.", "E0")
    need(volume, "volume.", "volume_dimensions", "n_voxels", "volume_centre")

    cameras = config.get("cameras")
    if cameras is not None:
        need(cameras, "cameras.", "n_cameras", "common_attributes")
        fail()
        common = cameras["common_attributes"]
        if not isinstance(common, dict):
            raise ConfigError(
                f"{where}: cameras.common_attributes must be a mapping, got {common!r}")
        need(common, "cameras.common_attributes.", "material", "size", "frame_origin")
        sens_model = (config.get("sensitivity") or {}).get(
            "sensitivity_model", "crystal_lattice")
        if sensitivity_only and sens_model == "crystal_lattice":
            need(common, "cameras.common_attributes.",
                 "crystal_pitch_mm", "n_crystals_per_submodule")
        for k in range(cameras["n_cameras"]):
            name = f"position_{k}"
            if name in cameras:
                need(cameras[name], f"cameras.{name}.", "Ox", "Oy", "Oz", "center")
            else:
                missing.append(f"cameras.{name}")

    need(algo, "lm_algo.", "cone_thickness")
    if algo.get("cone_thickness") == "par":
        need(algo, "lm_algo.", "width_factor", "n_sigma")

    model = sens.get("sensitivity_model", "crystal_lattice")
    if sensitivity_only:
        need(sens, "sensitivity.", "file_name", "save_dir")
        if model not in SENSITIVITY_MODELS:
            raise ConfigError(
                f"{where}: sensitivity.sensitivity_model must be one of "
                f"{', '.join(SENSITIVITY_MODELS)}, got {model!r}")
        if model == "crystal_lattice":
            need(sens, "sensitivity.", "sub_E")
            need(algo, "lm_algo.", "batch_size")
        else:
            need(sens, "sensitivity.", "sub_N", "include_attenuation")
    else:
        need(data, "data.", "file_name", "n_events", "max_ARM_sigma")
        # with n_best the events are not cut on sigma_arm
        if ("max_ARM_sigma" in data and data["max_ARM_sigma"] is None
                and not data.get("n_best")):
            raise ConfigError(f"{where}: data.max_ARM_sigma must be a number, got None")
        need(algo, "lm_algo.", "first_iter", "last_iter", "save_every", "batch_size",
             "use_sensitivity", "save_dir")
        if algo.get("OSEM_subset_schedule") is None:
            need(algo, "lm_algo.", "OSEM_n_subsets")
        if algo.get("use_sensitivity") and not algo.get("sensitivity_file"):
            missing.append("lm_algo.sensitivity_file")
    fail()
    _check_input_files(config, where, sensitivity_only)

    # values that are allowed to be empty only where nothing reads them
    empty = (("width_factor", "n_sigma") if algo["cone_thickness"] == "par"
             else ("maximum_cone_thickness", "arm_sigma_scale"))
    for key in empty:
        if key in algo and algo[key] is None:
            raise ConfigError(f"{where}: lm_algo.{key} must be a number, got None")

    if sensitivity_only:
        _check_writable(sens["save_dir"], where)
        name = sens["file_name"]
        if name is not None and (Path(sens["save_dir"]) / name).is_dir():
            raise ConfigError(
                f"{where}: sensitivity.file_name {name!r} is a directory in save_dir")
        return

    if algo["last_iter"] < algo["first_iter"]:
        raise ConfigError(
            f"{where}: lm_algo.last_iter must be at least lm_algo.first_iter "
            f"({algo['first_iter']}), got {algo['last_iter']}")
    _check_schedule(algo, where)

    if algo.get("tv") and not algo.get("alpha_tv"):
        raise ConfigError(
            f"{where}: lm_algo.alpha_tv must be larger than 0 with lm_algo.tv: true "
            "(with 0, the default, the total variation step changes nothing)")

    algorithm = str(algo.get("algorithm", "osem")).lower()
    if algorithm not in ("osem", "mlem"):
        raise ConfigError(
            f"{where}: lm_algo.algorithm must be osem or mlem, got {algo['algorithm']!r}")
    if algorithm == "mlem" and max(subset_counts(algo)) > 1:
        raise ConfigError(
            f"{where}: lm_algo.algorithm mlem is OSEM with 1 subset, got "
            f"{max(subset_counts(algo))} subsets: set OSEM_n_subsets to 1 or "
            "algorithm to osem")

    background = algo.get("background") or {}
    if (background.get("enabled") and background.get("mode") == "ml"
            and background.get("S0") is None):
        raise ConfigError(f"{where}: missing key(s): lm_algo.background.S0 (mode: ml)")
