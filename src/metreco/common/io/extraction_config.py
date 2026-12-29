"""Schema of the extraction config.

An extraction is described by one YAML file with EVERY parameter explicit. An
incomplete file is refused rather than completed with defaults: a parameter that
is not in the file has not been decided by anyone, and the outputs record the
file as the description of how they were made.

The boundary with the reconstruction: the noise, the definition of an event and
the policies are set here. Analysis cuts (minimum distance between the two
vertices, limits on E1) are reconstruction parameters, applied before
``data.n_events`` is honoured, so that changing them needs no new extraction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

from metreco.common.geometry.constants import ScannerConfig
from metreco.common.io.yaml_config import as_number
from metreco.common.io.coincidence_processor import (
    CoincidenceConfig,
    photopeak_window_keV,
)

SECTIONS = {
    "io": ("raw_dir", "pet_out", "cx_out"),
    "scanner": ("n_sectors", "scanner_radius_mm"),
    "noise": ("energy_resolution", "sc_blur_law", "sc_energy_sigma_keV",
              "cluster_energy_sigma_keV", "timing_resolution_ns",
              "doi_fwhm_sc_mm", "doi_fwhm_cluster_mm", "seed"),
    "event": ("coincidence_window_ns", "min_energy_keV", "E_i_keV",
              "photopeak_halfwidth", "min_sector_gap",
              "only_two_crystals_in_submodule"),
    "policy": ("doi_out_of_crystal", "cx_vertex_order_accuracy", "ic_method",
               "ic_accuracy", "include_double_ic"),
}
TOP_LEVEL = ("name", "outputs", "io", "scanner", "noise", "event", "policy",
             "advanced")
OUTPUTS = ("pet", "cx")

_INTEGER_KEYS = ("n_sectors", "seed", "min_sector_gap")
_FLOAT_KEYS = (
    "scanner_radius_mm", "energy_resolution", "sc_energy_sigma_keV",
    "cluster_energy_sigma_keV", "timing_resolution_ns", "doi_fwhm_sc_mm",
    "doi_fwhm_cluster_mm", "coincidence_window_ns", "min_energy_keV",
    "E_i_keV", "photopeak_halfwidth", "ic_accuracy",
    "cx_vertex_order_accuracy")

# Lowest accepted value of the numeric keys that have only that limit.
_MINIMUM = {
    "n_sectors": 1, "seed": 0, "min_sector_gap": 0, "sc_energy_sigma_keV": 0,
    "cluster_energy_sigma_keV": 0, "timing_resolution_ns": 0, "doi_fwhm_sc_mm": 0,
    "doi_fwhm_cluster_mm": 0, "coincidence_window_ns": 0, "min_energy_keV": 0,
}
# Keys that are a fraction, with an example for the message.
_FRACTIONS = {
    "energy_resolution": "0.12 for 12 %", "photopeak_halfwidth": "0.15 for 15 %",
    "ic_accuracy": "0.65 for 65 %", "cx_vertex_order_accuracy": "1.0 for 100 %",
}
_POSITIVE = ("scanner_radius_mm", "E_i_keV")

# The values each string key accepts: those that
# metreco.common.io.coincidence_processor acts on.
CHOICES = {
    "noise.sc_blur_law": ("fixed", "inverse_square", "gate_inverse_square"),
    "policy.doi_out_of_crystal": ("drop", "clip", "truncate"),
    "policy.ic_method": ("probabilistic", "centroid", "sc_only"),
}
# Switches. A quoted "false" would count as true, so text is refused.
_BOOLEAN_KEYS = (
    "only_two_crystals_in_submodule", "include_double_ic", "cx_legacy_strict",
    "cx_truth_vertices")

# Keys that belong to the RECONSTRUCTION config, refused with a message that
# says where they go.
RECO_ONLY = {
    "compton_e1_window_keV": "data.E1_min and data.E1_max",
    "compton_min_distance_mm": "data.d_min",
    "min_distance_mm": "data.d_min",
}

# YAML names that differ from the field of CoincidenceConfig.
_EVENT_ALIASES = {"only_two_crystals_in_submodule":
                  "cx_only_two_crystals_in_submodule"}
_POLICY_ALIASES = {"cx_vertex_order_accuracy": "cx_order_accuracy"}


class ExtractionConfigError(ValueError):
    """The config is not a runnable extraction. The message names the key."""


class _TrackedDict(dict):
    """A dict that remembers which keys were actually read via ``[]``.

    Used to catch drift between ``SECTIONS`` and the ``kwargs`` mapping built
    from ``event``/``noise``/``policy`` below: if a key is added to
    ``SECTIONS`` (so it becomes required and validated) but the code that
    builds ``kwargs`` is never updated to read it, that key would otherwise
    silently fall back to whatever default ``CoincidenceConfig`` happens to
    have — the exact failure mode this module exists to prevent. Tracking
    actual reads (rather than hand-maintaining a second "consumed" key list)
    means there is nothing else to keep in sync.
    """

    def __init__(self, data):
        super().__init__(data)
        self.read_keys: set[str] = set()

    def __getitem__(self, key):
        self.read_keys.add(key)
        return super().__getitem__(key)


@dataclass(frozen=True)
class ExtractionConfig:
    name: str
    outputs: tuple[str, ...]
    raw_dir: Path
    pet_out: Path | None
    cx_out: Path | None
    scanner: ScannerConfig
    coincidence: CoincidenceConfig
    advanced: dict
    provenance: dict


def _check_keys(section: str, got: dict, expected: tuple[str, ...],
                optional: tuple[str, ...] = ()) -> None:
    if not isinstance(got, dict):
        raise ExtractionConfigError(
            f"{section} must be a mapping of keys to values, got {got!r}")
    for key in got:
        if key in RECO_ONLY:
            raise ExtractionConfigError(
                f"{section}.{key} is a reconstruction parameter, not an "
                f"extraction one: set {RECO_ONLY[key]} in the reconstruction "
                f"config. The listmode keeps all events and the cut is applied "
                f"when it is loaded.")
        if key not in expected:
            raise ExtractionConfigError(
                f"unknown key {section}.{key}. Known: {sorted(expected)}")
    for key in expected:
        if key not in got and key not in optional:
            raise ExtractionConfigError(f"missing key {section}.{key}")


def _numbers(section: str, values: dict, where: str) -> dict:
    """A copy of ``values`` with every numeric key converted to a number and
    checked against its range."""
    numbers = {
        key: as_number(value, where, f"{section}.{key}",
                       integer=key in _INTEGER_KEYS)
        if key in _INTEGER_KEYS or key in _FLOAT_KEYS else value
        for key, value in values.items()
    }
    for key, value in numbers.items():
        name = f"{section}.{key}"
        if key in _FRACTIONS and not 0 <= value <= 1:
            raise ExtractionConfigError(
                f"{name} must be between 0 and 1 (a fraction, {_FRACTIONS[key]}), "
                f"got {value!r}")
        if key in _POSITIVE and not value > 0:
            raise ExtractionConfigError(f"{name} must be positive, got {value!r}")
        if key in _MINIMUM and not value >= _MINIMUM[key]:
            raise ExtractionConfigError(
                f"{name} must be at least {_MINIMUM[key]}, got {value!r}")
    return numbers


def _check_values(section: str, values: dict) -> None:
    """Refuse a value that the processing would not understand."""
    for key, value in values.items():
        name = f"{section}.{key}"
        if name in CHOICES and value not in CHOICES[name]:
            raise ExtractionConfigError(
                f"{name}: unknown value {value!r}; accepted: "
                f"{', '.join(CHOICES[name])}")
        if key in _BOOLEAN_KEYS and isinstance(value, (str, list, dict)):
            raise ExtractionConfigError(
                f"{name} must be true or false, got {value!r}")


def load_extraction_config(path: str | Path) -> ExtractionConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ExtractionConfigError(f"{path}: not a YAML mapping")

    _check_keys("", raw, TOP_LEVEL)

    outputs = raw["outputs"]
    if not isinstance(outputs, list) or not outputs:
        raise ExtractionConfigError(
            "outputs must be a non-empty list drawn from ('pet', 'cx')")
    for o in outputs:
        if o not in OUTPUTS:
            raise ExtractionConfigError(
                f"outputs: {o!r} is not one of {OUTPUTS}")

    # io.pet_out is needed only if PET is written, io.cx_out likewise.
    io_optional = tuple(
        k for k, o in (("pet_out", "pet"), ("cx_out", "cx")) if o not in outputs)
    _check_keys("io", raw["io"], SECTIONS["io"], optional=io_optional)
    for section in ("scanner", "noise", "event", "policy"):
        _check_keys(section, raw[section], SECTIONS[section])

    for key in ("raw_dir", "pet_out", "cx_out"):
        if key not in io_optional and not isinstance(raw["io"][key], str):
            raise ExtractionConfigError(
                f"io.{key} must be a path, got {raw['io'][key]!r}")

    advanced = {} if raw["advanced"] is None else raw["advanced"]
    digitizer_fields = tuple(f.name for f in fields(CoincidenceConfig))
    # Every digitizer field is a legal advanced override, but none is required:
    # advanced is a set of extra overrides on top of the base mapping below, not
    # a second copy of it.
    _check_keys("advanced", advanced, digitizer_fields, optional=digitizer_fields)
    for section, values in (("noise", raw["noise"]), ("event", raw["event"]),
                            ("policy", raw["policy"]), ("advanced", advanced)):
        _check_values(section, values)

    ev = _TrackedDict(_numbers("event", raw["event"], str(path)))
    no = _TrackedDict(_numbers("noise", raw["noise"], str(path)))
    po = _TrackedDict(_numbers("policy", raw["policy"], str(path)))
    kwargs = {
        "energy_window_keV": photopeak_window_keV(
            ev["E_i_keV"], ev["photopeak_halfwidth"]),
        "min_energy_keV": ev["min_energy_keV"],
        "E_i_keV": ev["E_i_keV"],
        "coincidence_window_ns": ev["coincidence_window_ns"],
        "min_sector_gap": ev["min_sector_gap"],
        "energy_resolution": no["energy_resolution"],
        "sc_blur_law": no["sc_blur_law"],
        "sc_energy_sigma_keV": no["sc_energy_sigma_keV"],
        "cluster_energy_sigma_keV": no["cluster_energy_sigma_keV"],
        "timing_resolution_ns": no["timing_resolution_ns"],
        "doi_fwhm_sc_mm": no["doi_fwhm_sc_mm"],
        "doi_fwhm_cluster_mm": no["doi_fwhm_cluster_mm"],
        "seed": no["seed"],
        "doi_out_of_crystal": po["doi_out_of_crystal"],
        "ic_method": po["ic_method"],
        "ic_accuracy": po["ic_accuracy"],
        "include_double_ic": po["include_double_ic"],
    }
    kwargs[_EVENT_ALIASES["only_two_crystals_in_submodule"]] = \
        ev["only_two_crystals_in_submodule"]
    kwargs[_POLICY_ALIASES["cx_vertex_order_accuracy"]] = \
        po["cx_vertex_order_accuracy"]

    # Drift guard: every key SECTIONS declares for these three sections must
    # have actually been read while building kwargs above, or it would land
    # in the config file (required + validated) and then be silently
    # dropped, never reaching CoincidenceConfig at all.
    for section_name, tracked in (("event", ev), ("noise", no), ("policy", po)):
        for key in tracked:
            if key not in tracked.read_keys:
                raise ExtractionConfigError(
                    f"internal: {section_name}.{key} is declared in SECTIONS "
                    f"but load_extraction_config never reads it while "
                    f"building CoincidenceConfig kwargs — SECTIONS and the "
                    f"kwargs mapping have drifted apart")

    # Which section owns each kwargs key, so an `advanced` override that
    # collides with one can name where the value it would silently beat comes
    # from — see the conflict check right below.
    field_owner = {
        "energy_window_keV": "event", "min_energy_keV": "event",
        "E_i_keV": "event", "coincidence_window_ns": "event",
        "min_sector_gap": "event",
        _EVENT_ALIASES["only_two_crystals_in_submodule"]: "event",
        "energy_resolution": "noise", "sc_blur_law": "noise",
        "sc_energy_sigma_keV": "noise", "cluster_energy_sigma_keV": "noise",
        "timing_resolution_ns": "noise", "doi_fwhm_sc_mm": "noise",
        "doi_fwhm_cluster_mm": "noise", "seed": "noise",
        "doi_out_of_crystal": "policy", "ic_method": "policy",
        "ic_accuracy": "policy", "include_double_ic": "policy",
        _POLICY_ALIASES["cx_vertex_order_accuracy"]: "policy",
    }
    if set(field_owner) != set(kwargs):
        raise ExtractionConfigError(
            "internal: field_owner and the kwargs mapping have drifted "
            f"apart ({set(kwargs) ^ set(field_owner)})")

    # advanced is for diagnostic switches that have no section
    # (cx_legacy_strict, cx_truth_vertices). A key that a section
    # already sets must not silently win via kwargs.update below — both
    # values would sit archived in the same file with nothing recording
    # which one actually applied.
    for key in advanced:
        if key in field_owner:
            raise ExtractionConfigError(
                f"advanced.{key} would silently override "
                f"{field_owner[key]}.{key} ({kwargs[key]!r}): remove "
                f"advanced.{key} or the {field_owner[key]} key it collides "
                f"with, an advanced override must not beat a section key")

    kwargs.update(advanced)

    from metreco import __version__ as metreco_version

    coincidence = CoincidenceConfig(**kwargs)

    return ExtractionConfig(
        name=raw["name"],
        outputs=tuple(outputs),
        raw_dir=Path(raw["io"]["raw_dir"]),
        pet_out=Path(raw["io"]["pet_out"]) if "pet" in outputs else None,
        cx_out=Path(raw["io"]["cx_out"]) if "cx" in outputs else None,
        scanner=ScannerConfig(**_numbers("scanner", raw["scanner"], str(path))),
        coincidence=coincidence,
        advanced=dict(advanced),
        provenance={"extraction_config": raw,
                    "extraction_config_resolved": asdict(coincidence),
                    "extraction_config_path": str(path),
                    "metreco_version": metreco_version},
    )


def extraction_config_template() -> str:
    """A complete commented config: the reference for the starting values."""
    return '''\
name: my_extraction

outputs: [pet, cx]                 # [pet], [cx] or both

io:
  raw_dir: data/raw/sim/my_sim
  pet_out: data/pet/listmodes/sim/my_extraction
  cx_out:  data/compton/listmodes/sim/my_extraction

scanner:
  n_sectors: 12
  scanner_radius_mm: 110.0

noise:
  energy_resolution: 0.12          # FWHM at 511 keV, isolated singles
  sc_blur_law: fixed               # how energy_resolution becomes the sigma of an isolated
                                    # single: fixed (same sigma at every energy) |
                                    # inverse_square (sigma grows as sqrt(511 keV / E); this
                                    # is NOT GATE's law) | gate_inverse_square (GATE's
                                    # InverseSquare: sigma grows as sqrt(E / 511 keV))
  sc_energy_sigma_keV: 0.0         # flat sigma (keV) for sc_blur_law: fixed; 0 = derived
                                    # from energy_resolution at 511 keV
  cluster_energy_sigma_keV: 12.0   # flat sigma (keV) of every single read together with
                                    # another one in the same submodule and time bunch;
                                    # 0 = no noise on these singles
  timing_resolution_ns: 0.200      # FWHM
  doi_fwhm_sc_mm: 3.0              # FWHM of the depth of an isolated single (alone in its
                                    # submodule in its time bunch): SC events, the lone
                                    # partner of an IC event, IC pairs split across two
                                    # submodules
  doi_fwhm_cluster_mm: 3.0         # FWHM of the depth of a single read together with
                                    # another one in the same submodule: IC and double IC
                                    # pairs within one submodule, CX vertices
  seed: 42

event:                             # what IS an event, not which events to keep
  coincidence_window_ns: 1.5
  min_energy_keV: 50.0
  E_i_keV: 511.0
  photopeak_halfwidth: 0.15        # window on the energy of each photon (one single, or
                                    # the sum of the two deposits of an IC or CX pair):
                                    # E_i_keV * (1 -/+ this) -> [434.35, 587.65] keV
  min_sector_gap: 2
  only_two_crystals_in_submodule: true   # CX: no third deposit in the submodule

policy:
  doi_out_of_crystal: drop         # measured depth outside the crystal: drop (as a
                                    # detector would) | clip (piles up on the faces) |
                                    # truncate (Gaussian truncated to the crystal)
  cx_vertex_order_accuracy: 1.0    # probability that V1/V2 follow the true times; 1.0 =
                                    # physical ordering
  ic_method: probabilistic         # probabilistic | centroid | sc_only
  ic_accuracy: 0.65                # probability of picking the first crystal of an IC pair
  include_double_ic: true

# Analysis cuts do NOT go here: the minimum distance between V1 and V2 and the limits
# on E1 are data.d_min, data.E1_min and data.E1_max of the reconstruction config,
# applied before data.n_events.
advanced: {}
'''
