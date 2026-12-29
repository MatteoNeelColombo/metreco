"""Reconstruction configuration."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

from metreco.common.io.yaml_config import check_keys, load_yaml_mapping, typed_value
from metreco.errors import ConfigError

# keys of a PET configuration that are not parameters of the reconstruction:
# the source (for the ground truth image) and the variants
EXTRA_KEYS = ("source_type", "source_kwargs", "variants")


def read_recon_yaml(path: str | Path, variant: str | None = None) -> dict:
    """The mapping of a PET configuration file, with ``variant`` applied.

    If the file has a top-level ``variants:`` mapping and ``variant`` is given,
    the matching entry is shallow-merged on top of the base. Raises
    ``ConfigError`` for an unknown variant or an unknown key.
    """
    raw = load_yaml_mapping(path)
    variants = raw.pop("variants", None) or {}
    where = str(path)
    if variant is not None:
        if not isinstance(variants, dict) or variant not in variants:
            available = ", ".join(sorted(map(str, variants))) or "(none defined)"
            raise ConfigError(f"{path}: no variant {variant!r}. Available: {available}")
        if not isinstance(variants[variant], dict):
            raise ConfigError(f"{path}: variant {variant!r} is not a mapping")
        raw.update(variants[variant])
        where = f"{path} (variant {variant})"
    known = {f.name for f in fields(ReconConfig)} | {"source_type", "source_kwargs"}
    check_keys(raw, known, where)
    return raw


@dataclass
class ReconConfig:
    """Parameters for OSEM listmode reconstruction."""

    # Input: a directory, all of whose .h5 files are read
    listmode_dir: str = ""
    n_files: int = 0  # only the first n files in name order; 0 = all

    # Image volume; the voxel size is fov_mm / image_shape
    fov_mm: list[float] = field(default_factory=lambda: [160.0, 160.0, 52.0])
    image_shape: list[int] = field(default_factory=lambda: [81, 81, 27])
    fov_radius_mm: float = 80.0  # radius of the cylindrical mask
    fov_half_height_mm: float = 0.0  # axial half height of the mask; 0 = no axial mask

    # Algorithm: "osem" or "bsrem"
    algorithm: str = "osem"
    n_iterations: int = 3
    n_subsets: int = 12

    # Prior, used by BSREM only
    prior: str = ""  # "relative_difference" or "" for none
    prior_strength: float = 0.005  # sets beta so that prior gradient ~ strength x sensitivity
    prior_beta: float = 0.0  # if > 0, use this beta and ignore prior_strength
    prior_gamma: float = 2.0  # edge preservation of the relative difference prior
    prior_delta: float = 1e-5

    # Depth of interaction (DOI), measured in mm from the front face of the crystal
    use_doi: bool = True
    n_doi_bins: int = 5  # depth bins of the sensitivity computation
    interaction_depth_mm: float = 10.0  # one depth for all events, when use_doi is false

    # Sensitivity computation. With use_doi, all pairs of depth bins enter with their
    # attenuation weights; false uses one depth (interaction_depth_mm) instead.
    sens_all_doi_bins: bool = True
    sens_doi_blur_fwhm_mm: float = 0.0  # DOI blur in the weights, FWHM in mm (0 = none)
    sens_doi_blur_policy: str = "drop"  # blurred depth outside the crystal: "drop" or "clip"

    # Sensitivity image used by the reconstruction: a file, or "uniform"
    sensitivity_path: str = ""
    # Sector gap of a pair: distance of the two sectors around the ring, at most
    # n_sectors // 2. Pairs below min_sector_gap are dropped from events and
    # sensitivity. max_sector_gap (0 = no limit) restricts the sensitivity only;
    # for opposite sectors only set min_sector_gap = n_sectors // 2.
    min_sector_gap: int = 2
    max_sector_gap: int = 0

    # Scanner geometry: the defaults are the 12-sector ring with 32 x 32 crystals
    # per sector
    n_sectors: int = 12
    scanner_radius_mm: float = 110.0  # to the middle of the crystals
    crystals_per_sector_trans: int = 32
    crystals_per_sector_axial: int = 32
    crystals_per_sipm_trans: int = 2
    crystals_per_sipm_axial: int = 2

    # Rings of SiPMs at the edge of each submodule that are switched off; their
    # crystals are left out of the sensitivity. 0 = all crystals are used.
    outer_sipm_layers: int = 0

    # Sigma of the Gaussian image-space PSF in mm; 0 = none
    psf_sigma_mm: float = 0.0

    # Several rays per pair, on an n x n grid over the crystal faces
    multiray: bool = False
    multiray_spacing_mm: float = 0.0  # 0 = crystal size / n
    multiray_n_per_side: int = 2

    # .npy with the expected random coincidences of every event ("" = no correction)
    randoms_path: str = ""

    device: str = "cuda"  # "auto", "cuda" or "cpu"
    chunk_size: int = 10_000_000  # LORs per projector call
    n_splits: int = 1  # accepted for old configurations; has no effect

    # Directory of this reconstruction, required by `metreco pet reconstruct`; a
    # previous run found there is replaced
    output_dir: str = ""
    # Save an image every so many iterations; the last one is always saved
    save_every: int = 1

    # Image to start from instead of a uniform one ("" = uniform)
    init_image_path: str = ""

    @property
    def voxel_size_mm(self) -> tuple[float, float, float]:
        """Voxel size, from the field of view and the image shape."""
        return tuple(f / n for f, n in zip(self.fov_mm, self.image_shape))

    def __post_init__(self):
        positive = ("n_iterations", "n_subsets", "chunk_size", "n_doi_bins", "save_every",
                    "multiray_n_per_side", "n_sectors", "scanner_radius_mm",
                    "crystals_per_sector_trans", "crystals_per_sector_axial",
                    "crystals_per_sipm_trans", "crystals_per_sipm_axial")
        not_negative = ("n_files", "psf_sigma_mm", "interaction_depth_mm", "fov_radius_mm",
                        "fov_half_height_mm", "min_sector_gap", "max_sector_gap",
                        "outer_sipm_layers", "multiray_spacing_mm", "sens_doi_blur_fwhm_mm")
        for name in positive:
            if not getattr(self, name) > 0:
                raise ConfigError(f"{name} must be positive, got {getattr(self, name)!r}")
        for name in not_negative:
            if not getattr(self, name) >= 0:
                raise ConfigError(f"{name} must not be negative, got {getattr(self, name)!r}")
        for name in ("fov_mm", "image_shape"):
            if not all(v > 0 for v in getattr(self, name)):
                raise ConfigError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.prior not in ("", "relative_difference"):
            raise ConfigError(f"unknown prior {self.prior!r}: choose relative_difference "
                              'or leave it empty')
        if str(self.algorithm).lower() not in ("osem", "bsrem"):
            raise ConfigError(f"unknown algorithm {self.algorithm!r}: choose osem or bsrem")
        if self.sens_doi_blur_policy not in ("drop", "clip"):
            raise ConfigError("sens_doi_blur_policy must be drop or clip, "
                              f"got {self.sens_doi_blur_policy!r}")

    @classmethod
    def from_yaml(cls, path: str | Path, variant: str | None = None) -> ReconConfig:
        """Load a configuration file (see :func:`read_recon_yaml`).

        Raises ``ConfigError`` for a value of the wrong type. Text that spells a
        number (YAML reads ``1e-3`` as text) is converted.
        """
        raw = read_recon_yaml(path, variant)
        where = str(path) if variant is None else f"{path} (variant {variant})"
        values = {f.name: typed_value(f, raw[f.name], where)
                  for f in fields(cls) if f.name in raw}
        try:
            return cls(**values)
        except ConfigError as error:
            raise ConfigError(f"{where}: {error}") from None
