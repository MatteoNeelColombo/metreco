"""Sinogram configuration."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

from metreco.common.geometry.constants import DEFAULT_CONFIG, ScannerConfig
from metreco.common.io.yaml_config import check_keys, load_yaml_mapping, typed_value
from metreco.errors import ConfigError


@dataclass
class SinogramConfig:
    """Parameters for 3D-PET sinogram construction (LOR / projection space).

    All bin edges are uniform. A bin includes its lower edge; the last bin of an
    axis includes its upper edge too. Events outside the range are not counted.
    """

    # Input
    listmode_path: str = ""

    # Output
    output_path: str = ""

    # Binning — radial axis (signed, mm)
    n_r: int = 100
    r_min_mm: float = -40.0
    r_max_mm: float = +40.0

    # Binning — angular axis (rad, in [0, π))
    n_phi: int = 64
    # phi range is fixed [0, π) by convention (LOR is undirected)

    # Binning — axial midpoint (mm)
    n_z: int = 16
    z_min_mm: float = -12.8
    z_max_mm: float = +12.8

    # Binning — ring difference dz = z2 - z1 (mm, signed)
    n_dz: int = 32
    dz_min_mm: float = -25.6
    dz_max_mm: float = +25.6

    # DOI policy
    use_doi: bool = True
    interaction_depth_mm: float = 10.0  # used when use_doi = False

    # Scanner geometry: it must be that of the listmode
    n_sectors: int = DEFAULT_CONFIG.n_sectors
    scanner_radius_mm: float = DEFAULT_CONFIG.scanner_radius_mm
    crystals_per_sector_trans: int = DEFAULT_CONFIG.crystals_per_sector_trans
    crystals_per_sector_axial: int = DEFAULT_CONFIG.crystals_per_sector_axial
    crystal_thickness_mm: float = DEFAULT_CONFIG.crystal_thickness_mm
    crystal_pitch_trans_mm: float = DEFAULT_CONFIG.crystal_pitch_trans_mm
    crystal_pitch_axial_mm: float = DEFAULT_CONFIG.crystal_pitch_axial_mm

    def __post_init__(self):
        for name in ("n_r", "n_phi", "n_z", "n_dz", "n_sectors", "scanner_radius_mm",
                     "crystals_per_sector_trans", "crystals_per_sector_axial",
                     "crystal_thickness_mm", "crystal_pitch_trans_mm",
                     "crystal_pitch_axial_mm"):
            if not getattr(self, name) > 0:
                raise ConfigError(f"{name} must be positive, got {getattr(self, name)!r}")
        if not self.interaction_depth_mm >= 0:
            raise ConfigError("interaction_depth_mm must not be negative, "
                              f"got {self.interaction_depth_mm!r}")
        for axis in ("r", "z", "dz"):
            low, high = getattr(self, f"{axis}_min_mm"), getattr(self, f"{axis}_max_mm")
            if not low < high:
                raise ConfigError(f"{axis}_min_mm must be below {axis}_max_mm, "
                                  f"got {low!r} and {high!r}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SinogramConfig":
        raw = load_yaml_mapping(path)
        check_keys(raw, {f.name for f in fields(cls)}, str(path))
        values = {f.name: typed_value(f, raw[f.name], str(path))
                  for f in fields(cls) if f.name in raw}
        try:
            return cls(**values)
        except ConfigError as error:
            raise ConfigError(f"{path}: {error}") from None

    def scanner(self) -> ScannerConfig:
        return ScannerConfig(
            n_sectors=self.n_sectors,
            scanner_radius_mm=self.scanner_radius_mm,
            crystals_per_sector_trans=self.crystals_per_sector_trans,
            crystals_per_sector_axial=self.crystals_per_sector_axial,
            crystal_thickness_mm=self.crystal_thickness_mm,
            crystal_pitch_trans_mm=self.crystal_pitch_trans_mm,
            crystal_pitch_axial_mm=self.crystal_pitch_axial_mm,
        )

    def bin_edges(self) -> dict[str, "np.ndarray"]:
        import numpy as np
        return {
            "r":   np.linspace(self.r_min_mm,  self.r_max_mm,  self.n_r   + 1),
            "phi": np.linspace(0.0, np.pi, self.n_phi + 1),
            "z":   np.linspace(self.z_min_mm,  self.z_max_mm,  self.n_z   + 1),
            "dz":  np.linspace(self.dz_min_mm, self.dz_max_mm, self.n_dz  + 1),
        }
