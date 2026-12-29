"""Physical constants and scanner configuration of the MET PET scanner."""

from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class ScannerConfig:
    """Configuration for the cylindrical LYSO PET scanner prototype.

    All lengths are in millimeters.
    """

    # Scanner layout
    n_sectors: int = 12
    scanner_radius_mm: float = 110.0  # head centres; front face at radius - thickness/2

    # Crystal grid per sector (2×2 submodules of 16×16 crystals each)
    crystals_per_sector_trans: int = 32
    crystals_per_sector_axial: int = 32

    # Module dimensions (mm) — physical box size of one head
    module_size_trans_mm: float = 51.13
    module_size_axial_mm: float = 51.13
    crystal_thickness_mm: float = 20.0  # depth along radial direction

    # Crystal dimensions (mm)
    crystal_size_trans_mm: float = 1.53
    crystal_size_axial_mm: float = 1.53
    crystal_pitch_trans_mm: float = 1.6  # repeat vector, uniform across submodules
    crystal_pitch_axial_mm: float = 1.6

    # Submodule layout (2×2 per module)
    n_submodules_trans: int = 2
    n_submodules_axial: int = 2
    crystals_per_submodule_trans: int = 16
    crystals_per_submodule_axial: int = 16

    # SiPM grid inside a submodule. With the default 16×16 crystals_per_submodule
    # and 2×2 crystals_per_sipm, a submodule has 8×8 SiPMs.
    crystals_per_sipm_trans: int = 2
    crystals_per_sipm_axial: int = 2

    # DOI discretization
    n_doi_bins: int = 5

    # Derived quantities
    @property
    def sector_angle_rad(self) -> float:
        return 2.0 * np.pi / self.n_sectors

    @property
    def crystals_per_sector(self) -> int:
        return self.crystals_per_sector_trans * self.crystals_per_sector_axial

    @property
    def n_crystals(self) -> int:
        return self.n_sectors * self.crystals_per_sector

    @property
    def doi_bin_edges_mm(self) -> np.ndarray:
        """Edges for DOI binning, from front face (0) to back (thickness)."""
        return np.linspace(0.0, self.crystal_thickness_mm, self.n_doi_bins + 1)

    @property
    def doi_bin_centers_mm(self) -> np.ndarray:
        """Center depth of each DOI bin from the front face."""
        edges = self.doi_bin_edges_mm
        return 0.5 * (edges[:-1] + edges[1:])


DEFAULT_CONFIG = ScannerConfig()
