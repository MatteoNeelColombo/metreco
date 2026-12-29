"""3D-PET sinogram building from listmode events.

Sinogram axes (LOR / projection space, fully decoupled from the image grid):

- r   : signed perpendicular distance from z-axis to LOR (mm)
- phi : LOR projection angle, mod π (rad)
- z   : axial midpoint of the LOR (mm)
- dz  : ring difference, signed axial separation between crystal_2 and crystal_1 (mm)

Public API:

- :class:`SinogramConfig`       — binning / DOI policy / scanner geometry
- :func:`events_to_sino_coords` — events → (r, φ, z, dz) vectorized
- :func:`build_sinogram`        — events → 4-D histogram
- :func:`save_sinogram`, :func:`load_sinogram` — HDF5 I/O
"""

from metreco.pet.sinogram.config import SinogramConfig
from metreco.pet.sinogram.coords import events_to_sino_coords
from metreco.pet.sinogram.builder import build_sinogram
from metreco.pet.sinogram.io import save_sinogram, load_sinogram

__all__ = [
    "SinogramConfig",
    "events_to_sino_coords",
    "build_sinogram",
    "save_sinogram",
    "load_sinogram",
]
