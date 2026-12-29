"""GATE detector-ID and depth-of-interaction (DOI) conversions.

GATE cubicArray ID convention (nX=1):
    ID = iy * nZ + iz

Submodule (nY=2, nZ=2):
    sub_iz = submoduleID % 2   (axial)
    sub_iy = submoduleID // 2  (tangential)

Crystal (nY=16, nZ=16):
    cryst_iz = crystalID % 16  (axial)
    cryst_iy = crystalID // 16 (tangential)

Reconstruction crystal_id:
    trans  = sub_iy * 16 + cryst_iy   (0..31)
    axial  = sub_iz * 16 + cryst_iz   (0..31)
    crystal_id = rsectorID * 1024 + axial * 32 + trans

The mapping is hard-coded for the crystal layout of the default ScannerConfig
(2x2 submodules of 16x16 crystals per sector); other layouts are not supported.
"""

from __future__ import annotations

import numpy as np

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG


def gate_ids_to_crystal_id(
    rsector: np.ndarray,
    submodule: np.ndarray,
    crystal: np.ndarray,
) -> np.ndarray:
    """Map GATE detector IDs to flat crystal_id.

    Parameters
    ----------
    rsector : int array — rsectorID (0..11)
    submodule : int array — submoduleID (0..3)
    crystal : int array — crystalID (0..255)

    Returns
    -------
    crystal_id : int array (0..12287)
    """
    sub_iz = submodule % 2
    sub_iy = submodule // 2
    cryst_iz = crystal % 16
    cryst_iy = crystal // 16

    trans = sub_iy * 16 + cryst_iy
    axial = sub_iz * 16 + cryst_iz

    return rsector * 1024 + axial * 32 + trans


def parse_opengate_volume_id(volume_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse OpenGATE ``PreStepUniqueVolumeID`` strings.

    Format: ``"crystal_rep_{N}-{world}_{pet}_{head}_{module}_{submodule}_{crystal}"``
    Example: ``"crystal_rep_120-0_0_6_0_3_120"`` → head=6, submodule=3, crystal=120.

    Uses a string → crystal_id cache: there are only ~12k unique volume IDs
    (one per crystal) but millions of events, so caching gives ~1000× speedup.

    Returns
    -------
    rsector, submodule, crystal : int arrays
    """
    n = len(volume_ids)
    rsector = np.empty(n, dtype=np.int32)
    submodule = np.empty(n, dtype=np.int32)
    crystal = np.empty(n, dtype=np.int32)

    cache = {}
    for i in range(n):
        vid = volume_ids[i]
        if vid not in cache:
            after_dash = vid.split("-", 1)[1]
            parts = after_dash.split("_")
            cache[vid] = (int(parts[2]), int(parts[4]), int(parts[5]))
        r, s, c = cache[vid]
        rsector[i] = r
        submodule[i] = s
        crystal[i] = c

    return rsector, submodule, crystal


def compute_doi_mm(
    global_pos_x: np.ndarray,
    global_pos_y: np.ndarray,
    crystal_id: np.ndarray,
    config: ScannerConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Depth of interaction of GATE global hit positions.

    The depth is the projection of the position on the radial direction of its
    sector, measured from the front face (inner surface) of the crystal.
    Projecting on the sector radius (not on ``sqrt(x^2 + y^2)``) keeps the depth
    unbiased for crystals off the sector centre.

    Parameters
    ----------
    global_pos_x, global_pos_y : float arrays (mm)
    crystal_id : int array, gives the sector and so the radial direction
    config : ScannerConfig

    Returns
    -------
    doi_mm : float32 array, without noise or clipping.
    """
    sector = crystal_id // config.crystals_per_sector
    sector_angle = sector * config.sector_angle_rad

    radial_dist = global_pos_x * np.cos(sector_angle) + global_pos_y * np.sin(sector_angle)

    front_face_r = config.scanner_radius_mm - config.crystal_thickness_mm / 2.0
    doi = radial_dist - front_face_r
    return doi.astype(np.float32)
