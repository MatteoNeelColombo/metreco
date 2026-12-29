"""Convert crystal IDs to LOR endpoint coordinates for parallelproj."""

from __future__ import annotations

import numpy as np

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.common.geometry.scanner import build_crystal_positions


def build_endpoints(
    crystal_id_1: np.ndarray,
    crystal_id_2: np.ndarray,
    config: ScannerConfig = DEFAULT_CONFIG,
    interaction_depth_mm: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build LOR endpoint coordinates from crystal IDs, at one fixed depth.

    Parameters
    ----------
    crystal_id_1, crystal_id_2 : shape (N,)
        Global crystal indices for each coincidence.
    config : ScannerConfig
    interaction_depth_mm : float
        Interaction depth from the front face, along the module normal
        (the default, 10 mm, is the middle of a 20 mm crystal).

    Returns
    -------
    xstart, xend : np.ndarray, shape (N, 3), dtype float32
        World coordinates of LOR endpoints in mm.
    """
    front_pos = build_crystal_positions(config)
    N = len(crystal_id_1)

    sector_1 = crystal_id_1 // config.crystals_per_sector
    sector_2 = crystal_id_2 // config.crystals_per_sector
    angle_1 = sector_1 * config.sector_angle_rad
    angle_2 = sector_2 * config.sector_angle_rad

    rad_1 = np.stack([np.cos(angle_1), np.sin(angle_1), np.zeros(N)], axis=1)
    rad_2 = np.stack([np.cos(angle_2), np.sin(angle_2), np.zeros(N)], axis=1)

    xstart = (front_pos[crystal_id_1] + interaction_depth_mm * rad_1).astype(np.float32)
    xend = (front_pos[crystal_id_2] + interaction_depth_mm * rad_2).astype(np.float32)
    return xstart, xend


def build_endpoints_doi(
    crystal_id_1: np.ndarray,
    crystal_id_2: np.ndarray,
    doi_1_mm: np.ndarray,
    doi_2_mm: np.ndarray,
    config: ScannerConfig = DEFAULT_CONFIG,
    endpoint_1_xyz: np.ndarray | None = None,
    endpoint_2_xyz: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build LOR endpoint coordinates with per-event continuous DOI.

    Parameters
    ----------
    crystal_id_1, crystal_id_2 : shape (N,)
    doi_1_mm, doi_2_mm : shape (N,)
        Continuous DOI in mm from front face.
    config : ScannerConfig
    endpoint_1_xyz, endpoint_2_xyz : shape (N, 3), optional
        Endpoint positions in mm. Rows that are not NaN replace the position
        given by crystal ID and depth.

    Returns
    -------
    xstart, xend : np.ndarray, shape (N, 3), dtype float32
    """
    front_pos = build_crystal_positions(config)
    N = len(crystal_id_1)

    sector_1 = crystal_id_1 // config.crystals_per_sector
    sector_2 = crystal_id_2 // config.crystals_per_sector
    angle_1 = sector_1 * config.sector_angle_rad
    angle_2 = sector_2 * config.sector_angle_rad

    rad_1 = np.stack([np.cos(angle_1), np.sin(angle_1), np.zeros(N)], axis=1)
    rad_2 = np.stack([np.cos(angle_2), np.sin(angle_2), np.zeros(N)], axis=1)

    xstart = (front_pos[crystal_id_1] + doi_1_mm[:, None] * rad_1).astype(np.float32)
    xend = (front_pos[crystal_id_2] + doi_2_mm[:, None] * rad_2).astype(np.float32)

    # Override with direct endpoints where available
    if endpoint_1_xyz is not None:
        has_direct = ~np.isnan(endpoint_1_xyz[:, 0])
        xstart[has_direct] = endpoint_1_xyz[has_direct].astype(np.float32)
    if endpoint_2_xyz is not None:
        has_direct = ~np.isnan(endpoint_2_xyz[:, 0])
        xend[has_direct] = endpoint_2_xyz[has_direct].astype(np.float32)

    return xstart, xend


def compute_multiray_shifts(
    crystal_id_1: np.ndarray,
    crystal_id_2: np.ndarray,
    spacing_mm: float,
    config: ScannerConfig = DEFAULT_CONFIG,
    n_per_side: int = 2,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute the shift vectors of an N×N grid of rays for each event.

    For each endpoint, the shifts lie in the crystal face plane (tangential ×
    axial) and form a centred grid of n_per_side² points. Ray k uses grid point
    k at both ends, each in the local frame of its own module.

    Parameters
    ----------
    spacing_mm : float
        Distance between adjacent grid points. With ``L / n_per_side``, the
        points are the midpoints of the n×n cells of a face of side L
        (typically crystal_size_trans_mm).
    n_per_side : int
        Grid points per side (total rays = n²). Default 2 (4 rays).

    Returns
    -------
    shifts_1, shifts_2 : list of n² np.ndarray each, shape (N, 3)
    """
    N = len(crystal_id_1)
    sector_1 = crystal_id_1 // config.crystals_per_sector
    sector_2 = crystal_id_2 // config.crystals_per_sector
    angle_1 = (sector_1 * config.sector_angle_rad).astype(np.float32)
    angle_2 = (sector_2 * config.sector_angle_rad).astype(np.float32)

    tang_1 = np.stack([-np.sin(angle_1), np.cos(angle_1), np.zeros(N)], axis=1)
    tang_2 = np.stack([-np.sin(angle_2), np.cos(angle_2), np.zeros(N)], axis=1)
    axial = np.zeros((N, 3), dtype=np.float32)
    axial[:, 2] = 1.0

    # Midpoint rule on the N×N grid. With spacing = L/N the points are at
    # ±L/4 for N=2 and at -L/3, 0, +L/3 for N=3.
    nodes = (np.arange(n_per_side) - (n_per_side - 1) / 2.0) * spacing_mm
    offsets = [(dt, da) for dt in nodes for da in nodes]

    shifts_1, shifts_2 = [], []
    for dt, da in offsets:
        shifts_1.append((dt * tang_1 + da * axial).astype(np.float32))
        shifts_2.append((dt * tang_2 + da * axial).astype(np.float32))

    return shifts_1, shifts_2
