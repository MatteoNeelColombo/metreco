"""Convert listmode events to 3D-PET sinogram coordinates (r, φ, z, dz).

Geometric convention:
    LOR direction   d = p2 - p1           (3D)
    phi             = atan2(d.y, d.x) modulo π   (LOR is undirected)
    canonical d     = direction such that phi ∈ [0, π) (flip if needed; a
                      direction at π within np.isclose counts as phi = 0)
    r               = signed perpendicular distance z-axis ↔ LOR
                    = (p1.x · d.y - p1.y · d.x) / ||d_xy||      (after canonicalization)
    z               = (p1.z + p2.z) / 2                          (axial midpoint)
    dz              = p2.z - p1.z                                (signed ring difference)

After canonicalization, dz inherits the sign flip from the direction reversal.
LORs that are exactly axial (d.x = d.y = 0) get NaN for r and phi.
"""

from __future__ import annotations

import numpy as np

from metreco.common.geometry.constants import ScannerConfig
from metreco.pet.projector.endpoints import build_endpoints, build_endpoints_doi


def events_to_sino_coords(
    crystal_id_1: np.ndarray,
    crystal_id_2: np.ndarray,
    doi_1_mm: np.ndarray | None,
    doi_2_mm: np.ndarray | None,
    scanner: ScannerConfig,
    use_doi: bool = True,
    interaction_depth_mm: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (r, phi, z, dz) for every event.

    Parameters
    ----------
    crystal_id_1, crystal_id_2 : (N,) int
    doi_1_mm, doi_2_mm : (N,) float or None
        Required when use_doi=True; ignored otherwise.
    scanner : ScannerConfig
    use_doi : bool
        If True use per-event DOI for endpoints; if False use a fixed depth.
    interaction_depth_mm : float
        Used when use_doi=False.

    Returns
    -------
    r, phi, z, dz : np.ndarray (N,) float64
        phi ∈ [0, π); r and dz are signed and tied to the canonical direction.
        Events with a purely axial LOR (d_xy = 0) get NaN for r and phi.
    """
    if use_doi:
        if doi_1_mm is None or doi_2_mm is None:
            raise ValueError("use_doi=True requires non-None doi_1_mm and doi_2_mm")
        p1, p2 = build_endpoints_doi(
            crystal_id_1, crystal_id_2, doi_1_mm, doi_2_mm, config=scanner
        )
    else:
        p1, p2 = build_endpoints(
            crystal_id_1, crystal_id_2,
            config=scanner, interaction_depth_mm=interaction_depth_mm,
        )

    p1 = p1.astype(np.float64)
    p2 = p2.astype(np.float64)

    dx = p2[:, 0] - p1[:, 0]
    dy = p2[:, 1] - p1[:, 1]
    norm_xy = np.sqrt(dx * dx + dy * dy)

    # Canonicalize: flip direction so phi ∈ [0, π).
    # Definition: phi_raw = atan2(dy, dx). If phi_raw < 0 we flip d → -d.
    phi_raw = np.arctan2(dy, dx)
    flip = phi_raw < 0
    dx_c = np.where(flip, -dx, dx)
    dy_c = np.where(flip, -dy, dy)
    phi = np.arctan2(dy_c, dx_c)  # in [0, π]
    # Directions at π (within isclose) are reversed too and get phi = 0, which
    # keeps phi ∈ [0, π); r and dz below follow the reversed direction.
    wrap = np.isclose(phi, np.pi)
    dx_c = np.where(wrap, -dx_c, dx_c)
    dy_c = np.where(wrap, -dy_c, dy_c)
    flip = flip ^ wrap
    phi = np.where(wrap, 0.0, phi)

    # Signed perpendicular distance (using canonicalized direction)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (p1[:, 0] * dy_c - p1[:, 1] * dx_c) / norm_xy

    z = 0.5 * (p1[:, 2] + p2[:, 2])
    dz = p2[:, 2] - p1[:, 2]
    dz = np.where(flip, -dz, dz)

    # Purely axial LORs: undefined (r, phi)
    bad = ~np.isfinite(r)
    if bad.any():
        r = np.where(bad, np.nan, r)
        phi = np.where(bad, np.nan, phi)

    return r, phi, z, dz
