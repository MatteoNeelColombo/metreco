"""Compute 3D positions of all crystals in the scanner."""

import numpy as np

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG


def build_crystal_positions(
    config: ScannerConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Compute the front-face center position of every crystal.

    Crystal indexing convention:
        crystal_id = sector * 1024 + axial * 32 + trans

    where sector is 0..11, axial is 0..31, trans is 0..31.

    Parameters
    ----------
    config : ScannerConfig

    Returns
    -------
    positions : np.ndarray, shape (n_crystals, 3)
        (x, y, z) coordinates of each crystal's front-face center in mm.
    """
    n = config.n_crystals
    positions = np.empty((n, 3), dtype=np.float64)

    for sector in range(config.n_sectors):
        angle = sector * config.sector_angle_rad

        # Front face position (inner surface of crystal layer)
        front_face_r = config.scanner_radius_mm - config.crystal_thickness_mm / 2.0
        cx = front_face_r * np.cos(angle)
        cy = front_face_r * np.sin(angle)

        # Local coordinate axes for this sector
        # Oz: radial inward (from detector toward FOV center)
        oz = np.array([-np.cos(angle), -np.sin(angle), 0.0])
        # Oy: tangential (counterclockwise)
        oy = np.array([-np.sin(angle), np.cos(angle), 0.0])
        # Ox: axial (along z)
        ox = np.array([0.0, 0.0, 1.0])

        for i_axial in range(config.crystals_per_sector_axial):
            for i_trans in range(config.crystals_per_sector_trans):
                crystal_id = (
                    sector * config.crystals_per_sector
                    + i_axial * config.crystals_per_sector_trans
                    + i_trans
                )

                # Offsets from sector center in local coords
                dt = (
                    i_trans - (config.crystals_per_sector_trans - 1) / 2.0
                ) * config.crystal_pitch_trans_mm
                da = (
                    i_axial - (config.crystals_per_sector_axial - 1) / 2.0
                ) * config.crystal_pitch_axial_mm

                # World position: sector center + tangential offset + axial offset
                positions[crystal_id] = (
                    np.array([cx, cy, 0.0]) + dt * oy + da * ox
                )

    return positions
