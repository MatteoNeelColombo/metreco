"""Generate ground truth activity images from source definitions."""

from __future__ import annotations

import numpy as np


# the source_kwargs that each source_type reads
SOURCE_KWARGS = {
    "point": ("position_mm",),
    "cylinder": ("position_mm", "radius_mm", "half_height_mm"),
    "line": ("positions_mm",),
    "nema": ("bg_radius_mm", "bg_half_height_mm", "sphere_diameters_mm",
             "sphere_orbit_radius_mm", "sphere_ratio", "lung_diameter_mm",
             "lung_half_height_mm"),
    "nema_topi": ("body_radius_mm", "section_half_height_mm", "cold_insert_diameter_mm",
                  "cold_insert_orbit_radius_mm", "cold_ratio", "rod_diameters_mm",
                  "rod_orbit_radius_mm"),
    "sphere_line": ("positions_mm", "diameter_mm"),
}


def make_ground_truth(
    source_type: str,
    image_shape: tuple[int, int, int],
    fov_mm: tuple[float, float, float],
    source_kwargs: dict | None = None,
) -> np.ndarray:
    """Generate a ground truth activity volume.

    Parameters
    ----------
    source_type : "point", "line", "cylinder", "sphere_line", "nema" or "nema_topi"
    image_shape : (nx, ny, nz)
    fov_mm : (fov_x, fov_y, fov_z) in mm
    source_kwargs : source parameters, named and in mm as in the source factories
        of ``metreco.simulation.sources``. "point" and "line" mark the voxel
        nearest to each position.

    Returns
    -------
    volume : np.ndarray, shape (nx, ny, nz)
        Proportional to the activity concentration, with the background or
        source at 1 and NOT normalised to a maximum of 1: ``nema`` puts
        ``sphere_ratio`` (default 4.0) inside the hot spheres, ``nema_topi``
        puts ``1/cold_ratio`` in the water insert. A metric that rescales a
        reconstruction to the maximum of a ``nema`` volume is off by
        ``sphere_ratio``.
    """
    if source_kwargs is None:
        source_kwargs = {}

    nx, ny, nz = image_shape
    dx, dy, dz = fov_mm[0] / nx, fov_mm[1] / ny, fov_mm[2] / nz

    # Voxel center coordinates (centered on origin)
    x = (np.arange(nx) - (nx - 1) / 2) * dx
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    z = (np.arange(nz) - (nz - 1) / 2) * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    if source_type == "point":
        pos = source_kwargs.get("position_mm", (0, 0, 0))
        vol = np.zeros(image_shape, dtype=np.float32)
        ix = int(round((pos[0] / dx) + (nx - 1) / 2))
        iy = int(round((pos[1] / dy) + (ny - 1) / 2))
        iz = int(round((pos[2] / dz) + (nz - 1) / 2))
        if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
            vol[ix, iy, iz] = 1.0
        return vol

    elif source_type == "cylinder":
        pos = source_kwargs.get("position_mm", (0, 0, 0))
        radius = source_kwargs.get("radius_mm", 25.0)
        half_h = source_kwargs.get("half_height_mm", 20.0)
        R = np.sqrt((X - pos[0]) ** 2 + (Y - pos[1]) ** 2)
        mask = (R <= radius) & (np.abs(Z - pos[2]) <= half_h)
        vol = mask.astype(np.float32)
        return vol

    elif source_type == "line":
        positions = source_kwargs.get("positions_mm", [(0, 0, 0)])
        vol = np.zeros(image_shape, dtype=np.float32)
        for pos in positions:
            ix = int(round((pos[0] / dx) + (nx - 1) / 2))
            iy = int(round((pos[1] / dy) + (ny - 1) / 2))
            iz = int(round((pos[2] / dz) + (nz - 1) / 2))
            if 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz:
                vol[ix, iy, iz] = 1.0
        return vol

    elif source_type == "nema":
        bg_radius = source_kwargs.get("bg_radius_mm", 80.0)
        bg_half_h = source_kwargs.get("bg_half_height_mm", 24.0)
        sphere_diams = source_kwargs.get("sphere_diameters_mm", [9.0, 12.0, 15.0, 20.0, 25.0, 33.0])
        orbit_r = source_kwargs.get("sphere_orbit_radius_mm", 51.0)
        ratio = source_kwargs.get("sphere_ratio", 4.0)
        lung_diam = source_kwargs.get("lung_diameter_mm", 0.0)
        lung_half_h = source_kwargs.get("lung_half_height_mm") or 0.0
        if lung_half_h <= 0:  # 0, the default, is the full height
            lung_half_h = bg_half_h

        R = np.sqrt(X**2 + Y**2)
        # Background cylinder = 1.0
        vol = np.zeros(image_shape, dtype=np.float32)
        bg_mask = (R <= bg_radius) & (np.abs(Z) <= bg_half_h)
        vol[bg_mask] = 1.0

        # Lung insert = 0.0 (cold)
        if lung_diam > 0:
            lung_r = lung_diam / 2.0
            lung_mask = (R <= lung_r) & (np.abs(Z) <= lung_half_h)
            vol[lung_mask] = 0.0

        # Hot spheres = sphere_ratio
        n_spheres = len(sphere_diams)
        for i, diam in enumerate(sphere_diams):
            angle = 2 * np.pi * i / n_spheres
            cx = orbit_r * np.cos(angle)
            cy = orbit_r * np.sin(angle)
            r = diam / 2.0
            dist = np.sqrt((X - cx)**2 + (Y - cy)**2 + Z**2)
            vol[dist <= r] = ratio

        return vol

    elif source_type == "nema_topi":
        R_body = source_kwargs.get("body_radius_mm", 15.0)
        h = source_kwargs.get("section_half_height_mm", 10.0)
        r_insert = source_kwargs.get("cold_insert_diameter_mm", 8.0) / 2.0
        orbit_cold = source_kwargs.get("cold_insert_orbit_radius_mm", 7.0)
        ratio = source_kwargs.get("cold_ratio", 4.0)
        rod_diams = source_kwargs.get("rod_diameters_mm", [1.0, 2.0, 3.0, 4.0, 5.0])
        orbit_rod = source_kwargs.get("rod_orbit_radius_mm", 8.0)

        R_xy = np.sqrt(X**2 + Y**2)
        vol = np.zeros(image_shape, dtype=np.float32)

        # Section A (z from -2h to 0): background at 1.0
        sec_a = (R_xy <= R_body) & (Z >= -2 * h) & (Z <= 0)
        vol[sec_a] = 1.0

        # Air insert at (0, +orbit_cold) — activity = 0
        air = (np.sqrt(X**2 + (Y - orbit_cold)**2) <= r_insert) & (Z >= -2 * h) & (Z <= 0)
        vol[air] = 0.0

        # Water insert at (0, -orbit_cold) — activity = 1/ratio
        water = (np.sqrt(X**2 + (Y + orbit_cold)**2) <= r_insert) & (Z >= -2 * h) & (Z <= 0)
        vol[water] = 1.0 / ratio

        # Section B (z from 0 to 2h): hot rods in cold PMMA
        n_rods = len(rod_diams)
        for i, diam in enumerate(rod_diams):
            angle = 2 * np.pi * i / n_rods
            cx = orbit_rod * np.cos(angle)
            cy = orbit_rod * np.sin(angle)
            r_rod = diam / 2.0
            rod = (np.sqrt((X - cx)**2 + (Y - cy)**2) <= r_rod) & (Z >= 0) & (Z <= 2 * h)
            vol[rod] = 1.0

        return vol

    elif source_type == "sphere_line":
        positions_mm = source_kwargs.get("positions_mm", [[0, 0, 0]])
        diameter_mm = source_kwargs.get("diameter_mm", 4.0)
        r = diameter_mm / 2.0
        vol = np.zeros(image_shape, dtype=np.float32)
        for pos in positions_mm:
            px, py, pz = pos
            sphere = ((X - px)**2 + (Y - py)**2 + (Z - pz)**2) <= r**2
            vol[sphere] = 1.0
        return vol

    else:
        raise ValueError(f"Unknown source type: {source_type}")
