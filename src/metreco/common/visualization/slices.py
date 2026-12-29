"""Orthogonal slice viewer for reconstructed volumes."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_orthogonal_slices(
    volume: np.ndarray,
    voxel_size_mm: tuple[float, float, float] = (1.0, 1.0, 1.0),
    slice_indices: tuple[int | None, int | None, int | None] = (None, None, None),
    title: str = "",
    cmap: str = "hot",
    vmax: float | None = None,
) -> Figure:
    """Plot axial, coronal, and sagittal slices through a 3D volume.

    Parameters
    ----------
    volume : np.ndarray, shape (Nx, Ny, Nz)
        3D reconstructed image. If 4D with batch dim, takes [0].
    voxel_size_mm : (dx, dy, dz)
    slice_indices : (ix, iy, iz)
        Slice indices for sagittal, coronal, axial. None = center.
    title : str
    cmap : str
    vmax : float, optional
        Upper end of the colour scale; default the 99.5th percentile.

    Returns
    -------
    fig : matplotlib Figure
    """
    if volume.ndim == 4:
        volume = volume[0]

    nx, ny, nz = volume.shape
    ix, iy, iz = slice_indices
    if ix is None:
        ix = nx // 2
    if iy is None:
        iy = ny // 2
    if iz is None:
        iz = nz // 2

    if vmax is None:
        vmax = np.percentile(volume, 99.5)

    dx, dy, dz = voxel_size_mm

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Axial (x-y plane at z=iz)
    ax = axes[0]
    extent_ax = [0, ny * dy, 0, nx * dx]
    ax.imshow(volume[:, :, iz], cmap=cmap, vmin=0, vmax=vmax,
              origin="lower", extent=extent_ax, aspect="equal")
    ax.set_title(f"Axial (z={iz})")
    ax.set_xlabel("y [mm]")
    ax.set_ylabel("x [mm]")

    # Coronal (x-z plane at y=iy)
    ax = axes[1]
    extent_co = [0, nz * dz, 0, nx * dx]
    ax.imshow(volume[:, iy, :], cmap=cmap, vmin=0, vmax=vmax,
              origin="lower", extent=extent_co, aspect="auto")
    ax.set_title(f"Coronal (y={iy})")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("x [mm]")

    # Sagittal (y-z plane at x=ix)
    ax = axes[2]
    extent_sa = [0, nz * dz, 0, ny * dy]
    ax.imshow(volume[ix, :, :], cmap=cmap, vmin=0, vmax=vmax,
              origin="lower", extent=extent_sa, aspect="auto")
    ax.set_title(f"Sagittal (x={ix})")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("y [mm]")

    if title:
        fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig
