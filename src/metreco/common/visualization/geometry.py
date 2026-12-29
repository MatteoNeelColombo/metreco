"""3D visualization of scanner geometry."""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.common.geometry.scanner import build_crystal_positions


def plot_scanner_geometry(
    config: ScannerConfig = DEFAULT_CONFIG,
    color_by_sector: bool = True,
    figsize: tuple[float, float] = (10, 10),
) -> Figure:
    """Plot all crystal positions in 3D, colored by sector.

    Parameters
    ----------
    config : ScannerConfig
    color_by_sector : bool
    figsize : tuple

    Returns
    -------
    fig : matplotlib Figure
    """
    positions = build_crystal_positions(config)
    n_crystals = config.n_crystals
    cpg = config.crystals_per_sector

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    if color_by_sector:
        sectors = np.arange(n_crystals) // cpg
        cmap = plt.cm.tab20(np.linspace(0, 1, config.n_sectors))
        for s in range(config.n_sectors):
            mask = sectors == s
            ax.scatter(
                positions[mask, 0],
                positions[mask, 1],
                positions[mask, 2],
                c=[cmap[s]],
                s=3,
                label=f"Sector {s}",
            )
    else:
        ax.scatter(
            positions[:, 0], positions[:, 1], positions[:, 2],
            s=3, c="steelblue",
        )

    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_zlabel("Z [mm]")
    ax.set_title("MET PET Scanner Geometry")
    ax.set_aspect("equal")

    return fig
