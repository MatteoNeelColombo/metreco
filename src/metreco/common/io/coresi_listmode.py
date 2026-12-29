"""CORESI-format listmode writer.

Consumes the ``events["compton"]`` dict produced by ``process_raw_singles`` (vertex
columns ``crystal_id_{1,2}``, ``doi_{1,2}_mm``, ``energy_{1,2}_keV`` plus an
``rsector`` column) and writes a ``(N, 9)`` float32 HDF5 array with the columns CORESI
expects. The CX events are always computed; what is written to disk is selected by
the ``outputs`` key of the extraction config (``metreco extract``).

Columns:

    [x1, y1, z1, E1, x2, y2, z2, E2, rsector]

Vertex 1 is the Compton scatter, vertex 2 the photoabsorption; ``rsector`` is the
sector of vertex 1. Lengths are in **mm** and energies in **keV**, and CORESI
reads them as such: it does NOT convert. The ``length_units`` attribute written
below is a label for whoever opens the file; no reader consults it.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.common.geometry.scanner import build_crystal_positions


CORESI_COLUMNS = (
    "x1_mm", "y1_mm", "z1_mm", "e1_keV",
    "x2_mm", "y2_mm", "z2_mm", "e2_keV",
    "rsectorID",
)


def _endpoints_mm(
    crystal_id: np.ndarray,
    doi_mm: np.ndarray | None,
    scanner_config: ScannerConfig,
    crystal_pos: np.ndarray,
) -> np.ndarray:
    """Compute 3D (x, y, z) endpoints in mm from crystal_id + DOI."""
    cpg = scanner_config.crystals_per_sector
    sector = (crystal_id // cpg).astype(np.int64)
    angles = sector * scanner_config.sector_angle_rad
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    pts = crystal_pos[crystal_id].copy()  # front-face centers (x, y, z) mm
    if doi_mm is not None:
        pts[:, 0] += doi_mm * cos_a
        pts[:, 1] += doi_mm * sin_a
    return pts


CX_MIN_VERTEX_DISTANCE_MM = 3.0
"""Minimum distance between the two vertices of a CX event, mm. NOT configurable.

The two vertices of a CX event lie in the same submodule, so they are close to
each other. Below 3 mm, less than two steps of the 1.6 mm crystal pitch, their
separation is comparable to the position quantisation (sigma = 1.53/sqrt(12) =
0.442 mm per axis), and the direction of the cone axis is set more by the crystal
lattice than by the Compton kinematics. Such events carry no usable angular
information and are excluded when the listmode is written.

It is a floor: ``min_distance_mm`` can cut higher, never lower. It is not an
analysis cut; those (``data.d_min``, ``data.E1_max``) are set in the
reconstruction config and applied when the listmode is loaded.
"""


def to_coresi_array(
    events: dict,
    scanner_config: ScannerConfig = DEFAULT_CONFIG,
    min_distance_mm: float = 0.0,
) -> np.ndarray:
    """Convert a Compton events dict to the CORESI ``(N, 9)`` array.

    Columns: (x1, y1, z1, E1, x2, y2, z2, E2, rsector). Lengths in mm,
    energies in keV. Rows with ‖V2 − V1‖ below
    :data:`CX_MIN_VERTEX_DISTANCE_MM` are always dropped; ``min_distance_mm``
    can raise that threshold but not lower it.

    If the dict carries ``truth_xyz_1``/``truth_xyz_2`` (digitizer run with
    ``cx_truth_vertices=True``), those ground-truth vertices are written
    verbatim and the crystal-centre + DOI projection is bypassed.
    """
    if "truth_xyz_1" in events:
        p1 = np.asarray(events["truth_xyz_1"], dtype=np.float64)
        p2 = np.asarray(events["truth_xyz_2"], dtype=np.float64)
    else:
        crystal_pos = build_crystal_positions(scanner_config)
        cid1 = np.asarray(events["crystal_id_1"], dtype=np.int64)
        cid2 = np.asarray(events["crystal_id_2"], dtype=np.int64)
        doi1 = events.get("doi_1_mm")
        doi2 = events.get("doi_2_mm")
        p1 = _endpoints_mm(cid1, doi1, scanner_config, crystal_pos)
        p2 = _endpoints_mm(cid2, doi2, scanner_config, crystal_pos)

    # The floor always applies; min_distance_mm can only raise it.
    threshold = max(CX_MIN_VERTEX_DISTANCE_MM, min_distance_mm)
    if threshold > 0.0:
        d = np.linalg.norm(p2 - p1, axis=1)
        keep = d >= threshold
        p1 = p1[keep]
        p2 = p2[keep]
        e1 = np.asarray(events["energy_1_keV"])[keep]
        e2 = np.asarray(events["energy_2_keV"])[keep]
        rs = np.asarray(events["rsector"])[keep]
    else:
        e1 = np.asarray(events["energy_1_keV"])
        e2 = np.asarray(events["energy_2_keV"])
        rs = np.asarray(events["rsector"])

    out = np.column_stack([
        p1[:, 0], p1[:, 1], p1[:, 2], e1,
        p2[:, 0], p2[:, 1], p2[:, 2], e2,
        rs,
    ]).astype(np.float32)
    return out


def write_coresi_listmode(
    path: str | Path,
    events: dict,
    scanner_config: ScannerConfig = DEFAULT_CONFIG,
    min_distance_mm: float = 0.0,
) -> int:
    """Convert a Compton events dict and write a CORESI-compatible HDF5.

    Returns the number of rows written.
    """
    data = to_coresi_array(events, scanner_config, min_distance_mm)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("listmode", data=data, compression="gzip", dtype="float32")
        f.attrs["columns"] = list(CORESI_COLUMNS)
        f.attrs["length_units"] = "mm"
        f.attrs["energy_units"] = "keV"
    return data.shape[0]
