"""HDF5 listmode I/O for PET coincidence events.

File schema (v1.0):

    /header/
        format_version      : str
        scanner_name        : str
        n_events            : uint64
        n_crystals          : uint32
        scanner_radius_mm   : float32
        has_doi             : bool

    /events/
        crystal_id_1        : uint16[N]   (0..12287)
        crystal_id_2        : uint16[N]   (0..12287)
        doi_1_mm            : float32[N]  (optional; 0..20, depth from front face)
        doi_2_mm            : float32[N]  (optional; 0..20)
        energy_1_keV        : float32[N]  (optional)
        energy_2_keV        : float32[N]  (optional)
        timestamp_ps        : uint64[N]   (optional)
        endpoint_1_xyz      : float32[N,3] (optional, mm; NaN = use crystal and DOI)
        endpoint_2_xyz      : float32[N,3] (optional, mm)

The ranges are those of the default scanner (12288 crystals, 20 mm long).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.errors import ConfigError

FORMAT_VERSION = "1.0"
CHUNK_SIZE = 10_000


def write_listmode(
    filepath: str | Path,
    crystal_id_1: np.ndarray,
    crystal_id_2: np.ndarray,
    doi_1_mm: np.ndarray | None = None,
    doi_2_mm: np.ndarray | None = None,
    energy_1_keV: np.ndarray | None = None,
    energy_2_keV: np.ndarray | None = None,
    timestamp_ps: np.ndarray | None = None,
    endpoint_1_xyz: np.ndarray | None = None,
    endpoint_2_xyz: np.ndarray | None = None,
    config: ScannerConfig = DEFAULT_CONFIG,
) -> None:
    """Write coincidence events to HDF5 listmode file.

    Parameters
    ----------
    filepath : path
        Output HDF5 file path.
    crystal_id_1, crystal_id_2 : np.ndarray of uint16
        Global crystal indices for each coincidence pair.
    doi_1_mm, doi_2_mm : np.ndarray of float32, optional
        Depth of interaction from front face (mm). If None, DOI is not stored.
    energy_1_keV, energy_2_keV : np.ndarray of float32, optional
    timestamp_ps : np.ndarray of uint64, optional
    endpoint_1_xyz : np.ndarray of float32, shape (N, 3), optional
        Direct 3D endpoint for side 1 (e.g. double IC centroid). NaN rows
        fall back to crystal_id_1 + doi_1.
    endpoint_2_xyz : np.ndarray of float32, shape (N, 3), optional
        Direct 3D endpoint for side 2 (e.g. IC centroid). NaN rows
        fall back to crystal_id_2 + doi_2.
    config : ScannerConfig
    """
    n_events = len(crystal_id_1)
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    has_doi = doi_1_mm is not None and doi_2_mm is not None

    with h5py.File(filepath, "w") as f:
        # Header
        hdr = f.create_group("header")
        hdr.attrs["format_version"] = FORMAT_VERSION
        hdr.attrs["scanner_name"] = "MET_PET_v1"
        hdr.attrs["n_events"] = np.uint64(n_events)
        hdr.attrs["n_crystals"] = np.uint32(config.n_crystals)
        hdr.attrs["scanner_radius_mm"] = np.float32(config.scanner_radius_mm)
        hdr.attrs["has_doi"] = has_doi

        # Events
        evt = f.create_group("events")
        chunks = (min(CHUNK_SIZE, n_events),)

        evt.create_dataset(
            "crystal_id_1",
            data=crystal_id_1.astype(np.uint16),
            chunks=chunks,
            compression="gzip",
        )
        evt.create_dataset(
            "crystal_id_2",
            data=crystal_id_2.astype(np.uint16),
            chunks=chunks,
            compression="gzip",
        )

        if has_doi:
            evt.create_dataset(
                "doi_1_mm",
                data=doi_1_mm.astype(np.float32),
                chunks=chunks,
                compression="gzip",
            )
            evt.create_dataset(
                "doi_2_mm",
                data=doi_2_mm.astype(np.float32),
                chunks=chunks,
                compression="gzip",
            )

        if energy_1_keV is not None:
            evt.create_dataset(
                "energy_1_keV",
                data=energy_1_keV.astype(np.float32),
                chunks=chunks,
                compression="gzip",
            )
        if energy_2_keV is not None:
            evt.create_dataset(
                "energy_2_keV",
                data=energy_2_keV.astype(np.float32),
                chunks=chunks,
                compression="gzip",
            )
        if timestamp_ps is not None:
            evt.create_dataset(
                "timestamp_ps",
                data=timestamp_ps.astype(np.uint64),
                chunks=chunks,
                compression="gzip",
            )
        if endpoint_1_xyz is not None:
            evt.create_dataset(
                "endpoint_1_xyz",
                data=endpoint_1_xyz.astype(np.float32),
                chunks=(min(CHUNK_SIZE, n_events), 3),
                compression="gzip",
            )
        if endpoint_2_xyz is not None:
            evt.create_dataset(
                "endpoint_2_xyz",
                data=endpoint_2_xyz.astype(np.float32),
                chunks=(min(CHUNK_SIZE, n_events), 3),
                compression="gzip",
            )


def check_crystal_ids(path, crystal_id_1, crystal_id_2, n_crystals: int) -> None:
    """``ConfigError`` if a crystal number of ``path`` does not exist in the scanner."""
    for ids in (crystal_id_1, crystal_id_2):
        if len(ids) and not (0 <= ids.min() and ids.max() < n_crystals):
            raise ConfigError(f"{path}: crystal numbers from {ids.min()} to {ids.max()}, "
                              f"but the scanner has {n_crystals} crystals: check the "
                              "scanner geometry")


def read_listmode(filepath: str | Path) -> dict[str, Any]:
    """Read coincidence events from HDF5 listmode file.

    Returns
    -------
    data : dict
        Keys: 'crystal_id_1', 'crystal_id_2', and optionally
        'doi_1_mm', 'doi_2_mm', 'energy_1_keV', 'energy_2_keV',
        'timestamp_ps', 'endpoint_1_xyz', 'endpoint_2_xyz'. Also includes a
        'header' dict with the metadata.
    """
    filepath = Path(filepath)
    data: dict[str, Any] = {}

    def refuse(why):
        return ConfigError(f"{filepath}: not a readable metreco PET listmode: {why}")

    try:
        with h5py.File(filepath, "r") as f:
            # Header
            hdr = f["header"]
            data["header"] = {key: hdr.attrs[key] for key in hdr.attrs}

            # Events (load all into memory)
            evt = f["events"]
            for key in evt:
                data[key] = evt[key][:]
    except FileNotFoundError:
        raise
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError) as error:
        raise refuse(error) from error

    for key in ("crystal_id_1", "crystal_id_2"):
        if key not in data or data[key].ndim != 1 or data[key].dtype.kind not in "iu":
            raise refuse(f"it has no list of crystal numbers {key}")
    n_events = len(data["crystal_id_1"])
    for key, values in data.items():
        if key == "header":
            continue
        shape = (n_events, 3) if key.startswith("endpoint") else (n_events,)
        if values.shape != shape:
            raise refuse(f"{key} has shape {values.shape} for {n_events} events")

    return data
