"""Sinogram HDF5 I/O — self-describing layout (axis bin edges as datasets).

Schema:
    /sinogram                     float32, (n_r, n_phi, n_z, n_dz), gzip
    /bin_edges_r                  float64, (n_r + 1,)
    /bin_edges_phi                float64, (n_phi + 1,)
    /bin_edges_z                  float64, (n_z + 1,)
    /bin_edges_dz                 float64, (n_dz + 1,)

The attributes of the ``sinogram`` dataset hold what the caller passes;
``metreco pet sinogram`` stores use_doi, interaction_depth_mm, n_sectors,
scanner_radius_mm, crystals_per_sector_trans, crystals_per_sector_axial, the
event counts and the listmode path.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


def save_sinogram(
    path: str | Path,
    sinogram: np.ndarray,
    bin_edges: dict[str, np.ndarray],
    attrs: dict | None = None,
    compression: str = "gzip",
    compression_opts: int = 4,
) -> Path:
    """Persist a sinogram with axis bin edges + free-form attrs."""
    path = Path(path)
    if path.suffix not in (".h5", ".hdf5"):
        path = path.with_name(path.name + ".h5")
    path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "sinogram",
            data=sinogram.astype(np.float32),
            compression=compression,
            compression_opts=compression_opts,
        )
        for k in ("r", "phi", "z", "dz"):
            f.create_dataset(f"bin_edges_{k}", data=bin_edges[k].astype(np.float64))
        if attrs:
            for k, v in attrs.items():
                # h5py cannot store dicts or None: they are left out
                if v is None:
                    continue
                if isinstance(v, dict):
                    continue
                ds.attrs[k] = v
    return path


def load_sinogram(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Read a sinogram + axis bin edges + attrs."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        sinogram = f["sinogram"][...]
        bin_edges = {
            k: f[f"bin_edges_{k}"][...] for k in ("r", "phi", "z", "dz")
        }
        attrs = dict(f["sinogram"].attrs)
    return sinogram, bin_edges, attrs
