"""Reconstruction-volume I/O helpers.

The on-disk format is HDF5 with gzip compression and a dataset named ``volume``.
``.npy`` files can also be read with :func:`load_volume`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

from metreco.errors import ConfigError


VOLUME_DATASET = "volume"
DEFAULT_COMPRESSION = "gzip"
DEFAULT_COMPRESSION_OPTS = 4


def h5_path(path: str | Path) -> Path:
    """``path`` with ``.h5`` appended if its name does not end with it.

    Appended, not substituted: a dot in a name ("sens_psf0.4") is not a suffix.
    """
    path = Path(path)
    if not path.name or path.name.endswith(".h5"):  # "." has no name to add to
        return path
    return path.with_name(path.name + ".h5")


def _existing(path: str | Path) -> Path:
    """``path``, or the file that ``save_volume(path, ...)`` wrote for it."""
    path = Path(path)
    return h5_path(path) if not path.exists() and h5_path(path).exists() else path


def save_volume(
    path: str | Path,
    array: np.ndarray,
    *,
    attrs: dict[str, Any] | None = None,
    dtype: np.dtype | None = None,
) -> Path:
    """Save a volume (typically 3D float32) to HDF5 with gzip compression.

    ``.h5`` is appended to a name that does not end with it. Metadata can be attached via ``attrs``
    and is written as attributes on the ``volume`` dataset.
    """
    path = h5_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    with h5py.File(path, "w") as f:
        dset = f.create_dataset(
            VOLUME_DATASET,
            data=array,
            compression=DEFAULT_COMPRESSION,
            compression_opts=DEFAULT_COMPRESSION_OPTS,
        )
        if attrs:
            for k, v in attrs.items():
                dset.attrs[k] = v
    return path


def load_volume(path: str | Path) -> np.ndarray:
    """Load a volume. Dispatches on suffix: ``.npy`` -> numpy, else HDF5.

    The HDF5 dataset is ``volume``; a dataset named ``image`` is read if there is
    no ``volume``.
    """
    path = _existing(path)
    try:
        if path.suffix == ".npy":
            vol = np.load(path)
        else:
            with h5py.File(path, "r") as f:
                key = VOLUME_DATASET if VOLUME_DATASET in f else "image"
                if key not in f:
                    raise ConfigError(f"{path}: not a volume file, it has no `volume` dataset")
                vol = f[key][:]
    except (ConfigError, FileNotFoundError):
        raise
    except (OSError, KeyError, TypeError, ValueError, EOFError, RuntimeError) as error:
        raise ConfigError(f"{path}: cannot read the volume: {error}") from error
    return vol


def load_volume_attrs(path: str | Path) -> dict:
    """The HDF5 attributes attached to a volume by ``save_volume``.

    Empty dict for a ``.npy`` file, for a volume saved without attrs, or for one
    whose dataset cannot be found — callers distinguish "nothing recorded" from
    "recorded and different", and both of those from an error.
    """
    path = _existing(path)
    if path.suffix == ".npy":
        return {}
    with h5py.File(path, "r") as f:
        key = VOLUME_DATASET if VOLUME_DATASET in f else "image"
        if key not in f:
            return {}
        return {k: v for k, v in f[key].attrs.items()}
