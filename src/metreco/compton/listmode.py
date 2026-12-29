"""Reading of Compton list modes."""

import h5py
import numpy as np

from metreco.errors import ConfigError


def read_listmode(path) -> np.ndarray:
    """The (N, 9) table of the dataset ``listmode`` of a Compton list mode."""
    try:
        with h5py.File(path, "r") as f:
            data = f.get("listmode")
            if not isinstance(data, h5py.Dataset):
                raise ConfigError(
                    f"{path}: no 'listmode' dataset, so it is not a Compton list mode "
                    f"(it holds: {', '.join(sorted(f)) or 'nothing'})")
            if data.ndim != 2 or data.shape[1] != 9 or data.dtype.kind not in "fiu":
                raise ConfigError(
                    f"{path}: 'listmode' must be a table of numbers with 9 columns, "
                    f"got shape {data.shape} of {data.dtype}")
            return data[:]
    except FileNotFoundError:
        raise
    except OSError as error:
        raise ConfigError(f"{path}: cannot be read as HDF5: {error}") from error
