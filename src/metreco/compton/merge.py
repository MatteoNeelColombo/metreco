"""Concatenate Compton listmodes of separate runs into one file.

A Compton listmode is an HDF5 file with one dataset, ``listmode``, of shape
(N, 9): position and deposited energy of the scatter vertex, the same for the
absorption vertex, and the sector number (see ``CORESI_COLUMNS``). Lengths are
in mm, energies in keV. A campaign split into runs writes one file per run; the
reconstruction reads a single file.
"""

from __future__ import annotations

import logging
from fnmatch import fnmatch
from pathlib import Path

import h5py
import numpy as np

from metreco.common.io.coresi_listmode import CORESI_COLUMNS
from metreco.compton.listmode import read_listmode
from metreco.errors import ConfigError, NoEventsError

logger = logging.getLogger(__name__)

_PATTERN = "*_compton.h5"


def _refuse_output(out: Path, in_dir: Path, files: list[Path]) -> None:
    target = out.resolve()
    if any(target == f.resolve() or (out.exists() and out.samefile(f)) for f in files):
        raise ConfigError(f"The output {out} is one of the input files")
    if target.parent == in_dir.resolve() and fnmatch(target.name, _PATTERN):
        raise ConfigError(
            f"The output {out} would be read as an input by the next merge: choose a "
            f"name that does not match {_PATTERN} or another directory")


def merge_listmodes(input_dir, output, n_max: int = 0) -> int:
    """Concatenate the ``*_compton.h5`` files of a directory.

    Parameters
    ----------
    input_dir : path
        Directory with the input files. They are read in the order of their
        names and every event keeps its place within its file.
    output : path
        Merged HDF5 file. Its attribute ``n_source_files`` counts the
        ``*_compton.h5`` files of the directory, also those not read because
        of ``n_max``.
    n_max : int
        Keep only the first ``n_max`` events (0: keep all).

    Returns
    -------
    int
        Number of events written to ``output``.

    Raises
    ------
    ConfigError
        If ``n_max`` is negative, ``output`` is one of the inputs or would be read
        as one by the next merge, an input is itself the output of a merge, or an
        input is not a Compton list mode.
    NoEventsError
        If there is no input file, or the input files hold no event.
    """
    if n_max < 0:
        raise ConfigError(f"n_max must be 0 (no limit) or positive, not {n_max}")
    in_dir = Path(input_dir)
    files = sorted(in_dir.glob(_PATTERN))
    if not files:
        raise NoEventsError(f"No *_compton.h5 in {in_dir}")

    out = Path(output)
    _refuse_output(out, in_dir, files)

    chunks = []
    total = 0
    for f in files:
        data = read_listmode(f)
        with h5py.File(f, "r") as h:
            if "n_source_files" in h.attrs:
                raise ConfigError(
                    f"{f} was written by an earlier merge: its events would be counted "
                    f"twice. Move it out of {in_dir}.")
        chunks.append(data)
        total += data.shape[0]
        if n_max and total >= n_max:
            break

    merged = np.concatenate(chunks, axis=0)
    if n_max and merged.shape[0] > n_max:
        merged = merged[:n_max]
    if not len(merged):
        raise NoEventsError(f"No event in the *_compton.h5 files of {in_dir}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as h:
        h.create_dataset("listmode", data=merged, compression="gzip", dtype="float32")
        h.attrs["columns"] = list(CORESI_COLUMNS)
        h.attrs["length_units"] = "mm"
        h.attrs["energy_units"] = "keV"
        h.attrs["n_source_files"] = len(files)

    logger.info("Merged %d files -> %s  (%s events, %.1f MB)", len(files), out,
                f"{merged.shape[0]:,}", out.stat().st_size / 1e6)
    return int(merged.shape[0])
