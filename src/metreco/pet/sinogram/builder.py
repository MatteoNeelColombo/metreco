"""Build a 4-D PET sinogram from listmode events."""

from __future__ import annotations

import numpy as np

from metreco.pet.sinogram.config import SinogramConfig
from metreco.pet.sinogram.coords import events_to_sino_coords


def build_sinogram(
    crystal_id_1: np.ndarray,
    crystal_id_2: np.ndarray,
    doi_1_mm: np.ndarray | None,
    doi_2_mm: np.ndarray | None,
    sino_cfg: SinogramConfig,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Histogram events into a 4-D sinogram (r, phi, z, dz).

    Parameters
    ----------
    crystal_id_1, crystal_id_2 : (N,) int
    doi_1_mm, doi_2_mm : (N,) float or None
    sino_cfg : SinogramConfig
    weights : (N,) float, optional
        Per-event weights. None = unit weight (count).

    Returns
    -------
    sinogram : np.ndarray, shape (n_r, n_phi, n_z, n_dz), float32
    info : dict
        Diagnostics: total, axial-dropped, in-range and out-of-range event
        counts, and the axis bin edges.
    """
    scanner = sino_cfg.scanner()
    r, phi, z, dz = events_to_sino_coords(
        crystal_id_1, crystal_id_2, doi_1_mm, doi_2_mm,
        scanner=scanner,
        use_doi=sino_cfg.use_doi,
        interaction_depth_mm=sino_cfg.interaction_depth_mm,
    )

    # Drop NaNs (purely axial LORs) before histogramming
    good = np.isfinite(r) & np.isfinite(phi) & np.isfinite(z) & np.isfinite(dz)
    n_total = len(r)
    n_dropped_nan = int((~good).sum())
    samples = np.stack([r[good], phi[good], z[good], dz[good]], axis=-1)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)[good]

    edges = sino_cfg.bin_edges()
    bin_edges = [edges["r"], edges["phi"], edges["z"], edges["dz"]]
    sinogram, _ = np.histogramdd(samples, bins=bin_edges, weights=w)
    sinogram = sinogram.astype(np.float32)

    # In-range events are those that landed in a bin. The upper comparison is
    # inclusive, as in np.histogramdd, which puts the rightmost edge in the last
    # bin: with `<`, an event exactly on r_max/z_max/dz_max would be both
    # histogrammed and reported out of range.
    # At a fixed depth z lies on a lattice of half the crystal pitch and dz on
    # one of the pitch, so events can sit exactly on an edge of that lattice
    # (e.g. z_max_mm = 12). With the default edges (12.8 and 25.6 mm, also
    # lattice points) the float32 rounding of the endpoints puts them just
    # inside or just outside instead.
    in_range = (
        (samples[:, 0] >= edges["r"][0])  & (samples[:, 0] <= edges["r"][-1])
      & (samples[:, 1] >= edges["phi"][0]) & (samples[:, 1] <= edges["phi"][-1])
      & (samples[:, 2] >= edges["z"][0])  & (samples[:, 2] <= edges["z"][-1])
      & (samples[:, 3] >= edges["dz"][0]) & (samples[:, 3] <= edges["dz"][-1])
    )
    n_in_range = int(in_range.sum())
    n_out_of_range = int(samples.shape[0] - n_in_range)

    info = {
        "n_events_total": n_total,
        "n_events_axial_dropped": n_dropped_nan,
        "n_events_in_range": n_in_range,
        "n_events_out_of_range": n_out_of_range,
        "bin_edges": edges,
    }
    return sinogram, info
