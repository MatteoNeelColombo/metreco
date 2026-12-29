"""Per-event random-coincidence estimation.

Formula
-------
For two crystals ``i`` and ``j`` with singles rates ``S_i``, ``S_j`` (cps),
the expected number of random coincidences on that pair during an acquisition
of length ``T_acq`` (s) is::

    R_ij = k * W * S_i * S_j * T_acq

where:

* ``W`` is the coincidence window (``coincidence_window_ns``, here in s): two
  singles are paired when their time difference is at most ``W``, whichever
  comes first, so the acceptance interval is ``2W`` wide (the extraction chains
  such gaps: singles whose successive differences are all at most ``W`` form one
  bunch);
* ``k`` (``multiples_policy_scale``) is 2 by default, which accounts for that
  interval; it is a parameter so that another treatment of multiple
  coincidences can be represented;
* the singles rate is the rate of each crystal after the energy window.

Consistency with the extraction
-------------------------------
The simulation output is raw singles, so this module repeats on them the energy
selection of :mod:`metreco.common.io.coincidence_processor`: the blur of an
isolated single, then the photopeak window. The blur law is therefore a
parameter here too (``sc_blur_law``/``sc_energy_sigma_keV``, same names and
defaults as ``CoincidenceConfig``); it must be the one of the listmode being
corrected, or the singles counted are not those that the listmode was made
from. The extraction gives a different energy width to singles that share a
submodule with another one (``noise.cluster_energy_sigma_keV``); that is not
reproduced here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import uproot

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.common.io.gate_ids import gate_ids_to_crystal_id, parse_opengate_volume_id
from metreco.common.io.listmode_hdf5 import check_crystal_ids, read_listmode
from metreco.errors import ConfigError
from metreco.common.io.coincidence_processor import (
    SC_BLUR_REF_KEV,
    photopeak_window_keV,
    sc_blur_sigma_keV,
)


def _apply_sc_blur(
    energy_keV: np.ndarray,
    *,
    ref_keV: float = 511.0,
    fwhm_ref: float = 0.12,
    rng: np.random.Generator | None = None,
    sc_blur_law: str = "fixed",
    sc_energy_sigma_keV: float = 0.0,
) -> np.ndarray:
    """Add the energy noise of an isolated single to ``energy_keV``.

    The sigma comes from ``coincidence_processor.sc_blur_sigma_keV``, the same
    function as in the extraction, so the two cannot diverge. ``ref_keV`` must
    equal ``SC_BLUR_REF_KEV``.
    """
    if rng is None:
        rng = np.random.default_rng()
    if float(ref_keV) != SC_BLUR_REF_KEV:
        raise ValueError(
            f"ref_keV={ref_keV} but the shared SC blur is defined at "
            f"{SC_BLUR_REF_KEV} keV; change SC_BLUR_REF_KEV instead of passing "
            "a different reference here, so the digitizer and the randoms "
            "estimate cannot diverge."
        )
    sigma = sc_blur_sigma_keV(energy_keV, fwhm_ref,
                              fixed_sigma_keV=sc_energy_sigma_keV,
                              law=sc_blur_law)
    return energy_keV + rng.normal(0.0, sigma, size=energy_keV.shape)


def count_singles_per_crystal(
    raw_singles_paths: list[Path],
    *,
    energy_window_keV: tuple[float, float] | None = None,
    energy_resolution: float = 0.12,
    min_energy_keV: float = 50.0,
    config: ScannerConfig = DEFAULT_CONFIG,
    rng: np.random.Generator | None = None,
    sc_blur_law: str = "fixed",
    sc_energy_sigma_keV: float = 0.0,
) -> np.ndarray:
    """Count singles per crystal across a list of raw-singles ROOT files.

    Applies the energy blur of an isolated single and the photopeak window (see
    the module docstring), so that the counts are those of the singles after the
    window.

    Parameters
    ----------
    raw_singles_paths : list of Path
        ``*_raw_singles.root`` files produced by :mod:`metreco.simulation`.
    energy_window_keV : (min, max)
        Photopeak window; None = that of the 511 keV line, the default of
        ``CoincidenceConfig``.
    energy_resolution : float
        Energy FWHM at 511 keV (default 0.12).
    min_energy_keV : float
        Singles whose energy before the blur is not above this value are
        discarded.
    config : ScannerConfig
    rng : np.random.Generator, optional
        Pass a seeded generator for reproducibility.
    sc_blur_law, sc_energy_sigma_keV
        Must match the ``CoincidenceConfig`` that produced the listmode this
        randoms estimate corrects; same names, same defaults.

    Returns
    -------
    counts : int64 array of shape (config.n_crystals,)
    """
    counts = np.zeros(config.n_crystals, dtype=np.int64)
    for path in raw_singles_paths:
        try:
            with uproot.open(str(path)) as f:
                arr = f["Singles"].arrays(
                    ["PreStepUniqueVolumeID", "TotalEnergyDeposit"], library="np"
                )
            vids = arr["PreStepUniqueVolumeID"]
            energy_keV = arr["TotalEnergyDeposit"].astype(np.float64) * 1000.0
        except (FileNotFoundError, MemoryError):
            raise
        except Exception as error:  # uproot fails in many ways on a damaged file
            raise ConfigError(f"{path}: not a usable raw-singles file: "
                              f"{type(error).__name__}: {error}") from error

        keep = energy_keV > min_energy_keV
        vids = vids[keep]
        energy_keV = energy_keV[keep]

        energy_keV = _apply_sc_blur(
            energy_keV, ref_keV=511.0, fwhm_ref=energy_resolution, rng=rng,
            sc_blur_law=sc_blur_law, sc_energy_sigma_keV=sc_energy_sigma_keV,
        )
        emin, emax = (energy_window_keV if energy_window_keV is not None
                      else photopeak_window_keV())
        keep = (energy_keV >= emin) & (energy_keV <= emax)
        vids = vids[keep]

        if len(vids) == 0:
            continue
        rsector, submodule, crystal = parse_opengate_volume_id(vids)
        cids = gate_ids_to_crystal_id(rsector, submodule, crystal)
        u, c = np.unique(cids, return_counts=True)
        counts[u] += c
    return counts


def per_event_randoms(
    listmode_paths: list[Path],
    singles_rate: np.ndarray,
    *,
    coincidence_window_ns: float = 1.5,
    t_acq_s: float,
    multiples_policy_scale: float = 2.0,
) -> np.ndarray:
    """For every coincidence, the expected randoms R_ij of its crystal pair.

    Parameters
    ----------
    listmode_paths : list of Path
        HDF5 listmode files produced by ``metreco extract``.
    singles_rate : float array (n_crystals,)
        Per-crystal singles rate in cps (typically
        ``count_singles_per_crystal(...) / T_acq``).
    coincidence_window_ns : float
        Maximum time difference of a coincidence (default 1.5 ns, as
        ``CoincidenceConfig``).
    t_acq_s : float
        Total acquisition time across all runs.
    multiples_policy_scale : float
        ``k`` in the randoms formula (see the module docstring).

    Returns
    -------
    randoms : float32 array, one value per listmode event, concatenated
        across files in the input order.
    """
    tau_s = coincidence_window_ns * 1e-9
    out = []
    for path in listmode_paths:
        data = read_listmode(path)
        c1 = np.asarray(data["crystal_id_1"])
        c2 = np.asarray(data["crystal_id_2"])
        check_crystal_ids(path, c1, c2, len(singles_rate))
        r = (
            multiples_policy_scale
            * tau_s
            * singles_rate[c1]
            * singles_rate[c2]
            * t_acq_s
        )
        out.append(r.astype(np.float32))
    if not out:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(out)


def total_randoms_all_pairs(
    singles_rate: np.ndarray,
    *,
    coincidence_window_ns: float,
    t_acq_s: float,
    multiples_policy_scale: float = 2.0,
) -> float:
    """Expected total random coincidences summed over *all* crystal pairs.

    Uses the closed form ``k * W * T_acq * ((ΣS)^2 - ΣS^2) / 2``, the sum of
    R_ij over all pairs of distinct crystals. It includes pairs that the
    extraction never writes (sector gap below ``min_sector_gap``), so it is an
    upper bound for the randoms in the listmode; do not compare it with the sum
    of the per-event values, which counts R_ij once per event rather than once
    per pair.
    """
    tau_s = coincidence_window_ns * 1e-9
    sum_s = float(singles_rate.sum())
    sum_s2 = float((singles_rate ** 2).sum())
    return multiples_policy_scale * tau_s * t_acq_s * (sum_s ** 2 - sum_s2) / 2.0
