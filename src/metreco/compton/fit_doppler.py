"""Calibrate the Doppler kernel of the Compton reconstruction.

The electron on which a photon scatters is bound and moving, so the scattering
angle computed from the measured energies differs from the geometric one even
with perfect detectors. This module measures that difference on simulated events
and writes the calibration read by
``metreco.compton.doppler_kernel.DopplerKMixCalibration``.

What is fitted
--------------
The density of the angular error of the cone,

    Delta = beta(energies) - beta(true geometry),

as a mixture of K zero-mean Gaussians whose widths and weights depend on beta:

    p(Delta | beta) = sum_c k_c(beta) N(Delta; 0, sigma_c(beta))

with log sigma_c(beta) [rad] and log k_c(beta) polynomials in beta [deg]. The
density has a cusp at zero and long tails, hence several components (K = 4 by
default). The means are fixed at zero: a bias belongs to the forward model, not
to the width of the kernel.

The input vertices must be the true ones (``companion`` table of
``metreco.compton.truth_listmode``): the reconstruction adds the position errors
of the detector to this width by itself, and fitting on blurred positions would
count them twice. beta is the angle computed from the energies, with E0 = E1 + E2
of each event; the reconstruction computes it with ``data.E0``.

Method
------
Expectation-maximisation in bins of beta, with the components sorted by width so
that component c is the same one in every bin, then a polynomial through the
values of the bins, weighted by the square root of their population. The log
reports the log-likelihood lost by the polynomial with respect to the bins.
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np

from metreco.compton.doppler_kernel import SCHEME_KMIX
from metreco.compton.listmode import read_listmode
from metreco.errors import ConfigError, NoEventsError

logger = logging.getLogger(__name__)


def _beta_deg_of_e1(e1_keV, E0_keV=511.0, m_e_keV=511.0):
    """Compton scattering angle of a scatter depositing `e1_keV`."""
    c = 1.0 - m_e_keV * e1_keV / (E0_keV * (E0_keV - e1_keV))
    return float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0))))


def _em_zero_mean_mixture(x, K, n_iter, tol=1e-7):
    """EM for a zero-mean K-Gaussian mixture on 1-D `x`. Returns (sigma, k, ll)."""
    n = len(x)
    x2 = x * x
    # Widths spread over the quantiles of |x|: the components must start on
    # different scales or EM collapses them onto the same one.
    q = np.percentile(np.abs(x), np.linspace(40.0, 99.5, K))
    sigma = np.maximum(q, 1e-6).astype(np.float64)
    k = np.full(K, 1.0 / K)

    prev = -np.inf
    for _ in range(n_iter):
        # responsibilities, in log space (the narrow component underflows)
        log_comp = (np.log(k)[:, None] - 0.5 * np.log(2.0 * np.pi)
                    - np.log(sigma)[:, None] - 0.5 * x2[None, :] / (sigma ** 2)[:, None])
        m = log_comp.max(axis=0)
        w = np.exp(log_comp - m)
        s = w.sum(axis=0)
        ll = float(np.mean(m + np.log(s)))
        r = w / s

        nk = r.sum(axis=1)
        k = nk / n
        sigma = np.sqrt((r * x2[None, :]).sum(axis=1) / np.maximum(nk, 1e-12))
        sigma = np.clip(sigma, 1e-6, 1.0)
        if ll - prev < tol:
            break
        prev = ll

    o = np.argsort(sigma)          # narrow -> wide, so bins stay comparable
    return sigma[o], k[o], ll


def _mixture_loglik(x, sigma, k):
    log_comp = (np.log(k)[:, None] - 0.5 * np.log(2.0 * np.pi)
                - np.log(sigma)[:, None] - 0.5 * (x * x)[None, :] / (sigma ** 2)[:, None])
    m = log_comp.max(axis=0)
    return float(np.mean(m + np.log(np.exp(log_comp - m).sum(axis=0))))


def _read_listmode(path) -> tuple[np.ndarray, np.ndarray]:
    """The events and the companion index of a list mode of ``truth-listmode``."""
    lm = read_listmode(path)
    with h5py.File(path, "r") as f:
        if "companion_index" not in f:
            raise ConfigError(
                f"{path} has no companion_index dataset, so its rows cannot be "
                f"matched to the companion table.")
        idx = f["companion_index"][:]
    if idx.shape != (len(lm),) or idx.dtype.kind not in "iu":
        raise ConfigError(
            f"{path}: companion_index must hold one integer per event ({len(lm)}), "
            f"got shape {idx.shape} of {idx.dtype}")
    return lm, idx


def _read_companion(path, idx: np.ndarray, listmode) -> tuple[np.ndarray, np.ndarray]:
    """``arm_deg`` and ``beta_energy_deg`` of the events of ``listmode``."""
    try:
        with np.load(path) as table:
            arm_deg, beta_deg = table["arm_deg"], table["beta_energy_deg"]
    except FileNotFoundError:
        raise
    except Exception as error:
        raise ConfigError(
            f"{path}: not a companion table (.npz with arm_deg and beta_energy_deg, "
            f"written by `metreco compton truth-listmode --companion`): "
            f"{type(error).__name__}: {error}") from error
    rows = min(len(arm_deg), len(beta_deg))
    if len(idx) and (idx.min() < 0 or idx.max() >= rows):
        raise ConfigError(
            f"{path} has {rows} rows, but companion_index of {listmode} goes up to "
            f"{int(idx.max())}: the two files do not belong together")
    return arm_deg[idx], beta_deg[idx]


def fit(
    listmode,
    companion,
    out,
    K: int = 4,
    poly_degree: int = 3,
    d_min: float = 0.0,
    e1_max: float | None = None,
    e1_min: float = 50.0,
    beta_range_deg=None,
    e_source_keV: float = 511.0,
    n_bins: int = 16,
    max_events: int = 8_000_000,
    em_iter: int = 400,
    seed: int = 20260823,
) -> dict:
    """Fit the angular-error mixture and write the calibration file.

    Parameters
    ----------
    listmode : path
        Compton listmode (.h5) with a ``companion_index`` dataset.
    companion : path
        Companion table (.npz) written with that listmode.
    out : path
        Calibration file (.npz).
    K : int
        Number of Gaussians.
    poly_degree : int
        Degree of the polynomials in beta.
    d_min : float
        Smallest distance between the two vertices (mm); use the value of
        ``data.d_min`` of the reconstruction.
    e1_max : float, optional
        Largest E1 (keV); use the value of ``data.E1_max`` of the reconstruction.
    e1_min : float
        Lower E1 threshold of the listmode (keV), used for the default range of
        beta.
    beta_range_deg : (float, float), optional
        Range of beta of the fit. Default: the angles of ``e1_min`` and of
        ``e1_max`` (or of the Compton edge).
    e_source_keV : float
        Energy of the source on which the listmode was selected.
    n_bins : int
        Bins in beta. Bins with fewer than 5000 events are skipped.
    max_events : int
        The fit uses a random subsample above this number.
    em_iter : int
        Largest number of EM iterations per bin.
    seed : int
        Seed of the subsample.

    Returns
    -------
    dict
        ``out`` (file written), ``n_events`` (in the listmode), ``n_selected``
        (after the cuts), ``n_fitted``, ``beta_range_deg``, ``bins`` (one dict
        per fitted bin: ``beta_deg`` centre, ``n``, ``sigma_rad``, ``k``),
        ``c_logsigma_rad`` and ``c_logk`` (K x (poly_degree + 1), highest power
        first), ``loglik_bins`` and ``loglik_polynomial`` (mean per event).

        The file holds ``scheme``, ``K``, ``c_logsigma_rad``, ``c_logk``,
        ``beta_range_deg``, ``E_source_keV``, ``poly_degree``, ``n_events``
        (events fitted), ``fit_population`` (input name and cuts),
        ``fit_d_min_mm`` and ``fit_E1_max_keV`` (inf without ``e1_max``).

    Raises
    ------
    ConfigError
        The listmode or the companion table cannot be read, or they do not
        belong together.
    NoEventsError
        Fewer than 10000 events after the cuts, or fewer usable bins than the
        polynomial needs.
    """
    rng = np.random.default_rng(seed)

    if beta_range_deg is None:
        # beta grows with E1, so the E1 cuts are the beta range of the data
        shoulder = 2.0 * e_source_keV ** 2 / (511.0 + 2.0 * e_source_keV)
        beta_range_deg = (_beta_deg_of_e1(e1_min, e_source_keV),
                          _beta_deg_of_e1(e1_max if e1_max else shoulder, e_source_keV))
        logger.info("beta range derived from E1 in [%s, %s] keV: [%.2f, %.2f] deg",
                    e1_min, e1_max, *beta_range_deg)

    lm, idx = _read_listmode(listmode)
    arm_deg, beta_deg = _read_companion(companion, idx, listmode)

    e1 = lm[:, 3].astype(np.float64)
    d = np.linalg.norm(lm[:, 4:7].astype(np.float64) - lm[:, 0:3].astype(np.float64), axis=1)

    lo, hi = beta_range_deg
    sel = (d >= d_min) & (beta_deg >= lo) & (beta_deg <= hi) & np.isfinite(arm_deg)
    if e1_max is not None:
        sel &= e1 <= e1_max
    n_sel = int(sel.sum())
    logger.info("%s events -> %s after d >= %s mm%s, beta in [%s, %s] deg", f"{len(lm):,}",
                f"{n_sel:,}", d_min, f", E1 <= {e1_max} keV" if e1_max else "", lo, hi)
    if n_sel < 10_000:
        raise NoEventsError("too few events to fit")

    arm = np.deg2rad(arm_deg[sel].astype(np.float64))
    beta = beta_deg[sel].astype(np.float64)
    if n_sel > max_events:
        take = rng.choice(n_sel, size=max_events, replace=False)
        arm, beta = arm[take], beta[take]
        logger.info("subsampled to %s for the fit", f"{len(arm):,}")

    edges = np.linspace(lo, hi, n_bins + 1)
    centres, sig_b, k_b, ll_b, n_b = [], [], [], [], []
    for i in range(n_bins):
        m = (beta >= edges[i]) & (beta < edges[i + 1] if i < n_bins - 1
                                  else beta <= edges[i + 1])
        if m.sum() < 5000:
            logger.info("bin %5.1f-%5.1f: %8d events, skipped", edges[i], edges[i + 1], m.sum())
            continue
        s, kk, ll = _em_zero_mean_mixture(arm[m], K, em_iter)
        centres.append(0.5 * (edges[i] + edges[i + 1]))
        sig_b.append(s)
        k_b.append(kk)
        ll_b.append(ll)
        n_b.append(int(m.sum()))
        logger.info("bin %5.1f-%5.1f: %8d events, sigma %s deg, k %s, ll %.4f",
                    edges[i], edges[i + 1], m.sum(),
                    np.array2string(np.rad2deg(s), precision=2, floatmode="fixed"),
                    np.array2string(kk, precision=3, floatmode="fixed"), ll)

    centres = np.asarray(centres)
    sig_b = np.asarray(sig_b)      # [B, K]
    k_b = np.asarray(k_b)
    if len(centres) <= poly_degree:
        raise NoEventsError(f"{len(centres)} usable bins cannot support degree {poly_degree}")

    # weight by bin population: the sparse high-beta bins must not steer the curve
    w = np.asarray(n_b, dtype=np.float64)
    c_logsigma = np.stack([np.polyfit(centres, np.log(sig_b[:, c]), poly_degree, w=np.sqrt(w))
                           for c in range(K)])
    c_logk = np.stack([np.polyfit(centres, np.log(k_b[:, c]), poly_degree, w=np.sqrt(w))
                       for c in range(K)])

    # What the smoothing costs: per-bin fit vs the polynomial evaluated there.
    ll_poly, ll_bin, tot = 0.0, 0.0, 0
    for j, cen in enumerate(centres):
        m = (beta >= edges[0]) & np.isclose(
            np.digitize(beta, edges[1:-1]), np.digitize(cen, edges[1:-1]))
        if not m.any():
            continue
        s = np.clip(np.exp([np.polyval(c, cen) for c in c_logsigma]), 1e-5, 1.0)
        kk = np.exp([np.polyval(c, cen) for c in c_logk])
        kk = kk / kk.sum()
        ll_poly += _mixture_loglik(arm[m], s, kk) * m.sum()
        ll_bin += ll_b[j] * m.sum()
        tot += int(m.sum())
    logger.info("mean log-likelihood: per bin %.5f -> polynomial %.5f (cost %+.5f nats/event)",
                ll_bin / tot, ll_poly / tot, ll_bin / tot - ll_poly / tot)

    pop = (f"{Path(listmode).name}, d>={d_min} mm"
           + (f", E1<={e1_max} keV" if e1_max else ""))
    out = Path(out)
    if out.suffix != ".npz":
        out = out.with_name(out.name + ".npz")   # the name np.savez would use
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        scheme=np.array([SCHEME_KMIX]),
        K=np.array([K]),
        c_logsigma_rad=c_logsigma,
        c_logk=c_logk,
        beta_range_deg=np.array([lo, hi]),
        E_source_keV=np.array([e_source_keV]),
        poly_degree=np.array([poly_degree]),
        n_events=np.array([len(arm)]),
        fit_population=np.array([pop]),
        fit_d_min_mm=np.array([d_min], dtype=np.float64),
        fit_E1_max_keV=np.array([np.inf if e1_max is None else e1_max], dtype=np.float64),
    )
    logger.info("wrote %s", out)
    return {
        "out": out,
        "n_events": len(lm),
        "n_selected": n_sel,
        "n_fitted": len(arm),
        "beta_range_deg": (float(lo), float(hi)),
        "bins": [dict(beta_deg=float(c), n=n, sigma_rad=s, k=kk)
                 for c, n, s, kk in zip(centres, n_b, sig_b, k_b)],
        "c_logsigma_rad": c_logsigma,
        "c_logk": c_logk,
        "loglik_bins": ll_bin / tot,
        "loglik_polynomial": ll_poly / tot,
    }
