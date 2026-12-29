"""Per-event Gaussian mixture kernel for Doppler broadening.

The angular-error density is fitted directly in radians as a function of β,
without any analytical Ribberfors σ. A calibration is valid only for the source
energy it was made with (β ⇔ E1 is one-to-one at fixed E0). There are two
schemes, both stored as polynomials in β [deg] in an ``.npz`` file:

- ``direct_sigma_rad``, two components: ``c_sigma1_rad``, ``c_sigma2_rad``,
  ``c_logk1``, ``c_logk2``;
- ``direct_sigma_rad_kmix``, K components: ``c_logsigma_rad`` and ``c_logk``
  (one row per component), ``K``.

Both also store ``scheme``, ``beta_range_deg``, ``E_source_keV``,
``poly_degree`` and ``n_events``.
"""
from __future__ import annotations

from contextlib import contextmanager
from logging import getLogger
from metreco.errors import ConfigError
from pathlib import Path

import numpy as np

from metreco.compton.data import packaged_calibration

logger = getLogger("CORESI")


def _warn_beta_out_of_calibration(beta_deg, lo: float, hi: float, who: str) -> None:
    """Say so when beta leaves the calibrated range, instead of clamping silently.

    Clamping is the right behaviour — extrapolating a polynomial fit past its
    data is worse — but doing it without a word means the width reported for
    those events is the value at the edge of the fit rather than a fit to them,
    and nothing downstream can tell. Logged once per call with the fraction
    affected, not once per event.
    """
    b = np.asarray(beta_deg)
    n_out = int(((b < lo) | (b > hi)).sum())
    if n_out:
        logger.warning(
            f"{who}: {n_out}/{b.size} events ({100.0 * n_out / b.size:.1f} %) have "
            f"beta outside the calibrated range [{lo:.1f}, {hi:.1f}] deg and are "
            f"clamped to its edge — their kernel width is the fit's boundary "
            f"value, not a fit to them."
        )

SCHEME_DIRECT = "direct_sigma_rad"


class DopplerMixtureCalibration:
    """Holds the 4 polynomial coefficient arrays + metadata."""

    def __init__(self, scheme, c_sigma1_rad, c_sigma2_rad, c_logk1, c_logk2,
                 beta_range_deg, E_source_keV, poly_degree, n_events):
        self.scheme = str(scheme)
        if self.scheme != SCHEME_DIRECT:
            raise ConfigError(
                f"Unsupported Doppler mixture scheme '{self.scheme}'. "
                f"Only '{SCHEME_DIRECT}' is supported."
            )
        self.c_sigma1_rad = np.asarray(c_sigma1_rad, dtype=np.float64)
        self.c_sigma2_rad = np.asarray(c_sigma2_rad, dtype=np.float64)
        self.c_logk1 = np.asarray(c_logk1, dtype=np.float64)
        self.c_logk2 = np.asarray(c_logk2, dtype=np.float64)
        self.beta_range_deg = tuple(beta_range_deg)
        self.E_source_keV = float(np.asarray(E_source_keV).ravel()[0])
        self.poly_degree = int(np.asarray(poly_degree).ravel()[0])
        self.n_events = int(np.asarray(n_events).ravel()[0])

    @classmethod
    def load(cls, path):
        d = np.load(path)
        scheme = str(np.asarray(d["scheme"]).ravel()[0]) if "scheme" in d.files else None
        if scheme != SCHEME_DIRECT:
            raise ConfigError(
                f"Calibration file {path} has scheme '{scheme}', expected "
                f"'{SCHEME_DIRECT}'. Recalibrate with "
                f"`metreco compton fit-doppler`."
            )
        return cls(scheme=scheme,
                   c_sigma1_rad=d["c_sigma1_rad"], c_sigma2_rad=d["c_sigma2_rad"],
                   c_logk1=d["c_logk1"], c_logk2=d["c_logk2"],
                   beta_range_deg=d["beta_range_deg"],
                   E_source_keV=d["E_source_keV"], poly_degree=d["poly_degree"],
                   n_events=d["n_events"])

    def mixture_params(self, beta_deg):
        """Return (σ1, σ2, k1, k2) for the given β (in deg).

        σ1, σ2 are in **radians** (use directly, no analytical σ scaling).
        k1, k2 are renormalised so k1+k2=1 per event. β is clamped to the
        calibration range.
        """
        _warn_beta_out_of_calibration(beta_deg, self.beta_range_deg[0],
                                      self.beta_range_deg[1], type(self).__name__)
        beta_clamped = np.clip(beta_deg, self.beta_range_deg[0], self.beta_range_deg[1])
        s1 = np.polyval(self.c_sigma1_rad, beta_clamped)
        s2 = np.polyval(self.c_sigma2_rad, beta_clamped)
        # floor at 1e-5 rad (≈6e-4°) to avoid pathological spikes
        s1 = np.clip(s1, 1.0e-5, 0.5)  # 0.5 rad ≈ 28°
        s2 = np.clip(s2, 1.0e-5, 1.0)  # 1 rad ≈ 57°
        k1 = np.exp(np.polyval(self.c_logk1, beta_clamped))
        k2 = np.exp(np.polyval(self.c_logk2, beta_clamped))
        # Ensure narrow < wide (symmetry swap if the polynomial overshoots),
        # CARRYING THE WEIGHTS WITH THE WIDTHS: where the two sigma polynomials
        # cross inside beta_range, swapping the sigmas alone would give the
        # narrow width the weight of the wide component.
        swap = s1 > s2
        s1, s2 = np.where(swap, s2, s1), np.where(swap, s1, s2)
        k1, k2 = np.where(swap, k2, k1), np.where(swap, k1, k2)
        Z = k1 + k2
        return s1, s2, k1 / Z, k2 / Z


SCHEME_KMIX = "direct_sigma_rad_kmix"


class DopplerKMixCalibration:
    """K-component Gaussian mixture, K >= 2.

    Two Gaussians cannot represent the measured angular-error density: the data
    have a cusp at Delta=0 and a tail decaying over three decades (a continuum of
    scales), so a 2-component fit leaves a plateau between 5 and 15 degrees. K=4
    is what the packaged calibrations use.

    Stored as polynomials in beta [deg] of log(sigma_c) [rad] and log(k_c); the
    logs guarantee positive widths and weights whatever the polynomial does.
    """

    def __init__(self, c_logsigma_rad, c_logk, beta_range_deg, E_source_keV,
                 poly_degree, n_events, K):
        self.scheme = SCHEME_KMIX
        self.c_logsigma_rad = np.asarray(c_logsigma_rad, dtype=np.float64)
        self.c_logk = np.asarray(c_logk, dtype=np.float64)
        self.K = int(np.asarray(K).ravel()[0])
        if self.c_logsigma_rad.shape[0] != self.K or self.c_logk.shape[0] != self.K:
            raise ConfigError(
                f"K={self.K} but coefficient arrays have shapes "
                f"{self.c_logsigma_rad.shape} / {self.c_logk.shape}")
        self.beta_range_deg = tuple(np.asarray(beta_range_deg).ravel()[:2])
        self.E_source_keV = float(np.asarray(E_source_keV).ravel()[0])
        self.poly_degree = int(np.asarray(poly_degree).ravel()[0])
        self.n_events = int(np.asarray(n_events).ravel()[0])

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(c_logsigma_rad=d["c_logsigma_rad"], c_logk=d["c_logk"],
                   beta_range_deg=d["beta_range_deg"], E_source_keV=d["E_source_keV"],
                   poly_degree=d["poly_degree"], n_events=d["n_events"], K=d["K"])

    def mixture_params(self, beta_deg):
        """Return (sigma, k) each of shape (K, N). sigma in radians, sum_c k_c = 1."""
        _warn_beta_out_of_calibration(beta_deg, self.beta_range_deg[0],
                                      self.beta_range_deg[1], type(self).__name__)
        b = np.clip(beta_deg, self.beta_range_deg[0], self.beta_range_deg[1])
        s = np.exp(np.stack([np.polyval(c, b) for c in self.c_logsigma_rad]))
        s = np.clip(s, 1.0e-5, 1.0)
        k = np.exp(np.stack([np.polyval(c, b) for c in self.c_logk]))
        return s, k / k.sum(axis=0, keepdims=True)


@contextmanager
def _readable(path):
    """Turn the failure to read a calibration file into one error that names it."""
    try:
        yield
    except (FileNotFoundError, ConfigError):
        raise
    except Exception as error:
        raise ConfigError(
            f"{path}: not a Doppler calibration (.npz written by `metreco compton "
            f"fit-doppler`): {type(error).__name__}: {error}") from error


def resolve_calibration(calib_path, E_source_keV):
    """Return the calibration path to use, raising if it cannot be honoured.

    A path given in ``calib_path`` is used as it is. Without one the calibration
    packaged for ``E_source_keV`` is taken (see
    :func:`metreco.compton.data.packaged_calibration`). Either way the file must
    exist: a silent fallback to the single Gaussian would change the
    reconstruction without saying so. The Gaussian angular kernel is wrong in
    shape, not just in width (the measured angular error has a cusp at zero and
    a tail spanning three decades), and pushes unexplained events onto the FOV
    boundary. Pass the string ``"single_gauss"`` to ask for it on purpose.
    """
    if isinstance(calib_path, str) and calib_path.strip().lower() == "single_gauss":
        return None
    energy = float(np.asarray(E_source_keV).ravel()[0])
    p = Path(calib_path) if calib_path else packaged_calibration(energy)
    if p is not None and p.exists():
        return str(p)
    missing = (f"Doppler calibration not found: {p}" if p is not None
               else f"No packaged Doppler calibration for {energy:g} keV.")
    if calib_path and packaged_calibration(energy) is not None:
        missing += (f"\n  Removing data.doppler_calib uses the calibration packaged "
                    f"for {energy:g} keV.")
    raise FileNotFoundError(
        f"{missing}\n"
        f"  Build one with `metreco compton fit-doppler` and name it in "
        f"data.doppler_calib, or set data.doppler_calib: single_gauss to ask for "
        f"the single-Gaussian kernel explicitly.")


def warn_if_cuts_differ(calib_path, d_min, E1_max) -> None:
    """Warn when the event selection differs from the one of the calibration fit.

    Only calibrations that record ``fit_d_min_mm`` / ``fit_E1_max_keV`` are
    checked. ``d_min`` and ``E1_max`` are ``data.d_min`` and ``data.E1_max``
    (``None``: no cut).
    """
    with _readable(calib_path), np.load(calib_path) as d:
        if "fit_d_min_mm" not in d.files or "fit_E1_max_keV" not in d.files:
            return
        fit_d_min = float(d["fit_d_min_mm"].ravel()[0])
        fit_E1_max = float(d["fit_E1_max_keV"].ravel()[0])  # inf: no cut
    d_min = float(d_min or 0.0)
    run_E1_max = np.inf if E1_max is None else float(E1_max)
    if (abs(d_min - fit_d_min) > 0.05
            or (run_E1_max != fit_E1_max and not abs(run_E1_max - fit_E1_max) <= 0.5)):
        fitted = ("no E1_max" if np.isinf(fit_E1_max)
                  else f"E1_max = {fit_E1_max:g} keV")
        logger.warning(
            f"The Doppler calibration {Path(calib_path).name} was fitted with "
            f"d_min = {fit_d_min:g} mm and {fitted}, this run "
            f"uses data.d_min = {d_min:g} mm and data.E1_max = {E1_max} keV."
        )


def load_default_calibration(calib_path=None):
    """Load a Doppler calibration, dispatching on its scheme.

    Returns a 2-component (`DopplerMixtureCalibration`) or K-component
    (`DopplerKMixCalibration`) object; both expose `mixture_params(beta_deg)`,
    the first returning (s1, s2, k1, k2) and the second (sigma[K,N], k[K,N]).
    """
    if calib_path is None:
        return None
    p = Path(calib_path)
    if not p.exists():
        return None
    with _readable(p):
        d = np.load(p)
        scheme = str(np.asarray(d["scheme"]).ravel()[0]) if "scheme" in d.files else None
        if scheme == SCHEME_KMIX:
            return DopplerKMixCalibration.load(p)
        return DopplerMixtureCalibration.load(p)
