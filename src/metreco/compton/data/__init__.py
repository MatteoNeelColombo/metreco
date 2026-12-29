"""Physics constants and Doppler calibrations shipped with the package.

The calibrations are K-component Gaussian mixtures of the angular error of
simulated Compton events in the 12-module LYSO ring (see ``doppler_kernel``).
Each one is valid for one source energy. All but the default 511 keV one record
the event selection of the fit in ``fit_d_min_mm`` and ``fit_E1_max_keV``.
"""
from pathlib import Path

_DATA = Path(__file__).resolve().parent

# Largest distance between a source energy and a calibrated line: enough for the
# usual rounded values (364, 662, 909, 1275 keV), far below the line spacing.
_ENERGY_TOLERANCE_KEV = 1.5

# Line energy [keV] -> calibration used when a configuration names none.
# doppler_mixture_k4_511_12mod_dmin10_e250.npz is not in the table: it is used
# only when a configuration asks for it by path.
_CALIBRATIONS = {
    364.49: "doppler_mixture_k4_364_12mod_dmin10_e148.npz",
    511.0: "doppler_mixture_k4_pipeline511_12mod.npz",
    661.7: "doppler_mixture_k4_662_12mod_dmin10_e366.npz",
    909.15: "doppler_mixture_k4_909_12mod_dmin10_e573.npz",
    1274.5: "doppler_mixture_k4_1274_12mod_dmin10_e898.npz",
}


def constants_path() -> Path:
    """The packaged ``constants.yaml``."""
    return _DATA / "constants.yaml"


def packaged_calibration(E_source_keV: float) -> Path | None:
    """The packaged Doppler calibration for a source energy, or ``None``.

    A calibration is returned when ``E_source_keV`` is within 1.5 keV of one of
    the calibrated lines: 364.49, 511, 661.7, 909.15 or 1274.5 keV.
    """
    energy = min(_CALIBRATIONS, key=lambda line: abs(line - E_source_keV))
    if abs(energy - E_source_keV) > _ENERGY_TOLERANCE_KEV:
        return None
    return _DATA / _CALIBRATIONS[energy]
