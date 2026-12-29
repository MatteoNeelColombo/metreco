"""Camera geometry of the cylindrical ring, as the `cameras:` block of a config."""
from math import cos, isfinite, pi, sin, tan
from numbers import Integral, Real

from metreco.errors import ConfigError

_FACE_SIZE_MM = 51.13
_CRYSTAL_PITCH_MM = 1.6
_CRYSTALS_PER_SUBMODULE = 16


def _rounded(values, digits: int) -> list[float]:
    # + 0.0 turns -0.0 into 0.0
    return [round(float(v), digits) + 0.0 for v in values]


def _require_length(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ConfigError(f"scanner.{name} must be a finite number, got {value!r}")


def ring_cameras(n_sectors: int = 12, scanner_radius_mm: float = 110.0,
                 crystal_length_mm: float = 20.0) -> dict:
    """The complete `cameras` block of a ring of identical LYSO modules.

    ``scanner_radius_mm`` is the radius of the module centres, so the front face
    of the crystals is at ``scanner_radius_mm - crystal_length_mm / 2``. Sector
    ``k`` sits at the angle ``2 pi k / n_sectors``; its ``Oz`` points to the ring
    axis and its ``Ox`` along that axis.

    Two limits: the ``crystal_lattice`` sensitivity model accepts only the ring
    of 12 sectors, and the module face is fixed at 51.13 mm, so too many sectors
    or too small a radius would make adjacent modules overlap (refused).
    """
    if isinstance(n_sectors, bool) or not isinstance(n_sectors, Integral) or n_sectors < 1:
        raise ConfigError(f"scanner.n_sectors must be a positive integer, got {n_sectors!r}")
    _require_length("scanner_radius_mm", scanner_radius_mm)
    _require_length("crystal_length_mm", crystal_length_mm)
    if not crystal_length_mm > 0:
        raise ConfigError(f"scanner.crystal_length_mm must be positive, got {crystal_length_mm!r}")
    if not scanner_radius_mm > crystal_length_mm / 2:
        raise ConfigError(
            f"scanner.scanner_radius_mm = {scanner_radius_mm!r} must exceed half the "
            f"crystal length ({crystal_length_mm / 2:g} mm)")
    # Seen along the ring axis, a module stays inside its sector of 2 pi / n as
    # long as the corners of its front face do (it only gets further inside at
    # larger radii).
    front_radius = scanner_radius_mm - crystal_length_mm / 2
    if n_sectors > 1 and _FACE_SIZE_MM / 2 > front_radius * tan(pi / n_sectors):
        raise ConfigError(
            f"scanner: adjacent modules overlap. {n_sectors} faces of {_FACE_SIZE_MM} mm "
            f"need a front-face radius of at least "
            f"{_FACE_SIZE_MM / 2 / tan(pi / n_sectors):.2f} mm, got {front_radius:g} mm")

    cameras = {
        "n_cameras": n_sectors,
        "common_attributes": {
            "material": "LYSO",
            "size": [_FACE_SIZE_MM, _FACE_SIZE_MM, float(crystal_length_mm)],
            "frame_origin": [0, 0, 0],
            "crystal_pitch_mm": _CRYSTAL_PITCH_MM,
            "n_crystals_per_submodule": _CRYSTALS_PER_SUBMODULE,
        },
    }
    radius = scanner_radius_mm - crystal_length_mm / 2
    for k in range(n_sectors):
        phi = 2 * pi * k / n_sectors
        cameras[f"position_{k}"] = {
            "Ox": [0, 0, 1],
            "Oy": _rounded((-sin(phi), cos(phi)), 6) + [0],
            "Oz": _rounded((-cos(phi), -sin(phi)), 6) + [0],
            "center": _rounded((radius * cos(phi), radius * sin(phi)), 4) + [0],
        }
    return cameras
