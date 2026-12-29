"""The camera ring generated from the `scanner:` block."""
import math

import pytest

from metreco.compton.coresi.single_layer_camera import setup_single_layer_cameras
from metreco.compton.geometry import ring_cameras
from metreco.errors import ConfigError


def _position(Oy, Oz, center):
    return {"Ox": [0, 0, 1], "Oy": [*Oy, 0], "Oz": [*Oz, 0], "center": [*center, 0]}


# The 12-module ring as written by hand in a configuration file.
HANDWRITTEN = {
    "n_cameras": 12,
    "common_attributes": {
        "material": "LYSO",
        "size": [51.13, 51.13, 20.0],
        "frame_origin": [0, 0, 0],
        "crystal_pitch_mm": 1.6,
        "n_crystals_per_submodule": 16,
    },
    "position_0": _position((0, 1), (-1, 0), (100.0, 0.0)),
    "position_1": _position((-0.5, 0.866025), (-0.866025, -0.5), (86.6025, 50.0)),
    "position_2": _position((-0.866025, 0.5), (-0.5, -0.866025), (50.0, 86.6025)),
    "position_3": _position((-1, 0), (0, -1), (0.0, 100.0)),
    "position_4": _position((-0.866025, -0.5), (0.5, -0.866025), (-50.0, 86.6025)),
    "position_5": _position((-0.5, -0.866025), (0.866025, -0.5), (-86.6025, 50.0)),
    "position_6": _position((0, -1), (1, 0), (-100.0, 0.0)),
    "position_7": _position((0.5, -0.866025), (0.866025, 0.5), (-86.6025, -50.0)),
    "position_8": _position((0.866025, -0.5), (0.5, 0.866025), (-50.0, -86.6025)),
    "position_9": _position((1, 0), (0, 1), (0.0, -100.0)),
    "position_10": _position((0.866025, 0.5), (-0.5, 0.866025), (50.0, -86.6025)),
    "position_11": _position((0.5, 0.866025), (-0.866025, 0.5), (86.6025, -50.0)),
}


def test_generated_ring_equals_the_handwritten_cameras():
    ring = ring_cameras()
    assert ring["position_1"] == {
        "Ox": [0, 0, 1], "Oy": [-0.5, 0.866025, 0],
        "Oz": [-0.866025, -0.5, 0], "center": [86.6025, 50.0, 0]}
    assert ring == HANDWRITTEN


def test_generated_ring_has_no_negative_zero():
    for name, position in ring_cameras().items():
        if name.startswith("position_"):
            for vector in position.values():
                assert all(math.copysign(1, v) == 1 for v in vector if v == 0), name


def test_ring_parameters_set_radius_and_crystal_length():
    ring = ring_cameras(n_sectors=4, scanner_radius_mm=80.0, crystal_length_mm=10.0)
    assert ring["n_cameras"] == 4
    assert ring["common_attributes"]["size"] == [51.13, 51.13, 10.0]
    assert ring["position_1"]["center"] == [0.0, 75.0, 0]
    assert len(setup_single_layer_cameras(ring)) == 4


@pytest.mark.parametrize("bad", [{"n_sectors": 0}, {"n_sectors": 2.5},
                                 {"scanner_radius_mm": 5.0}, {"crystal_length_mm": 0.0}])
def test_impossible_rings_are_refused(bad):
    with pytest.raises(ConfigError):
        ring_cameras(**bad)


@pytest.mark.parametrize("overlapping", [{"n_sectors": 13}, {"scanner_radius_mm": 105.0},
                                         {"crystal_length_mm": 30.0}])
def test_overlapping_modules_are_refused(overlapping):
    with pytest.raises(ConfigError, match="overlap"):
        ring_cameras(**overlapping)


@pytest.mark.parametrize("fitting", [{}, {"n_sectors": 1}, {"n_sectors": 2},
                                     {"scanner_radius_mm": 106.0}])
def test_modules_that_do_not_overlap_are_accepted(fitting):
    ring_cameras(**fitting)
