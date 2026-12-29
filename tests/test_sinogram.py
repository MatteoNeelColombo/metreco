"""Sinogram coordinates of a LOR do not depend on the order of its crystals."""

import numpy as np
import pytest

from metreco.common.geometry.constants import DEFAULT_CONFIG as SCANNER
from metreco.pet.sinogram.coords import events_to_sino_coords

# sector pairs that are mirror images about the y axis: they hold LORs along x
X_PAIRS = [(0, 6), (1, 5), (2, 4), (7, 11), (8, 10)]


def _x_sector_pairs():
    """All transverse crystal pairs of X_PAIRS, the two in different axial rows."""
    nt = SCANNER.crystals_per_sector_trans
    t1, t2 = (t.ravel() for t in np.meshgrid(np.arange(nt), np.arange(nt)))
    c1 = [s1 * SCANNER.crystals_per_sector + 3 * nt + t1 for s1, _ in X_PAIRS]
    c2 = [s2 * SCANNER.crystals_per_sector + 20 * nt + t2 for _, s2 in X_PAIRS]
    return np.concatenate(c1), np.concatenate(c2)


def _random_pairs():
    rng = np.random.default_rng(0)
    c1, c2 = rng.integers(0, SCANNER.n_crystals, (2, 100_000))
    other_sector = c1 // SCANNER.crystals_per_sector != c2 // SCANNER.crystals_per_sector
    return c1[other_sector], c2[other_sector]


@pytest.mark.parametrize("pairs", [_x_sector_pairs, _random_pairs])
def test_sino_coords_do_not_depend_on_crystal_order(pairs):
    c1, c2 = pairs()
    one = events_to_sino_coords(c1, c2, None, None, SCANNER, use_doi=False)
    other = events_to_sino_coords(c2, c1, None, None, SCANNER, use_doi=False)
    for name, a, b in zip(("r", "phi", "z", "dz"), one, other):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9, err_msg=name)
    phi = one[1]
    assert phi.min() >= 0 and phi.max() < np.pi
