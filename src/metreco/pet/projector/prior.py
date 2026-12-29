"""Relative Difference Prior (RDP) for regularized reconstruction."""

from __future__ import annotations

import torch


# 26-neighborhood: (dx, dy, dz, weight)
# weight = 1/distance = 1 for face, 1/sqrt(2) for edge, 1/sqrt(3) for corner
_NEIGHBORS_26 = []
for dx in (-1, 0, 1):
    for dy in (-1, 0, 1):
        for dz in (-1, 0, 1):
            if dx == 0 and dy == 0 and dz == 0:
                continue
            dist = (dx**2 + dy**2 + dz**2) ** 0.5
            _NEIGHBORS_26.append((dx, dy, dz, 1.0 / dist))


def _shift_zero_pad(image: torch.Tensor, dx: int, dy: int, dz: int) -> torch.Tensor:
    """Neighbour lookup at offset (dx, dy, dz), zero outside the volume.

    Zero padding (not ``torch.roll``, which wraps around and would make opposite
    faces of the volume neighbours of each other) states that there is no
    activity outside the reconstructed volume. The Compton quadratic penalty
    (``conv3d(padding=1)`` in ``compton/coresi/algorithm.py``) uses the same
    convention.
    """
    out = torch.zeros_like(image)
    # Destination slice on each axis, and the matching source slice.
    def spans(d, n):
        if d > 0:
            return slice(0, n - d), slice(d, n)
        if d < 0:
            return slice(-d, n), slice(0, n + d)
        return slice(0, n), slice(0, n)

    nx, ny, nz = image.shape
    dxo, dxi = spans(dx, nx)
    dyo, dyi = spans(dy, ny)
    dzo, dzi = spans(dz, nz)
    out[dxo, dyo, dzo] = image[dxi, dyi, dzi]
    return out


def rdp_gradient(
    image: torch.Tensor,
    beta: float,
    gamma: float = 2.0,
    delta: float = 1e-5,
) -> torch.Tensor:
    """Compute the gradient of the Relative Difference Prior.

    RDP penalty: sum_i sum_j w_ij * (x_i - x_j)^2 / (x_i + x_j + gamma*|x_i - x_j| + delta)

    FACTOR OF TWO, to be aware of when choosing beta. The double sum counts
    every pair of voxels twice and the summand is symmetric, so for a voxel away
    from the edges of the volume the derivative of the sum above is
    2 * sum_j d/dx_i f(x_i, x_j). This function returns beta * sum_j of those
    terms, i.e. half of it: the gradient of beta/2 times the penalty. The
    neighbours outside the volume enter with x_j = 0; at the edges this is the
    gradient of a penalty in which these pairs also count twice.

    STIR's RelativeDifferencePrior defines its value with a factor 1/2, so its
    gradient has the same normalisation as this one (its neighbour weights and
    edge handling can differ). With ``prior_strength`` (the default) beta is
    scaled automatically and the factor cancels; it matters only for an explicit
    ``prior_beta``.

    The reconstruction keeps the voxels outside its mask at 0, so they count as
    neighbours of value 0 too.

    Parameters
    ----------
    image : shape (Nx, Ny, Nz), non-negative
    beta : prior strength
    gamma : RDP shape parameter (default 2.0)
    delta : small constant for numerical stability

    Returns
    -------
    grad : same shape as image
    """
    grad = torch.zeros_like(image)

    for dx, dy, dz, w in _NEIGHBORS_26:
        xj = _shift_zero_pad(image, dx, dy, dz)
        diff = image - xj
        abs_diff = torch.abs(diff)
        s = image + xj + gamma * abs_diff + delta

        # Gradient of (x_i - x_j)^2 / s w.r.t. x_i:
        # = [2*(x_i - x_j) * s - (x_i - x_j)^2 * (1 + gamma * sign(x_i - x_j))] / s^2
        sign_diff = torch.sign(diff)
        num = 2.0 * diff * s - diff * diff * (1.0 + gamma * sign_diff)
        grad += w * num / (s * s)

    grad *= beta
    return grad
