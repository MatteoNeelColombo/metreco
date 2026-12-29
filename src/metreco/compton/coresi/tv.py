# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-License-Identifier: MIT

from logging import getLogger
from math import sqrt

import torch
from metreco.errors import ConfigError

# -*- coding: utf-8 -*-
"""
Iterative algorithms for the reconstruction

@author: Louise Friot--Giroux and adapted to PyTorch by Vincent Lequertier
"""

logger = getLogger("CORESI")


def torch_gradient(a: torch.Tensor) -> torch.Tensor:
    """
    Compute gradient of a

    Parameters
    ----------
    a : torch.array
        data

    Returns
    -------
    grad : torch.array
           gradient(a)
    """
    dim = a.dim()
    grad = torch.zeros_like(a, dtype=torch.float32).repeat(
        dim, *[1 for _ in range(dim)]
    )
    for d in range(dim):
        grad[d] = torch.diff(a, 1, dim=d, append=a.select(dim=d, index=-1).unsqueeze(d))
    return grad


def torch_gradient_div(a: torch.Tensor) -> torch.Tensor:
    """
    Compute the backward differences of a, for the divergence

    Parameters
    ----------
    a : torch.array
        data

    Returns
    -------
    grad : torch.array
           backward differences of a
    """
    dim = a.dim()
    grad = torch.zeros_like(a, dtype=torch.float32).repeat(
        dim, *[1 for _ in range(dim)]
    )
    for d in range(dim):
        # Backward difference with a ZERO prepended, and the last slice of the
        # field treated as zero — the exact negative adjoint of torch_gradient's
        # forward difference (which duplicates the last element, so its last
        # forward difference is 0). A difference that wraps around the volume
        # would couple its two ends and break the adjoint identity
        # <grad u, p> = -<u, div p> that the Chambolle iteration below relies on
        # for convergence.
        q = a.clone()
        q.select(dim=d, index=q.shape[d] - 1).zero_()
        zeros = torch.zeros_like(q.select(dim=d, index=0)).unsqueeze(d)
        grad[d] = torch.diff(q, 1, dim=d, prepend=zeros)
    return grad


def torch_divergence(u: torch.Tensor) -> torch.Tensor:
    """
    Compute divergence of u

    Parameters
    ----------
    u : torch.array
        data

    Returns
    -------
    torch.array
        divergence(u)
    """
    dim = u.shape[0]
    return torch.stack([torch_gradient_div(u[d])[d] for d in range(dim)]).sum(dim=0)


def torch_module(q: torch.Tensor) -> torch.Tensor:
    """
    Compute the module

    Parameters
    ----------
    q : torch.array
        dimension of q : (2,Nx,Ny)

    Return
    ------
    m : torch.array
        (m)_ij = ((q1)_ij**2 + (q2)_ik**2))**(1/2))
        dimension of m : (Nx,Ny)
    """
    return torch.sqrt(torch.sum(torch.pow(q, 2), dim=0))


def TV_dual_denoising(
    f: torch.Tensor,
    s: torch.Tensor,
    alpha: float,
    NTViter: int = 50,
    epsilon: float = 1e-8,
):
    """
    Compute dual denoising, from Maxim2018. Used for Poisson noise

    Parameters
    ----------
    f : np.array
        image to denoise
    s : np.array
        sensitivity
    alpha : float
            TV parameter
    NTViter : int
              Number of iteration
    epsilon : float
              Minimum value of the returned image

    Returns
    -------
    f : np.array
        denoised image
    """

    size = [f.dim(), *f.shape]
    device = f.device

    # raise the sensitivity to at least 0.1, to get rid of zeros (clone: the
    # caller's tensor is not modified)
    s = s.clone()
    s[s < 0.1] = 0.1

    if size[0] == 2:
        den = s - 4 * alpha
        den[den < 0] = torch.min(s)
        Lh = 8 * alpha**2 * s * f / den**2
    elif size[0] == 3:
        den = s - 6 * alpha
        den[den < 0] = torch.min(s)
        Lh = 12 * alpha**2 * s * f / den**2
    else:
        raise ConfigError(f"TV denoising needs a 2D or 3D image, not {size[0]}D")

    tau = 0.9 * alpha * div_zer(torch.ones_like(Lh), Lh)

    # Compute phi
    phi = torch.zeros(size, dtype=torch.float32, device=device)
    phi_ = torch.zeros(size, dtype=torch.float32, device=device)
    tTV = 1

    for k in range(NTViter):
        z = torch.nn.functional.relu(div_zer(s * f, s + alpha * torch_divergence(phi)))
        phi__ = phi - tau * torch_gradient(z)
        phi__ = phi__ / torch.maximum(torch_module(phi__), torch.ones_like(phi__))

        # FISTA
        tTV_ = (1 + sqrt(1 + 4 * tTV**2)) * 0.5
        phi = phi__ + (tTV - 1) / tTV_ * (phi__ - phi_)
        tTV = tTV_
        phi_ = phi__

    f = div_zer(f, 1 + alpha * torch_divergence(phi) / s)
    # Ensure we don't return negative values
    f[f < epsilon] = epsilon

    return f


def div_zer(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    assert a.shape == b.shape, "Both matrix should have the same size"
    new = torch.zeros_like(a)
    mask = b > 0
    new[mask] = a[mask] / b[mask]
    return new
