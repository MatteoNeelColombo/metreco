# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-License-Identifier: MIT


import hashlib
import math
import tempfile
from datetime import datetime, timezone
from logging import getLogger
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
import numpy as np
import h5py

import metreco
from metreco.compton.coresi.single_layer_camera import SingleLayerCamera as Camera
from metreco.compton.coresi.image import Image
from metreco.compton.coresi.Events import Events, energy_resolution_sigma
from metreco.errors import ConfigError, NoEventsError


logger = getLogger("CORESI")


def second_hit_weight(
    E2: torch.Tensor,
    d: torch.Tensor,
    cfg: dict | None,
    camera: Camera,
) -> torch.Tensor:
    """Per-pair second-hit weighting factor for a Compton-then-photoelectric event.

    Used by both ``solid_angle`` and ``crystal_lattice``, so that the two
    sensitivity models treat the second interaction in the same way.

    Physical picture: a photon Compton-scatters at V1 (energy ``E2`` afterwards)
    and travels a distance ``d`` to a second interaction V2. This function
    returns the relative weight of that V1->V2 leg — everything the projector
    itself does NOT already account for:

    - ``solid_angle_power`` (``p``): the ``1/d**p`` fall-off of the solid angle
      subtended by V2 as seen from V1 (``p=2`` is the 3-D volume element used by
      both call sites; ``p=0`` disables it).
    - ``photoelectric``: which NIST cross-section stands in for "an interaction
      happens at V2" — ``mu_photo(E2)`` (photoelectric absorption, appropriate
      when V2 is required to fully absorb the scattered photon) when ``True``,
      ``mu_tot(E2)`` (any interaction, incl. Rayleigh) when ``False``. This rate
      factor is always applied when ``enabled``.
    - ``path_attenuation``: multiplies by ``exp(-mu_tot(E2) * d)``, the survival
      probability of the scattered photon along the V1->V2 path.

    ``enabled: False`` returns a weight of 1 everywhere the shape of ``E2`` and
    ``d`` broadcast to — i.e. no second-hit refinement at all. Absent
    ``enabled`` key (including ``cfg={}``/``None``) defaults to ``True``: with
    every other key also absent this reduces to ``mu_tot(E2) / d**2``, the
    bare interaction rate times solid angle.

    Klein-Nishina is deliberately NOT one of these knobs. ``solid_angle`` is
    analytic and does not pass through the projector, so it applies
    Klein-Nishina itself, around its call to this function
    (``solid_angle_maxim`` has no second hit). For ``crystal_lattice`` it is
    forbidden: the cross-section is already in the projector kernel, and
    applying it again here would count it twice.

    Args:
        E2: scattered-photon energy at V2 (keV). Any shape.
        d: |V2 - V1| (mm). Must broadcast against ``E2``.
        cfg: ``sensitivity.second_hit`` config block, i.e.
            ``{enabled, solid_angle_power, path_attenuation, photoelectric}``.
            Any missing key uses the default noted above/inline.
        camera: provides the NIST cross-section table (``camera.nist``,
            columns: [0]=E_MeV, [2]=Photoelectric, [4]=Total incl. coherent)
            and ``camera.density`` (g/cm^3) to convert NIST cm^2/g to mm^-1.

    Returns:
        Tensor broadcasting ``E2`` and ``d``, same device/dtype family as ``d``.
    """
    cfg = cfg or {}
    if not cfg.get("enabled", True):
        return torch.ones_like(E2 + d)

    device = d.device
    nist = camera.nist.to(device).to(torch.double)
    nist_E_MeV = nist[:, 0].contiguous()
    E_MeV = E2.to(torch.double) / 1000.0
    idx = (torch.searchsorted(nist_E_MeV, E_MeV) - 1).clamp(
        min=0, max=nist_E_MeV.shape[0] - 2
    )
    e_lo = nist_E_MeV[idx]
    e_hi = nist_E_MeV[idx + 1]
    interp_frac = (E_MeV - e_lo) / (e_hi - e_lo)
    density_over_10 = float(camera.density) / 10.0  # NIST cm^2/g -> mm^-1

    def _interp_mu(column: int) -> torch.Tensor:
        v_lo = nist[idx, column]
        v_hi = nist[idx + 1, column]
        sigma = v_lo + (v_hi - v_lo) * interp_frac
        return sigma * density_over_10

    rate_column = 2 if cfg.get("photoelectric", False) else 4
    weight = _interp_mu(rate_column)

    power = cfg.get("solid_angle_power", 2)
    if power:
        weight = weight / torch.pow(d, power)

    if cfg.get("path_attenuation", False):
        mu_tot = _interp_mu(4)
        weight = weight * torch.exp(-mu_tot * d)

    return weight


def solid_angle(
    cameras: list[Camera],
    volume_config: dict,
    E_0: float,
    sens_device: torch.device,
    sub_N: list[int],
    use_attn: bool,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    chunk_size: int = 100_000,
    second_hit_cfg: dict | None = None,
    klein_nishina_second_hit: bool = True,
    cos_power: int = 1,
):
    """Solid-angle sensitivity computed by chunking over voxels.

    ``cos_power`` is the power of ``cos(theta)`` in the geometric integrand:
    1 (default) is Maxim 2016 eq. (17) as published, ``cos(theta)/r**2``, the
    projection of a thin planar element; 0 drops the cosine, ``1/r**2``, the
    form consistent with the ``cos0rho2*`` forward models, in which the projected
    area of a volume element and the path inside it cancel.

    ``klein_nishina_second_hit=False`` gives Maxim et al. 2016 (PMB 61 243)
    eq. (17), the sensitivity of upstream CORESI: the sum over the
    sub-detector grid of ``cos(theta)/r**2 = D/r**3``, times the optional
    depth attenuation ``exp(-mu_tot(E_0) * depth * r/D)`` when ``use_attn``.
    No Klein-Nishina, no second hit: a purely geometric model whose shape
    does not depend on ``E_0`` except through that attenuation term. This is
    the ``solid_angle_maxim`` sensitivity model. Distances are in mm and
    ``mu_tot`` in mm^-1.

    The integrand has shape ``(sub_Nx, sub_Ny, sub_Nz, N_voxels)`` —
    materialising it whole costs ``prod(sub_N) * N_voxels * 8 B`` (× ~4 for
    intermediates). For typical configs (sub_N=[16,16,10] = 2560, voxels in
    the millions) this exceeds GPU memory. We loop in chunks of ``chunk_size``
    voxels: peak GPU footprint ≈ ``prod(sub_N) * chunk_size * 4 * 8 B``.
    Default 100k → ~8 GB on a 24 GB GPU.

    MET extension (not upstream): approximates the second-hit integral of
    Muñoz 2018 eq. (8), adapted to the MET *CX* coincidence geometry (2 hits
    in the same 16×16 submodule of a sector).

    For each (source r_0, first-hit r_1) pair, we loop over a coarse grid of
    second-hit positions r_2 inside the same camera. A mask restricts the sum
    to positions within the *same submodule* of r_1 (4 quadrants of the
    51 × 51 mm camera face, split at x = 0 and y = 0 in local frame) and
    excludes r_2 too close to r_1 (single-crystal pair-up).

    For each valid r_2 with θ = ∠((r_1-r_0), (r_2-r_1)), the contribution is
    ``KN(θ, E_0) * second_hit_weight(E'(θ), |r_2-r_1|, second_hit_cfg, camera)``,
    with ``E'(θ) = E_0 / (1 + α(1 - cos θ))``, ``α = E_0 / m_e c²``. Klein-Nishina
    (``KN``) is applied whenever the second-hit integral is computed
    (``klein_nishina_second_hit=True``); ``second_hit_cfg`` only controls the
    refinement on top of it (by default ``mu_tot(E') / d**2``, see
    ``second_hit_weight``).

    The second-hit grid resolution is ``sub_N_r2 = [4, 4, 4]`` (64 positions
    in the camera, ~16 per submodule). The minimum r_2↔r_1 separation is
    one crystal pitch (1.6 mm).
    """
    sensitivity_vol = Image(volume_config, sens_device)
    hx = cameras[0].dim.x / sub_N[0]
    hy = cameras[0].dim.y / sub_N[1]
    hz = cameras[0].dim.z / sub_N[2]
    a = -cameras[0].dim.x / 2
    c = -cameras[0].dim.y / 2

    if len(cameras) > 1:
        _require_rotatable_volume(volume_config)
        _require_evenly_turned(cameras, "solid_angle")
        ones = torch.ones_like(sensitivity_vol.values).permute(2, 0, 1)
        _require_filled_mask(
            sum(_turned(ones, i, len(cameras)) for i in range(len(cameras))).permute(1, 2, 0),
            len(cameras), sensitivity_vol, volume_config)

    # Sub-detector grid (shared across all voxel chunks)
    m = torch.arange(sub_N[0], device=sens_device, dtype=torch.double)
    n = torch.arange(sub_N[1], device=sens_device, dtype=torch.double)
    l = torch.arange(sub_N[2], device=sens_device, dtype=torch.double)
    mm, nn, ll = torch.meshgrid(m, n, l, indexing='ij')
    x_grid = (a + (mm + 0.5) * hx).unsqueeze(-1)  # (sub_Nx, sub_Ny, sub_Nz, 1)
    y_grid = (c + (nn + 0.5) * hy).unsqueeze(-1)
    z_grid = (-(ll + 0.5) * hz).unsqueeze(-1)

    # Voxel centres in world coords, then rotated into camera 0's local frame
    points_world = torch.stack(torch.meshgrid(x, y, z, indexing='ij'), dim=-1).reshape(-1, 3)  # (N_voxels, 3)
    N_voxels = points_world.shape[0]

    camera = cameras[0]
    camera_rotation = torch.tensor(np.array([camera.Ox, camera.Oy, camera.Oz]), dtype=torch.double).T
    points = torch.tensordot(points_world - camera.centre, camera_rotation, dims=1).to(sens_device)

    # Optional attenuation factors (constant across chunks)
    if use_attn:
        depth = torch.abs(z_grid)
        # NIST σ (cm²/g) × density (g/cm³) = μ (cm⁻¹). Convert to mm⁻¹ to
        # match the distances used below (depth, sqrt(sq), D are in mm).
        mu_compton = camera.get_incoherent_diff_xsection(E_0) * camera.density / 10.0
        mu_total = camera.get_total_diff_xsection(E_0) * camera.density / 10.0
        logger.info(f"mu_compton = {mu_compton:.6f} mm-1")
        logger.info(f"mu_total = {mu_total:.6f} mm-1")

    # Second-hit angular weighting (MET extension, see docstring). Klein-Nishina
    # is mandatory for this analytic model (it does not pass through a
    # projector kernel, so it must carry its own Compton cross-section), so
    # the r_2 loop below runs unless klein_nishina_second_hit is False;
    # second_hit_weight (which owns the
    # remaining, optional refinements) decides how much beyond KN is applied.
    cam0 = cameras[0]
    # Build a coarse grid of r_2 positions covering the WHOLE camera face
    # (camera 0 local frame). The submodule mask in the inner loop
    # restricts each r_1 to its own quadrant of the face.
    sub_N_r2 = [4, 4, 4]   # 64 positions / camera; ~16 per submodule
    hx_r2 = cam0.dim.x / sub_N_r2[0]
    hy_r2 = cam0.dim.y / sub_N_r2[1]
    hz_r2 = cam0.dim.z / sub_N_r2[2]
    a_r2 = -cam0.dim.x / 2
    c_r2 = -cam0.dim.y / 2
    r2_list = []
    for ix in range(sub_N_r2[0]):
        for iy in range(sub_N_r2[1]):
            for iz in range(sub_N_r2[2]):
                r2_list.append((
                    a_r2 + (ix + 0.5) * hx_r2,
                    c_r2 + (iy + 0.5) * hy_r2,
                    -(iz + 0.5) * hz_r2,
                ))
    r2_centers = torch.tensor(
        r2_list, device=sens_device, dtype=torch.double
    )  # (N_r2, 3)
    # Precompute submodule signs for r_1 grid (broadcast against chunks).
    # Quadrant = (sign(x_grid), sign(y_grid)).
    sign_x1 = torch.sign(x_grid)  # (sub_Nx, 1, 1, 1) — z, y broadcasted
    sign_y1 = torch.sign(y_grid)  # (1, sub_Ny, 1, 1)
    MIN_SEP_SQ_MM2 = 1.6 * 1.6     # exclude r_2 within one crystal pitch of r_1

    E_0_over_mec2 = float(E_0) / 510.99895  # m_e c² in keV
    if not klein_nishina_second_hit:
        logger.info("Maxim 2016 eq. (17): no Klein-Nishina, no second hit")
    else:
        logger.info(
            f"second-hit weighting: klein_nishina=always | second_hit_cfg={second_hit_cfg} | "
            f"region=same-submodule, sub_N_r2={sub_N_r2} ({r2_centers.shape[0]} r2 grid points, "
            f"~{r2_centers.shape[0] // 4} per submodule), α={E_0_over_mec2:.4f}"
        )

    # Accumulator for the per-voxel integrated solid-angle response
    rect = torch.zeros(N_voxels, dtype=torch.double, device=sens_device)

    n_chunks = (N_voxels + chunk_size - 1) // chunk_size
    logger.info(
        f"solid_angle: {N_voxels} voxels, sub_N={sub_N} ({sub_N[0]*sub_N[1]*sub_N[2]} sub-detectors), "
        f"chunk_size={chunk_size} -> {n_chunks} chunks"
    )

    exp_min, exp_max, exp_sum, exp_n = float('inf'), float('-inf'), 0.0, 0  # for logging when use_attn
    for ci in range(n_chunks):
        i0 = ci * chunk_size
        i1 = min(i0 + chunk_size, N_voxels)
        chunk_pts = points[i0:i1]

        px = chunk_pts[:, 0].unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1,1,1,K)
        py = chunk_pts[:, 1].unsqueeze(0).unsqueeze(0).unsqueeze(0)
        pz = chunk_pts[:, 2].unsqueeze(0).unsqueeze(0).unsqueeze(0)

        sq = (x_grid - px) ** 2 + (y_grid - py) ** 2 + (z_grid - pz) ** 2  # (sub_Nx, sub_Ny, sub_Nz, K)
        D_chunk = torch.abs(z_grid - pz)

        if use_attn:
            exp_total = torch.exp(-mu_total * depth * torch.sqrt(sq) / D_chunk)
            exp_min = min(exp_min, float(exp_total.min().item()))
            exp_max = max(exp_max, float(exp_total.max().item()))
            exp_sum += float(exp_total.sum().item())
            exp_n += exp_total.numel()
            if cos_power == 1:
                integrand = D_chunk * torch.pow(sq, -1.5) * exp_total
            else:
                integrand = torch.pow(D_chunk, cos_power) * torch.pow(sq, -(2 + cos_power) / 2) * exp_total
            del exp_total
        elif cos_power == 1:
            integrand = D_chunk * torch.pow(sq, -1.5)
        else:
            integrand = torch.pow(D_chunk, cos_power) * torch.pow(sq, -(2 + cos_power) / 2)

        if not klein_nishina_second_hit:
            # Maxim 2016 eq. (17): geometry (and optional attenuation) only.
            rect[i0:i1] = integrand.sum(dim=(0, 1, 2))
            del sq, D_chunk, integrand
            continue

        # Incoming direction r_0 → r_1 (broadcast against r_2 points). Klein-Nishina
        # is mandatory here (see second_hit_weight), so this always runs;
        # second_hit_weight decides how much extra weighting rides on top of it.
        in_x = x_grid - px
        in_y = y_grid - py
        in_z = z_grid - pz
        sqrt_in = torch.sqrt(sq)
        second_weight = torch.zeros_like(sq)
        for k in range(r2_centers.shape[0]):
            r2x = r2_centers[k, 0]
            r2y = r2_centers[k, 1]
            r2z = r2_centers[k, 2]
            # Same-submodule mask: only r_1 with same quadrant signs as r_2.
            # Boundary (sign==0) is treated as inclusive on both sides.
            sgn_x_r2 = torch.sign(r2x)
            sgn_y_r2 = torch.sign(r2y)
            same_sub = (
                ((sign_x1 * sgn_x_r2) >= 0)
                & ((sign_y1 * sgn_y_r2) >= 0)
            )

            out_x = r2x - x_grid
            out_y = r2y - y_grid
            out_z = r2z - z_grid
            out_sq = out_x * out_x + out_y * out_y + out_z * out_z
            # Exclude r_2 too close to r_1 (single crystal pair-up)
            valid = same_sub & (out_sq > MIN_SEP_SQ_MM2)
            if not bool(valid.any()):
                continue
            dot = in_x * out_x + in_y * out_y + in_z * out_z
            d = torch.sqrt(out_sq)
            cos_theta = torch.clamp(dot / (sqrt_in * d), -1.0, 1.0)
            one_minus_cos = 1.0 - cos_theta
            E_ratio = 1.0 / (1.0 + E_0_over_mec2 * one_minus_cos)   # E'/E_0
            sin2_theta = 1.0 - cos_theta * cos_theta
            kn = 0.5 * E_ratio * E_ratio * (E_ratio + 1.0 / E_ratio - sin2_theta)
            E_prime_keV = float(E_0) * E_ratio
            factor = kn * second_hit_weight(E_prime_keV, d, second_hit_cfg, cam0)
            # Mask
            contrib = torch.where(valid, factor, torch.zeros_like(factor))
            second_weight = second_weight + contrib
            del out_x, out_y, out_z, out_sq, dot, d, cos_theta, factor, contrib, valid, same_sub
        integrand = integrand * second_weight
        del in_x, in_y, in_z, sqrt_in, second_weight

        rect[i0:i1] = integrand.sum(dim=(0, 1, 2))
        del sq, D_chunk, integrand

    if use_attn:
        logger.info(
            f"exp_total - min: {exp_min:.6f}, max: {exp_max:.6f}, mean: {exp_sum / max(exp_n, 1):.6f}"
        )

    rect = rect.reshape(sensitivity_vol.values.shape)
    tmp_zxy = rect.permute(2, 0, 1)  # (x,y,z) -> (z,x,y) for TF.rotate
    for i in range(len(cameras)):
        tmp = _turned(tmp_zxy, i, len(cameras))
        sensitivity_vol.values += tmp.permute(1, 2, 0)

    sensitivity_vol.values[~sensitivity_vol.mask] = 0.0
    voldim = volume_config["n_voxels"][0] * volume_config["n_voxels"][1] * volume_config["n_voxels"][2]
    sensitivity_vol.values = (sensitivity_vol.values / torch.linalg.norm(sensitivity_vol.values)) * voldim
    sensitivity_vol.values[~sensitivity_vol.mask] = 1.0
    return sensitivity_vol.values


def _crystal_lattice_points(
    n_crystals: int, n_depth: int, cry_stride: int, pitch_mm: float, depth_mm: float,
    centred: bool = False,
) -> np.ndarray:
    """Centres (axial, tangential, depth) of ONE submodule, negative/negative
    quadrant, in the camera's local frame -- or, with ``centred``, of one
    submodule centred on the camera axis (a camera that is a single submodule).

    Transversally the true events do not live on a continuum: they live on
    crystal centres (fixed ``pitch_mm``), so this is not a quadrature grid, it
    is the exact enumeration of the crystal lattice. ``cry_stride`` takes
    every k-th crystal along each transverse axis -- a cheap proxy for
    measuring depth-quadrature convergence without paying for the full
    transverse lattice (see ``crystal_lattice``'s docstring).
    """
    if centred:
        half = (np.arange(n_crystals) - (n_crystals - 1) / 2) * pitch_mm
    else:
        half = (np.arange(n_crystals) - (2 * n_crystals - 1) / 2) * pitch_mm
    half = half[::cry_stride]
    dep = (np.arange(n_depth) + 0.5) * (depth_mm / n_depth)
    A, T, D = np.meshgrid(half, half, dep, indexing="ij")
    return np.stack([A.ravel(), T.ravel(), D.ravel()], axis=1)


def _crystal_lattice_to_world(
    points: np.ndarray, camera: Camera, flip_axial: bool = False, flip_tangential: bool = False
) -> np.ndarray:
    """Camera-local (axial, tangential, depth) -> world (x, y, z).

    ``flip_axial``/``flip_tangential`` place the same points in one of the
    other three submodules by reflection. Used only by the folding-exactness
    check (the production path in ``crystal_lattice`` uses ``_fold_reflections``
    instead: the same reflection applied to the BACKPROJECTED volume rather
    than to the input points, which is exact and 4x cheaper; see that
    function's docstring).
    """
    a = -points[:, 0] if flip_axial else points[:, 0]
    t = -points[:, 1] if flip_tangential else points[:, 1]
    return np.stack([camera.centre[0] + points[:, 2], t, a], axis=1)


def _crystal_lattice_theta_grid(
    E_0: float, e1_min_keV: float, e1_max_keV, sub_E_deg: float
):
    """Midpoint-rule quadrature nodes on the exact physical Compton window.

    Always the midpoint rule: each node stands for the interval of width ``h``
    centred on it, so the nodes cover the whole window symmetrically. The
    window is ``[E1_min, E1_max]`` in scattering angle (10 deg to 180 deg for
    the bounds that are not set).

    Returns ``(theta_deg, E1_keV, E2_keV)`` numpy arrays, one entry per node.
    """
    def theta_of_E1(e1: float) -> float:
        E2 = E_0 - e1
        c = 1.0 - (E_0 / E2 - 1.0) / (E_0 / 511.0)
        return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))

    if e1_max_keV is not None and e1_min_keV > float(e1_max_keV):
        raise ConfigError(
            f"empty E1 window: E1_min = {e1_min_keV} keV is above E1_max = {e1_max_keV} keV"
        )
    th_lo = theta_of_E1(e1_min_keV) if e1_min_keV > 0 else 10.0
    th_hi = theta_of_E1(float(e1_max_keV)) if e1_max_keV is not None else 180.0
    n_nodes = max(1, int(round((th_hi - th_lo) / float(sub_E_deg))))
    h = (th_hi - th_lo) / n_nodes
    theta = th_lo + (np.arange(n_nodes) + 0.5) * h
    E2 = E_0 / (1.0 + (E_0 / 511.0) * (1.0 - np.cos(np.deg2rad(theta))))
    E1 = E_0 - E2
    return theta, E1, E2


def _lattice_pairs(P: np.ndarray, d_min: float, ring_min: int, pitch_mm: float):
    """Ordered lattice pairs ``(ii, jj)`` with ``d >= d_min`` (and ``d > 0``)
    and, when ``ring_min > 0``, crystals at least ``ring_min`` rings apart --
    the Chebyshev distance of the crystal indices, the same quantity
    ``Events.event_ring`` measures on the data. Points are exact multiples of the
    pitch transversally, so the rounding is exact here.
    """
    dist = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    sel = (dist >= d_min) & (dist > 0)
    del dist
    if ring_min:
        da = np.abs(P[:, None, 0] - P[None, :, 0])
        dt = np.abs(P[:, None, 1] - P[None, :, 1])
        sel &= np.rint(np.maximum(da, dt) / pitch_mm) >= ring_min
    return np.where(sel)


def _lattice_layout(cameras: list[Camera]) -> str:
    """Which detector ``crystal_lattice`` is looking at: ``"ring"`` (12 sectors
    of 2x2 submodules, folded by reflection and rotation) or
    ``"single_submodule"`` (one camera that is one submodule, as in a
    single-module bench setup).
    Anything else is refused rather than guessed: the ring machinery would
    happily sum a single camera as twelve sectors.
    """
    per_side = cameras[0].n_submodules_per_side
    n_cameras = len(cameras)
    if (per_side, n_cameras) == (2, 12):
        return "ring"
    if (per_side, n_cameras) == (1, 1):
        return "single_submodule"
    raise ConfigError(
        f"crystal_lattice supports n_submodules_per_side=2 with n_cameras=12 (the "
        f"MET ring) or n_submodules_per_side=1 with n_cameras=1 (one submodule); "
        f"got n_submodules_per_side={per_side}, n_cameras={n_cameras}."
    )


def _require_foldable_volume(volume_config: dict) -> None:
    """Refuse a volume on which the fold of the ring is not exact.

    ``_fold_reflections`` reverses voxel indices and ``_twelve_fold`` rotates the
    array about its middle: both describe the detector only if the grid is
    centred on the ring, and the quarter turns need a square transverse grid.
    """
    centre = volume_config.get("volume_centre", [0, 0, 0])
    n = volume_config["n_voxels"]
    size = volume_config["volume_dimensions"]
    ring = "the crystal_lattice sensitivity of the 12-sector ring"
    if any(float(c) != 0 for c in centre):
        raise ConfigError(f"volume.volume_centre must be [0, 0, 0] for {ring}, got {list(centre)}")
    if n[0] != n[1]:
        raise ConfigError(f"volume.n_voxels must be equal in x and y for {ring}, got {list(n)}")
    if float(size[0]) != float(size[1]):
        raise ConfigError(
            f"volume.volume_dimensions must be equal in x and y for {ring}, got {list(size)}")


def _require_rotatable_volume(volume_config: dict) -> None:
    """Refuse a volume on which the camera rotation of ``solid_angle`` is wrong.

    One camera is computed and the array is rotated about its middle for the
    others: this needs the grid centred on the ring axis and voxels of equal
    size in x and y. An axial offset and unequal numbers of voxels are fine.
    """
    centre = volume_config.get("volume_centre", [0, 0, 0])
    n = volume_config["n_voxels"]
    size = volume_config["volume_dimensions"]
    ring = "the solid_angle sensitivities of several cameras"
    if any(float(c) != 0 for c in centre[:2]):
        raise ConfigError(
            f"volume.volume_centre must be 0 in x and y for {ring}, got {list(centre)}")
    if not math.isclose(float(size[0]) / n[0], float(size[1]) / n[1], rel_tol=1e-9):
        raise ConfigError(
            f"volume.volume_dimensions / volume.n_voxels must be equal in x and y "
            f"for {ring}, got {list(size)} / {list(n)}")


def _turned(tmp_zxy: torch.Tensor, i: int, n_cameras: int) -> torch.Tensor:
    """The (z, x, y) map of camera 0 turned to the place of camera ``i``."""
    return TF.rotate(tmp_zxy, angle=i * (360 / n_cameras),
                     interpolation=TF.InterpolationMode.BILINEAR)


# How far a camera may be from camera 0 turned in equal steps: centre in mm,
# and the components of the unit axes.
_TURN_TOLERANCE_MM = 0.1
_TURN_TOLERANCE_AXIS = 1e-3


def _require_evenly_turned(cameras: list[Camera], model: str) -> None:
    """Refuse cameras that are not camera 0 turned about z by 360/N degrees.

    The models compute camera 0 and rotate its map in equal steps. The order of
    the other cameras does not matter, and neither does the direction of their
    ``Ox`` and ``Oy``: the face is symmetric about its centre.
    """
    def xyz(p):
        return np.array([p.x, p.y, p.z], dtype=float)

    n = len(cameras)
    left = list(cameras)
    for k in range(n):
        angle = 2 * np.pi * k / n
        turn = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        centre = turn @ xyz(cameras[0].centre)
        ox, oy, oz = (turn @ xyz(v) for v in (cameras[0].Ox, cameras[0].Oy, cameras[0].Oz))

        def there(camera):
            def close(a, b):
                return np.all(np.abs(a - b) <= _TURN_TOLERANCE_AXIS)

            return (np.all(np.abs(xyz(camera.centre) - centre) <= _TURN_TOLERANCE_MM)
                    and close(xyz(camera.Oz), oz)
                    and any(close(sign * xyz(camera.Ox), ox) for sign in (1, -1))
                    and any(close(sign * xyz(camera.Oy), oy) for sign in (1, -1)))

        match = next((camera for camera in left if there(camera)), None)
        if match is None:
            raise ConfigError(
                f"cameras: the {model} sensitivity computes camera 0 and rotates it by "
                f"360/{n} degrees about the z axis for the others, and no camera is "
                f"camera 0 turned by {360 * k / n:g} degrees")
        left.remove(match)


def _require_filled_mask(total: torch.Tensor, n_cameras: int, volume: Image,
                         volume_config: dict) -> None:
    """Refuse a mask with voxels that the rotation of the cameras cannot fill.

    ``total`` is the sum over the cameras of maps of ones, rotated as the maps of
    the sensitivity are: below ``n_cameras`` a voxel has lost part of its value.
    """
    if not bool((total[volume.mask] < n_cameras * (1 - 1e-6)).any()):
        return
    size, n = volume_config["volume_dimensions"], volume_config["n_voxels"]
    safe = min(float(size[axis]) / 2 - float(size[axis]) / n[axis] / 2 for axis in (0, 1))
    raise ConfigError(
        f"volume.mask_radius_mm = {volume_config.get('mask_radius_mm')} is too large for "
        "the rotation of one camera to the others, which loses values beyond the last "
        f"voxel centre: {safe:g} mm or less is always accepted (the default, null)")


def _fold_reflections(B: torch.Tensor) -> torch.Tensor:
    """Sum the 4-submodule contribution of camera 0 from the ONE submodule
    ``B`` was backprojected from, by reflection instead of translation.

    Exact: reflections about the camera's median planes are symmetries of the
    WHOLE system (camera, cylindrical FOV, world origin), and every quantity
    ``Events``' sigma_theta depends on (|V1|, angles to the origin, dot
    products with the camera axis Oz) is evaluated AT THE ORIGIN, hence
    unchanged by them. A translation would not be equivalent: it changes |V1|
    and the angles to the origin, on which sigma_theta depends (1.6 % median
    error). On a volume grid centred at the origin
    the reflection is an index reversal: no interpolation, no resampling.
    """
    return B + B.flip(1) + B.flip(2) + B.flip(1).flip(2)


def _twelve_fold(camera_volume: torch.Tensor) -> torch.Tensor:
    """12-sector sum: an exact 4-fold cross (rot90 permutations) plus two
    interpolated rotations (30, 60 deg) of that cross.

    ``cross = sum_k rot90^k(B)`` covers sectors 0/3/6/9 exactly (rot90 is an
    index permutation, no interpolation). ``cross + rot30(cross) +
    rot60(cross)`` then covers all 12 sectors: it agrees with the sum of 12
    single rotations to 1.8e-6, with 2 interpolated calls instead of 8.
    """
    t = camera_volume.permute(2, 0, 1)  # (x,y,z) -> (z,x,y), as compute_sensitivity
    cross = sum(torch.rot90(t, k, (1, 2)) for k in range(4))
    total = (
        cross
        + TF.rotate(cross, 30.0, interpolation=TF.InterpolationMode.BILINEAR)
        + TF.rotate(cross, 60.0, interpolation=TF.InterpolationMode.BILINEAR)
    )
    return total.permute(1, 2, 0)


def _backproject_lattice_pairs(
    P1_world: np.ndarray,
    P2_world: np.ndarray,
    theta_deg: np.ndarray,
    E1_keV: np.ndarray,
    E2_keV: np.ndarray,
    constants: dict,
    cameras: list[Camera],
    E_0,
    sens_device: torch.device,
    n_voxels,
    sm_line,
    batch_size: int,
    tmp_dir: Path,
    tag: str,
    doppler_calib: str | None = None,
    max_arm_sigma: float = 0.0,
    selection_eff: str | None = None,
    second_hit_cfg: dict | None = None,
    angles_per_chunk: int = 6,
) -> torch.Tensor:
    """Backproject every (P1, P2) world-frame pair x every angle node,
    streaming ``angles_per_chunk`` angles at a time (the full cross product
    does not fit in VRAM/host memory at once for a realistic lattice).

    Each chunk becomes a throwaway CORESI listmode HDF5 fed through the real
    ``Events``/``sm_line`` (camera 0, rsector 0 -- ``crystal_lattice``'s
    fold/12-fold-cross machinery supplies the other submodules/sectors), so
    this is exactly what the reconstruction sees, not a hand-rolled
    approximation of it. An event batch that fails the ``max_arm_sigma`` cut
    for every angle in a chunk simply empties that chunk (``Events`` accepts
    an empty selection).

    Every surviving event's weight is scaled by ``second_hit_weight(E2,
    |V2-V1|, second_hit_cfg, camera)`` (Klein-Nishina is NOT applied here --
    it is already inside ``sm_line``'s kernel, unlike ``solid_angle`` where
    it must be applied explicitly; see ``second_hit_weight``'s docstring).
    ``second_hit_cfg=None`` does not mean "no weighting": it is forwarded as is
    and ``second_hit_weight`` applies its own default (enabled,
    ``solid_angle_power=2``), as ``solid_angle`` does. Use
    ``second_hit: {enabled: false}`` to disable it.

    The weights are NOT renormalised, and must not be normalised per streaming
    chunk: the chunks are summed, so a factor that differs between chunks
    rescales the angular intervals against one another, and different theta
    illuminate the field of view differently. With ``sub_E = 2`` deg and the
    weights divided by their mean in each chunk, streaming 6 angles per chunk
    instead of all in one changes the sensitivity by 3.11 % at peak, with a
    -3.06 % centre-to-rim tilt (1.16e-6 without second-hit weights), and the
    result does not converge as ``sub_E`` is refined (1.5 % at 10 deg, 3.4 %
    at 2 deg).
    A global factor is irrelevant, since the whole sensitivity is normalised
    to ``|s| = voldim`` at the end.
    """
    camera = cameras[0]
    acc = torch.zeros(tuple(int(n) for n in n_voxels), device=sens_device)
    npair = len(P1_world)
    if npair == 0:
        return acc
    per = max(1, angles_per_chunk)
    for c0 in range(0, len(theta_deg), per):
        idx = slice(c0, min(c0 + per, len(theta_deg)))
        na = idx.stop - idx.start
        rows = np.empty((npair * na, 9), dtype=np.float32)
        for k in range(na):
            s = slice(k * npair, (k + 1) * npair)
            rows[s, 0:3] = P1_world
            rows[s, 3] = E1_keV[idx][k]
            rows[s, 4:7] = P2_world
            rows[s, 7] = E2_keV[idx][k]
            rows[s, 8] = 0.0
        f = tmp_dir / f"_crystal_lattice_{tag}_{c0}.h5"
        with h5py.File(f, "w") as g:
            g.create_dataset("listmode", data=rows)
        ev = Events(
            str(f), constants, sens_device, cameras, None, E_0, max_arm_sigma,
            data_doppler_calib=doppler_calib,
            data_d_min=None, data_E1_max=None,  # already applied upstream (pairs/theta window)
            data_selection_eff=selection_eff,
        )
        f.unlink()
        n = ev.n_events
        if n == 0:
            continue
        w_ev = ev.selection_eff.reshape(-1)
        # second_hit_weight is called for cfg=None too: its own defaults
        # decide (enabled, solid_angle_power=2). The weights are not
        # renormalised per chunk, see the docstring.
        dd = ev.delta_mag.reshape(-1).double()
        # NB: don't call this "E2" -- would shadow the angular-grid E2 array.
        E2_ev = (ev.E0 - ev.Ee).reshape(-1).double()
        w2 = second_hit_weight(E2_ev, dd, second_hit_cfg, camera).to(sens_device).float()
        w_ev = w_ev * w2
        indices = torch.arange(n, device=sens_device)
        for s0 in range(0, n, batch_size):
            b = indices[s0:s0 + batch_size]
            acc += (sm_line(ev, b) * w_ev[b].reshape(-1, 1, 1, 1)).sum(0)
        del ev
        torch.cuda.empty_cache()
    return acc


def refuse_E1_min(config_sens: dict) -> None:
    """Raise if the ``sensitivity`` block has the key ``E1_min``, which nothing reads.

    ``d_min``, ``E1_max`` and ``ring_min`` keep their name of the ``data`` block
    there, the lower bound on E1 does not.
    """
    if "E1_min" in config_sens:
        raise ConfigError(
            "sensitivity.E1_min is not a key: the sensitivity-only lower E1 bound is "
            "sensitivity.lm_min_e1_keV (it falls back to data.E1_min when absent)."
        )


def resolve_crystal_lattice_cuts(config_sens: dict, data_config: dict) -> dict:
    """``d_min``/``E1_max``/``lm_max_arm_sigma``/``lm_min_e1_keV``/``sub_E_deg``
    actually applied when ``crystal_lattice`` builds its synthetic list-mode
    -- a key of the ``sensitivity`` block overrides the same one of the
    ``data`` block (``d_min``, ``E1_max``, ``ring_min``; ``lm_min_e1_keV``
    falls back to ``data.E1_min``; ``lm_max_arm_sigma`` and ``sub_E`` have no
    ``data`` fallback). Used by both ``crystal_lattice`` and
    ``build_sensitivity_provenance``, so that the recorded values are the
    applied ones.

    ``sub_E_deg`` and ``lm_min_e1_keV`` both feed
    ``_crystal_lattice_theta_grid`` (the angular quadrature grid) alongside
    ``E1_max``, so they change the numbers and are part of the provenance.
    """
    refuse_E1_min(config_sens)
    return {
        "d_min": float(config_sens.get("d_min", data_config.get("d_min")) or 0.0),
        "E1_max": config_sens.get("E1_max", data_config.get("E1_max")),
        "lm_max_arm_sigma": float(config_sens.get("lm_max_arm_sigma", 0.0)),
        "lm_min_e1_keV": float(
            config_sens.get("lm_min_e1_keV", data_config.get("E1_min")) or 0.0
        ),
        "ring_min": int(config_sens.get("ring_min", data_config.get("ring_min")) or 0),
        "sub_E_deg": float(config_sens["sub_E"]),
    }


def resolve_crystal_lattice_geometry(config_sens: dict) -> dict:
    """``n_depth``/``cry_stride``/``angles_per_chunk`` actually used by
    ``crystal_lattice``'s backprojection (``sensitivity.lattice.*``). See
    ``resolve_crystal_lattice_cuts`` for why this is factored out.
    """
    lattice_cfg = config_sens.get("lattice") or {}
    return {
        "n_depth": int(lattice_cfg.get("n_depth", 10)),
        "cry_stride": int(lattice_cfg.get("cry_stride", 1)),
        "angles_per_chunk": int(lattice_cfg.get("angles_per_chunk", 6)),
    }


def resolve_sensitivity_model(config_sens: dict) -> str:
    """Effective ``sensitivity.sensitivity_model``: ``"crystal_lattice"`` when the
    key is absent.

    The only place where this default is defined: both
    ``Algorithm.compute_sensitivity`` and ``build_sensitivity_provenance``
    call it, so the recorded model is the computed one.
    """
    return config_sens.get("sensitivity_model", "crystal_lattice")


def resolve_second_hit_provenance(cfg: dict | None) -> dict:
    """Effective ``second_hit`` settings, canonicalised the same way
    ``second_hit_weight`` resolves its own defaults -- so two configs that
    spell the SAME physics differently compare equal instead of tripping a
    spurious provenance mismatch (e.g. no ``solid_angle_power`` vs an
    explicit ``solid_angle_power: 2``).

    An absent block means the defaults (weighting enabled) for ``solid_angle``
    and ``crystal_lattice``,
    so it is not equivalent to ``{enabled: false}``.
    """
    c = cfg or {}
    if not c.get("enabled", True):
        return {"enabled": False}
    return {
        "enabled": True,
        "solid_angle_power": c.get("solid_angle_power", 2),
        "path_attenuation": bool(c.get("path_attenuation", False)),
        "photoelectric": bool(c.get("photoelectric", False)),
    }


def crystal_lattice(
    cameras: list[Camera],
    constants: dict,
    E_0,
    sens_device: torch.device,
    volume_config: dict,
    sm_line,
    batch_size: int,
    config_sens: dict,
    data_config: dict,
    second_hit_cfg: dict | None = None,
    tmp_dir=None,
) -> torch.Tensor:
    """Sensitivity from a synthetic list-mode built on the CRYSTAL LATTICE.

    Transversally, real CX events do not live on a continuum: they live on
    crystal centres (fixed pitch). So the transverse "quadrature" is not an
    approximation of an integral, it is the sum over crystal pairs. Compared
    with a regular continuum grid of detector points this avoids transverse
    aliasing, applies the ``d_min`` acceptance to the same separations as in
    the data, and reaches the true detector edge.

    Only ONE submodule's crystal pairs are ever enumerated and
    backprojected; the other 3 submodules of camera 0 come for free from
    ``_fold_reflections`` (exact: reflections about the camera's median
    planes are symmetries of the whole system), and the other 11 sectors
    from ``_twelve_fold`` (exact 4-fold cross of index permutations + 2
    interpolated rotations). The reflections save a factor of 4 in
    backprojection.

    The backprojection goes through ``sm_line`` -- the SAME
    ``SM_Model.SM_line`` the reconstruction uses (passed in by the caller,
    e.g. ``Algorithm.compute_sensitivity`` passes its own ``self.SM_line``)
    -- so the sensitivity and the forward model cannot drift apart.

    Geometry (pitch, crystals-per-submodule side) is read from ``cameras[0]``
    (``crystal_pitch_mm``, ``n_crystals_per_submodule``, set on
    ``SingleLayerCamera`` from ``cameras.common_attributes``), not
    hard-coded, so that another detector geometry does not silently reuse
    the numbers of the MET prototype.

    Args:
        config_sens: the ``sensitivity`` config block. Reads ``sub_E`` (deg,
            angular quadrature step, required), ``d_min``/``E1_max``/
            ``ring_min``/``doppler_calib`` (each falling back to the matching
            ``data_config`` key, so one setting keeps the sensitivity's
            acceptance matched to the reconstruction's),
            ``selection_eff`` (no fallback),
            ``lm_min_e1_keV`` (falls back to ``data.E1_min``, else 0.0),
            ``lm_max_arm_sigma`` (default 0.0, no data-block fallback), and
            ``lattice.{n_depth, cry_stride,
            angles_per_chunk}`` (default 10, 1, 6): ``n_depth`` slices the
            crystal thickness into that many depth points; ``cry_stride``
            takes every k-th crystal transversally, a cheap proxy for
            depth-convergence studies that does not need the full transverse
            lattice; ``angles_per_chunk`` is the streaming batch size of
            ``_backproject_lattice_pairs`` (recorded in the provenance, see
            ``build_sensitivity_provenance`` below).
        second_hit_cfg: ``sensitivity.second_hit`` block, forwarded to
            ``second_hit_weight`` for every synthetic pair (Klein-Nishina is
            NOT applied here, unlike ``solid_angle`` -- it is already in
            ``sm_line``'s kernel; see ``second_hit_weight``'s docstring).
            ``None`` (the block absent from the config) runs
            ``second_hit_weight``'s own ``enabled=True``/
            ``solid_angle_power=2`` default, as ``solid_angle`` does; pass
            ``{"enabled": False}`` to disable the weighting.

    Returns:
        The normalised (``|s| = voldim`` in-FOV, ``1.0`` outside)
        sensitivity volume, same shape/orientation as
        ``Image(volume_config, ...).values``.
    """
    for key in ("crystal_pitch_mm", "n_crystals_per_submodule"):
        if getattr(cameras[0], key) is None:
            raise ConfigError(
                f"crystal_lattice needs cameras.common_attributes.{key}")
    camera = cameras[0]
    layout = _lattice_layout(cameras)
    if layout == "ring":
        _require_foldable_volume(volume_config)
    # _crystal_lattice_to_world places the points as sector 0 of the ring
    # (depth along +x, face centre on the x axis); refuse any other pose.
    oz = np.array([camera.Oz.x, camera.Oz.y, camera.Oz.z], dtype=float)
    if not (np.allclose(oz, [-1.0, 0.0, 0.0], atol=1e-6)
            and camera.centre.y == 0 and camera.centre.z == 0):
        raise ConfigError(
            "cameras.position_0: crystal_lattice assumes the sector-0 orientation "
            "(Oz = (-1, 0, 0), centre on the x axis), which _crystal_lattice_to_world "
            f"hard-codes; got Oz = {tuple(oz)}, centre = {camera.centre}."
        )
    if layout == "ring":
        _require_evenly_turned(cameras, "crystal_lattice")
        volume = Image(volume_config, sens_device)
        _require_filled_mask(
            _twelve_fold(torch.ones_like(volume.values)), len(cameras), volume, volume_config)
    pitch_mm = camera.crystal_pitch_mm
    n_crystals = camera.n_crystals_per_submodule
    missing = [k for k, v in (("crystal_pitch_mm", pitch_mm),
                              ("n_crystals_per_submodule", n_crystals)) if v is None]
    if missing:
        # Refused here, not in the camera constructor: this is the only model
        # that needs a crystal lattice, and failing in the constructor would
        # break every reconstruction too.
        raise ConfigError(
            f"sensitivity model 'crystal_lattice' needs {missing} in the config's "
            "cameras.common_attributes block: it builds the lattice from the real "
            "crystal centres of one submodule, so it cannot guess the pitch or how "
            "many crystals a submodule holds. For the MET prototype these are "
            "crystal_pitch_mm: 1.6 and n_crystals_per_submodule: 16."
        )
    depth_mm = float(camera.dim.z)

    # Cuts/lattice-geometry resolution is shared with `build_sensitivity_provenance`
    # (below) via these two helpers, so the provenance recorded on disk can never
    # state different knobs than were actually applied here.
    lattice_geom = resolve_crystal_lattice_geometry(config_sens)
    n_depth = lattice_geom["n_depth"]
    cry_stride = lattice_geom["cry_stride"]
    angles_per_chunk = lattice_geom["angles_per_chunk"]

    cuts = resolve_crystal_lattice_cuts(config_sens, data_config)
    d_min = cuts["d_min"]
    ring_min = cuts["ring_min"]
    e1_max = cuts["E1_max"]
    max_arm_sigma = cuts["lm_max_arm_sigma"]
    e1_min = cuts["lm_min_e1_keV"]
    sub_E_deg = cuts["sub_E_deg"]

    E0f = float(E_0)
    theta, E1, E2 = _crystal_lattice_theta_grid(E0f, e1_min, e1_max, sub_E_deg)
    logger.info(
        f"crystal_lattice: midpoint quadrature, {len(theta)} nodes on "
        f"[{theta[0]:.2f}, {theta[-1]:.2f}] deg (step {sub_E_deg} deg), "
        f"E1 in [{E1.min():.0f}, {E1.max():.0f}] keV"
    )

    doppler_calib = config_sens.get("doppler_calib", data_config.get("doppler_calib"))
    selection_eff = config_sens.get("selection_eff")

    P = _crystal_lattice_points(n_crystals, n_depth, cry_stride, pitch_mm, depth_mm,
                                centred=(layout == "single_submodule"))
    ii, jj = _lattice_pairs(P, d_min, ring_min, pitch_mm)
    logger.info(
        f"crystal_lattice: {len(P)} points/submodule (grid {n_crystals}x{n_crystals}x{n_depth}, "
        f"cry_stride={cry_stride}), {len(ii):,} ordered pairs with d>={d_min} mm"
        f"{f' and ring>={ring_min}' if ring_min else ''}, "
        f"{len(ii) * len(theta):,} synthetic events"
    )

    nvox = volume_config["n_voxels"]

    # The synthetic list-mode chunks go through files: a private directory keeps
    # sensitivities computed at the same time on one machine apart.
    with tempfile.TemporaryDirectory(prefix="metreco-sens-", dir=tmp_dir) as work:
        B = _backproject_lattice_pairs(
            _crystal_lattice_to_world(P[ii], camera),
            _crystal_lattice_to_world(P[jj], camera),
            theta, E1, E2, constants, cameras, E_0, sens_device, nvox, sm_line,
            batch_size, Path(work), tag="crystal_lattice",
            doppler_calib=doppler_calib, max_arm_sigma=max_arm_sigma,
            selection_eff=selection_eff, second_hit_cfg=second_hit_cfg,
            angles_per_chunk=angles_per_chunk,
        )
    # One submodule IS the whole detector: nothing to fold, no other sector.
    values = B if layout == "single_submodule" else _twelve_fold(_fold_reflections(B))

    mask = Image(volume_config, sens_device, init="zeros").mask
    voldim = int(np.prod(nvox))
    values[~mask] = 0.0
    norm = torch.linalg.norm(values)
    if norm == 0:
        raise NoEventsError(
            "No events for the sensitivity: it would be empty. Check d_min, ring_min, "
            "E1_max, lm_min_e1_keV and lm_max_arm_sigma of the sensitivity and data blocks.")
    values = (values / norm) * voldim
    values[~mask] = 1.0
    return values


# ---------------------------------------------------------------------------
# Sensitivity provenance
# ---------------------------------------------------------------------------
#
# A sensitivity volume is the product of physics/geometry knobs spread across
# three config blocks (``sensitivity``, ``data``, ``lm_algo``) plus
# constants.yaml -- and a reconstruction that loads one from disk has no other
# way to know whether it was built with the SAME knobs it is about to use. A
# config file can be edited after the sensitivity was computed, so the values
# are stored with the volume.
#
# ``build_sensitivity_provenance`` computes the SAME nested dict at both call
# sites -- ``Algorithm.compute_sensitivity`` (write) and
# ``Algorithm.init_sensitivity`` (the "expected" side of the startup check) --
# so the two can never state the physics differently than what each actually
# used. ``write_sensitivity_provenance``/``read_sensitivity_provenance``
# persist/recall it as a flat, human-readable ``provenance/`` HDF5 group
# (dotted keys for nested fields, e.g. ``resolutions.sigma_planar_mm`` --
# deliberately NOT a hash of the whole block: a hash says "different" without
# saying which key changed, and the point of this group is that a human can
# read the offending key straight off with ``h5py``/``h5dump``).
# ``compare_sensitivity_provenance`` is the field-by-field check; ``created`` and
# ``metreco_version`` are recorded but never compared: they are information,
# not a gate, or every release would invalidate the sensitivities on disk.


def build_sensitivity_provenance(
    config_sens: dict,
    data_config: dict,
    volume_config: dict,
    constants: dict,
    E_0,
    sm_model=None,
    cameras=None,
    algo_config: dict | None = None,
) -> dict:
    """The nested provenance dict for a sensitivity volume: every knob that
    determines its numerical content, at the granularity the startup check
    compares (``sensitivity_model``, ``forward_model``, ``second_hit``,
    ``cuts`` (incl. the quadrature knobs ``sub_E_deg``/``lm_min_e1_keV``, see
    below), ``resolutions``, ``doppler_calib``, ``selection_eff``, ``lattice``,
    ``camera_geometry``, ``cone_truncation``, ``volume``).

    For every model it also records ``mask_radius_mm`` (the radius applied,
    whether or not the config sets it), ``cameras`` (``camera_record`` of every
    camera, one list per field) and the source energy (``E0_keV``; in
    ``solid_angle`` for those two models). ``crystal_lattice`` adds
    ``projector``, the ``lm_algo`` settings of its system matrix, read from
    ``algo_config``. ``cameras`` and ``projector`` are left out when
    ``cameras`` or ``algo_config`` is not given. ``selection_eff_sha256`` is the
    digest of the content of ``selection_eff``.

    ``sensitivity_model`` is recorded and compared explicitly, so that a model
    swap is reported as such and does not depend on which other fields happen
    to differ.

    ``cuts`` bundles every knob that scopes WHICH synthetic events enter the
    backprojection and how the angular quadrature grid is built:
    ``d_min``/``E1_max``/``lm_max_arm_sigma`` (event acceptance) and
    ``sub_E_deg``/``lm_min_e1_keV`` (theta-grid construction, see
    ``resolve_crystal_lattice_cuts``). ``ring_min`` is recorded only when
    set.

    ``selection_eff`` is the path of the optional selection efficiency
    (``sensitivity.selection_eff``, ``None`` for all ones): an ``.npz`` with a
    polynomial in the scattering angle beta, not a map. Its keys are
    ``beta_range_deg`` (two values; beta is clipped to them), ``c_logeff``
    (coefficients of the log efficiency in beta [deg], highest power first) and
    ``cut_deg`` (only logged). The efficiency, limited to [1e-6, 1], multiplies
    the weight of every synthetic event (see ``Events.selection_eff``).

    ``camera_geometry`` (``crystal_pitch_mm``/``n_crystals_per_submodule``/
    ``depth_mm``, read off ``cameras[0]``) is the crystal lattice itself:
    changing any of the three changes every point in
    ``_crystal_lattice_points``.

    ``sm_model`` is the reconstruction's ``SM_Model`` instance -- only
    ``.cos_power``/``.rho_power``/``.first_hit_attenuation``/``.limit_arm``
    are read (duck-typed: a test double works fine, no ``torch.compile``
    needed). Pass ``None`` only when unavailable; ``forward_model``/
    ``cone_truncation`` are then ``None`` too, same as for ``solid_angle``
    (see below). ``.limit_arm`` itself is only set on ``SM_model`` when
    ``cone_thickness == "arm"``; absent (``cone_thickness == "par"``) also
    yields ``cone_truncation = None``.

    ``cameras`` (the reconstruction's ``list[Camera]``) is likewise only read
    for ``camera_geometry`` when ``is_crystal_lattice``; ``None`` when
    unavailable yields ``camera_geometry = None``.

    ``solid_angle`` and ``solid_angle_maxim`` do not go through
    ``SM_Model``/``SM_line``: they are analytic geometric models with no
    dependency on the forward-model triple, cone truncation, or the
    ``resolutions``/``cuts``/``lattice``/``doppler_calib``/``selection_eff``/
    ``camera_geometry`` knobs, which are ``None`` for them on both sides. What
    they are made from is in ``sensitivity_model``, ``second_hit``, ``volume``
    and ``solid_angle`` (``sub_N``, ``include_attenuation``, the source energy).
    """
    # The same resolver as Algorithm.compute_sensitivity, so that a config
    # without `sensitivity_model` records the model that was computed.
    sensitivity_model = str(resolve_sensitivity_model(config_sens))
    is_crystal_lattice = sensitivity_model == "crystal_lattice"

    if is_crystal_lattice:
        cuts = resolve_crystal_lattice_cuts(config_sens, data_config)
        # ring_min only when set: a file without the key matches a run without
        # the cut, and one built with the cut cannot load without it.
        if not cuts["ring_min"]:
            cuts = {k: v for k, v in cuts.items() if k != "ring_min"}
        lattice = resolve_crystal_lattice_geometry(config_sens)
        doppler_calib = config_sens.get("doppler_calib", data_config.get("doppler_calib"))
        selection_eff = config_sens.get("selection_eff")

        if sm_model is not None:
            forward_model = {
                "cos_power": int(sm_model.cos_power),
                "rho_power": int(sm_model.rho_power),
                "first_hit_attenuation": bool(sm_model.first_hit_attenuation),
            }
            limit_arm = getattr(sm_model, "limit_arm", None)
            cone_truncation = float(limit_arm) if limit_arm is not None else None
        else:
            forward_model = None
            cone_truncation = None

        if cameras:
            camera0 = cameras[0]
            pitch, n_crystals = camera0.crystal_pitch_mm, camera0.n_crystals_per_submodule
            camera_geometry = {
                "crystal_pitch_mm": None if pitch is None else float(pitch),
                "n_crystals_per_submodule": None if n_crystals is None else int(n_crystals),
                "depth_mm": float(camera0.dim.z),
            }
            # Only when it departs from the ring sector: a file without the key
            # matches a ring camera.
            per_side = getattr(camera0, "n_submodules_per_side", 2)
            if per_side != 2:
                camera_geometry["n_submodules_per_side"] = int(per_side)
        else:
            camera_geometry = None

        elist = E_0 if isinstance(E_0, (list, tuple)) else [E_0]
        sigma_E_keV = [float(energy_resolution_sigma(constants, e)) for e in elist]
        resolutions = {
            "sigma_planar_mm": float(constants["spatial_resolutions"]["sigma_planar"]),
            "sigma_DOI_mm": float(constants["spatial_resolutions"]["sigma_DOI"]),
            "sigma_E_keV": sigma_E_keV[0] if len(sigma_E_keV) == 1 else sigma_E_keV,
            "doppler_C_LSO": float(constants["doppler_broadening"]["C_LSO"]),
        }
    else:
        cuts = {
            "d_min": None, "E1_max": None, "lm_max_arm_sigma": None,
            "lm_min_e1_keV": None, "sub_E_deg": None,
        }
        lattice = None
        doppler_calib = None
        selection_eff = None
        camera_geometry = None
        forward_model = None
        cone_truncation = None
        resolutions = None

    # What else the two solid-angle models are made from.
    solid_angle_settings = None
    if not is_crystal_lattice:
        sub_N = config_sens.get("sub_N")
        attenuation = config_sens.get("include_attenuation")
        solid_angle_settings = {
            "sub_N": None if sub_N is None else [int(n) for n in sub_N],
            "include_attenuation": None if attenuation is None else bool(attenuation),
            "E0_keV": [float(e) for e in E_0] if isinstance(E_0, (list, tuple)) else float(E_0),
        }

    maxim_extra = None
    if sensitivity_model == "solid_angle_maxim":
        # Maxim 2016 eq. (17) has no second hit, whatever the config says.
        second_hit = {"enabled": False}
        # Recorded only when it departs from the published form: a file
        # without the key stands for cos_power = 1.
        if int(config_sens.get("cos_power", 1)) != 1:
            maxim_extra = {"cos_power": int(config_sens.get("cos_power", 1))}
    else:
        second_hit = resolve_second_hit_provenance(config_sens.get("second_hit"))

    nv = volume_config["n_voxels"]
    vd = volume_config["volume_dimensions"]
    vc = volume_config.get("volume_centre", [0, 0, 0])
    volume = {
        "n_voxels": [int(n) for n in nv],
        "volume_dimensions_mm": [round(float(v), 6) for v in vd],
        "volume_centre_mm": [round(float(v), 6) for v in vc],
    }

    prov = {
        "sensitivity_model": sensitivity_model,
        "forward_model": forward_model,
        "second_hit": second_hit,
        "cuts": cuts,
        "resolutions": resolutions,
        "doppler_calib": doppler_calib,
        "doppler_calib_sha256": _file_sha256(doppler_calib, "the Doppler calibration"),
        "selection_eff": selection_eff,
        "selection_eff_sha256": _file_sha256(selection_eff, "the selection efficiency"),
        "lattice": lattice,
        "camera_geometry": camera_geometry,
        "cone_truncation": cone_truncation,
        "volume": volume,
    }
    prov["mask_radius_mm"] = _mask_radius_mm(volume_config)
    if cameras:
        records = [camera_record(c) for c in cameras]
        prov["cameras"] = {"number": len(records)}
        for name in records[0]:
            values = [r[name] for r in records]
            if name in ("material", "attenuation_sha256"):
                values = ",".join(values)
            elif name in ("crystal_pitch_mm", "n_crystals_per_submodule"):
                values = [-1 if v is None else v for v in values]  # not set
            prov["cameras"][name] = values
    if is_crystal_lattice:
        prov["E0_keV"] = (
            [float(e) for e in E_0] if isinstance(E_0, (list, tuple)) else float(E_0))
        if algo_config is not None:
            prov["projector"] = _projector_settings(algo_config)
    if solid_angle_settings is not None:
        prov["solid_angle"] = solid_angle_settings
    if maxim_extra is not None:
        prov["maxim"] = maxim_extra
    return prov


def camera_record(camera) -> dict:
    """Pose, size, material and crystal layout of one camera.

    The material is described by the density and by a digest of the attenuation
    table in use, which a ``constants.yaml`` next to the configuration can change.
    """
    def xyz(v):
        return [float(a) for a in (v.x, v.y, v.z)]

    table = camera.nist.detach().cpu().numpy()
    return {
        "center": xyz(camera.centre), "Ox": xyz(camera.Ox), "Oy": xyz(camera.Oy),
        "Oz": xyz(camera.Oz), "size": xyz(camera.dim), "frame_origin": xyz(camera.origin),
        "material": str(camera.material),
        "density": float(camera.density),
        "attenuation_sha256": hashlib.sha256(table.tobytes()).hexdigest(),
        "crystal_pitch_mm": camera.crystal_pitch_mm,
        "n_crystals_per_submodule": camera.n_crystals_per_submodule,
        "n_submodules_per_side": camera.n_submodules_per_side,
    }


# How far two values of a camera may be apart and still be the same: positions
# and sizes in mm, and the components of the unit axes.
_CAMERA_TOLERANCE = {"center": 1e-3, "size": 1e-3, "frame_origin": 1e-3,
                     "Ox": 1e-6, "Oy": 1e-6, "Oz": 1e-6}


def same_camera_value(name: str, a, b) -> bool:
    """Whether two values of the field ``name`` of ``camera_record`` (one camera
    or a list of cameras) are the same."""
    tolerance = _CAMERA_TOLERANCE.get(name)
    if tolerance is None:
        return a == b
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tolerance))


def _plain(value):
    """``value`` as plain Python, or ``...`` if it is too long to print."""
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.tolist()
    if isinstance(value, bytes):
        value = value.decode()
    if value == "none":
        return None
    if isinstance(value, (list, dict)) or (isinstance(value, str) and len(value) > 40):
        return ...
    return value


def describe_difference(key: str, old, new, old_name: str, new_name: str,
                        verb: str = "") -> str:
    """One entry on a key that differs; lists and digests are not printed.

    ``verb`` goes between a name and its value ("the file has 2")."""
    if isinstance(old, str) and old == "<absent>":
        return f"{key}: {old_name} does not record it"
    if isinstance(new, str) and new == "<absent>":
        return f"{key}: {new_name} has no such setting"
    old, new = _plain(old), _plain(new)
    if old is ... or new is ...:
        return f"{key}: differs"
    return f"{key}: {old_name}{verb} {old!r}, {new_name}{verb} {new!r}"


def list_differences(lines: list[str], keys: list[str], shown: int = 8) -> str:
    """The entries of a message, one a line, separated by ";" so that they stay
    apart when the lines are joined; after ``shown`` of them only the keys."""
    out = [f"  {line}" for line in lines[:shown]]
    if len(lines) > shown:
        out.append(f"  and {len(lines) - shown} more: {', '.join(keys[shown:])}")
    return ";\n".join(out) + "."


def _mask_radius_mm(volume_config: dict) -> float:
    """The radius of the cylindrical mask that ``Image`` applies to this volume."""
    radius = volume_config.get("mask_radius_mm")
    if radius is None:
        size = volume_config["volume_dimensions"]
        axis = 0 if size[0] <= size[1] else 1
        radius = size[axis] / 2 - size[axis] / volume_config["n_voxels"][axis] / 2
    return float(radius)


def _projector_settings(algo_config: dict) -> dict:
    """The ``lm_algo`` settings that change the system matrix, with the defaults
    of ``SM_Model``. A setting that the chosen ``cone_thickness`` does not read
    is ``None``."""
    cone = str(algo_config["cone_thickness"])
    par = cone == "par"
    return {
        "cone_thickness": cone,
        "n_sigma": float(algo_config["n_sigma"]) if par else None,
        "width_factor": float(algo_config["width_factor"]) if par else None,
        "energy_kernel": None if par else str(algo_config.get("energy_kernel", "beta")),
        "arm_sigma_scale": None if par else float(algo_config.get("arm_sigma_scale", 1.0)),
        "fixed_arm_sigma_deg": (
            None if par else float(algo_config.get("fixed_arm_sigma_deg", 0.0))),
        "voxel_integration": (
            None if par else bool(algo_config.get("voxel_integration", False))),
    }


def _file_sha256(path, what: str) -> str | None:
    """SHA-256 of the file ``path``, which a warning calls ``what``.

    ``None`` if no file is named (empty or ``single_gauss``) or, with a warning,
    if the named one cannot be read.
    """
    if not path or str(path).strip().lower() == "single_gauss":
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as e:
        logger.warning(
            f"Cannot hash {what} {path} ({e}): the sensitivity "
            "provenance will not check its content.")
        return None


def _flatten_provenance(d: dict, prefix: str = "") -> dict:
    """Flatten the nested provenance dict to dotted scalar keys. h5py
    attributes cannot hold nested dicts, and dotted leaf keys are what let a
    mismatch message name the exact offending key (e.g.
    ``resolutions.sigma_planar_mm``) instead of an opaque whole-block diff.
    ``None`` becomes the string ``"none"`` (h5py attrs cannot hold ``None``
    either); booleans become ``0``/``1`` for a stable HDF5 round-trip.
    """
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_provenance(v, prefix=f"{key}."))
        elif v is None:
            out[key] = "none"
        elif isinstance(v, bool):
            out[key] = int(v)
        else:
            out[key] = v
    return out


PROVENANCE_GROUP = "provenance"


def write_sensitivity_provenance(path, provenance: dict) -> None:
    """Write the ``provenance/`` HDF5 group onto an already-saved sensitivity
    file (``save_volume`` must have run first -- this re-opens the file in
    append mode). Every field of ``provenance`` becomes a plain,
    human-readable attribute (see ``_flatten_provenance``). ``created`` and
    ``metreco_version`` are added here, not part of ``provenance`` itself,
    since they are informational and must never be compared -- see
    ``compare_sensitivity_provenance``.
    """
    flat = _flatten_provenance(provenance)
    with h5py.File(path, "a") as f:
        grp = f.require_group(PROVENANCE_GROUP)
        for k, v in flat.items():
            grp.attrs[k] = v
        grp.attrs["created"] = datetime.now(timezone.utc).isoformat()
        grp.attrs["metreco_version"] = metreco.__version__


def read_sensitivity_provenance(path) -> dict | None:
    """Read back the ``provenance/`` group as a flat dict (values are mostly
    numpy-typed, straight off h5py attrs), or ``None`` if the file has no such
    group. The caller MUST treat ``None`` as "provenance unknown, cannot be
    verified", never as a match.
    """
    with h5py.File(path, "r") as f:
        if PROVENANCE_GROUP not in f:
            return None
        grp = f[PROVENANCE_GROUP]
        return {k: grp.attrs[k] for k in grp.attrs}


def _norm_provenance_value(v):
    """Normalise a provenance value -- either a plain Python value (from a
    freshly-built dict) or a numpy scalar/array (read back from h5py
    attributes) -- to something comparable with ``==``."""
    if isinstance(v, np.ndarray):
        return [_norm_provenance_value(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_norm_provenance_value(x) for x in v]
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, (np.floating, float)):
        return round(float(v), 9)
    if isinstance(v, np.integer):
        return int(v)
    return v


# Information about the file; code_revision is in files of older versions.
_NOT_COMPARED = {"created", "metreco_version", "code_revision"}

# Keys that a sensitivity file may lack: it then loads, with a warning.
_OPTIONAL_KEYS = ("solid_angle.", "cameras.", "projector.", "mask_radius_mm", "E0_keV")


# Files recorded by name and by a digest of their content.
_FILE_KEYS = ("doppler_calib", "selection_eff")


def _explains_first(key: str) -> tuple[int, str]:
    """Sort key of the differences: what explains other differences comes first,
    since a message prints the values of the first ones only."""
    if key == "sensitivity_model":
        return 0, key
    if key.startswith(("volume.", "mask_radius_mm")):
        return 1, key
    if key.startswith(("cameras.", "camera_geometry")):
        return 2, key
    return 3, key


def provenance_differences(expected: dict, loaded: dict) -> list[tuple]:
    """``(key, value in the file, value expected)`` for every key that differs
    between a nested ``expected`` provenance and a flat ``loaded`` one.

    A key that one side lacks differs. ``created``, ``metreco_version`` and the
    ``code_revision`` of older files are not compared. ``_FILE_KEYS`` are
    compared by file name only, as the same file may sit in another folder, and
    camera poses with a tolerance.
    """
    expected_flat = _flatten_provenance(expected)
    out = []
    for k in sorted((set(expected_flat) | set(loaded)) - _NOT_COMPARED, key=_explains_first):
        e = expected_flat.get(k, "<absent>")
        l = loaded.get(k, "<absent>")
        ne, nl = _norm_provenance_value(e), _norm_provenance_value(l)
        if k in _FILE_KEYS:
            ne, nl = Path(str(ne)).name, Path(str(nl)).name
        if ne == nl:
            continue
        if (k.startswith("cameras.") and "<absent>" not in (str(e), str(l))
                and same_camera_value(k.partition(".")[2], ne, nl)):
            continue
        out.append((k, l, e))
    return out


def compare_sensitivity_provenance(
    expected: dict,
    loaded: dict,
    *,
    allow_mismatch: bool = False,
) -> list[str]:
    """Compare a freshly-built (nested) ``expected`` provenance against a
    ``loaded`` FLAT one (as returned by ``read_sensitivity_provenance``),
    field by field (see ``provenance_differences``).

    Keys of ``_OPTIONAL_KEYS`` that the file lacks, and the digests of
    ``_FILE_KEYS`` that it lacks, cannot be checked: one warning lists them.

    Returns the list of mismatch lines (empty if none). On a non-empty list:
    raises ``ConfigError`` naming every differing key with both values side by
    side, UNLESS ``allow_mismatch``, in which case the same message is logged
    as a warning and execution proceeds.
    """
    unchecked, keys, lines = [], [], []
    differences = provenance_differences(expected, loaded)
    # With another number of cameras every list of them differs: one line says it.
    if any(k == "cameras.number" and str(l) != "<absent>" for k, l, _ in differences):
        differences = [d for d in differences
                       if d[0] == "cameras.number" or not d[0].startswith("cameras.")]
    for k, l, e in differences:
        missing = str(l) == "<absent>"
        if k.endswith("_sha256") and k[:-len("_sha256")] in _FILE_KEYS \
                and {str(e), str(l)} & {"<absent>", "none"}:
            if str(e) not in ("<absent>", "none"):
                unchecked.append(k)
        elif missing and k.startswith(_OPTIONAL_KEYS):
            unchecked.append(k)
        else:
            keys.append(k)
            lines.append(describe_difference(k, l, e, "sensitivity file", "this run"))
    mismatches = lines
    if unchecked:
        logger.warning(
            f"The sensitivity file does not record {', '.join(unchecked)}: these "
            "cannot be checked against this run.")
    if mismatches:
        msg = (
            "Sensitivity provenance mismatch: the loaded sensitivity file was "
            "built with different physics/geometry than this reconstruction is "
            "about to use.\n" + list_differences(lines, keys)
        )
        if allow_mismatch:
            logger.warning(msg + "\n--allow-sens-mismatch is set: proceeding anyway.")
        else:
            raise ConfigError(msg + "\nPass --allow-sens-mismatch to override.")
    return mismatches
