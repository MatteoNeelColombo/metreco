"""Sensitivity computation for the MET PET scanner."""

from __future__ import annotations

import numpy as np
import torch

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.common.geometry.scanner import build_crystal_positions


def is_outer_sipm_crystal(cid: np.ndarray, config: ScannerConfig,
                           n_outer_layers: int) -> np.ndarray:
    """True for the crystals read by a SiPM in the outer ``n_outer_layers``
    rings of its submodule, one value per crystal ID in ``cid``.

    It serves data acquired with those channels switched off: the pairs that
    cannot produce events have to be left out of the sensitivity as well.
    """
    cid = np.asarray(cid)
    if n_outer_layers <= 0:
        return np.zeros_like(cid, dtype=bool)
    cpg = config.crystals_per_sector
    cpt = config.crystals_per_sector_trans
    cpsm_t = config.crystals_per_submodule_trans
    cpsm_a = config.crystals_per_submodule_axial
    cps_t = config.crystals_per_sipm_trans
    cps_a = config.crystals_per_sipm_axial
    n_sipm_t = cpsm_t // cps_t
    n_sipm_a = cpsm_a // cps_a

    cid_in_sec   = cid % cpg
    axial        = cid_in_sec // cpt
    trans        = cid_in_sec %  cpt
    trans_in_sub = trans % cpsm_t
    axial_in_sub = axial % cpsm_a            # = axial when n_submodules_axial == 1
    sipm_col     = trans_in_sub // cps_t
    sipm_row     = axial_in_sub // cps_a

    L = n_outer_layers
    return ((sipm_col < L) | (sipm_col >= n_sipm_t - L)
          | (sipm_row < L) | (sipm_row >= n_sipm_a - L))


def compute_sensitivity_ids(
    config: ScannerConfig = DEFAULT_CONFIG,
    min_sector_gap: int = 2,
    use_doi: bool = True,
    device: str = "cpu",
    max_sector_gap: int = 0,
    outer_sipm_layers: int = 0,
    allowed_sector_pairs: list | None = None,
) -> torch.Tensor:
    """Generate all valid detector ID pairs for sensitivity computation.

    Each unordered pair of crystals in two different sectors appears once. The
    pairs are filtered by the angular separation of the sectors and, if
    requested, by sector pair and by the outer-SiPM-ring mask.

    Parameters
    ----------
    config : ScannerConfig
    min_sector_gap : int
        Minimum sector gap of a valid pair. The gap is folded,
        ``min(d, n_sectors - d)``, so it never exceeds ``n_sectors // 2``.
    use_doi : bool
        If True, the IDs are ``crystal_id * n_doi_bins + n_doi_bins // 2``
        (the middle depth bin of each crystal); if False, plain crystal IDs.
    device : str
        Not used: the pairs are built on the CPU.
    max_sector_gap : int, optional
        If > 0, also reject pairs with a larger (folded) gap. The value
        ``n_sectors // 2`` therefore rejects nothing. To keep only
        diametrically opposite sectors, set
        ``min_sector_gap = n_sectors // 2``.
    outer_sipm_layers : int, optional
        If > 0, exclude the pairs in which either crystal is read by a SiPM in
        the outer layers of its submodule. It must agree with the channels that
        are missing from the data, so that events and sensitivity cover the
        same part of the detector.
    allowed_sector_pairs : list of (int, int), optional
        If given, keep only these pairs of sectors (in either order).

    Returns
    -------
    detector_ids_sensitivity : torch.Tensor, shape (N_pairs, 2), int64
    """
    return _compute_pairs(config, min_sector_gap, use_doi,
                          max_sector_gap=max_sector_gap,
                          outer_sipm_layers=outer_sipm_layers,
                          allowed_sector_pairs=allowed_sector_pairs)


def _compute_pairs(
    config: ScannerConfig,
    min_sector_gap: int,
    use_doi: bool,
    max_sector_gap: int = 0,
    outer_sipm_layers: int = 0,
    allowed_sector_pairs: list | None = None,
) -> torch.Tensor:
    """Generate all valid detector ID pairs.

    Parameters
    ----------
    max_sector_gap : int
        If > 0, reject pairs with gap > max_sector_gap.
    outer_sipm_layers : int
        If > 0, drop pairs whose either crystal sits on the outer N SiPM
        layers of its submodule (for data acquired with those channels switched off).
    """
    n_sectors = config.n_sectors
    cpg = config.crystals_per_sector

    allowed_set = None
    if allowed_sector_pairs is not None:
        allowed_set = {tuple(sorted(int(x) for x in p)) for p in allowed_sector_pairs}

    valid_sector_pairs = []
    for s1 in range(n_sectors):
        for s2 in range(s1 + 1, n_sectors):
            gap = min(s2 - s1, n_sectors - (s2 - s1))
            if gap < min_sector_gap:
                continue
            if max_sector_gap > 0 and gap > max_sector_gap:
                continue
            if allowed_set is not None and (s1, s2) not in allowed_set:
                continue
            valid_sector_pairs.append((s1, s2))

    # the crystals of every sector that take part, in increasing order
    crystals = []
    for sector in range(n_sectors):
        cids = np.arange(sector * cpg, (sector + 1) * cpg, dtype=np.int64)
        if outer_sipm_layers > 0:
            cids = cids[~is_outer_sipm_crystal(cids, config, outer_sipm_layers)]
        crystals.append(cids)

    # with use_doi the IDs encode crystal * n_doi_bins + the middle depth bin
    n_doi, center_doi = (config.n_doi_bins, config.n_doi_bins // 2) if use_doi else (1, 0)
    ids = [cids * n_doi + center_doi for cids in crystals]

    # for each pair of sectors, every crystal of the first with each of the second
    pairs = np.empty((sum(len(ids[s1]) * len(ids[s2]) for s1, s2 in valid_sector_pairs), 2),
                     dtype=np.int64)
    start = 0
    for s1, s2 in valid_sector_pairs:
        stop = start + len(ids[s1]) * len(ids[s2])
        pairs[start:stop, 0] = np.repeat(ids[s1], len(ids[s2]))
        pairs[start:stop, 1] = np.tile(ids[s2], len(ids[s1]))
        start = stop
    return torch.from_numpy(pairs)


def make_cylindrical_mask(
    image_shape: tuple[int, int, int],
    voxel_size_mm: tuple[float, float, float],
    radius_mm: float,
) -> np.ndarray:
    """Create a cylindrical boolean mask centered on the image.

    Parameters
    ----------
    image_shape : (nx, ny, nz)
    voxel_size_mm : (dx, dy, dz)
    radius_mm : cylinder radius in mm

    Returns
    -------
    mask : np.ndarray, shape (nx, ny, nz), dtype bool
    """
    nx, ny, nz = image_shape
    dx, dy, _ = voxel_size_mm
    x = (np.arange(nx) - (nx - 1) / 2) * dx
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    X, Y = np.meshgrid(x, y, indexing="ij")
    R = np.sqrt(X**2 + Y**2)
    mask_2d = R <= radius_mm
    return np.broadcast_to(mask_2d[:, :, np.newaxis], image_shape).copy()


def compute_sensitivity_image(
    crystal_id_1: np.ndarray,
    crystal_id_2: np.ndarray,
    img_shape: tuple[int, int, int],
    voxel_size_mm: tuple[float, float, float],
    config: ScannerConfig = DEFAULT_CONFIG,
    multiray: bool = False,
    multiray_spacing_mm: float = 0.0,
    multiray_n_per_side: int = 2,
    psf_sigma_mm: float = 0.0,
    chunk_size: int = 1_000_000,
    device: str = "cuda",
    all_doi_bins: bool = False,
    interaction_depth_mm: float | None = None,
    doi_blur_fwhm_mm: float = 0.0,
    doi_blur_policy: str = "drop",
) -> np.ndarray:
    """Compute sensitivity image by backprojecting all crystal pairs.

    Every pair is back-projected with parallelproj, optionally with several
    rays per pair and with several interaction depths per crystal.

    The result is not normalised: its absolute scale follows the number of
    pairs and the depth weights. An
    overall factor only changes the image units as long as there is no additive
    (randoms) term and, for BSREM, beta is scaled automatically; with randoms or
    an explicit ``prior_beta`` the scale affects the result.

    Parameters
    ----------
    crystal_id_1, crystal_id_2 : shape (N_pairs,)
        Crystal IDs for each valid pair.
    img_shape : (Nx, Ny, Nz)
    voxel_size_mm : (dx, dy, dz)
    config : ScannerConfig
    multiray : bool
        Average several rays per pair, on a grid over the crystal faces.
    multiray_spacing_mm : float
        Distance between adjacent grid points; 0 = automatic
        (``crystal_size_trans_mm / multiray_n_per_side``).
    multiray_n_per_side : int
        Grid points per side of the face.
    psf_sigma_mm : float
        PSF Gaussian sigma in mm (0 = disabled).
    chunk_size : int
        LORs per projector call.
    device : str
    all_doi_bins : bool
        If True (and ``config.n_doi_bins > 1``), sum over all combinations of
        depth bins of the two crystals. The endpoints are at the bin centres.
        Without DOI blur, the weight of a bin with edges ``d_lo, d_hi`` for a
        photon at angle theta to the module normal is
        ``exp(-mu*d_lo/cos(theta)) - exp(-mu*d_hi/cos(theta))``, the
        probability that it first interacts in that bin; the weight of the
        pair of bins is the product of the two.
    interaction_depth_mm : float, optional
        The one depth used otherwise; None = half the crystal thickness.
    doi_blur_fwhm_mm : float
        If > 0 (all depth bins only), use for each bin the fraction of
        interactions *measured* there, with a Gaussian depth error of this
        FWHM. These fractions sum to 1 over the bins at every angle, so they do
        not contain the probability of interacting in the crystal.
    doi_blur_policy : str
        What happens to a measured depth outside the crystal: "drop" or "clip"
        (to the nearest face), as ``policy.doi_out_of_crystal`` in the
        extraction.

    Returns
    -------
    sensitivity : np.ndarray, shape img_shape, float32
    """
    from metreco.pet.projector.endpoints import compute_multiray_shifts
    from metreco.pet.projector.projector import back_project

    voxel_size = np.array(voxel_size_mm, dtype=np.float32)
    img_origin = (-(np.array(img_shape, dtype=np.float32) / 2) + 0.5) * voxel_size

    origin_t = torch.as_tensor(img_origin, dtype=torch.float32, device=device)
    voxsize_t = torch.as_tensor(voxel_size, dtype=torch.float32, device=device)

    psf_sigma = None
    if psf_sigma_mm > 0:
        psf_sigma = tuple(psf_sigma_mm / vs for vs in voxel_size)

    N = len(crystal_id_1)
    front_pos = build_crystal_positions(config)

    # Outward normal of each endpoint's module, along which the depth increases
    sector_1 = crystal_id_1 // config.crystals_per_sector
    sector_2 = crystal_id_2 // config.crystals_per_sector
    angle_1 = (sector_1 * config.sector_angle_rad).astype(np.float32)
    angle_2 = (sector_2 * config.sector_angle_rad).astype(np.float32)

    pos1_t = torch.as_tensor(front_pos[crystal_id_1], dtype=torch.float32, device=device)
    pos2_t = torch.as_tensor(front_pos[crystal_id_2], dtype=torch.float32, device=device)
    rad_1_t = torch.zeros(N, 3, dtype=torch.float32, device=device)
    rad_2_t = torch.zeros(N, 3, dtype=torch.float32, device=device)
    rad_1_t[:, 0] = torch.as_tensor(np.cos(angle_1), device=device)
    rad_1_t[:, 1] = torch.as_tensor(np.sin(angle_1), device=device)
    rad_2_t[:, 0] = torch.as_tensor(np.cos(angle_2), device=device)
    rad_2_t[:, 1] = torch.as_tensor(np.sin(angle_2), device=device)

    # Multiray shifts — compute once, keep on the device
    shifts_1, shifts_2 = None, None
    if multiray:
        spacing = multiray_spacing_mm if multiray_spacing_mm > 0 else config.crystal_size_trans_mm / multiray_n_per_side
        shifts_1_np, shifts_2_np = compute_multiray_shifts(
            crystal_id_1, crystal_id_2, spacing, config, n_per_side=multiray_n_per_side)
        shifts_1 = [torch.as_tensor(s, dtype=torch.float32, device=device) for s in shifts_1_np]
        shifts_2 = [torch.as_tensor(s, dtype=torch.float32, device=device) for s in shifts_2_np]

    sensitivity = torch.zeros(img_shape, dtype=torch.float32, device=device)

    if all_doi_bins and config.n_doi_bins > 1:
        n_doi = config.n_doi_bins
        mu_lyso_mm = 0.0820  # LYSO (7.1 g/cm3) at 511 keV, XCOM total with coherent
        bin_edges = torch.as_tensor(config.doi_bin_edges_mm, dtype=torch.float32, device=device)
        doi_nodes = config.doi_bin_centers_mm

        # Blur-aware weights via Monte Carlo, tabulated over cos_theta: true
        # depths are drawn from the exponential law within the crystal, blurred
        # and binned. They replace the analytical weights of the loop below.
        # Table shape (n_doi, n_cos_grid): w_mc[d_bin, cos_bin].
        w_mc_table_t = None
        cos_grid_t = None
        if doi_blur_fwhm_mm > 0:
            sigma_blur = doi_blur_fwhm_mm / 2.3548
            thk = config.crystal_thickness_mm
            edges_np = config.doi_bin_edges_mm
            n_cos_grid = 20  # grid over cos_theta ∈ [0.1, 1.0]
            cos_grid = np.linspace(0.1, 1.0, n_cos_grid, dtype=np.float32)
            rng = np.random.default_rng(42)  # reproducible weights
            N_mc_per_cos = 2_000_000  # MC samples per cos_theta grid point
            w_mc_table = np.zeros((n_doi, n_cos_grid), dtype=np.float32)
            for j, ct in enumerate(cos_grid):
                mu_eff = mu_lyso_mm / ct  # effective μ along radial axis at this angle
                u = rng.uniform(0, 1, N_mc_per_cos)
                d_true = -np.log(1 - u * (1 - np.exp(-mu_eff * thk))) / mu_eff
                d_meas = d_true + rng.normal(0, sigma_blur, N_mc_per_cos)
                if doi_blur_policy == "drop":
                    d_meas = d_meas[(d_meas >= 0) & (d_meas <= thk)]
                elif doi_blur_policy == "clip":
                    d_meas = np.clip(d_meas, 0.0, thk)
                else:
                    raise ValueError(
                        f"doi_blur_policy: unknown value {doi_blur_policy!r} (drop | clip). "
                        "The 'truncate' value of policy.doi_out_of_crystal in the "
                        "extraction has no sensitivity model.")
                counts, _ = np.histogram(d_meas, bins=edges_np)
                w_mc_table[:, j] = counts / counts.sum()
            w_mc_table_t = torch.as_tensor(w_mc_table, dtype=torch.float32, device=device)
            cos_grid_t = torch.as_tensor(cos_grid, dtype=torch.float32, device=device)
            print(f"  DOI blur-aware weights (FWHM={doi_blur_fwhm_mm} mm, {doi_blur_policy}, "
                  f"cos_θ tabulated over {n_cos_grid} values ∈ [0.1, 1.0])")
            for j in [0, n_cos_grid // 2, n_cos_grid - 1]:
                print(f"    cos_θ={cos_grid[j]:.3f}: {[f'{w:.4f}' for w in w_mc_table[:, j]]}")

        # Cosine of the incidence angle on each module, for the weights. The LOR
        # direction is taken between the crystal front faces; the lower clip
        # keeps the division by the cosine bounded and inside the table.
        n_sectors = config.n_sectors
        sector_angles = np.arange(n_sectors) * config.sector_angle_rad
        sector_normals = np.stack([
            -np.cos(sector_angles), -np.sin(sector_angles), np.zeros(n_sectors)
        ], axis=1)

        lor_dir = front_pos[crystal_id_2] - front_pos[crystal_id_1]
        lor_len = np.linalg.norm(lor_dir, axis=1, keepdims=True)
        lor_dir /= lor_len

        cos_theta1_t = torch.as_tensor(
            np.clip(np.abs((lor_dir * sector_normals[sector_1]).sum(axis=1)), 0.1, 1.0),
            dtype=torch.float32, device=device)
        cos_theta2_t = torch.as_tensor(
            np.clip(np.abs((lor_dir * sector_normals[sector_2]).sum(axis=1)), 0.1, 1.0),
            dtype=torch.float32, device=device)

        def _interp_mc_weight(d_bin, cos_theta_t):
            """Linear interp of w_mc_table[d_bin, :] at cos_theta values per LOR."""
            grid_range = cos_grid_t[-1] - cos_grid_t[0]
            idx_f = (cos_theta_t - cos_grid_t[0]) / grid_range * (len(cos_grid_t) - 1)
            idx_lo = torch.clamp(idx_f.floor().long(), 0, len(cos_grid_t) - 2)
            idx_hi = idx_lo + 1
            frac = idx_f - idx_lo.float()
            w_lo = w_mc_table_t[d_bin, idx_lo]
            w_hi = w_mc_table_t[d_bin, idx_hi]
            return w_lo * (1 - frac) + w_hi * frac

        total_combos = n_doi * n_doi
        combo_idx = 0
        for d1 in range(n_doi):
            # Weights and endpoints for d1 — all on the device
            if w_mc_table_t is not None:
                w1_t = _interp_mc_weight(d1, cos_theta1_t)
            else:
                w1_t = (torch.exp(-mu_lyso_mm * bin_edges[d1] / cos_theta1_t)
                        - torch.exp(-mu_lyso_mm * bin_edges[d1 + 1] / cos_theta1_t))
            depth_1 = float(doi_nodes[d1])
            xs = pos1_t + depth_1 * rad_1_t

            for d2 in range(n_doi):
                combo_idx += 1
                if w_mc_table_t is not None:
                    w2_t = _interp_mc_weight(d2, cos_theta2_t)
                else:
                    w2_t = (torch.exp(-mu_lyso_mm * bin_edges[d2] / cos_theta2_t)
                            - torch.exp(-mu_lyso_mm * bin_edges[d2 + 1] / cos_theta2_t))
                values = w1_t * w2_t

                depth_2 = float(doi_nodes[d2])
                xe = pos2_t + depth_2 * rad_2_t

                sensitivity += back_project(
                    values, xs, xe, img_shape, origin_t, voxsize_t,
                    shifts_1, shifts_2, chunk_size, psf_sigma)

                if combo_idx % max(1, total_combos // 5) == 0 or combo_idx == total_combos:
                    print(f"    DOI combo {combo_idx}/{total_combos} done")
    else:
        # Fixed depth
        depth = interaction_depth_mm if interaction_depth_mm is not None else config.crystal_thickness_mm / 2.0
        xs = pos1_t + depth * rad_1_t
        xe = pos2_t + depth * rad_2_t

        values = torch.ones(N, dtype=torch.float32, device=device)

        sensitivity += back_project(
            values, xs, xe, img_shape, origin_t, voxsize_t,
            shifts_1, shifts_2, chunk_size, psf_sigma)

    return sensitivity.cpu().numpy()




# --------------------------------------------------------------------------
# Sensitivity provenance
# --------------------------------------------------------------------------
# A PET sensitivity is only valid for the pair set, geometry and projector
# settings it was built with. Three settings (max_sector_gap,
# outer_sipm_layers, --sector-pair) restrict that pair set and have no
# counterpart on the event side: with the wrong file the reconstruction
# back-projects LORs that the denominator says do not exist. A file name does
# not identify these settings. As for the Compton provenance in
# metreco.compton.coresi.sensitivity, they are therefore stored as a flat,
# readable set of HDF5 attributes, written on save and compared on load, so
# that every differing key can be named (rather than a single hash).

PROVENANCE_PREFIX = "prov."


def build_pet_sensitivity_provenance(
    config,
    scanner_config: ScannerConfig,
    *,
    multiray: bool,
    multiray_spacing_mm: float,
    multiray_n_per_side: int,
    interaction_depth_mm: float,
    allowed_sector_pairs=None,
    all_doi_bins: bool | None = None,
    doi_blur_fwhm_mm: float | None = None,
    doi_blur_policy: str | None = None,
    projector: str | None = None,
) -> dict:
    """Everything about a sensitivity that the reconstruction must agree with.

    Keys are flat and prefixed (``prov.``) so they sit next to the existing
    attributes without colliding. Values are HDF5-native scalars/strings.

    ``all_doi_bins``, ``doi_blur_*`` and ``projector`` (name and version of the
    projector library) are recorded but not compared: they concern only the
    sensitivity, and the reconstruction has nothing to compare them against.
    Recording them tells a reader how the file was made.
    """
    prov = {
        # pair set — the part with no event-side counterpart
        "min_sector_gap": int(config.min_sector_gap),
        "max_sector_gap": int(config.max_sector_gap),
        "outer_sipm_layers": int(config.outer_sipm_layers),
        "sector_pairs": (
            ";".join(f"{a},{b}" for a, b in allowed_sector_pairs)
            if allowed_sector_pairs else ""
        ),
        # scanner geometry
        "n_sectors": int(scanner_config.n_sectors),
        "scanner_radius_mm": float(scanner_config.scanner_radius_mm),
        "crystals_per_sector_trans": int(scanner_config.crystals_per_sector_trans),
        "crystals_per_sector_axial": int(scanner_config.crystals_per_sector_axial),
        "crystals_per_sipm_trans": int(scanner_config.crystals_per_sipm_trans),
        "crystals_per_sipm_axial": int(scanner_config.crystals_per_sipm_axial),
        # projector model
        "use_doi": bool(config.use_doi),
        "n_doi_bins": int(scanner_config.n_doi_bins) if config.use_doi else 0,
        "interaction_depth_mm": (
            0.0 if config.use_doi else float(interaction_depth_mm)
        ),
        "psf_sigma_mm": float(config.psf_sigma_mm),
        "multiray": bool(multiray),
        "multiray_spacing_mm": float(multiray_spacing_mm) if multiray else 0.0,
        "multiray_n_per_side": int(multiray_n_per_side) if multiray else 0,
        # image grid
        "image_shape": ",".join(str(int(v)) for v in config.image_shape),
        "voxel_size_mm": ",".join(f"{float(v):.6g}" for v in config.voxel_size_mm),
        "fov_radius_mm": float(config.fov_radius_mm),
        "fov_half_height_mm": float(config.fov_half_height_mm),
    }
    # Record-only fields: no reconstruction-side counterpart to compare with.
    if all_doi_bins is not None:
        prov["all_doi_bins_norecheck"] = bool(all_doi_bins)
    if doi_blur_fwhm_mm is not None:
        prov["doi_blur_fwhm_mm_norecheck"] = float(doi_blur_fwhm_mm)
    if doi_blur_policy is not None:
        prov["doi_blur_policy_norecheck"] = str(doi_blur_policy)
    if projector is not None:
        prov["projector_norecheck"] = str(projector)
    return prov


def provenance_attrs(prov: dict) -> dict:
    """`prov` as HDF5 attribute names."""
    return {PROVENANCE_PREFIX + k: v for k, v in prov.items()}


def read_provenance_attrs(attrs: dict) -> dict:
    """The inverse: the provenance recorded on a loaded volume, or {}."""
    return {k[len(PROVENANCE_PREFIX):]: v
            for k, v in attrs.items() if k.startswith(PROVENANCE_PREFIX)}


def compare_pet_sensitivity_provenance(expected: dict, found: dict) -> list[str]:
    """Differences between what this run needs and what the file records.

    Returns one human-readable line per differing key, empty if they agree.
    Keys ending in `_norecheck` are informational and never compared; a key
    absent from `found` is reported, because a sensitivity that does not say
    what its pair set was cannot be shown to match.
    """
    diffs = []
    for key, want in sorted(expected.items()):
        if key.endswith("_norecheck"):
            continue
        if key not in found:
            diffs.append(f"{key}: file does not record it (this run: {want!r})")
            continue
        got = found[key]
        if isinstance(got, bytes):
            got = got.decode()
        if isinstance(got, np.generic):
            got = got.item()  # h5py hands back np.int64/np.bool_; repr them as Python
        if isinstance(want, float) or isinstance(got, (float, np.floating)):
            same = abs(float(got) - float(want)) <= 1e-9 * max(1.0, abs(float(want)))
        else:
            same = type(want)(got) == want if not isinstance(want, str) else str(got) == want
        if not same:
            diffs.append(f"{key}: sensitivity has {got!r}, this run needs {want!r}")
    return diffs
