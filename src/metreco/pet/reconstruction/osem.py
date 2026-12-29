"""OSEM and BSREM listmode reconstruction using parallelproj directly."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from metreco.common.geometry.constants import ScannerConfig, DEFAULT_CONFIG
from metreco.pet.projector.endpoints import build_endpoints, build_endpoints_doi, compute_multiray_shifts
from metreco.pet.projector.projector import back_project, forward_project, projector_device
from metreco.pet.projector.prior import rdp_gradient
from metreco.common.io.listmode_hdf5 import check_crystal_ids, read_listmode
from metreco.common.io.volume_io import h5_path, save_volume, load_volume, load_volume_attrs
from metreco.pet.reconstruction.config import ReconConfig
from metreco.pet.system.sensitivity import is_outer_sipm_crystal
from metreco.errors import ConfigError, NoEventsError


def _check_sensitivity_provenance(config, scanner_config, *, allow_mismatch: bool,
                                  regenerate: str) -> None:
    """Refuse a sensitivity built for a different pair set / geometry / projector.

    Three settings (`max_sector_gap`, `outer_sipm_layers`, `--sector-pair`)
    restrict the pair set of the sensitivity and have no counterpart on the
    event side, and two physically different sensitivities can easily carry the
    same file name. Reusing the wrong one inflates whole regions of the image by
    a large factor, silently.

    A sensitivity with no provenance recorded warns and proceeds: there is
    nothing to compare. One made with parallelproj 1.x, or that does not say
    which projector made it, also warns, and so does one computed with other
    ``sens_*`` settings than the configuration has. ``regenerate`` is the
    command that the messages advise.
    """
    from metreco.pet.system.sensitivity import (
        build_pet_sensitivity_provenance,
        compare_pet_sensitivity_provenance,
        read_provenance_attrs,
    )

    attrs = load_volume_attrs(config.sensitivity_path)
    found = read_provenance_attrs(attrs)
    projector = found.get("projector_norecheck")
    if "bench_geometry" in attrs:  # written by `bench-geometry correct`
        projector = attrs.get("projector")
        regenerate = "metreco pet bench-geometry correct"
    if isinstance(projector, bytes):
        projector = projector.decode()
    if projector is None or str(projector).startswith("parallelproj 1"):
        print(f"  [warn] {config.sensitivity_path} was made with "
              f"{projector or 'an unrecorded projector version'}; parallelproj 1.x "
              "projects slightly differently from the current library. Recompute it "
              f"with `{regenerate}`.")
    if not found:
        print(f"  [warn] {config.sensitivity_path} records no provenance, so it "
              "CANNOT be verified against this reconstruction.")
        return

    n_side = max(1, int(config.multiray_n_per_side))
    expected = build_pet_sensitivity_provenance(
        config, scanner_config,
        multiray=config.multiray,
        multiray_spacing_mm=(config.multiray_spacing_mm if config.multiray_spacing_mm > 0
                             else scanner_config.crystal_size_trans_mm / n_side),
        multiray_n_per_side=n_side,
        interaction_depth_mm=config.interaction_depth_mm,
        allowed_sector_pairs=None,
    )
    # The sensitivity may legitimately restrict the pair set to sector pairs the
    # data really contains; the reconstruction has no such setting, so it cannot
    # state an expectation. Report it, do not fail on it.
    if found.get("sector_pairs"):
        print(f"  [warn] sensitivity is restricted to sector pairs "
              f"{found['sector_pairs']}; the reconstruction filters events by "
              f"min_sector_gap only.")
    expected.pop("sector_pairs", None)

    # How the sensitivity was computed: a difference does not make it wrong for
    # these events, so it only warns.
    all_bins = bool(config.sens_all_doi_bins and config.use_doi)
    computed = {"all_doi_bins": all_bins,
                "doi_blur_fwhm_mm": float(config.sens_doi_blur_fwhm_mm) if all_bins else 0.0}
    if computed["doi_blur_fwhm_mm"] > 0:
        computed["doi_blur_policy"] = config.sens_doi_blur_policy
    other = compare_pet_sensitivity_provenance(
        {f"sens_{k}": v for k, v in computed.items() if f"{k}_norecheck" in found},
        {f"sens_{k}": found[f"{k}_norecheck"] for k in computed if f"{k}_norecheck" in found})
    if other:
        print("  [warn] the sensitivity was computed with other settings than the "
              "configuration has:\n  - " + "\n  - ".join(other))

    diffs = compare_pet_sensitivity_provenance(expected, found)
    if not diffs:
        if not other:
            print("  Sensitivity provenance: matches this reconstruction")
        return
    msg = ("Sensitivity " + str(config.sensitivity_path) +
           " was built for different settings than this reconstruction:\n  - " +
           "\n  - ".join(diffs))
    if allow_mismatch:
        print(f"  [warn] {msg}\n  (proceeding: allow_sens_mismatch)")
    else:
        raise ConfigError(
            msg + f"\n\nRegenerate it with `{regenerate}`, or pass "
            "--allow-sens-mismatch if the difference is deliberate."
        )


@dataclass
class ReconInputs:
    """Everything a reconstruction reads, loaded and checked (see :func:`load_inputs`).

    Arrays per event have length N; an endpoint array is (N, 3) in mm, with NaN
    rows where crystal ID and depth are to be used.
    """

    crystal_id_1: np.ndarray  # events left after the sector gap filter
    crystal_id_2: np.ndarray
    doi_1: np.ndarray | None
    doi_2: np.ndarray | None
    endpoint_1: np.ndarray | None
    endpoint_2: np.ndarray | None
    sensitivity: np.ndarray | None  # None: uniform
    randoms: np.ndarray | None  # one value per event above
    init_image: np.ndarray | None
    xstart: np.ndarray  # (N, 3), the two ends of the LORs in mm
    xend: np.ndarray


def listmode_files(config: ReconConfig) -> list[Path]:
    """The listmode files that the configuration selects."""
    if not config.listmode_dir:
        raise ConfigError("no listmode: set listmode_dir in the configuration")
    paths = sorted(Path(config.listmode_dir).glob("*.h5"))
    if config.n_files > 0:
        paths = paths[:config.n_files]
    if not paths:
        raise NoEventsError(f"listmode_dir: no *.h5 listmode file in {config.listmode_dir}; "
                            "`metreco extract` makes them")
    return paths


def fov_mask(config: ReconConfig) -> np.ndarray:
    """The voxels inside the cylindrical field of view, a boolean image."""
    nx, ny, nz = image_shape = tuple(config.image_shape)
    dx, dy, dz = np.array(config.voxel_size_mm, dtype=np.float32)
    x = (np.arange(nx) - (nx - 1) / 2) * dx
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    z = (np.arange(nz) - (nz - 1) / 2) * dz
    xx, yy = np.meshgrid(x, y, indexing='ij')
    mask = xx**2 + yy**2 <= config.fov_radius_mm**2
    mask = np.broadcast_to(mask[:, :, None], image_shape).copy()
    if config.fov_half_height_mm > 0:
        mask[:, :, np.abs(z) > config.fov_half_height_mm] = False
    return mask


def _any_lor_crosses_the_image(xstart: np.ndarray, xend: np.ndarray, fov_mm) -> bool:
    """Whether at least one segment meets the box of the image, centred on 0."""
    half = np.asarray(fov_mm, dtype=float) / 2
    for i0 in range(0, len(xstart), 1_000_000):
        start = xstart[i0:i0 + 1_000_000].astype(float)
        step = xend[i0:i0 + 1_000_000] - start
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-half - start) / step, (half - start) / step
        # a segment parallel to a pair of faces is between them everywhere or nowhere
        flat, between = step == 0, np.abs(start) <= half
        enter = np.where(flat, np.where(between, -np.inf, np.inf), np.minimum(t1, t2))
        leave = np.where(flat, np.where(between, np.inf, -np.inf), np.maximum(t1, t2))
        if np.any(np.maximum(enter.max(axis=1), 0) < np.minimum(leave.min(axis=1), 1)):
            return True
    return False


def _bench_corrected(path) -> bool:
    """Whether ``bench-geometry correct`` wrote the listmode."""
    with h5py.File(path, "r") as f:
        return "bench_geometry" in f.attrs


def _load_randoms(path, n_events: int) -> np.ndarray:
    try:
        randoms = np.load(path)
    except FileNotFoundError:
        raise
    except (OSError, ValueError, EOFError) as error:
        raise ConfigError(f"{path}: cannot read the randoms: {error}") from error
    if not (isinstance(randoms, np.ndarray) and randoms.ndim == 1
            and randoms.dtype.kind in "fiu"):
        raise ConfigError(f"{path}: not a list of numbers, one per event")
    if len(randoms) != n_events:
        raise ConfigError(f"{path} has {len(randoms):,} values for {n_events:,} events")
    return randoms


def check_header(path, header: dict, scanner_config: ScannerConfig,
                 warned: set[str]) -> None:
    """Warn, once per entry, if a listmode was written for another scanner."""
    for key, name in (("scanner_radius_mm", "scanner_radius_mm"),
                      ("n_crystals", "number of crystals")):
        if key in warned or key not in header:
            continue
        written, configured = header[key], getattr(scanner_config, key)
        # the header holds the radius in single precision
        if np.ndim(written) == 0 and np.isclose(written, configured, rtol=1e-6, atol=0):
            continue
        warned.add(key)
        print(f"  [warn] {Path(path).name} was written with {name} = {written}, the "
              f"configuration has {configured}: check the scanner geometry")


def _check_input_files(config: ReconConfig, listmode_paths: list, regenerate: str) -> None:
    """Fail at the start, naming key and file, if a file to be read is not there."""
    if not config.sensitivity_path:
        raise ConfigError("sensitivity_path is required (use 'uniform' for uniform sensitivity)")
    inputs = [("listmode", path, "`metreco extract`") for path in listmode_paths]
    if config.sensitivity_path != "uniform":
        inputs.append(("sensitivity_path", config.sensitivity_path, f"`{regenerate}`"))
    if config.randoms_path:
        inputs.append(("randoms_path", config.randoms_path, "`metreco pet randoms`"))
    if config.init_image_path:
        inputs.append(("init_image_path", config.init_image_path,
                       "`metreco pet reconstruct` (an image of an earlier run)"))
    for key, path, command in inputs:
        # an image may be named without the .h5 that was appended when it was saved
        volume = key in ("sensitivity_path", "init_image_path")
        if Path(path).is_file() or volume and h5_path(path).is_file():
            continue
        if Path(path).is_dir():
            raise ConfigError(f"{key}: {path} is a directory, not a file")
        raise FileNotFoundError(f"{key}: {path} does not exist; it is made by {command}")


def load_inputs(
    listmode_paths: str | Path | list[str | Path] | None,
    config: ReconConfig,
    scanner_config: ScannerConfig = DEFAULT_CONFIG,
    allow_sens_mismatch: bool = False,
    regenerate: str = "metreco pet sensitivity",
) -> ReconInputs:
    """Read and check everything a reconstruction needs, without writing anything.

    Raises ``NoEventsError`` if there is no event to reconstruct and
    ``ConfigError`` or ``FileNotFoundError`` if an input is missing or does not
    fit the configuration.

    The events of all files are concatenated and those below
    ``config.min_sector_gap`` are removed. ``randoms_path`` must hold one value
    per event before that filter, in the same order.
    """
    if listmode_paths is None:
        listmode_paths = listmode_files(config)
    if isinstance(listmode_paths, (str, Path)):
        listmode_paths = [listmode_paths]
    if not listmode_paths:
        raise NoEventsError("no listmode file given")
    _check_input_files(config, listmode_paths, regenerate)

    if config.n_splits != 1:
        print("  [warn] n_splits has no effect")
    if config.prior and config.algorithm.lower() == "osem":
        print("  [warn] the prior is used by BSREM only: algorithm osem ignores it")

    warned: set[str] = set()
    all_cid1, all_cid2, all_doi1, all_doi2 = [], [], [], []
    all_ep1, all_ep2 = [], []
    ignored_endpoints = False
    for path in listmode_paths:
        data = read_listmode(path)
        check_crystal_ids(path, data["crystal_id_1"], data["crystal_id_2"],
                          scanner_config.n_crystals)
        check_header(path, data["header"], scanner_config, warned)
        all_cid1.append(data["crystal_id_1"])
        all_cid2.append(data["crystal_id_2"])
        if config.use_doi:
            if "doi_1_mm" not in data or "doi_2_mm" not in data:
                raise ConfigError(f"{path} has no DOI: set `use_doi: false`")
            all_doi1.append(data["doi_1_mm"])
            all_doi2.append(data["doi_2_mm"])
        elif "endpoint_1_xyz" in data or "endpoint_2_xyz" in data:
            if _bench_corrected(path):
                raise ConfigError(
                    f"{path} was written by `bench-geometry correct`: use_doi false "
                    "would ignore its corrected end points and undo the correction. "
                    "Set `use_doi: true`, which is right with --fixed-depth too.")
            ignored_endpoints = True
        all_ep1.append(data.get("endpoint_1_xyz"))
        all_ep2.append(data.get("endpoint_2_xyz"))
        print(f"  Loaded {len(data['crystal_id_1']):,} events from {Path(path).name}")
    if ignored_endpoints:
        print("  [warn] use_doi is false: the end points stored in the listmode are ignored")

    def join_endpoints(parts):
        """NaN rows for the files without end points, so that rows match events."""
        if not config.use_doi or all(part is None for part in parts):
            return None
        return np.concatenate([
            np.full((len(ids), 3), np.nan, np.float32) if part is None else part
            for part, ids in zip(parts, all_cid1)])

    crystal_id_1 = np.concatenate(all_cid1)
    crystal_id_2 = np.concatenate(all_cid2)
    doi_1 = np.concatenate(all_doi1) if config.use_doi else None
    doi_2 = np.concatenate(all_doi2) if config.use_doi else None
    endpoint_1 = join_endpoints(all_ep1)
    endpoint_2 = join_endpoints(all_ep2)
    n_total = len(crystal_id_1)
    print(f"  Total events: {n_total:,}")
    if n_total == 0:
        raise NoEventsError("the listmode has no events")

    # --- Filter by min_sector_gap ---
    cpg = scanner_config.crystals_per_sector
    n_sectors = scanner_config.n_sectors
    sector_1 = crystal_id_1 // cpg
    sector_2 = crystal_id_2 // cpg
    gap = np.abs(sector_1.astype(np.int32) - sector_2.astype(np.int32))
    gap = np.minimum(gap, n_sectors - gap)
    mask = gap >= config.min_sector_gap
    crystal_id_1 = crystal_id_1[mask]
    crystal_id_2 = crystal_id_2[mask]
    if doi_1 is not None:
        doi_1 = doi_1[mask]
        doi_2 = doi_2[mask]
    if endpoint_1 is not None:
        endpoint_1 = endpoint_1[mask]
    if endpoint_2 is not None:
        endpoint_2 = endpoint_2[mask]
    print(f"  After sector gap filter (>={config.min_sector_gap}): {len(crystal_id_1):,} events")
    if len(crystal_id_1) == 0:
        raise NoEventsError(f"none of the {n_total:,} events has a sector gap "
                            f">= min_sector_gap = {config.min_sector_gap}")

    # Events that the sensitivity cannot contain
    outside = np.zeros(len(crystal_id_1), dtype=bool)
    if config.max_sector_gap > 0:
        outside |= gap[mask] > config.max_sector_gap
    if config.outer_sipm_layers > 0:
        for ids in (crystal_id_1, crystal_id_2):
            outside |= is_outer_sipm_crystal(ids.astype(np.int64), scanner_config,
                                             config.outer_sipm_layers)
    if outside.any():
        print(f"  [warn] {int(outside.sum()):,} of {len(outside):,} events are outside the "
              "pairs that max_sector_gap and outer_sipm_layers leave in the sensitivity; "
              "they are kept and bias the image")

    # --- LOR end points ---
    if config.use_doi:
        xstart, xend = build_endpoints_doi(
            crystal_id_1, crystal_id_2, doi_1, doi_2, config=scanner_config,
            endpoint_1_xyz=endpoint_1, endpoint_2_xyz=endpoint_2)
    else:
        xstart, xend = build_endpoints(crystal_id_1, crystal_id_2, config=scanner_config,
                                       interaction_depth_mm=config.interaction_depth_mm)
    if not _any_lor_crosses_the_image(xstart, xend, config.fov_mm):
        raise NoEventsError("no line of response crosses the image: check fov_mm and the "
                            "scanner geometry")

    # --- Sensitivity ---
    image_shape = tuple(config.image_shape)
    inside = fov_mask(config)
    if not inside.any():
        raise ConfigError("no voxel is inside the field of view: check fov_radius_mm and "
                          "fov_half_height_mm")
    sensitivity = None
    if config.sensitivity_path != "uniform":
        sensitivity = load_volume(config.sensitivity_path)
        print(f"  Sensitivity loaded from {config.sensitivity_path}")
        if sensitivity.shape != image_shape:
            raise ConfigError(f"sensitivity {config.sensitivity_path} has shape "
                              f"{sensitivity.shape}, image_shape is {image_shape}")
        _check_sensitivity_provenance(config, scanner_config,
                                      allow_mismatch=allow_sens_mismatch,
                                      regenerate=regenerate)
        if not (sensitivity[inside] > 0).any():
            raise ConfigError(f"sensitivity {config.sensitivity_path} is zero everywhere "
                              "in the field of view")

    randoms = None
    if config.randoms_path:
        randoms = _load_randoms(config.randoms_path, n_total)[mask]

    init_image = None
    if config.init_image_path:
        init_image = load_volume(config.init_image_path)
        if tuple(init_image.shape) != image_shape:
            raise ConfigError(
                f"init_image_path shape {init_image.shape} != image_shape {image_shape}")

    return ReconInputs(crystal_id_1, crystal_id_2, doi_1, doi_2, endpoint_1, endpoint_2,
                       sensitivity, randoms, init_image, xstart, xend)


# OSEM iterations that give BSREM its starting image
_BSREM_WARMUP = 2


def _image_name(prefix: str, iteration: int, n_subsets: int) -> str:
    return f"{prefix}_it{iteration:02d}_{n_subsets}ss.h5"


def _is_saved(iteration: int, last: int, config: ReconConfig) -> bool:
    """Every ``save_every``-th image of a loop is written, and always its last."""
    return iteration % max(1, config.save_every) == 0 or iteration == last


def image_names(config: ReconConfig) -> list[str]:
    """The files that :func:`reconstruct` writes into ``output_dir``."""
    algorithm = config.algorithm.lower()
    loops = [("osem_warmup", _BSREM_WARMUP)] if algorithm == "bsrem" else []
    loops.append((algorithm, config.n_iterations))
    return [_image_name(prefix, it, config.n_subsets) for prefix, last in loops
            for it in range(1, last + 1) if _is_saved(it, last, config)]


def reconstruct(
    listmode_paths: str | Path | list[str | Path] | None = None,
    config: ReconConfig | None = None,
    scanner_config: ScannerConfig = DEFAULT_CONFIG,
    allow_sens_mismatch: bool = False,
    inputs: ReconInputs | None = None,
) -> torch.Tensor:
    """Run OSEM or BSREM listmode reconstruction.

    Parameters
    ----------
    listmode_paths : path or list of paths, optional
        One or more HDF5 listmode files. If None, those of config.listmode_dir.
    config : ReconConfig, optional
        Reconstruction parameters. Uses defaults if None.
    scanner_config : ScannerConfig
        Scanner geometry configuration.
    inputs : ReconInputs, optional
        What :func:`load_inputs` returned for the same config; nothing is then
        read again.
    allow_sens_mismatch : bool
        Only warn, instead of failing, if the sensitivity was built for other
        settings.

    Returns
    -------
    recon : torch.Tensor
        Reconstructed volume, shape (Nx, Ny, Nz).
    """
    if config is None:
        config = ReconConfig()

    if not config.output_dir:
        raise ConfigError("output_dir is required")
    device = projector_device(config.device)
    if inputs is None:
        inputs = load_inputs(listmode_paths, config, scanner_config, allow_sens_mismatch)
    crystal_id_1, crystal_id_2 = inputs.crystal_id_1, inputs.crystal_id_2
    N = len(crystal_id_1)

    xstart, xend = inputs.xstart, inputs.xend
    if config.use_doi:
        n_direct = 0
        if inputs.endpoint_2 is not None:
            n_direct = int((~np.isnan(inputs.endpoint_2[:, 0])).sum())
        print(f"  Continuous DOI endpoints ({n_direct:,} given directly on side 2)")

    # --- Multi-ray shifts ---
    shifts_1, shifts_2 = None, None
    if config.multiray:
        # The automatic spacing is crystal size / n_per_side, the same rule as in
        # the sensitivity computation, which must model the same rays.
        n_side = max(1, int(config.multiray_n_per_side))
        spacing = (config.multiray_spacing_mm if config.multiray_spacing_mm > 0
                   else scanner_config.crystal_size_trans_mm / n_side)
        shifts_1, shifts_2 = compute_multiray_shifts(
            crystal_id_1, crystal_id_2, spacing, scanner_config, n_per_side=n_side)
        print(f"  Multi-ray: {n_side}x{n_side} grid "
              f"({n_side ** 2} rays, spacing={spacing:.3f} mm)")

    # --- Image geometry ---
    image_shape = tuple(config.image_shape)
    voxel_size = np.array(config.voxel_size_mm, dtype=np.float32)
    img_origin = (-(np.array(image_shape, dtype=np.float32) / 2) + 0.5) * voxel_size
    voxsize_t = torch.as_tensor(voxel_size, dtype=torch.float32, device=device)
    origin_t = torch.as_tensor(img_origin, dtype=torch.float32, device=device)
    print(f"  Image: {image_shape}, voxel: {voxel_size[0]:.2f}x{voxel_size[1]:.2f}x{voxel_size[2]:.2f} mm")

    # --- PSF ---
    psf_sigma = None
    if config.psf_sigma_mm > 0:
        psf_sigma = tuple(config.psf_sigma_mm / vs for vs in voxel_size)
        print(f"  PSF: Gaussian sigma={config.psf_sigma_mm} mm (FWHM={config.psf_sigma_mm * 2.3548:.3f} mm)")

    # --- FOV mask ---
    fov_mask_t = torch.as_tensor(fov_mask(config), dtype=torch.float32, device=device)

    # --- Sensitivity ---
    if inputs.sensitivity is None:
        print("  Sensitivity: uniform")
        sensitivity = torch.ones(image_shape, dtype=torch.float32, device=device)
        sensitivity *= fov_mask_t
    else:
        sensitivity = torch.tensor(inputs.sensitivity, dtype=torch.float32, device=device)
        sensitivity *= fov_mask_t
        print(f"  Sensitivity: max={sensitivity.max().item():.2f}, "
              f"nonzero={int((sensitivity > 0).sum().item()):,}")

    sens_valid = sensitivity > 0

    # --- Randoms ---
    additive_term = None
    if inputs.randoms is not None:
        additive_term = torch.tensor(inputs.randoms, dtype=torch.float32, device=device)
        print(f"  Randoms: mean={additive_term.mean().item():.6f}")

    # --- Output dir ---
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load the endpoints on the device once ---
    xstart_gpu = torch.as_tensor(xstart, dtype=torch.float32, device=device)
    xend_gpu = torch.as_tensor(xend, dtype=torch.float32, device=device)
    shifts_1_gpu = [torch.as_tensor(s, dtype=torch.float32, device=device) for s in shifts_1] if shifts_1 else None
    shifts_2_gpu = [torch.as_tensor(s, dtype=torch.float32, device=device) for s in shifts_2] if shifts_2 else None
    print(f"  Endpoints loaded: {xstart_gpu.shape[0]:,} events, "
          f"{xstart_gpu.nelement() * 4 * 2 / 1e6:.0f} MB")

    # --- Subsets: every n_subsets-th event, so sizes differ by at most one and some
    # are empty with fewer events than subsets ---
    events = torch.arange(N, device=device)
    subset_indices = [events[i::config.n_subsets] for i in range(config.n_subsets)]
    chunk_size = config.chunk_size

    # --- Algorithm ---
    algo_name = config.algorithm.lower()
    print(f"  Algorithm: {algo_name}")

    # --- Initial image (continue from checkpoint if init_image_path is set) ---
    if inputs.init_image is not None:
        image = torch.tensor(inputs.init_image, dtype=torch.float32, device=device)
        print(f"  Initial image loaded from {config.init_image_path} "
              f"(max={image.max().item():.4g}, nonzero={int((image > 0).sum().item()):,})")
    else:
        image = torch.ones(image_shape, dtype=torch.float32, device=device)
    image *= fov_mask_t

    # --- BSREM starts from the image after two OSEM iterations ---
    n_warmup = _BSREM_WARMUP if algo_name == "bsrem" else 0

    for w_it in range(1, n_warmup + 1):
        for si in range(config.n_subsets):
            idx = subset_indices[si]
            if len(idx) == 0:
                continue
            image = _osem_subset_update(
                image, xstart_gpu, xend_gpu, idx, sensitivity, sens_valid,
                origin_t, voxsize_t, image_shape, config.n_subsets,
                shifts_1_gpu, shifts_2_gpu, psf_sigma, additive_term, chunk_size)
        if _is_saved(w_it, n_warmup, config):
            warmup_path = output_dir / _image_name("osem_warmup", w_it, config.n_subsets)
            save_volume(warmup_path, image.cpu().numpy(),
                        attrs={"iteration": w_it, "algorithm": "osem_warmup",
                               "n_subsets": config.n_subsets})
            print(f"  Warmup {w_it}/{n_warmup} saved -> {warmup_path.name}")
        else:
            print(f"  Warmup {w_it}/{n_warmup} (skipped save)")

    # --- Prior setup (BSREM) ---
    beta = 0.0
    if algo_name == "bsrem" and config.prior == "relative_difference":
        sens_mean = sensitivity[sens_valid].mean().item()
        if config.prior_beta > 0:
            beta = config.prior_beta
            print(f"  Prior: RDP, beta={beta} (explicit)")
        else:
            grad_unit = rdp_gradient(image, beta=1.0, gamma=config.prior_gamma, delta=config.prior_delta)
            grad_mean = grad_unit.abs().mean().item()
            if grad_mean > 0:
                beta = config.prior_strength * sens_mean / grad_mean
            else:
                beta = 1.0
            print(f"  Prior: RDP, strength={config.prior_strength}")
            print(f"    sens_mean={sens_mean:.2e}, grad(beta=1)={grad_mean:.2e}, auto_beta={beta:.4f}")

    # --- Main reconstruction loop ---
    for it in range(1, config.n_iterations + 1):
        for si in range(config.n_subsets):
            idx = subset_indices[si]
            if len(idx) == 0:
                continue  # fewer events than subsets: an empty subset has no data

            if algo_name == "osem":
                image = _osem_subset_update(
                    image, xstart_gpu, xend_gpu, idx, sensitivity, sens_valid,
                    origin_t, voxsize_t, image_shape, config.n_subsets,
                    shifts_1_gpu, shifts_2_gpu, psf_sigma, additive_term, chunk_size)
            else:
                # BSREM subset update
                image = _bsrem_subset_update(
                    image, xstart_gpu, xend_gpu, idx, sensitivity, sens_valid,
                    origin_t, voxsize_t, image_shape, config.n_subsets,
                    shifts_1_gpu, shifts_2_gpu, psf_sigma, additive_term, chunk_size,
                    beta, config.prior_gamma, config.prior_delta, it)

        if _is_saved(it, config.n_iterations, config):
            iter_path = output_dir / _image_name(algo_name, it, config.n_subsets)
            save_volume(iter_path, image.cpu().numpy(),
                        attrs={"iteration": it, "algorithm": algo_name,
                               "n_subsets": config.n_subsets})
            print(f"  Iteration {it}/{config.n_iterations} saved -> {iter_path.name}")
        else:
            print(f"  Iteration {it}/{config.n_iterations} (skipped save)")

    return image


def _osem_subset_update(
    image, xstart_gpu, xend_gpu, idx, sensitivity, sens_valid,
    origin_t, voxsize_t, image_shape, n_subsets,
    shifts_1_gpu, shifts_2_gpu, psf_sigma, additive_term, chunk_size,
):
    """One OSEM subset update: image *= backproj(1/fwd) / sens_subset.

    ``fwd`` includes the additive term, and ``sens_subset`` is
    ``sensitivity / n_subsets``. ``idx`` selects the events of the subset.
    """
    xs_sub = xstart_gpu[idx]
    xe_sub = xend_gpu[idx]
    sh1 = [s[idx] for s in shifts_1_gpu] if shifts_1_gpu else None
    sh2 = [s[idx] for s in shifts_2_gpu] if shifts_2_gpu else None

    fwd = forward_project(image, xs_sub, xe_sub, origin_t, voxsize_t,
                          sh1, sh2, chunk_size, psf_sigma)
    if additive_term is not None:
        fwd += additive_term[idx]
    fwd = torch.clamp(fwd, min=1e-8)  # no division by zero

    ratio = 1.0 / fwd
    update = back_project(ratio, xs_sub, xe_sub, image_shape, origin_t, voxsize_t,
                          sh1, sh2, chunk_size, psf_sigma)

    # n_subsets is passed in, not derived from the sizes: N // len(idx) is wrong
    # for the larger subsets when N is not a multiple of n_subsets.
    image[sens_valid] *= n_subsets * update[sens_valid] / sensitivity[sens_valid]
    image[~sens_valid] = 0

    return image


def _bsrem_subset_update(
    image, xstart_gpu, xend_gpu, idx, sensitivity, sens_valid,
    origin_t, voxsize_t, image_shape, n_subsets,
    shifts_1_gpu, shifts_2_gpu, psf_sigma, additive_term, chunk_size,
    beta, gamma, delta, iteration,
):
    """One BSREM subset update with relaxation.

    A gradient step preconditioned by image / sensitivity, with step size
    1 / sqrt(iteration), on the data term (scaled by n_subsets) minus the
    sensitivity minus the whole prior gradient; negative values are then set
    to zero.
    """
    xs_sub = xstart_gpu[idx]
    xe_sub = xend_gpu[idx]
    sh1 = [s[idx] for s in shifts_1_gpu] if shifts_1_gpu else None
    sh2 = [s[idx] for s in shifts_2_gpu] if shifts_2_gpu else None

    fwd = forward_project(image, xs_sub, xe_sub, origin_t, voxsize_t,
                          sh1, sh2, chunk_size, psf_sigma)
    if additive_term is not None:
        fwd += additive_term[idx]
    fwd = torch.clamp(fwd, min=1e-8)

    ratio = 1.0 / fwd
    grad_data = back_project(ratio, xs_sub, xe_sub, image_shape, origin_t, voxsize_t,
                             sh1, sh2, chunk_size, psf_sigma)

    # BSREM gradient: data term - sensitivity - prior. n_subsets is passed in
    # for the reason given in _osem_subset_update.
    grad_likelihood = n_subsets * grad_data - sensitivity
    grad_prior = rdp_gradient(image, beta, gamma, delta)

    alpha = 1.0 / math.sqrt(max(iteration, 1))
    step = alpha * image / sensitivity
    step[~sens_valid] = 0

    image += step * (grad_likelihood - grad_prior)
    image = torch.clamp(image, min=0)
    image[~sens_valid] = 0

    return image
