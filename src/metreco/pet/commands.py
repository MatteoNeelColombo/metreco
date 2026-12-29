"""The PET steps from files to files: sensitivity, randoms, reconstruction, sinogram.

These are the functions behind ``metreco pet``. Lengths are in mm, energies in
keV.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import yaml

from metreco.common.geometry.constants import ScannerConfig
from metreco.common.io.volume_io import h5_path, save_volume
from metreco.common.io.yaml_config import check_keys, load_yaml_mapping
from metreco.errors import ConfigError, NoEventsError
from metreco.pet.projector.projector import projector_device, projector_version
from metreco.pet.reconstruction import osem
from metreco.pet.reconstruction.config import ReconConfig, read_recon_yaml


def _scanner_config(config: ReconConfig, with_doi_bins: bool = True) -> ScannerConfig:
    kwargs = {name: getattr(config, name) for name in (
        "n_sectors", "scanner_radius_mm", "crystals_per_sector_trans",
        "crystals_per_sector_axial", "crystals_per_sipm_trans", "crystals_per_sipm_axial")}
    if with_doi_bins:
        kwargs["n_doi_bins"] = config.n_doi_bins
    return ScannerConfig(**kwargs)


def _check_writable(path: Path) -> None:
    """Fail now, not after a long computation, if ``path`` cannot be written."""
    if path.is_dir():
        raise ConfigError(f"output {path} is a directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not os.access(path if path.exists() else path.parent, os.W_OK):
        raise ConfigError(f"output {path} cannot be written")


def compute_sensitivity(
    config: ReconConfig,
    output: str | Path,
    *,
    sector_pairs: list[tuple[int, int]] | None = None,
    chunk_size: int = 1_000_000,
) -> Path:
    """Compute the sensitivity image of ``config`` and write it to ``output``.

    All crystal pairs that the configuration accepts are back-projected;
    ``sector_pairs`` restricts them to the listed pairs of sectors. Returns the
    path written (the suffix is made ``.h5``).
    """
    from metreco.pet.system.sensitivity import (
        build_pet_sensitivity_provenance,
        compute_sensitivity_ids,
        compute_sensitivity_image,
        make_cylindrical_mask,
        provenance_attrs,
    )

    if chunk_size < 1:
        raise ConfigError(f"chunk_size must be positive, got {chunk_size}")
    device = projector_device(config.device)
    _check_writable(h5_path(output))

    # DOI bins exist only with use_doi
    all_doi_bins = bool(config.sens_all_doi_bins and config.use_doi)
    doi_blur_fwhm = config.sens_doi_blur_fwhm_mm if all_doi_bins else 0.0
    if config.sens_doi_blur_fwhm_mm > 0 and not all_doi_bins:
        print("  [warn] the DOI blur is ignored: it needs use_doi and all DOI bins")

    if all_doi_bins and config.interaction_depth_mm != ReconConfig.interaction_depth_mm:
        print("  [warn] interaction_depth_mm has no effect on the sensitivity: all DOI "
              "bins are used")

    image_shape = tuple(config.image_shape)
    voxel_size = config.voxel_size_mm
    print(f"  Image: {image_shape}, voxel: "
          f"{voxel_size[0]:.2f}x{voxel_size[1]:.2f}x{voxel_size[2]:.2f} mm")
    print(f"  DOI: {config.use_doi}, min_sector_gap: {config.min_sector_gap}")

    scanner_config = _scanner_config(config, with_doi_bins=config.use_doi)
    print(f"  Scanner: n_sectors={scanner_config.n_sectors}, "
          f"radius={scanner_config.scanner_radius_mm:.1f} mm")

    if sector_pairs:
        print(f"  Restricted to sector pairs: {sector_pairs}")
    sens_ids = compute_sensitivity_ids(
        config=scanner_config,
        min_sector_gap=config.min_sector_gap,
        max_sector_gap=config.max_sector_gap,
        outer_sipm_layers=config.outer_sipm_layers,
        use_doi=config.use_doi,
        allowed_sector_pairs=sector_pairs,
    )
    if sens_ids.numel() == 0:
        raise ConfigError("no crystal pair is left: check min_sector_gap, max_sector_gap, "
                          "outer_sipm_layers and the sector pairs")
    ids = sens_ids.numpy()
    n_doi = scanner_config.n_doi_bins if config.use_doi else 1
    cid1, cid2 = ids[:, 0] // n_doi, ids[:, 1] // n_doi
    print(f"  Total pairs: {len(cid1):,}")

    # spacing 0 = automatic; the provenance records the spacing that is used
    n_per_side = max(1, int(config.multiray_n_per_side))
    spacing = (config.multiray_spacing_mm if config.multiray_spacing_mm > 0
               else scanner_config.crystal_size_trans_mm / n_per_side)
    if config.multiray:
        print(f"  Multi-ray: {n_per_side}x{n_per_side} grid (spacing={spacing:.3f} mm)")
    if all_doi_bins:
        print(f"  DOI bins: {scanner_config.n_doi_bins} (all combinations)")
    else:
        print(f"  One interaction depth: {config.interaction_depth_mm} mm")

    print("  Computing sensitivity (brute-force)...", flush=True)
    sens = compute_sensitivity_image(
        crystal_id_1=cid1,
        crystal_id_2=cid2,
        img_shape=image_shape,
        voxel_size_mm=voxel_size,
        config=scanner_config,
        multiray=config.multiray,
        multiray_spacing_mm=spacing,
        multiray_n_per_side=n_per_side,
        psf_sigma_mm=config.psf_sigma_mm,
        chunk_size=chunk_size,
        device=device,
        all_doi_bins=all_doi_bins,
        interaction_depth_mm=config.interaction_depth_mm,
        doi_blur_fwhm_mm=doi_blur_fwhm,
        doi_blur_policy=config.sens_doi_blur_policy,
    )

    if config.fov_radius_mm > 0:
        sens[~make_cylindrical_mask(image_shape, voxel_size, config.fov_radius_mm)] = 0.0
        print(f"  FOV mask: r={config.fov_radius_mm} mm")
    if config.fov_half_height_mm > 0:
        z = (np.arange(image_shape[2]) - (image_shape[2] - 1) / 2) * voxel_size[2]
        sens[:, :, np.abs(z) > config.fov_half_height_mm] = 0.0
        print(f"  Axial mask: |z|<={config.fov_half_height_mm} mm")

    print(f"  Sensitivity: shape={sens.shape}, max={sens.max():.2f}, "
          f"nonzero={int((sens > 0).sum()):,}")

    prov = build_pet_sensitivity_provenance(
        config, scanner_config,
        multiray=config.multiray,
        multiray_spacing_mm=spacing,
        multiray_n_per_side=n_per_side,
        interaction_depth_mm=config.interaction_depth_mm,
        allowed_sector_pairs=sector_pairs,
        all_doi_bins=all_doi_bins,
        doi_blur_fwhm_mm=doi_blur_fwhm,
        doi_blur_policy=config.sens_doi_blur_policy,
        projector=projector_version(),
    )
    out_path = save_volume(output, sens,
                           attrs={"all_doi_bins": all_doi_bins,
                                  "multiray": bool(config.multiray),
                                  **provenance_attrs(prov)})
    print(f"  Saved -> {out_path}")
    return out_path


# The list of the files of a run, kept in its output directory: this line, then
# one name per line
_RECORD = ".metreco_run"
_RECORD_HEADER = ("Files that `metreco pet reconstruct` wrote here: a rerun replaces "
                  "these and no others.")


def _read_record(directory: Path) -> set[str] | None:
    """The names listed in the record of ``directory``; None if it has none."""
    record = directory / _RECORD
    if record.is_symlink() or not record.is_file():
        return None
    try:
        lines = record.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if lines[:1] != [_RECORD_HEADER]:
        return None
    return set(lines[1:])  # only entries of the directory are ever removed


def _check_output_dir(output_dir: Path, inputs: list[Path], new_names: list[str],
                      runs_own: bool) -> list[Path]:
    """Refuse to lose data; return the files of the previous run, to be removed.

    ``output_dir`` may be used if it is new, empty, holds nothing but the
    configuration file being run (as ``config.yaml``, ``runs_own``) or has the
    record of a previous run. Only what that record lists is replaced.
    ``new_names`` are the files about to be written.
    """
    if output_dir.is_symlink():
        raise ConfigError(f"output_dir {output_dir} is a symbolic link: give the "
                          "directory itself")
    target = output_dir.resolve()
    if Path.cwd().resolve().is_relative_to(target):
        raise ConfigError(f"output_dir {output_dir} contains the working directory, "
                          "and files in it would be deleted")
    if not target.exists():
        written = []
    elif target.is_dir():
        written = sorted(target.iterdir())
    else:
        raise ConfigError(f"output_dir {output_dir} is a file")
    for path in inputs:
        # as given (a link inside output_dir) and resolved (a file inside it)
        if (Path(os.path.abspath(path)).is_relative_to(os.path.abspath(output_dir))
                or path.resolve().is_relative_to(target)):
            raise ConfigError(f"{path} is inside output_dir {output_dir}, where the "
                              "files of a previous run are deleted")

    own = target / "config.yaml"
    previous = _read_record(target)
    if previous is None:
        names = [p.name for p in written]
        if names and not (runs_own and names == ["config.yaml"]):
            listed = ", ".join(names[:5]) + (", ..." if len(names) > 5 else "")
            raise ConfigError(
                f"output_dir {output_dir} is not empty and was not written by this "
                f"version of `metreco pet reconstruct` (no {_RECORD}): choose a new "
                f"directory or empty it. Found: {listed}")
        previous = set()

    def replaceable(path):
        """Listed and of the kind that was written: the sensitivity is a link."""
        if path.name not in previous:
            return False
        if path.name.startswith("sensitivity."):
            return path.is_symlink()
        return path.is_symlink() or path.is_file()

    for path in written:
        if path.name in new_names and not replaceable(path):
            raise ConfigError(f"{path} is in the way: it was not written by a run of "
                              "this command")
    return [path for path in written
            if replaceable(path) and not (runs_own and path == own)]


def _keep_initial_image(config: ReconConfig, output_dir: Path) -> Path | None:
    """Copy an initial image out of ``output_dir``, before files there are deleted."""
    if not config.init_image_path:
        return None
    source = Path(config.init_image_path).resolve()
    if not source.is_file():
        source = h5_path(source)
    if not source.is_relative_to(output_dir.resolve()):
        return None
    keep = output_dir.parent / f".{output_dir.name}_init{source.suffix}"
    number = 1
    while os.path.lexists(keep):
        keep = output_dir.parent / f".{output_dir.name}_init{number}{source.suffix}"
        number += 1
    shutil.copy2(source, keep)
    print(f"  init_image is inside the output dir; preserved as {keep}")
    return keep


def _config_with_initial_image(config_path: Path, variant: str | None, image: Path) -> bytes:
    """The configuration file with ``init_image_path`` replaced by ``image``."""
    raw = load_yaml_mapping(config_path)
    raw["init_image_path"] = str(image)
    if variant is not None and "init_image_path" in raw["variants"][variant]:
        raw["variants"][variant]["init_image_path"] = str(image)
    header = "# rewritten: the initial image was moved out of the output directory\n"
    return (header + yaml.safe_dump(raw, sort_keys=False)).encode()


def reconstruct(config_path: str | Path, *, variant: str | None = None,
                allow_sens_mismatch: bool = False) -> Path:
    """Run the reconstruction of a configuration file; return its output directory.

    ``output_dir`` is required. It must be new, empty, hold only the
    configuration file as ``config.yaml``, or hold the record ``.metreco_run``
    of a previous run. Once every check has passed (configuration, device,
    listmode, sensitivity), the files listed there are removed and the files of
    this run are listed anew, before they are written. Everything else stays.
    """
    config_path = Path(config_path)
    config = ReconConfig.from_yaml(config_path, variant=variant)
    raw = read_recon_yaml(config_path, variant)
    if not config.output_dir:
        raise ConfigError(f"{config_path}: output_dir is required")
    print(f"Config: {config}")
    config.device = projector_device(config.device)

    ground_truth = None
    if "source_type" in raw:
        ground_truth = _ground_truth(config_path, config, raw)

    listmodes = osem.listmode_files(config)
    scanner_config = _scanner_config(config)
    regenerate = (f"metreco pet sensitivity -c {config_path}"
                  + (f" --variant {variant}" if variant is not None else "") + " -o <file>")
    inputs = osem.load_inputs(listmodes, config, scanner_config, allow_sens_mismatch,
                              regenerate=regenerate)

    output_dir = Path(config.output_dir)
    sens_src = None
    read = list(listmodes) + [Path(config.listmode_dir)]
    if config.sensitivity_path != "uniform":
        given = Path(config.sensitivity_path)
        given = given if given.exists() else h5_path(given)
        sens_src = given.resolve(strict=True)
        read += [given]
    if config.randoms_path:
        read.append(Path(config.randoms_path))
    # a config.yaml of the output directory that is being run is the user's own
    # file: it is neither listed nor removed
    own = output_dir.resolve() / "config.yaml"
    runs_own = not own.is_symlink() and own.is_file() and config_path.resolve() == own
    new_names = [] if runs_own else ["config.yaml"]
    new_names += osem.image_names(config)
    if variant is not None:
        new_names.append("variant.txt")
    if sens_src is not None:
        new_names.append(f"sensitivity{sens_src.suffix}")
    if ground_truth is not None:
        new_names.append("ground_truth.h5")
    previous = _check_output_dir(output_dir, read, new_names, runs_own)

    config_text = config_path.read_bytes()  # the file may be inside output_dir
    keep = _keep_initial_image(config, output_dir)
    if keep is not None:
        config.init_image_path = str(keep)
        config_text = _config_with_initial_image(config_path, variant, keep)

    output_dir.mkdir(parents=True, exist_ok=True)
    for path in previous:
        path.unlink()
    # before the files themselves, so that an interrupted run can be run again
    (output_dir / _RECORD).write_text("\n".join([_RECORD_HEADER, *new_names]) + "\n")
    (output_dir / "config.yaml").write_bytes(config_text)
    if variant is not None:
        (output_dir / "variant.txt").write_text(variant + "\n")
    # a link, not a copy: a sensitivity can be hundreds of MB
    if sens_src is not None:
        (output_dir / f"sensitivity{sens_src.suffix}").symlink_to(sens_src)
    if ground_truth is not None:
        save_volume(output_dir / "ground_truth.h5", ground_truth,
                    attrs={"source_type": raw["source_type"]})
        print(f"  Ground truth saved -> ground_truth.h5 "
              f"(nonzero voxels: {(ground_truth > 0).sum():,})")

    osem.reconstruct(config=config, scanner_config=scanner_config, inputs=inputs)
    return output_dir


def _ground_truth(config_path: Path, config: ReconConfig, raw: dict) -> np.ndarray:
    """The activity image of ``source_type`` and ``source_kwargs``."""
    from metreco.simulation.ground_truth import SOURCE_KWARGS, make_ground_truth

    source_type = raw["source_type"]
    if not isinstance(source_type, str) or source_type not in SOURCE_KWARGS:
        raise ConfigError(f"{config_path}: unknown source_type {source_type!r}: choose one "
                          f"of {', '.join(SOURCE_KWARGS)}")
    kwargs = raw.get("source_kwargs") or {}
    if not isinstance(kwargs, dict):
        raise ConfigError(f"{config_path}: source_kwargs must be a mapping")
    check_keys(kwargs, SOURCE_KWARGS[source_type], f"{config_path}: source_kwargs")
    try:
        return make_ground_truth(source_type=source_type,
                                 image_shape=tuple(config.image_shape),
                                 fov_mm=tuple(config.fov_mm), source_kwargs=kwargs)
    except (ValueError, TypeError, IndexError, KeyError, ArithmeticError) as error:
        raise ConfigError(f"{config_path}: wrong value in source_kwargs: {error}") from error


def compute_randoms(
    raw_dir: str | Path,
    listmode_dir: str | Path,
    output: str | Path,
    duration: float,
    *,
    window: float = 1.5,
    scale: float = 2.0,
    energy_window: tuple[float, float] | None = None,
    energy_resolution: float = 0.12,
    sc_blur_law: str = "fixed",
    sc_energy_sigma: float = 0.0,
    seed: int | None = None,
) -> Path:
    """Write the expected random coincidences of every listmode event to ``output``.

    ``duration`` is the acquisition time of one run (s), ``window`` the
    coincidence window (ns), ``energy_window`` the photopeak window (keV; by
    default that of the 511 keV line, as in the extraction). The other
    parameters are those of the energy blur of the extraction. Returns the path
    written (``.npy``).
    """
    from metreco.common.io.coincidence_processor import photopeak_window_keV
    from metreco.common.io.extract import _find_raw_files
    from metreco.pet.system.randoms import (
        count_singles_per_crystal,
        per_event_randoms,
        total_randoms_all_pairs,
    )

    if not Path(output).name:  # "."
        raise ConfigError(f"output {output} is a directory")
    raw_paths = _find_raw_files(Path(raw_dir))  # the files that `extract` reads
    lm_paths = sorted(Path(listmode_dir).glob("*.h5"))
    if not lm_paths:
        raise NoEventsError(f"no *.h5 listmode file in {listmode_dir}")
    if not duration > 0:
        raise ConfigError(f"duration must be positive, got {duration}")
    if energy_window is None:
        energy_window = photopeak_window_keV()
    if not energy_window[0] < energy_window[1]:
        raise ConfigError(f"the energy window is empty: {energy_window[0]} to "
                          f"{energy_window[1]} keV")
    for name, value in (("window", window), ("scale", scale),
                        ("energy_resolution", energy_resolution),
                        ("sc_energy_sigma", sc_energy_sigma)):
        if not value >= 0:
            raise ConfigError(f"{name} must not be negative, got {value}")

    t_acq_s = duration * len(raw_paths)
    rng = np.random.default_rng(seed) if seed is not None else None
    config = ScannerConfig()

    print(f"Raw-singles files: {len(raw_paths)}  (T_acq = {t_acq_s:.2f} s)")
    print(f"Listmode files   : {len(lm_paths)}")
    print(f"Energy window    : {energy_window[0]:.0f}-{energy_window[1]:.0f} keV "
          f"(FWHM at 511 keV = {energy_resolution * 100:.1f} %)")
    print(f"Coinc window     : {window} ns   Scale k = {scale}")

    print("\nCounting singles (post blur + window)...")
    counts = count_singles_per_crystal(
        raw_paths,
        energy_window_keV=tuple(energy_window),
        energy_resolution=energy_resolution,
        sc_blur_law=sc_blur_law,
        sc_energy_sigma_keV=sc_energy_sigma,
        config=config,
        rng=rng,
    )
    rate = counts / t_acq_s
    print(f"  Total post-window singles: {int(counts.sum()):,}")
    print(f"  Mean per-crystal rate   : {rate.mean():.1f} cps")
    print(f"  Active crystals         : {(rate > 0).sum()} / {config.n_crystals}")

    print(f"\nComputing per-event randoms for {len(lm_paths)} listmode file(s)...")
    model = dict(coincidence_window_ns=window, t_acq_s=t_acq_s, multiples_policy_scale=scale)
    randoms = per_event_randoms(lm_paths, singles_rate=rate, **model)
    if len(randoms) == 0:
        raise NoEventsError(f"the listmode files of {listmode_dir} have no events")
    print(f"  Events:                  {len(randoms):,}")
    print(f"  Mean per-event R_ij:     {float(randoms.mean()):.4f}")
    print(f"  Sum of R_ij over events: {float(randoms.sum()):.1f}")
    print(f"  Expected total (all pairs): {total_randoms_all_pairs(rate, **model):.1f}")

    output = Path(output)
    if output.suffix != ".npy":
        output = output.with_name(output.name + ".npy")  # as numpy.save does
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, randoms)
    print(f"\nSaved -> {output}  ({len(randoms):,} events, float32)")
    return output


def build_sinogram(
    config: str | Path,
    input: str | Path | None = None,
    output: str | Path | None = None,
    no_doi: bool = False,
) -> Path:
    """Histogram a listmode into the sinogram of a sinogram configuration.

    ``input`` and ``output`` replace ``listmode_path`` and ``output_path`` of
    the configuration; ``no_doi`` puts every event at the fixed interaction
    depth. Returns the path written.
    """
    from metreco.common.io.listmode_hdf5 import check_crystal_ids, read_listmode
    from metreco.pet import sinogram

    cfg = sinogram.SinogramConfig.from_yaml(config)
    if input is not None:
        cfg.listmode_path = str(input)
    if output is not None:
        cfg.output_path = str(output)
    if no_doi:
        cfg.use_doi = False
    if not cfg.listmode_path:
        raise ConfigError("listmode_path is missing (set it in the configuration or with -i)")
    if not cfg.output_path:
        raise ConfigError("output_path is missing (set it in the configuration or with -o)")

    target = Path(cfg.output_path)
    if not target.name:  # "."
        raise ConfigError(f"output {target} is a directory")
    if target.suffix not in (".h5", ".hdf5"):
        target = target.with_name(target.name + ".h5")  # as save_sinogram does
    if target.resolve() == Path(cfg.listmode_path).resolve():
        raise ConfigError(f"the output {target} is the input listmode")

    print(f"  Listmode:  {cfg.listmode_path}")
    print(f"  Binning:   r={cfg.n_r}@[{cfg.r_min_mm},{cfg.r_max_mm}] mm  "
          f"phi={cfg.n_phi}@[0,pi)  z={cfg.n_z}@[{cfg.z_min_mm},{cfg.z_max_mm}] mm  "
          f"dz={cfg.n_dz}@[{cfg.dz_min_mm},{cfg.dz_max_mm}] mm")
    print(f"  DOI:       "
          f"{'per-event' if cfg.use_doi else f'fixed at {cfg.interaction_depth_mm} mm'}")

    if Path(cfg.listmode_path).is_dir():
        raise ConfigError(f"listmode_path: {cfg.listmode_path} is a directory, not a file")
    if not Path(cfg.listmode_path).is_file():
        raise FileNotFoundError(f"listmode_path: {cfg.listmode_path} does not exist; it is "
                                "made by `metreco extract`")
    data = read_listmode(cfg.listmode_path)
    if "endpoint_1_xyz" in data or "endpoint_2_xyz" in data:
        if osem._bench_corrected(cfg.listmode_path):
            raise ConfigError(
                f"{cfg.listmode_path} was written by `bench-geometry correct`: a sinogram "
                "is built from crystals and depths, which would ignore the corrected end "
                "points and undo the correction")
        print("  [warn] the end points stored in the listmode are ignored")
    if len(data["crystal_id_1"]) == 0:
        raise NoEventsError(f"{cfg.listmode_path} has no events")
    osem.check_header(cfg.listmode_path, data["header"], cfg.scanner(), set())
    check_crystal_ids(cfg.listmode_path, data["crystal_id_1"], data["crystal_id_2"],
                      cfg.scanner().n_crystals)
    if cfg.use_doi and ("doi_1_mm" not in data or "doi_2_mm" not in data):
        raise ConfigError(f"{cfg.listmode_path} has no DOI: pass --no-doi")
    sino, info = sinogram.build_sinogram(
        crystal_id_1=data["crystal_id_1"].astype("int64"),
        crystal_id_2=data["crystal_id_2"].astype("int64"),
        doi_1_mm=data.get("doi_1_mm"),
        doi_2_mm=data.get("doi_2_mm"),
        sino_cfg=cfg,
    )
    counts = {key: info[key] for key in (
        "n_events_total", "n_events_axial_dropped",
        "n_events_in_range", "n_events_out_of_range")}
    print(f"  Events:    total={counts['n_events_total']:,}  "
          f"axial-dropped={counts['n_events_axial_dropped']:,}  "
          f"in-range={counts['n_events_in_range']:,}  "
          f"out-of-range={counts['n_events_out_of_range']:,}")
    print(f"  Sinogram:  shape={sino.shape}  sum={sino.sum():.0f}  "
          f"max={sino.max():.0f}  nonzero={(sino > 0).sum():,}")

    scanner = {name: getattr(cfg, name) for name in (
        "n_sectors", "scanner_radius_mm", "crystals_per_sector_trans",
        "crystals_per_sector_axial")}
    out = sinogram.save_sinogram(
        cfg.output_path, sino, info["bin_edges"],
        attrs={**counts, "use_doi": int(cfg.use_doi),
               "interaction_depth_mm": cfg.interaction_depth_mm,
               **scanner, "listmode_path": cfg.listmode_path})
    print(f"  Saved ->   {out}")
    return out
