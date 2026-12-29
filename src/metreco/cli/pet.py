"""``metreco pet``: PET sensitivity, reconstruction, randoms, sinogram, bench geometry."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

from metreco.cli._options import add_command
from metreco.errors import ConfigError

# the descriptions below are prose: let argparse wrap them
_add = partial(add_command, formatter_class=argparse.HelpFormatter)


def _sector_pair(text: str) -> tuple[int, int]:
    try:
        first, second = (int(x) for x in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected S1,S2 (e.g. 0,6), got {text!r}") from None
    return first, second


def register(subparsers) -> None:
    pet = _add(
        subparsers, "pet", help="PET sensitivity and reconstruction",
        description="PET listmode reconstruction. Lengths are in mm, energies in keV.")
    commands = pet.add_subparsers(title="PET commands", metavar="PET_COMMAND", required=True)
    _register_sensitivity(commands)
    _register_reconstruct(commands)
    _register_randoms(commands)
    _register_sinogram(commands)
    _register_bench(commands)


def _register_sensitivity(commands) -> None:
    p = _add(
        commands, "sensitivity", help="compute a sensitivity image",
        description="Compute the sensitivity image of a reconstruction config by "
                    "back-projecting all accepted crystal pairs. Options that are "
                    "not given are taken from the config.")
    p.add_argument("-c", "--config", required=True,
                   help="reconstruction YAML config (lengths in mm)")
    p.add_argument("-o", "--output", required=True,
                   help="output volume; .h5 is appended if the name does not end with it")
    p.add_argument("--variant",
                   help="entry of the config's `variants:` mapping to merge on the base")
    p.add_argument("--all-doi-bins", dest="sens_all_doi_bins", default=None,
                   action=argparse.BooleanOptionalAction,
                   help="all pairs of DOI bins with attenuation weights, or one depth "
                        "(config: sens_all_doi_bins, default on with use_doi)")
    p.add_argument("--doi-blur-fwhm", dest="sens_doi_blur_fwhm_mm", type=float, metavar="MM",
                   help="DOI blur in the weights, FWHM in mm, 0 = none "
                        "(config: sens_doi_blur_fwhm_mm)")
    p.add_argument("--doi-blur-policy", dest="sens_doi_blur_policy", choices=["drop", "clip"],
                   help="blurred depths outside the crystal (config: sens_doi_blur_policy)")
    p.add_argument("--multiray", default=None, action="store_true",
                   help="trace several rays per LOR (config: multiray)")
    p.add_argument("--multiray-spacing", dest="multiray_spacing_mm", type=float, metavar="MM",
                   help="ray spacing in mm, 0 = crystal size / N (config: multiray_spacing_mm)")
    p.add_argument("--multiray-n", dest="multiray_n_per_side", type=int, metavar="N",
                   help="N x N rays (config: multiray_n_per_side)")
    p.add_argument("--interaction-depth", dest="interaction_depth_mm", type=float, metavar="MM",
                   help="depth from the front face in mm, when one depth is used "
                        "(config: interaction_depth_mm)")
    p.add_argument("--chunk-size", type=int, default=1_000_000,
                   help="LORs per projector call (default 1000000)")
    p.add_argument("--sector-pair", action="append", type=_sector_pair, metavar="S1,S2",
                   help="restrict to this pair of sectors; may be repeated")
    p.set_defaults(func=run_sensitivity)


def run_sensitivity(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from metreco.pet.commands import compute_sensitivity
    from metreco.pet.reconstruction.config import ReconConfig

    names = ("sens_all_doi_bins", "sens_doi_blur_fwhm_mm", "sens_doi_blur_policy",
             "multiray", "multiray_spacing_mm", "multiray_n_per_side", "interaction_depth_mm")
    given = {n: getattr(args, n) for n in names if getattr(args, n) is not None}
    config = replace(ReconConfig.from_yaml(args.config, variant=args.variant), **given)
    # the computation warns about a depth that differs from the default
    if (given.get("interaction_depth_mm") == ReconConfig.interaction_depth_mm
            and config.sens_all_doi_bins and config.use_doi):
        print("  [warn] --interaction-depth has no effect: all DOI bins are used")
    compute_sensitivity(config, args.output, sector_pairs=args.sector_pair,
                        chunk_size=args.chunk_size)
    return 0


def _register_reconstruct(commands) -> None:
    p = _add(
        commands, "reconstruct", help="OSEM or BSREM listmode reconstruction",
        description="Reconstruct the listmode of a config into its output_dir, which "
                    "is required and lists the files of a run in .metreco_run: a "
                    "rerun DELETES and replaces those, once the inputs have been checked, "
                    "and leaves all others. A directory with files but without that list "
                    "is an error, unless its only file is the config.yaml being run.")
    p.add_argument("-c", "--config", required=True,
                   help="reconstruction YAML config (lengths in mm)")
    p.add_argument("--variant",
                   help="entry of the config's `variants:` mapping to merge on the base")
    p.add_argument("--allow-sens-mismatch", action="store_true",
                   help="go on, with a warning, if the sensitivity was made for other "
                        "settings (default: stop)")
    p.set_defaults(func=run_reconstruct)


def run_reconstruct(args: argparse.Namespace) -> int:
    from metreco.pet.commands import reconstruct

    reconstruct(args.config, variant=args.variant,
                allow_sens_mismatch=args.allow_sens_mismatch)
    return 0


def _register_randoms(commands) -> None:
    p = _add(
        commands, "randoms", help="expected random coincidences of every event",
        description="Per-event random coincidences (R = k * window * S_i * S_j * T), "
                    "for the randoms_path key of a reconstruction config. The singles "
                    "rates are counted on the raw singles.")
    p.add_argument("--raw-dir", type=Path, required=True,
                   help="directory with the raw singles: every *.root "
                        "except *_hits.root is read")
    p.add_argument("--listmode-dir", type=Path, required=True,
                   help="directory with the *.h5 listmode files")
    p.add_argument("-o", "--output", type=Path, required=True,
                   help="output .npy, one value per listmode event")
    p.add_argument("--duration", type=float, required=True,
                   help="acquisition time of one run (s)")
    p.add_argument("--window", type=float, default=1.5,
                   help="coincidence window in ns (default 1.5)")
    p.add_argument("--scale", type=float, default=2.0,
                   help="factor k of the multiples policy (default 2.0, TakeAllGoods)")
    p.add_argument("--energy-window", type=float, nargs=2, metavar=("MIN", "MAX"),
                   help="photopeak window in keV (default: that of the 511 keV line, "
                        "as in the extraction)")
    p.add_argument("--energy-resolution", type=float, default=0.12,
                   help="energy FWHM at 511 keV, as a fraction (default 0.12)")
    p.add_argument("--sc-blur-law", default="fixed",
                   choices=["fixed", "inverse_square", "gate_inverse_square"],
                   help="energy blur law, as in the extraction")
    p.add_argument("--sc-energy-sigma", type=float, default=0.0,
                   help="sigma in keV for the law 'fixed' (0 = from --energy-resolution)")
    p.add_argument("--seed", type=int, help="seed of the energy blur")
    p.set_defaults(func=run_randoms)


def run_randoms(args: argparse.Namespace) -> int:
    from metreco.pet.commands import compute_randoms

    compute_randoms(args.raw_dir, args.listmode_dir, args.output, args.duration,
                    window=args.window, scale=args.scale,
                    energy_window=args.energy_window,
                    energy_resolution=args.energy_resolution,
                    sc_blur_law=args.sc_blur_law, sc_energy_sigma=args.sc_energy_sigma,
                    seed=args.seed)
    return 0


def _register_sinogram(commands) -> None:
    p = _add(
        commands, "sinogram", help="histogram a listmode into a sinogram",
        description="Build a 3-D PET sinogram (r, phi, z, dz; lengths in mm) from a "
                    "listmode.")
    p.add_argument("-c", "--config", required=True,
                   help="sinogram YAML config (lengths in mm)")
    p.add_argument("-i", "--input", help="listmode .h5 (replaces listmode_path)")
    p.add_argument("-o", "--output", help="output .h5 (replaces output_path)")
    p.add_argument("--no-doi", action="store_true",
                   help="one depth (interaction_depth_mm, in mm) instead of the DOI")
    p.set_defaults(func=run_sinogram)


def run_sinogram(args: argparse.Namespace) -> int:
    from metreco.pet.commands import build_sinogram

    build_sinogram(args.config, args.input, args.output, args.no_doi)
    return 0


def _register_bench(commands) -> None:
    bench = _add(
        commands, "bench-geometry", help="geometry of a rotating-plate bench",
        description="Two-head bench with a rotating source plate: measure the plate "
                    "axis and correct the events. Lengths in mm, angles in degrees.")
    actions = bench.add_subparsers(title="actions", metavar="ACTION", required=True)

    p = _add(
        actions, "locate", help="measure the plate axis and the sense of rotation",
        description="Measure the plate axis (mm) and the sense of rotation from one "
                    "listmode per position.")
    p.add_argument("lm_dir", help="directory of listmodes named arm_A_plate_P.h5 or plate_P.h5")
    p.add_argument("--min-events", type=int, default=2000,
                   help="files with fewer events are listed but not fitted (default 2000)")
    p.add_argument("--doi-bins", type=int, default=10, help="DOI bins (default 10)")
    p.set_defaults(func=run_locate)

    p = _add(
        actions, "correct", help="write the corrected listmode and its sensitivity",
        description="Move the events to the frame of the plate and compute the "
                    "matching sensitivity.")
    p.add_argument("lm_dir", help="directory of per-position listmodes, as for locate")
    p.add_argument("--C", type=float, nargs=2, required=True, metavar=("X", "Y"),
                   help="plate axis in the head frame (mm), from locate")
    p.add_argument("--s", type=int, choices=[-1, 1], required=True,
                   help="+1: the source turns counter-clockwise in the head frame as the "
                        "plate angle grows; from locate")
    p.add_argument("--arms", type=int, nargs="+", default=[180],
                   help="arm angles to use, in degrees (default 180)")
    p.add_argument("--arm-true", nargs="*", default=[], metavar="NOMINAL=TRUE",
                   help="angle in degrees that the moving head really reached, e.g. 150=151.0")
    p.add_argument("--Ca", type=float, nargs=2, default=[0.0, 0.0], metavar=("X", "Y"),
                   help="pivot of the arm in the head frame (mm), from locate")
    p.add_argument("--sa", type=int, choices=[-1, 1], default=1,
                   help="-1: the arm turns opposite to the input convention (not verified)")
    p.add_argument("--out-dir", required=True,
                   help="listmode directory for corrected.h5 (keep nothing else there)")
    p.add_argument("--sens-out", required=True, help="sensitivity file, outside --out-dir")
    p.add_argument("--image-shape", type=int, nargs=3, default=[120, 120, 51],
                   help="voxels of the sensitivity, as in the reconstruction")
    p.add_argument("--fov-mm", type=float, nargs=3, default=[120.0, 120.0, 51.0],
                   help="field of view in mm, as in the reconstruction")
    p.add_argument("--fov-radius", type=float, default=30.0,
                   help="radius of the sensitivity mask in mm (default 30)")
    p.add_argument("--fov-half-height", type=float, default=10.0,
                   help="half height of the mask in mm, 0 = none (default 10)")
    p.add_argument("--psf", type=float, default=1.0,
                   help="sigma of the image-space PSF in mm, as in the reconstruction")
    p.add_argument("--outer", type=int, default=1,
                   help="rings of SiPMs switched off at the submodule edges (default 1)")
    p.add_argument("--doi-bins", type=int, default=10, help="DOI bins (default 10)")
    p.add_argument("--fixed-depth", type=float, metavar="MM",
                   help="ignore the DOI: every endpoint at this depth (mm from the front face)")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="cuda",
                   help="device of the sensitivity; cpu needs the CPU build of the projector "
                        "(default cuda)")
    p.set_defaults(func=run_correct)


def _show_log():
    """Print the progress messages of the bench-geometry functions."""
    import logging
    import sys

    logger = logging.getLogger("metreco.pet.bench_geometry")
    handler = logging.StreamHandler(sys.stdout)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger, handler


def run_locate(args: argparse.Namespace) -> int:
    from metreco.pet import bench_geometry

    logger, handler = _show_log()
    try:
        result = bench_geometry.locate(args.lm_dir, min_events=args.min_events,
                                       doi_bins=args.doi_bins)
    finally:
        logger.removeHandler(handler)
    circle = result["circles"].get(180)
    if circle:
        print(f"next: metreco pet bench-geometry correct {args.lm_dir} "
              f"--C {circle['C'][0]:.2f} {circle['C'][1]:.2f} --s {circle['s']} "
              "--out-dir DIR --sens-out FILE")
    return 0


def run_correct(args: argparse.Namespace) -> int:
    from metreco.pet import bench_geometry

    if Path(args.sens_out).resolve().is_relative_to(Path(args.out_dir).resolve()):
        raise ConfigError("--sens-out must be outside --out-dir: a reconstruction reads "
                          "every .h5 file of its listmode directory")
    logger, handler = _show_log()
    try:
        bench_geometry.correct(
            args.lm_dir, C=args.C, s=args.s, out_dir=args.out_dir, sens_out=args.sens_out,
            arms=args.arms, arm_true=args.arm_true, Ca=args.Ca, sa=args.sa,
            image_shape=args.image_shape, fov_mm=args.fov_mm, fov_radius=args.fov_radius,
            fov_half_height=args.fov_half_height, psf=args.psf, outer=args.outer,
            doi_bins=args.doi_bins, fixed_depth=args.fixed_depth, device=args.device)
    finally:
        logger.removeHandler(handler)
    return 0
