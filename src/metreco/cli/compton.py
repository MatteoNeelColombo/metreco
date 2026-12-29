"""``metreco compton``: Compton camera reconstruction and the tools around it."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from metreco.cli._options import add_command

_EPILOG = """\
examples:
  metreco compton sensitivity -c compton.yaml
  metreco compton reconstruct -c compton.yaml
"""


def register(subparsers) -> None:
    p = add_command(
        subparsers, "compton",
        help="Compton sensitivity, reconstruction and list mode tools",
        description="Compton camera reconstruction and the tools around it.",
        epilog=_EPILOG)
    commands = p.add_subparsers(title="commands", metavar="COMMAND", required=True)

    def add(name, func, summary):
        sub = add_command(commands, name, help=summary, description=summary)
        sub.set_defaults(func=func, parser=sub)
        sub.add_argument("-v", "--verbose", action="store_true", help="log debug messages")
        return sub

    for name, func, summary in (
            ("sensitivity", run_sensitivity,
             "compute the sensitivity of a configuration"),
            ("reconstruct", run_reconstruct, "reconstruct a Compton list mode")):
        sub = add(name, func, summary)
        sub.add_argument("-c", "--config", type=Path, required=True,
                         help="path to the YAML configuration")
        sub.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                         help="'auto' (default) takes an NVIDIA GPU, else an Apple GPU, "
                              "else the CPU")
        if name == "reconstruct":
            sub.add_argument("--allow-sens-mismatch", action="store_true",
                             help="use a sensitivity made with other physics or geometry "
                                  "(with a warning) instead of refusing it")

    sub = add("merge", run_merge, "concatenate the Compton list modes of several runs")
    sub.add_argument("input_dir", type=Path, help="directory containing *_compton.h5 files")
    sub.add_argument("-o", "--output", type=Path, required=True, help="merged HDF5 file")
    sub.add_argument("--n-max", type=int, default=0,
                     help="keep only the first N events (0 = all)")

    sub = add("truth-listmode", run_truth_listmode,
              "Compton list modes from the Monte Carlo truth of a simulation")
    sub.add_argument("hits_dir", type=Path, help="directory with *_hits.root")
    sub.add_argument("-o", "--out-dir", type=Path, required=True)
    sub.add_argument("--tag", required=True, help="suffix of the output file names")
    sub.add_argument("--variant", action="append", choices=["truth", "snap", "snap_doi"],
                     help="repeatable; default: all three")
    sub.add_argument("--companion", action="store_true",
                     help="also write the true emission point and angular error per event")
    sub.add_argument("--energy-blur-keV", type=float, default=0.0,
                     help="sigma of a Gaussian error on E1; writes an extra file per "
                          "variant (default 0 = off)")
    sub.add_argument("--doi-fwhm-mm", type=float, default=3.0,
                     help="depth blur of the snap_doi variant (default 3)")
    sub.add_argument("--min-energy-keV", type=float, default=50.0,
                     help="smallest deposit (default 50)")
    sub.add_argument("--e-source-keV", type=float, default=511.0,
                     help="source energy (default 511)")
    sub.add_argument("--photopeak-frac", type=float, default=0.15,
                     help="half-width of the E1+E2 window as a fraction of the source "
                          "energy (default 0.15)")
    sub.add_argument("--seed", type=int, default=20260823)
    sub.add_argument("--n-workers", type=int, default=20,
                     help="worker processes (default 20)")
    sub.add_argument("--n-runs", type=int, help="use only the first N runs")
    sub.add_argument("--n-sectors", type=int, default=12,
                     help="sectors of the simulated scanner (default 12)")
    sub.add_argument("--scanner-radius-mm", type=float, default=110.0,
                     help="radius of the simulated scanner (default 110)")

    sub = add("fit-doppler", run_fit_doppler,
              "fit the angular-error calibration used by the reconstruction")
    sub.add_argument("listmode", type=Path,
                     help="Compton list mode (.h5) with a companion_index dataset")
    sub.add_argument("companion", type=Path,
                     help="companion .npz written by truth-listmode --companion")
    sub.add_argument("-o", "--out", type=Path, required=True, help="calibration (.npz)")
    sub.add_argument("--K", type=int, default=4, help="number of Gaussians (default 4)")
    sub.add_argument("--poly-degree", type=int, default=3,
                     help="degree of the polynomials in beta (default 3)")
    sub.add_argument("--d-min", type=float, default=0.0,
                     help="mm; use data.d_min of the reconstruction")
    sub.add_argument("--e1-max", type=float,
                     help="keV; use data.E1_max of the reconstruction")
    sub.add_argument("--e1-min", type=float, default=50.0,
                     help="keV; lower energy threshold of the list mode (default 50)")
    sub.add_argument("--beta-range-deg", type=float, nargs=2,
                     help="default: from --e1-min and --e1-max")
    sub.add_argument("--e-source-keV", type=float, default=511.0,
                     help="line energy of the list mode (default 511)")
    sub.add_argument("--n-bins", type=int, default=16, help="bins in beta (default 16)")
    sub.add_argument("--max-events", type=int, default=8_000_000,
                     help="fit a random subsample above this number")
    sub.add_argument("--em-iter", type=int, default=400)
    sub.add_argument("--seed", type=int, default=20260823)


def _log_to_terminal(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="[%(asctime)s] %(filename)s:%(lineno)d %(levelname)s"
                               " - %(message)s")


def _options(args: argparse.Namespace, *positional: str) -> dict:
    """The options of a command as keyword arguments of its function."""
    skip = {"func", "parser", "debug", "verbose", *positional}
    return {key: value for key, value in vars(args).items() if key not in skip}


def _reconstruction(args: argparse.Namespace, **kwargs) -> int:
    _log_to_terminal(args)

    from metreco.compton.coresi.main import run

    run(args.config, device=args.device, verbose=args.verbose, **kwargs)
    return 0


def run_sensitivity(args: argparse.Namespace) -> int:
    return _reconstruction(args, sensitivity_only=True)


def run_reconstruct(args: argparse.Namespace) -> int:
    return _reconstruction(args, allow_sens_mismatch=args.allow_sens_mismatch)


def run_merge(args: argparse.Namespace) -> int:
    _log_to_terminal(args)

    from metreco.compton.merge import merge_listmodes

    merge_listmodes(args.input_dir, args.output, n_max=args.n_max)
    return 0


def run_truth_listmode(args: argparse.Namespace) -> int:
    _log_to_terminal(args)

    from metreco.compton import truth_listmode

    truth_listmode.generate(args.hits_dir, args.out_dir, args.tag,
                            **_options(args, "hits_dir", "out_dir", "tag"))
    return 0


def run_fit_doppler(args: argparse.Namespace) -> int:
    _log_to_terminal(args)

    from metreco.compton import fit_doppler

    fit_doppler.fit(args.listmode, args.companion, args.out,
                    **_options(args, "listmode", "companion", "out"))
    return 0
