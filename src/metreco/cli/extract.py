"""``metreco extract``: build the PET and Compton listmodes from raw singles."""

from __future__ import annotations

import argparse

from metreco.cli._options import add_command
from metreco.errors import ConfigError

_EPILOG = """\
examples:
  metreco extract --write-template extraction.yaml
  metreco extract -c extraction.yaml --n-workers 8

Every noise and policy parameter is in the config file; the command line only
selects the config and the number of worker processes.
"""


def register(subparsers) -> None:
    p = add_command(
        subparsers, "extract", help="extract PET and Compton listmodes from raw singles",
        description="Extract PET and/or Compton (CX) listmodes from the "
                    "*.root raw singles of a simulation.",
        epilog=_EPILOG)
    p.add_argument("-c", "--config", help="path to the YAML extraction config")
    p.add_argument("--n-workers", type=int, default=1,
                   help="parallel processes (default 1)")
    p.add_argument("--write-template", metavar="PATH",
                   help="write a complete commented config to PATH and exit")
    p.set_defaults(func=run, parser=p)


def run(args: argparse.Namespace) -> int:
    if args.write_template:
        from metreco.common.io.extraction_config import extraction_config_template

        try:
            with open(args.write_template, "x", encoding="utf-8") as f:
                f.write(extraction_config_template())
        except FileExistsError:
            raise ConfigError(f"{args.write_template} already exists: choose "
                              "another path or remove it") from None
        print(f"Template written to {args.write_template}")
        return 0
    if not args.config:
        args.parser.error("one of -c/--config or --write-template is required")

    from metreco.common.io.extract import run_extraction

    run_extraction(args.config, n_workers=args.n_workers)
    return 0
