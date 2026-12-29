"""The ``metreco`` command line.

Each module of this package reads the arguments of one command and calls a
function of the library. Heavy packages (torch, opengate, matplotlib) are
imported only when a command runs, so that ``--help`` is immediate.
"""

from __future__ import annotations

import argparse
import sys

from metreco import __version__
from metreco.cli import compton, extract, mip, pet, simulate
from metreco.cli._options import add_debug_option
from metreco.errors import MetrecoError

# Pipeline order: this is the order in which --help lists the commands.
_COMMANDS = (simulate, extract, pet, compton, mip)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metreco",
        description="Simulation, listmode extraction and image reconstruction.")
    add_debug_option(parser)
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(title="commands", metavar="COMMAND",
                                       required=True)
    for command in _COMMANDS:
        command.register(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code.

    2 for an error of the configuration, the files or the installation, 130
    after Ctrl-C.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (MetrecoError, OSError) as error:
        if getattr(args, "debug", False):
            raise
        print(f"metreco: error: {' '.join(str(error).split())}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        if getattr(args, "debug", False):
            raise
        return 130
