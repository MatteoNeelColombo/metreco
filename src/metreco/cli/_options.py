"""What every command and subcommand of ``metreco`` has in common."""

from __future__ import annotations

import argparse


def add_debug_option(parser: argparse.ArgumentParser) -> None:
    # SUPPRESS: a parser that does not see --debug leaves the value set by the
    # parser above it, so the option works before and after the command.
    parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS,
                        help="show the full traceback of an error")


def add_command(subparsers, name: str, **kwargs) -> argparse.ArgumentParser:
    """``subparsers.add_parser`` with the common options; keeps the epilog layout."""
    kwargs.setdefault("formatter_class", argparse.RawDescriptionHelpFormatter)
    parser = subparsers.add_parser(name, **kwargs)
    add_debug_option(parser)
    return parser
