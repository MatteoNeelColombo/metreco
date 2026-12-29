"""``metreco simulate``: run the Monte Carlo simulations of a config file."""

from __future__ import annotations

import argparse

from metreco.cli._options import add_command

_EPILOG = """\
examples:
  metreco simulate -c sim.yaml
  metreco simulate -c sim.yaml --n-parallel 12
  metreco simulate -c sim.yaml --run-id 0

exit status: 0 if every simulation succeeded, 1 if any failed, 2 if the
configuration cannot be run.
"""


def register(subparsers) -> None:
    p = add_command(
        subparsers, "simulate", help="run a GATE simulation (raw singles)",
        description="Run a PET simulation from a YAML config file.",
        epilog=_EPILOG)
    p.add_argument("-c", "--config", required=True, help="path to the YAML config file")
    p.add_argument("--run-id", type=int, default=None, help="run a single run_id")
    p.add_argument("--n-parallel", type=int, default=None,
                   help="number of parallel simulations (overrides the config; "
                        "1 forces sequential)")
    p.add_argument("--n-runs", type=int, default=None,
                   help="override n_runs from the config (useful for quick partial runs)")
    existing = p.add_mutually_exclusive_group()
    existing.add_argument("--skip-existing", action="store_true",
                          help="run only the runs whose raw singles do not exist yet")
    existing.add_argument("--overwrite", action="store_true",
                          help="replace existing outputs; without one of these two "
                               "options nothing runs if outputs exist")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    from metreco.simulation.campaign import run_campaign

    n_failed = run_campaign(
        args.config, run_id=args.run_id, n_parallel=args.n_parallel,
        n_runs=args.n_runs, skip_existing=args.skip_existing,
        overwrite=args.overwrite)
    return 1 if n_failed else 0
