"""``metreco mip``: maximum-intensity-projection images of a volume.

A 3-panel static PNG (axial / coronal / sagittal) and, optionally, a rotating
MIP GIF (sweep about Z) of any HDF5 volume saved with
``metreco.common.io.volume_io.save_volume`` (single dataset named ``volume``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from metreco.cli._options import add_command

_EPILOG = """\
examples:
  # static MIP next to the reconstruction
  metreco mip recon/osem_it20_4ss.h5

  # static + rotating GIF
  metreco mip recon/osem_it20_4ss.h5 --rotating --n-angles 72 --fps 24

  # clip to a percentile range (useful with a hot edge artifact)
  metreco mip volume.h5 --vmin-pct 0 --vmax-pct 99.5

  # compare two reconstructions
  metreco mip recon_a.h5 recon_b.h5 -o plots/mip_compare.png
"""


def register(subparsers) -> None:
    p = add_command(
        subparsers, "mip", help="maximum-intensity-projection images of a volume",
        description="Maximum Intensity Projection images of 3-D volumes: a "
                    "3-panel PNG (axial / coronal / sagittal) and, optionally, "
                    "a rotating GIF.",
        epilog=_EPILOG)
    p.add_argument("volumes", nargs="+", type=Path,
                   help="one or more *.h5 volumes (several are stacked for comparison)")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="output PNG path (default: <first-volume-dir>/mip_<stem>.png)")
    p.add_argument("--rotating", action="store_true",
                   help="also render the rotating GIF (first volume only)")
    p.add_argument("--gif-output", type=Path, default=None,
                   help="output GIF path (default: the PNG path with .gif)")
    p.add_argument("--n-angles", type=int, default=72,
                   help="rotating frames (default 72, one every 5 degrees)")
    p.add_argument("--fps", type=int, default=24, help="GIF frame rate")
    p.add_argument("--upscale", type=int, default=4,
                   help="integer upscaling of the GIF, nearest neighbour; "
                        "1 = native voxels")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                   help="torch device for the rotating sweep (default cuda; the CPU "
                        "is used if there is no CUDA GPU)")
    p.add_argument("--cmap", default="hot")
    p.add_argument("--vmin", type=float, default=None)
    p.add_argument("--vmax", type=float, default=None)
    p.add_argument("--vmin-pct", type=float, default=0.0,
                   help="percentile for vmin if --vmin is not given (default 0)")
    p.add_argument("--vmax-pct", type=float, default=99.9,
                   help="percentile for vmax if --vmax is not given (default 99.9)")
    p.set_defaults(func=run, parser=p)


def run(args: argparse.Namespace) -> int:
    for v in args.volumes:
        if not v.exists():
            args.parser.error(f"volume not found: {v}")

    import matplotlib
    matplotlib.use("Agg")

    from metreco.common.visualization.mip import render_mip

    render_mip(
        args.volumes, args.output, rotating=args.rotating,
        gif_output=args.gif_output, n_angles=args.n_angles, fps=args.fps,
        upscale=args.upscale, device=args.device, cmap=args.cmap,
        vmin=args.vmin, vmax=args.vmax, vmin_pct=args.vmin_pct,
        vmax_pct=args.vmax_pct)
    return 0
