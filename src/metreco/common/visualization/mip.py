"""Maximum-Intensity-Projection (MIP) utilities for 3-D volumes.

Static MIPs along the cardinal axes are a one-liner (``np.max``); the rotating
variant — the staple of PET / nuclear-medicine review — is implemented as a
GPU raycaster via ``torch.nn.functional.{affine_grid, grid_sample}``: for
each viewing angle the volume is rotated about Z with trilinear interpolation
and projected along X.

Functions:
    * :func:`mip_along` — single 2-D projection along axis 0, 1 or 2.
    * :func:`mip_panel` — 3-panel matplotlib figure (axial / coronal / sagittal).
    * :func:`mip_rotating` — ``(n_angles, H, W)`` stack of rotating MIPs.
    * :func:`save_mip_gif` — write a frame stack to an animated GIF via PIL.
    * :func:`render_mip` — the PNG (and GIF) of one or more volume files.

Axis convention follows the rest of metreco: volumes are ``(Nx, Ny, Nz)`` with
Z the scanner axial direction. The rotating MIP rotates about Z so the viewer
walks around the patient horizontally — frame 0 looks along ``+X``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np

from metreco.common.io.volume_io import load_volume
from metreco.errors import MetrecoError


def mip_along(volume: np.ndarray, axis: int) -> np.ndarray:
    """Max-intensity projection of ``volume`` along ``axis`` (0=X, 1=Y, 2=Z).

    Returns a 2-D array with the projected axis removed.
    """
    if volume.ndim != 3:
        raise ValueError(f"volume must be 3-D, got shape {volume.shape}")
    return volume.max(axis=axis)


def mip_panel(
    volume: np.ndarray,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "hot",
    title: str = "",
):
    """3-panel matplotlib figure (axial / coronal / sagittal MIP).

    Returns the figure; caller is responsible for ``savefig`` / ``close``.
    """
    import matplotlib.pyplot as plt

    if volume.ndim != 3:
        raise ValueError(f"volume must be 3-D, got shape {volume.shape}")
    mip_axial = mip_along(volume, axis=2)
    mip_cor = mip_along(volume, axis=1)
    mip_sag = mip_along(volume, axis=0)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    panels = [
        ("axial (MIP along +Z)", mip_axial),
        ("coronal (MIP along +Y)", mip_cor),
        ("sagittal (MIP along +X)", mip_sag),
    ]
    for ax, (subtitle, sl) in zip(axs, panels):
        ax.imshow(sl.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(subtitle, fontsize=10)
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def _rotation_device(device: str) -> str:
    """The device that computes a rotating MIP asked for on ``device``."""
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            return "cpu"
    return device


def mip_rotating(
    volume: np.ndarray,
    n_angles: int = 72,
    *,
    device: str = "cuda",
    mode: Literal["bilinear", "nearest"] = "bilinear",
) -> np.ndarray:
    """Sweep of MIPs rotating about Z (one frame per viewing angle).

    For each θ in ``[0, 2π)`` the volume is rotated by ``-θ`` about its
    centre and projected by ``max`` along the +X axis. The result is a stack
    of ``n_angles`` 2-D frames of shape ``(Ny, Nz)``.

    Parameters
    ----------
    volume : np.ndarray, shape ``(Nx, Ny, Nz)``
        Input volume. Cast to float32 internally.
    n_angles : int
        Number of equally spaced angles in ``[0, 2π)``. 72 → 5° step.
    device : str
        Torch device. Falls back to ``"cpu"`` if CUDA is unavailable.
    mode : ``"bilinear"`` or ``"nearest"``
        Interpolation mode passed to ``grid_sample``. Trilinear is the
        usual choice; ``nearest`` is faster but gives blockier MIPs.

    Returns
    -------
    frames : np.ndarray, shape ``(n_angles, Ny, Nz)``
        Per-frame maximum-intensity projection. Same dtype family as ``volume``.
    """
    import torch
    import torch.nn.functional as F

    if volume.ndim != 3:
        raise ValueError(f"volume must be 3-D, got shape {volume.shape}")
    device = _rotation_device(device)

    Nx, Ny, Nz = volume.shape
    # PyTorch grid_sample expects (N, C, D, H, W). Map (Nx, Ny, Nz) → (D=Nz, H=Ny, W=Nx)
    # so that the W axis (last) is X — the axis we will MIP-project along.
    V = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.float32))
    V = V.permute(2, 1, 0).contiguous()[None, None].to(device)   # (1, 1, Nz, Ny, Nx)

    angles = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False, dtype=np.float32)
    frames = np.empty((n_angles, Ny, Nz), dtype=np.float32)

    for i, theta in enumerate(angles):
        cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))
        # affine_grid maps output coords (in [-1, 1]) → input coords.
        # The 3 components of the affine are ordered (W=x, H=y, D=z).
        # Rotation by -θ about Z (so the "camera" rotates by +θ):
        affine = torch.tensor(
            [[ cos_t, sin_t, 0.0, 0.0],
             [-sin_t, cos_t, 0.0, 0.0],
             [ 0.0,   0.0,   1.0, 0.0]],
            dtype=torch.float32, device=device,
        ).unsqueeze(0)
        grid = F.affine_grid(affine, list(V.shape), align_corners=False)
        V_rot = F.grid_sample(V, grid, mode=mode, padding_mode="zeros", align_corners=False)
        # MIP along the W axis (= X). V_rot is (1, 1, Nz, Ny, Nx).
        mip = V_rot[0, 0].max(dim=2).values     # → (Nz, Ny)
        frames[i] = mip.permute(1, 0).cpu().numpy()   # → (Ny, Nz)

    return frames


def save_mip_gif(
    frames: np.ndarray,
    path: str | Path,
    *,
    fps: int = 24,
    cmap: str = "hot",
    vmin: float | None = None,
    vmax: float | None = None,
    upscale: int = 1,
) -> None:
    """Write a stack of 2-D frames as an animated GIF (looped).

    Parameters
    ----------
    frames : np.ndarray, shape ``(N, H, W)``
        Output of :func:`mip_rotating` (or any other sequence of 2-D frames).
    path : str or Path
        Destination ``.gif`` file. Parent directory must exist.
    fps : int
        Frames per second. PIL stores per-frame durations in ms; we use
        ``round(1000 / fps)``.
    cmap : str
        Matplotlib colormap name. Default ``"hot"``.
    vmin, vmax : float, optional
        Manual clip range. Default: ``min`` / ``max`` over the whole stack
        (consistent intensity scale across frames).
    upscale : int
        Integer-factor nearest-neighbour upscaling on output. Useful when
        the volume is small (e.g. 40×40) so the GIF is not microscopic.
    """
    import matplotlib
    from PIL import Image

    if frames.ndim != 3:
        raise ValueError(f"frames must be (N, H, W), got shape {frames.shape}")
    if vmin is None:
        vmin = float(frames.min())
    if vmax is None:
        vmax = float(frames.max())
    if vmax <= vmin:
        vmax = vmin + 1e-6
    cmap_obj = matplotlib.colormaps.get_cmap(cmap)

    images: list[Image.Image] = []
    for f in frames:
        norm = np.clip((f - vmin) / (vmax - vmin), 0.0, 1.0)
        # Y axis flipped so up = top in the GIF (matches imshow origin="lower").
        rgb = (cmap_obj(norm)[:, :, :3] * 255.0).astype(np.uint8)
        rgb = np.transpose(rgb, (1, 0, 2))[::-1]   # (W, H, 3) view, top-row first
        img = Image.fromarray(rgb)
        if upscale > 1:
            img = img.resize((img.width * upscale, img.height * upscale), Image.NEAREST)
        images.append(img)

    duration_ms = int(round(1000.0 / fps))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )


def _load(path: Path) -> np.ndarray:
    try:
        vol = load_volume(path).astype(np.float32)
    except MetrecoError:
        raise  # names the file already
    except (OSError, KeyError, TypeError, ValueError, EOFError) as error:
        raise MetrecoError(f"{path}: cannot load a volume: {error}") from error
    if vol.ndim != 3:
        raise MetrecoError(f"{path}: expected a 3-D volume, got shape {vol.shape}")
    return vol


def _intensity_range(vol, vmin, vmax, vmin_pct, vmax_pct) -> tuple[float, float]:
    if vmin is not None and vmax is not None:
        return vmin, vmax
    finite = vol[np.isfinite(vol)]
    if finite.size == 0:
        return 0.0, 1.0
    lo = vmin if vmin is not None else np.percentile(finite, vmin_pct)
    hi = vmax if vmax is not None else np.percentile(finite, vmax_pct)
    return float(lo), float(hi)


def _stacked_panels(paths, volumes, ranges, cmap):
    """The 3-panel MIPs of several volumes, one row each."""
    import matplotlib.pyplot as plt

    n = len(volumes)
    fig, axs = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axs = axs.reshape(1, 3)
    for row, (path, vol, (vmin, vmax)) in enumerate(zip(paths, volumes, ranges)):
        panels = [
            ("axial (MIP along +Z)", mip_along(vol, axis=2)),
            ("coronal (MIP along +Y)", mip_along(vol, axis=1)),
            ("sagittal (MIP along +X)", mip_along(vol, axis=0)),
        ]
        for col, (subtitle, sl) in enumerate(panels):
            ax = axs[row, col]
            ax.imshow(sl.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(f"{path.name}\n{subtitle}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    return fig


def render_mip(
    paths,
    output=None,
    *,
    rotating: bool = False,
    gif_output=None,
    n_angles: int = 72,
    fps: int = 24,
    upscale: int = 4,
    device: str = "cuda",
    cmap: str = "hot",
    vmin: float | None = None,
    vmax: float | None = None,
    vmin_pct: float = 0.0,
    vmax_pct: float = 99.9,
) -> None:
    """Write the MIP images of the volume files ``paths``.

    A 3-panel PNG, one row per volume, to ``output`` (default
    ``mip_<stem>.png`` next to the first volume); with ``rotating`` also a
    rotating GIF of the first volume. ``vmin`` / ``vmax`` default to the given
    percentiles of each volume. ``MetrecoError`` if a volume cannot be read or
    an image format is not supported.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    for option, value in (("--n-angles", n_angles), ("--fps", fps)):
        if value < 1:
            raise MetrecoError(f"{option} must be at least 1, got {value}")
    if cmap not in matplotlib.colormaps:
        raise MetrecoError(f"--cmap: unknown colormap {cmap!r}")
    paths = [Path(p) for p in paths]
    volumes = [_load(p) for p in paths]
    ranges = [_intensity_range(v, vmin, vmax, vmin_pct, vmax_pct) for v in volumes]

    if len(paths) == 1:
        fig = mip_panel(volumes[0], vmin=ranges[0][0], vmax=ranges[0][1],
                        cmap=cmap, title=paths[0].name)
    else:
        fig = _stacked_panels(paths, volumes, ranges, cmap)
    out_png = Path(output) if output else paths[0].with_name(f"mip_{paths[0].stem}.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out_png, dpi=120, bbox_inches="tight")
    except ValueError as error:
        raise MetrecoError(f"cannot write {out_png}: {error}") from error
    finally:
        plt.close(fig)
    print(f"Saved {out_png}")

    if rotating:
        lo, hi = ranges[0]
        device = _rotation_device(device)
        print(f"Rotating MIP: {n_angles} frames on {device} …")
        frames = mip_rotating(volumes[0], n_angles=n_angles, device=device)
        gif_path = Path(gif_output) if gif_output else out_png.with_suffix(".gif")
        try:
            save_mip_gif(frames, gif_path, fps=fps, cmap=cmap, vmin=lo, vmax=hi,
                         upscale=upscale)
        except ValueError as error:
            raise MetrecoError(f"cannot write {gif_path}: {error}") from error
        print(f"Saved {gif_path}  ({n_angles} frames @ {fps} fps, "
              f"range [{lo:.3g}, {hi:.3g}])")
