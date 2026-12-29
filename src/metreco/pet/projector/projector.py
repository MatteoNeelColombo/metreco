"""Forward and backward projection using parallelproj-core with multi-ray and PSF support."""

from __future__ import annotations

import functools

import numpy as np
import torch
import torch.nn.functional as F

from metreco.common.device import resolve_device
from metreco.errors import BackendError, DeviceError

def _backend():
    """Return the parallelproj_core module, imported on first use."""
    try:
        import parallelproj_core
    except ModuleNotFoundError as error:
        raise BackendError(
            "PET projection needs parallelproj-core. Install it with "
            "`pip install 'metreco[cuda13]'` (or 'metreco[cuda12]') to use an NVIDIA GPU, "
            "or with `pip install 'metreco[cpu]'` without one."
        ) from error
    except ImportError as error:
        raise BackendError(f"parallelproj-core cannot be imported: {error}") from error
    return parallelproj_core


def projector_version() -> str:
    """Name and version of the projector library, e.g. "parallelproj-core 3.1.0"."""
    return f"parallelproj-core {_backend().__version__}"


@functools.cache
def _gpu_is_visible() -> bool:
    """Whether PyTorch sees a CUDA GPU; asked once per process."""
    return torch.cuda.is_available()


def _backend_for(device: torch.device):
    """Return the backend after checking that it can work on `device`."""
    backend = _backend()
    if device.type == "cuda" and not backend.cuda_enabled:
        raise BackendError(
            "The installed parallelproj-core was built without CUDA and cannot project "
            "on the GPU. Use `device: cpu`, or first `pip uninstall parallelproj-core`, "
            'then `pip install "metreco[cuda13]"` (or "metreco[cuda12]"): both packages '
            "install the same module."
        )
    if backend.cuda_enabled and not _gpu_is_visible():
        # a CUDA build runs on the GPU even for CPU tensors
        raise BackendError(
            "The installed parallelproj-core is a CUDA build, which needs a GPU even for "
            "CPU tensors, and PyTorch sees no GPU. To run without one, first "
            "`pip uninstall parallelproj-core-cuda13` (or parallelproj-core-cuda12), then "
            '`pip install "metreco[cpu]"`. Both packages install the same module, so the '
            "CUDA one must be removed first."
        )
    return backend


def projector_device(name: str) -> str:
    """The device on which to project for ``name`` ("auto", "cuda" or "cpu").

    Raises ``DeviceError`` or ``BackendError`` if the projector cannot work
    there, so that a command can fail before it writes anything. "auto" takes
    the CPU where the projector cannot use a GPU.
    """
    device = resolve_device(name)
    if device == "mps":
        if name != "auto":
            raise DeviceError("the PET projector does not run on Apple GPUs (MPS): "
                              "set `device: cpu` in the configuration")
        device = "cpu"
    if name == "auto" and device == "cuda" and not _backend().cuda_enabled:
        device = "cpu"
    _backend_for(torch.device(device))
    return device


def _kernel_array(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """The kernels take contiguous float32 arrays, all on the same device."""
    return tensor.to(device=device, dtype=torch.float32).contiguous()


def _joseph_fwd(
    xstart: torch.Tensor,
    xend: torch.Tensor,
    image: torch.Tensor,
    img_origin: torch.Tensor,
    voxsize: torch.Tensor,
) -> torch.Tensor:
    """Line integrals of `image` along the LORs, shape (N,)."""
    dev = image.device
    backend = _backend_for(dev)
    projection = torch.zeros(len(xstart), dtype=torch.float32, device=dev)
    if len(xstart) == 0:
        return projection  # the CUDA kernel fails on zero LORs
    backend.joseph3d_fwd(
        *(_kernel_array(a, dev) for a in (xstart, xend, image, img_origin, voxsize)),
        projection)
    return projection


def _joseph_back(
    xstart: torch.Tensor,
    xend: torch.Tensor,
    img_shape: tuple[int, int, int],
    img_origin: torch.Tensor,
    voxsize: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    """Adjoint of `_joseph_fwd`: an image of shape `img_shape`."""
    dev = values.device
    backend = _backend_for(dev)
    image = torch.zeros(tuple(img_shape), dtype=torch.float32, device=dev)
    if len(xstart) == 0:
        return image  # the CUDA kernel fails on zero LORs
    xs, xe, origin, vox, vals = (
        _kernel_array(a, dev) for a in (xstart, xend, img_origin, voxsize, values))
    backend.joseph3d_back(xs, xe, image, origin, vox, vals)
    return image


def _gaussian_kernel_1d(sigma: float, truncate: float = 4.0) -> torch.Tensor:
    """Create a 1D Gaussian kernel."""
    radius = int(truncate * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    return kernel


def apply_psf(image: torch.Tensor, sigma_voxels: tuple[float, float, float]) -> torch.Tensor:
    """Apply 3D separable Gaussian PSF via conv3d.

    Parameters
    ----------
    image : shape (Nx, Ny, Nz)
    sigma_voxels : (sigma_x, sigma_y, sigma_z) in voxel units

    Returns
    -------
    blurred : same shape as image
    """
    result = image.unsqueeze(0).unsqueeze(0)  # (1, 1, Nx, Ny, Nz)

    for axis, sigma in enumerate(sigma_voxels):
        if sigma < 0.1:
            continue
        k = _gaussian_kernel_1d(sigma).to(image.device)
        ksize = len(k)
        shape = [1, 1, 1, 1, 1]
        shape[axis + 2] = ksize
        k = k.reshape(shape)
        pad = [0] * 6
        pad[2 * (2 - axis)] = ksize // 2
        pad[2 * (2 - axis) + 1] = ksize // 2
        result = F.conv3d(F.pad(result, pad, mode='replicate'), k)

    return result.squeeze(0).squeeze(0)


def _to_gpu(arr, device):
    """Convert numpy array or torch tensor to GPU tensor."""
    if isinstance(arr, torch.Tensor):
        return arr.to(device) if arr.device != device else arr
    return torch.as_tensor(arr, dtype=torch.float32, device=device)


def forward_project(
    image: torch.Tensor,
    xstart: np.ndarray | torch.Tensor,
    xend: np.ndarray | torch.Tensor,
    img_origin: torch.Tensor,
    voxsize: torch.Tensor,
    shifts_1: list[np.ndarray] | None = None,
    shifts_2: list[np.ndarray] | None = None,
    chunk_size: int = 10_000_000,
    psf_sigma: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Forward projection with optional multi-ray and PSF.

    Multi-ray: forward = (1/n_rays) * sum_k joseph3d_fwd(xstart+shift_k, xend+shift_k, image)
    PSF: applied to image before projection.
    """
    if psf_sigma is not None:
        image = apply_psf(image, psf_sigma)

    dev = image.device
    N = len(xstart)
    fwd = torch.zeros(N, dtype=torch.float32, device=dev)
    xs_gpu = _to_gpu(xstart, dev)
    xe_gpu = _to_gpu(xend, dev)

    if shifts_1 is not None:
        for s1, s2 in zip(shifts_1, shifts_2):
            s1_gpu = _to_gpu(s1, dev)
            s2_gpu = _to_gpu(s2, dev)
            xs = xs_gpu + s1_gpu
            xe = xe_gpu + s2_gpu
            for i0 in range(0, N, chunk_size):
                i1 = min(i0 + chunk_size, N)
                fwd[i0:i1] += _joseph_fwd(
                    xs[i0:i1], xe[i0:i1], image, img_origin, voxsize)
            del s1_gpu, s2_gpu, xs, xe
        fwd /= len(shifts_1)
    else:
        for i0 in range(0, N, chunk_size):
            i1 = min(i0 + chunk_size, N)
            fwd[i0:i1] = _joseph_fwd(
                xs_gpu[i0:i1], xe_gpu[i0:i1], image, img_origin, voxsize)

    del xs_gpu, xe_gpu
    return fwd


def back_project(
    values: torch.Tensor,
    xstart: np.ndarray | torch.Tensor,
    xend: np.ndarray | torch.Tensor,
    img_shape: tuple[int, int, int],
    img_origin: torch.Tensor,
    voxsize: torch.Tensor,
    shifts_1: list[np.ndarray] | None = None,
    shifts_2: list[np.ndarray] | None = None,
    chunk_size: int = 10_000_000,
    psf_sigma: tuple[float, float, float] | None = None,
) -> torch.Tensor:
    """Backprojection with optional multi-ray and PSF.

    Multi-ray: back = (1/n_rays) * sum_k joseph3d_back(xstart+shift_k, xend+shift_k, values)
    PSF: applied to backprojected image (adjoint of forward PSF).
    """
    dev = values.device
    N = len(xstart)
    back = torch.zeros(img_shape, dtype=torch.float32, device=dev)
    n_rays = len(shifts_1) if shifts_1 is not None else 1
    weight = 1.0 / n_rays

    xs_gpu = _to_gpu(xstart, dev)
    xe_gpu = _to_gpu(xend, dev)

    if shifts_1 is not None:
        for s1, s2 in zip(shifts_1, shifts_2):
            s1_gpu = _to_gpu(s1, dev)
            s2_gpu = _to_gpu(s2, dev)
            xs = xs_gpu + s1_gpu
            xe = xe_gpu + s2_gpu
            for i0 in range(0, N, chunk_size):
                i1 = min(i0 + chunk_size, N)
                back += _joseph_back(
                    xs[i0:i1], xe[i0:i1], img_shape, img_origin, voxsize,
                    values[i0:i1] * weight)
            del s1_gpu, s2_gpu, xs, xe
    else:
        for i0 in range(0, N, chunk_size):
            i1 = min(i0 + chunk_size, N)
            back += _joseph_back(
                xs_gpu[i0:i1], xe_gpu[i0:i1], img_shape, img_origin, voxsize,
                values[i0:i1])

    del xs_gpu, xe_gpu

    if psf_sigma is not None:
        back = apply_psf(back, psf_sigma)

    return back
