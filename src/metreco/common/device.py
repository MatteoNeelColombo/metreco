"""Choice of the compute device."""

from __future__ import annotations

from metreco.errors import DeviceError

DEVICES = ("auto", "cuda", "mps", "cpu")


def resolve_device(name: str, remedy: str = (
        "set `device: cpu` or `device: auto` in the configuration")) -> str:
    """The torch device for ``name``: "auto", "cuda", "mps" or "cpu".

    "auto" picks an NVIDIA GPU, else an Apple GPU, else the CPU. Raises
    ``DeviceError`` if the name is unknown or the device is not there, so that
    a run fails before it reads data or writes output. ``remedy`` ends that
    message: how the caller is told to choose another device.
    """
    if name not in DEVICES:
        raise DeviceError(f"unknown device {name!r}: choose one of {', '.join(DEVICES)}")
    if name == "cpu":
        return "cpu"

    import torch

    if name in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if name in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps"
    if name == "auto":
        return "cpu"
    what = "NVIDIA GPU (CUDA)" if name == "cuda" else "Apple GPU (MPS)"
    raise DeviceError(f"device {name!r} was requested but no {what} is available: "
                      f"{remedy}")
