# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-FileCopyrightText: 2024 Matteo Colombo
# SPDX-License-Identifier: MIT

"""
Single-layer camera model for detectors without separate scatterer/absorber.
Suitable for LSO, CZT, LaBr3, NaI ring detectors in Compton imaging.
"""

from logging import getLogger
from math import pi
from enum import StrEnum
from functools import lru_cache

import numpy as np
import torch
from pathlib import Path

import yaml

from metreco.compton.coresi.point import Point
from metreco.compton.data import constants_path as packaged_constants_path
from metreco.errors import ConfigError

logger = getLogger("CORESI")

class Material(StrEnum):
    LutetiumOxyorthosilicate = "LSO"
    LutetiumYttriumOxyorthosilicate = "LYSO"


_CONSTANTS_PATH: Path | None = None


def set_constants_path(path) -> None:
    """Point the cameras at the constants file `main.py` resolved.

    It may be a ``constants.yaml`` next to the configuration, which is not
    necessarily in the current working directory. Module state rather than a
    parameter because the readers are reached from several call sites that have
    no config in hand, and the value is a property of the run, not of a camera.
    """
    global _CONSTANTS_PATH
    _CONSTANTS_PATH = Path(path) if path is not None else None


def _read_constants(path: Path) -> dict:
    """The parsed ``constants.yaml``; do not modify what it returns.

    Every camera of a ring asks for it, and parsing the NIST tables takes long:
    the file is parsed again only when it changes.
    """
    status = Path(path).stat()
    return _parse_yaml(path, status.st_mtime_ns, status.st_size)


@lru_cache(maxsize=4)
def _parse_yaml(path: Path, mtime_ns: int, size: int) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def constants_path() -> Path:
    """The resolved constants file, or the packaged one if none was set."""
    return _CONSTANTS_PATH if _CONSTANTS_PATH is not None else packaged_constants_path()


class SingleLayerCamera(object):
    """
    Simplified camera model for single-layer detectors (e.g., LSO ring).
    
    Unlike a camera made of a scatterer and an absorber,
    this model treats the detector as a single material where both Compton
    scattering and photoelectric absorption can occur.
    
    Key features:
    - No separate scatterer/absorber layers
    - Single material for all interactions
    - One camera per sector of a ring
    - Same physics (Klein-Nishina, NIST cross-sections)
    """

    def __init__(self, comm_attrs: dict, position: dict, device="cpu"):
        super(SingleLayerCamera, self).__init__()

        self.device = torch.device(device)
        
        # Single material for both scattering and absorption
        self.material = Material(comm_attrs["material"])
        
        # Load material properties
        constants_material = self.read_constants_material(self.material)
        
        self.nist = torch.tensor(constants_material.pop("NIST"), device=self.device)
        self.nist_slice = self.nist[:, 0].contiguous()
        self.density = constants_material["density"]
        
        self.centre = Point(*position["center"])

        logger.debug(f"Detector centre: {self.centre}")
        

        self.dim = Point(*comm_attrs["size"])
        logger.debug(f"Detector dimensions: {self.dim}")

        # Crystal lattice geometry (`crystal_lattice` sensitivity model):
        # transversally the camera face is not a continuum, it's a grid of
        # crystal centres per submodule at a fixed pitch. Read from the config so
        # that another detector geometry does not silently reuse the MET numbers.
        # Only `crystal_lattice` (both keys) and `data.ring_min` (the pitch) need
        # them, so they are optional here and refused there when missing.
        self.crystal_pitch_mm = (
            float(comm_attrs["crystal_pitch_mm"])
            if "crystal_pitch_mm" in comm_attrs else None
        )
        self.n_crystals_per_submodule = (
            int(comm_attrs["n_crystals_per_submodule"])
            if "n_crystals_per_submodule" in comm_attrs else None
        )
        # Submodules along each transverse side of the camera: 2 for a MET ring
        # sector (2x2), 1 for a camera that IS one submodule. Default 2.
        self.n_submodules_per_side = int(comm_attrs.get("n_submodules_per_side", 2))

        # Reference frame
        self.origin = Point(*comm_attrs["frame_origin"])
        self.Ox = Point(*position["Ox"]).normalized()
        self.Oy = Point(*position["Oy"]).normalized()
        self.Oz = Point(*position["Oz"]).normalized()

    def read_constants_material(self, material: Material) -> dict:
        """Material constants (density, NIST cross-sections) for this camera."""
        path = constants_path()
        try:
            # a copy: the caller removes the NIST table from it
            return dict(_read_constants(path)["materials"][material])
        except (IOError, KeyError) as e:
            raise ConfigError(f"Failed to load constants for material {material} "
                              f"from {path}: {e}") from e

    def get_incoherent_diff_xsection(
        self, energy: int | torch.Tensor
        ) -> float:
        table_index, nist_table = self.get_table_and_index(energy)
        if isinstance(energy, float):
            return nist_table[table_index][1] + (
                nist_table[table_index + 1][1] - nist_table[table_index][1]
            ) * ((energy / 1000) - nist_table[table_index][0]) / (
                nist_table[table_index + 1][0] - nist_table[table_index][0]
            )
        else:
            return nist_table[table_index, 1] + (
                nist_table[table_index + 1, 1] - nist_table[table_index, 1]
            ) * ((energy / 1000) - nist_table[table_index, 0]) / (
                nist_table[table_index + 1, 0] - nist_table[table_index, 0]
            )
    
    def get_total_diff_xsection(
        self, energy: int | torch.Tensor
    ) -> float:
        table_index, nist_table = self.get_table_and_index(energy)
        if isinstance(energy, float):
            return nist_table[table_index][4] + (
                nist_table[table_index + 1][4] - nist_table[table_index][4]
            ) * ((energy / 1000) - nist_table[table_index][0]) / (
                nist_table[table_index + 1][0] - nist_table[table_index][0]
            )
        else:
            return nist_table[table_index, 4] + (
                nist_table[table_index + 1, 4] - nist_table[table_index, 4]
            ) * ((energy / 1000) - nist_table[table_index, 0]) / (
                nist_table[table_index + 1, 0] - nist_table[table_index, 0]
            )

    def get_table_and_index(
        self, energy: float
    ) -> tuple[int, torch.Tensor]:
        # Convert to MeV
        # Divide this way to avoid modifying by reference
        energy = energy / 1000

        if (isinstance(energy, float) and energy < self.nist[0][0]) or (
            not isinstance(energy, float) and energy.min() < self.nist[0][0]
        ):
            raise ConfigError(
                f"Table index energy of {str(energy)} below minimum in NIST table")
        # The upper bound is the last row, nist[-1]: the tables do not have the
        # same number of rows.
        elif (isinstance(energy, float) and energy > self.nist[-1][0]) or (
            not isinstance(energy, float) and energy.max() > self.nist[-1][0]
        ):
            raise ConfigError(
                f"Table index energy of {str(energy)} above maximum in NIST table = "
                f"{str(self.nist[-1][0])}")
        return torch.searchsorted(self.nist_slice, energy) - 1, self.nist


def setup_single_layer_cameras(config_cameras: dict,
                              device="cpu") -> list[SingleLayerCamera]:
    """
    Setup single-layer cameras from configuration.
    
    Args:
        config_cameras: Configuration dictionary with camera parameters
        device: torch device of the run, on which the cross-section tables live
    
    Returns:
        List of SingleLayerCamera instances
    """
    cameras = [
        SingleLayerCamera(
            config_cameras["common_attributes"],
            config_cameras[f"position_{camera_idx}"],
            device,
        )
        for camera_idx in range(int(config_cameras["n_cameras"]))
    ]
    logger.info(f"Created {len(cameras)} single-layer camera(s) with material {cameras[0].material}")
    return cameras

