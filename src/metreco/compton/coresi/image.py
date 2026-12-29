# SPDX-FileCopyrightText: 2024 Vincent Lequertier <vincent@vl8r.eu>, Voichita Maxim <voichita.maxim@creatis.insa-lyon.fr>
# CREATIS Laboratory, INSA Lyon, France
# SPDX-License-Identifier: MIT

import torch

from metreco.compton.coresi.point import Point


class Image:
    """A voxel grid (mm) with its values and a cylindrical mask."""

    def __init__(self, config: dict,device:torch.device, init: str = "zeros"):
        super(Image, self).__init__()
        self.dim_in_voxels = Point(*config["n_voxels"])
        self.dim_mm = Point(*config["volume_dimensions"])
        self.voxel_size = self.dim_mm / self.dim_in_voxels
        self.center = Point(*config["volume_centre"])
        # Bottom left corner
        self.corner = self.center - (self.dim_mm / 2)
        self.device = device

        # Optional explicit cylindrical-mask radius (mm). If absent, the mask
        # is the inscribed circle of the XY box minus half a voxel.
        self.mask_radius_mm = config.get("mask_radius_mm", None)

        # Create cylindrical mask (inscribed or explicit-radius)
        self.mask = self.set_mask()

        # Contains the actual values of the image
        if init == "zeros":
            self.values = torch.zeros(
                int(self.dim_in_voxels.x),
                int(self.dim_in_voxels.y),
                int(self.dim_in_voxels.z),
                device=self.device,
            )
        if init == "ones":
            self.values = torch.ones(
                int(self.dim_in_voxels.x),
                int(self.dim_in_voxels.y),
                int(self.dim_in_voxels.z),
                device=self.device,
            )
            self.values[~self.mask] = 0.0
            
            
      

    def set_mask(self):
        """
        Create a binary cylindrical mask, a circle in the XY plane: of radius
        ``mask_radius_mm`` if set, else the inscribed circle minus half a voxel.
        The mask is True inside the cylinder, False outside.
        The cylinder extends along the entire Z axis.

        Returns:
            torch.Tensor: Boolean mask of shape (nx, ny, nz) with dtype=torch.bool
        """
        nx = int(self.dim_in_voxels.x)
        ny = int(self.dim_in_voxels.y)
        nz = int(self.dim_in_voxels.z)

        # Use the same coordinate system as create_mesh_axes to ensure alignment
        # Points are centered at the middle of each voxel
        x = torch.linspace(
            self.corner.x + (self.voxel_size.x / 2),
            self.corner.x + self.dim_mm.x - (self.voxel_size.x / 2),
            nx,
            device=self.device
        )
        y = torch.linspace(
            self.corner.y + (self.voxel_size.y / 2),
            self.corner.y + self.dim_mm.y - (self.voxel_size.y / 2),
            ny,
            device=self.device
        )

        # Create meshgrid
        X, Y = torch.meshgrid(x, y, indexing='ij')

        # Radius: explicit if config["mask_radius_mm"] is set, otherwise the
        # inscribed circle of the XY box (smaller dim) minus half a voxel.
        if self.mask_radius_mm is not None:
            radius = float(self.mask_radius_mm)
        else:
            # Shrink by half a voxel OF THE LIMITING AXIS: x and y voxel sizes
            # may differ.
            if self.dim_mm.x <= self.dim_mm.y:
                radius = self.dim_mm.x / 2 - self.voxel_size.x / 2
            else:
                radius = self.dim_mm.y / 2 - self.voxel_size.y / 2

        # Calculate distance from center for each point in XY plane
        distance = torch.sqrt((X - self.center.x)**2 + (Y - self.center.y)**2)

        # Create 2D circular mask as boolean (True inside circle, False outside)
        mask_2d = distance < radius

        # Expand to 3D cylinder (same mask for all Z slices)
        mask_3d = mask_2d.unsqueeze(2).expand(nx, ny, nz).contiguous()

        return mask_3d
