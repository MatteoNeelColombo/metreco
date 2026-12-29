"""Projector module — direct parallelproj interface with multi-ray support."""

from metreco.pet.projector.endpoints import build_endpoints, build_endpoints_doi, compute_multiray_shifts
from metreco.pet.projector.projector import forward_project, back_project
from metreco.pet.projector.prior import rdp_gradient
