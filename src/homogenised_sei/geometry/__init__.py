"""Layer 1: domains, meshes and the transport scale of each phase."""

from .domains import Domain, Scale, sphere_specific_area
from .shell import Shell

__all__ = ["Domain", "Scale", "Shell", "sphere_specific_area"]
