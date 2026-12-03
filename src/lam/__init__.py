"""Layer-adapted meshes for singularly perturbed convection-diffusion problems."""

from .fd import P1, P2, Problem, bisect, nodal_error, solve  # noqa: F401
from .meshes import (  # noqa: F401
    MESHES,
    bakhvalov,
    bakhvalov_shishkin,
    equidistribute,
    shishkin,
    uniform,
)
