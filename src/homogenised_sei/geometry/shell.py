"""A layer of changing thickness on a spherical particle."""

from dataclasses import dataclass
from typing import Any

import pybamm

from .domains import Domain, Scale


@dataclass(frozen=True)
class Shell:
    """A spherical shell of thickness L(t) on a particle of radius zeta, such as
    an SEI layer, mapped to a fixed coordinate.

    The shell is zeta < r < zeta + L. A grid in r would have to follow the
    outer face, so the balances are written on

        xi = (r - zeta) / L   in (0, 1),

    where the shell is described by three fields:

    * the area ratio a = (r / zeta)^2, the area of the sphere through a point
      over that of the particle;
    * the weight w = L a, the volume between two values of xi per unit area of
      the particle;
    * the velocity of the grid, xi dL/dt, which carries what is stored through
      the grid as the layer grows.

    A balance on a shell is then

        d(w c)/dt = -d/dxi [ a (N - xi dL/dt c) ] + w S,

    with N the physical flux, whose gradients are those in xi divided by L.
    :class:`~homogenised_sei.species.Balance` and
    :class:`~homogenised_sei.species.ChargeBalance` take a shell in place of a
    domain and write this form. In it, the bracket at xi = 1 is the flux
    relative to the moving face, which is what a reaction on the face gives.

    Parameters
    ----------
    domain
        The domain of xi; see :meth:`coordinate_domain`.
    inner_radius
        Radius zeta of the particle [m].
    thickness
        Thickness L [m]: a number, or a field on the parent of ``domain``.
    thickness_rate
        dL/dt [m.s-1]: the expression that the model uses for it. Zero for a
        layer that does not grow.
    specific_area
        Area of the particles per unit volume of electrode [m-1]; needed only
        for the amount stored per unit volume of electrode.
    """

    domain: Domain
    inner_radius: Any
    thickness: Any
    thickness_rate: Any = 0.0
    specific_area: Any = None

    def __post_init__(self):
        if self.domain.scale is not Scale.MICRO or self.domain.coord_sys != "cartesian":
            msg = (
                f"Domain {self.domain.name!r} cannot carry a shell: use "
                "Shell.coordinate_domain"
            )
            raise ValueError(msg)

    @staticmethod
    def coordinate_domain(
        name: str, coordinate: str = "xi", parent: Domain | None = None
    ) -> Domain:
        """The domain of the coordinate xi of a shell, on which its unknowns
        are created. It is separate from the shell because the thickness and
        its rate are usually expressions in those unknowns.

        With a parent, the name must contain "particle": PyBaMM lets a field of
        an electrode be taken onto the domains of its particles only, and
        recognises them by name.
        """
        if parent is not None and "particle" not in name:
            msg = (
                f"A shell with a parent needs a name with 'particle' in it, such "
                f"as 'negative particle layer'; got {name!r}"
            )
            raise ValueError(msg)
        return Domain(name, coordinate, Scale.MICRO, "cartesian", parent)

    @property
    def geometry(self) -> dict:
        """PyBaMM geometry entry: xi from 0 to 1."""
        return self.domain.geometry(0, 1)

    # Fields on the cells of the shell and on their edges -------------------------

    @property
    def xi(self) -> pybamm.SpatialVariable:
        return self.domain.spatial_variable

    @property
    def xi_edges(self) -> pybamm.SpatialVariableEdge:
        return pybamm.SpatialVariableEdge(
            self.domain.coordinate, domains=self.domain.domains, coord_sys="cartesian"
        )

    def on_cells(self, field):
        """A field of the parent domain, such as the thickness, on the cells of
        the shell."""
        if self._on_parent(field):
            return pybamm.PrimaryBroadcast(field, self.domain.name)
        return field

    def on_edges(self, field):
        """A field of the parent domain on the edges of the cells."""
        if self._on_parent(field):
            return pybamm.PrimaryBroadcastToEdges(field, self.domain.name)
        return field

    def _on_parent(self, field) -> bool:
        parent = self.domain.parent
        return (
            parent is not None
            and isinstance(field, pybamm.Symbol)
            and field.domain == parent.names
        )

    def _stretch(self, xi, to):
        """r / zeta = 1 + xi L / zeta."""
        return 1 + xi * to(self.thickness) / self.inner_radius

    @property
    def area_ratio(self):
        """a = (r / zeta)^2 on the cells."""
        return self._stretch(self.xi, self.on_cells) ** 2

    @property
    def area_ratio_edges(self):
        """a = (r / zeta)^2 on the edges."""
        return self._stretch(self.xi_edges, self.on_edges) ** 2

    @property
    def outer_area_ratio(self):
        """a at the outer face, (1 + L / zeta)^2: the area of the outer face
        over that of the particle."""
        return (1 + self.thickness / self.inner_radius) ** 2

    @property
    def weight(self):
        """w = L a on the cells [m]."""
        return self.on_cells(self.thickness) * self.area_ratio

    @property
    def weight_rate(self):
        """dw/dt at fixed xi [m.s-1]."""
        stretch = self._stretch(self.xi, self.on_cells)
        swept = 2 * self.xi * self.on_cells(self.thickness) / self.inner_radius
        return self.on_cells(self.thickness_rate) * stretch * (stretch + swept)

    @property
    def grows(self) -> bool:
        """Whether a thickness rate was given."""
        rate = self.thickness_rate
        return isinstance(rate, pybamm.Symbol) or rate != 0

    def _area(self):
        if self.specific_area is None:
            msg = "The shell needs a specific_area for quantities per volume"
            raise ValueError(msg)
        return self.specific_area

    @property
    def outer_specific_area(self):
        """Area of the outer faces per unit volume of electrode [m-1]: where
        the layers meet the electrolyte."""
        return self._area() * self.outer_area_ratio

    @property
    def volume_fraction(self):
        """Volume of the layers per unit volume of electrode."""
        return self._area() * self.volume

    @property
    def volume_fraction_rate(self):
        """d(volume_fraction)/dt [s-1]: the outer area times dL/dt. The pore
        loses what the layers gain."""
        return self.outer_specific_area * self.thickness_rate

    def volume_fraction_gained(self, reference_thickness):
        """Volume fraction of the layers minus what it is at a reference
        thickness. A porosity known at that thickness, minus this, is the
        porosity now."""
        zeta = self.inner_radius
        now = (1 + self.thickness / zeta) ** 3
        then = (1 + reference_thickness / zeta) ** 3
        return self._area() * zeta * (now - then) / 3

    def per_thickness(self, expression):
        """An expression written with gradients in xi, on the edges, as the
        physical one: divided by L. Fluxes from the transport closures, which
        take gradients with ``pybamm.grad``, need this on a shell."""
        return expression / self.on_edges(self.thickness)

    def integral(self, field):
        """Integral of a field over the shell per unit area of the particle:
        int_0^1 w field dxi."""
        return pybamm.Integral(self.weight * field, self.xi)

    @property
    def volume(self):
        """Volume of the shell per unit area of the particle [m]:
        zeta [(1 + L / zeta)^3 - 1] / 3."""
        return (
            self.inner_radius * ((1 + self.thickness / self.inner_radius) ** 3 - 1) / 3
        )
