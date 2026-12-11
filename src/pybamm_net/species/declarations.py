"""Species and phases as data (SEI 2, Table 1)."""

from dataclasses import dataclass

from ..geometry import Scale


@dataclass(frozen=True)
class Species:
    """A species, with its charge number."""

    name: str
    charge: int = 0


@dataclass(frozen=True)
class Phase:
    """A mixture of species, reduced by electroneutrality to one occupancy.

    Parameters
    ----------
    name
        Name of the phase.
    species
        All the species of the phase, including the immobile background.
    mobile
        The mobile lithium species. Its occupancy y is the unknown of the phase
        and its balance is the one that is generated.
    neutralised_by
        Species whose occupancy equals y by electroneutrality, so that they need
        no unknown of their own. Their charges must cancel that of ``mobile``.
    scale
        Scale on which the flux of the mobile species varies.
    charge_scale
        Scale on which the current density varies; that of the mobile species
        unless given. The two differ in the active material, where lithium
        diffuses within a particle but electrons are conducted across the
        electrode.
    """

    name: str
    species: tuple[Species, ...]
    mobile: Species
    neutralised_by: tuple[Species, ...] = ()
    scale: Scale = Scale.MACRO
    charge_scale: Scale | None = None

    def __post_init__(self):
        if self.charge_scale is None:
            object.__setattr__(self, "charge_scale", self.scale)
        object.__setattr__(self, "species", tuple(self.species))
        object.__setattr__(self, "neutralised_by", tuple(self.neutralised_by))
        names = [species.name for species in self.species]
        if len(set(names)) != len(names):
            msg = f"Phase {self.name!r} declares a species twice: {names}"
            raise ValueError(msg)
        for species in (self.mobile, *self.neutralised_by):
            if species not in self.species:
                msg = f"{species.name!r} is not a species of phase {self.name!r}"
                raise ValueError(msg)
        if self.mobile in self.neutralised_by:
            msg = f"{self.mobile.name!r} cannot neutralise itself"
            raise ValueError(msg)
        charge = sum(species.charge for species in self.reduced)
        if charge != 0:
            msg = (
                f"Phase {self.name!r} is not electroneutral: the species sharing "
                f"its occupancy carry a total charge of {charge:+d}"
            )
            raise ValueError(msg)

    @property
    def reduced(self) -> tuple[Species, ...]:
        """The species that share the occupancy y of the phase."""
        return (self.mobile, *self.neutralised_by)

    @property
    def charge_number(self) -> int:
        """Charge number z of the mobile species."""
        return self.mobile.charge
