"""The model of one spherical particle in a reservoir."""

import pybamm

from .. import constitutive
from ..definition import Charge, Definition, LatticeDiffusion
from ..geometry import Domain, Scale
from ..species import Balance, Exchange
from ..species.declarations import Phase as ReducedPhase
from .parameters import Parameters, title
from .physics import (
    initial_occupancy,
    interface,
    lattice_diffusion,
    log_activity,
    mixing_function,
    not_built,
    site_concentration,
)

#: Points along the radius of the particle, by default.
POINTS = 20


def _phase_of(model: Definition, region, role: str):
    phases = [phase for phase in model.phases if phase.region == region]
    if not phases:
        msg = f"The model has no phase in region {region.name!r}, the {role}"
        raise ValueError(msg)
    return phases[0]


def build_single_particle(built) -> None:
    """Write the equations of ``built``, a :class:`~pybamm_net.Model` whose
    representation is one spherical particle in a reservoir.

    In the particle the balance of the species whose occupancy is the unknown
    is solved along the radius, with the reactions as its condition on the
    surface. Nothing is solved for in the reservoir.
    """
    model, representation = built.definition, built.representation
    if model.terminals is not None:
        msg = (
            "SingleParticle has no terminals: the potential of the particle "
            "against the reservoir is given"
        )
        raise ValueError(msg)
    particle = _phase_of(model, representation.sphere, "sphere")
    reservoir = _phase_of(model, representation.reservoir, "reservoir")
    if len(model.phases) != 2:
        others = [p.name for p in model.phases if p not in (particle, reservoir)]
        msg = f"SingleParticle has no place for the phases {others}"
        raise ValueError(msg)

    parameters = Parameters()
    built._default_name = f"{particle} particle in {reservoir}"
    T = parameters("Reference temperature [K]", "Temperature of the model")

    # The particle: one occupancy along the radius, and a uniform potential
    laws = model.laws(particle)
    (species,) = laws.unknowns.compositions
    moved_by = [law for law in laws.laws.transport if species in law.species]
    if not isinstance(moved_by[0], LatticeDiffusion):
        raise not_built(f"{moved_by[0]} of phase {particle.name!r} in a sphere")
    mixing = mixing_function(laws, parameters, T)
    c_max = site_concentration(particle, parameters)
    Particle = title(particle.name)
    domain = Domain.particle(representation.sphere.name, "r")
    y = constitutive.occupancy(f"{Particle} occupancy of {species}", mixing, domain)
    y_surface = pybamm.surf(y)
    diffusion = lattice_diffusion(laws, mixing, y, T, parameters)
    voltage = parameters.of_time(
        "Voltage function [V]",
        f"Electric potential of {particle} against {reservoir}, a number or a "
        "function of time",
    )

    # The reservoir: its composition and its potential are given
    reservoir_laws = model.laws(reservoir)
    reservoir_mixing = mixing_function(reservoir_laws, parameters, T)
    y_reservoir = initial_occupancy(reservoir_laws, parameters)

    potentials = {particle: voltage, reservoir: pybamm.Scalar(0)}
    occupancies = {particle: y_surface, reservoir: y_reservoir}
    (reservoir_species,) = reservoir_laws.unknowns.compositions
    concentrations = {
        particle: (species, c_max * y_surface),
        reservoir: (
            reservoir_species,
            site_concentration(reservoir, parameters) * y_reservoir,
        ),
    }
    mixings = {particle: (laws, mixing), reservoir: (reservoir_laws, reservoir_mixing)}

    # The reactions on the surface
    outward_flux = pybamm.Scalar(0)
    # the species that balances the charge is supplied by the circuit
    balanced_by_circuit = {
        fixed for fixed, law in laws.unknowns.fixed if isinstance(law, Charge)
    }
    for reaction in model.reactions:
        if set(reaction.phases) != {particle, reservoir}:
            raise not_built(
                f"Reaction {reaction.name!r}, which is not between "
                f"{particle.name!r} and {reservoir.name!r},"
            )
        built.placements[reaction] = f"on the surface of {representation.sphere}"
        for constituent, nu in reaction.stoichiometry.items():
            fixed = constituent.species not in (species, *balanced_by_circuit)
            if constituent.phase == particle and fixed and nu != 0:
                raise not_built(
                    f"Reaction {reaction.name!r}, which makes or uses "
                    f"{constituent}, a species that does not move,"
                )
        activities = {
            constituent: log_activity(
                constituent, *mixings[constituent.phase], occupancies[constituent.phase]
            )
            for constituent in reaction.stoichiometry
        }
        at_surface = interface(
            model.laws(reaction), activities, potentials, concentrations, T, parameters
        )
        outward_flux = outward_flux - at_surface.production(particle[species])
        Name = title(reaction.name)
        built.variables |= {
            f"{Name} current density [A.m-2]": at_surface.current_density,
            f"{Name} rate [mol.m-2.s-1]": at_surface.rate,
            f"{Name} overpotential [V]": at_surface.overpotential,
            f"{Name} equilibrium potential [V]": at_surface.equilibrium_potential,
        }

    # The balance of the species, with the reactions as its surface condition.
    # The balance of the layers below is written for a phase with one mobile
    # species and a scale, which is what this phase is in a sphere.
    reduced = ReducedPhase(
        particle.name, particle.species, mobile=species, scale=Scale.MICRO
    )
    balance = Balance(
        reduced,
        domain,
        y,
        diffusion.gradient_coefficient(y),
        site_concentration=c_max,
        exchanges=[Exchange(outward_flux)],
    )
    built.rhs = {y: balance.rhs}
    built.boundary_conditions = {y: balance.boundary_conditions}
    built.initial_conditions = {y: initial_occupancy(laws, parameters)}
    occupancy = f"{Particle} occupancy of {species}"
    built.events = [
        *constitutive.bound_events(occupancy, y, mixing),
        *constitutive.bound_events(f"surface {occupancy}", y_surface, mixing),
    ]
    built.variables |= {
        occupancy: y,
        f"{Particle} surface occupancy of {species}": y_surface,
        f"{Particle} mean occupancy of {species}": balance.density / c_max,
        f"{Particle} concentration of {species} [mol.m-3]": c_max * y,
        f"{Particle} electrostatic potential [V]": voltage,
        f"{title(reservoir.name)} electrostatic potential [V]": potentials[reservoir],
        "Voltage [V]": voltage,
        "Time [s]": pybamm.t,
    }

    radius = parameters(
        f"{title(representation.sphere.name)} radius [m]",
        f"Radius of the sphere that represents {representation.sphere}",
    )
    built._geometry = domain.geometry(0, radius)
    built._var_pts = {domain.coordinate: POINTS}
    built.parameter_descriptions = parameters.descriptions
