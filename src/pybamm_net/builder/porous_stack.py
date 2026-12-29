"""The model of porous layers stacked between two current collectors: a cell."""

from dataclasses import dataclass, field
from typing import Any

import pybamm

from .. import constitutive
from ..constitutive.thermodynamics import F
from ..definition import (
    CahnHilliard,
    Conduction,
    ForwardOnly,
    Immobile,
    LatticeDiffusion,
    Phase,
    Reaction,
    ResolvedPhase,
    TwoCarrierTransport,
)
from ..definition import Equilibrium as AtEquilibrium
from ..geometry import Domain, Shell, sphere_specific_area
from ..species import Balance, ChargeBalance, Conservation, Exchange, PotentialBalance
from .parameters import Parameters, title
from .physics import (
    check_scales,
    equilibrium,
    gradient_energy,
    initial_occupancy,
    interface,
    lattice_diffusion,
    log_activity,
    mixing_function,
    molar_volume,
    not_built,
    site_concentration,
    two_carrier_transport,
)

#: Points along a layer with particles, along one without, along the radius
#: of a particle and across a shell, by default.
POINTS_ELECTRODE, POINTS_SEPARATOR, POINTS_RADIUS, POINTS_SHELL = 20, 10, 20, 10
#: Points along the radius of a particle that separates into two phases, by
#: default: it has an interface to resolve.
POINTS_RADIUS_INTERFACE = 40


def coordinate(prefix: str, name: str) -> str:
    """Name of the coordinate of a layer or of a phase: PyBaMM tells the
    coordinates of a mesh apart by their names."""
    return f"{prefix}_{name.replace(' ', '_')}"


@dataclass
class _Solid:
    """The phase of the particles of a layer, as it is built."""

    phase: Phase
    laws: ResolvedPhase
    layer: Domain
    particle: Domain
    index: int
    guest: Any
    carrier: Any
    mixing: constitutive.MixingFunction
    site_concentration: Any
    y: pybamm.Symbol
    phi: pybamm.Symbol
    volume_fraction: Any
    radius: Any
    specific_area: Any
    shell: "_Shell | None" = None
    #: The gradient energy of the phase and the chemical potential of the
    #: guest, in units of R T, which is then an unknown along the radius.
    energy: constitutive.GradientEnergy | None = None
    mu: pybamm.Symbol | None = None

    @property
    def y_surface(self):
        if self.energy is not None:
            # the occupancy has no gradient at the surface
            return constitutive.flat_boundary_value(self.y)
        return pybamm.surf(self.y)

    @property
    def mu_surface(self):
        """What a reaction on the surface takes for the chemical potential of
        the guest, where that is not the mixing function at the occupancy."""
        return None if self.mu is None else pybamm.surf(self.mu)


@dataclass
class _Shell:
    """The phase of the shells on the particles of a layer, as it is built.

    The unknowns are the occupancy of its first carrier and its potential, on
    the coordinate across the shell, and its thickness, along the layer. The
    potential that is solved for is the reduced one, with the diffusion
    potential added: the current is then the conductivity times its gradient.

    What the reactions on its two faces give is gathered here, per unit area
    of the face: the first carrier and the current that leave the shell
    through it, and on the outer face the rate at which the shell thickens.
    """

    phase: Phase
    laws: ResolvedPhase
    solid: _Solid
    domain: Domain
    ion: Any
    partner: Any
    lattice: tuple
    mixing: constitutive.MixingFunction
    site_concentration: Any
    closure: constitutive.TwoCarrierTransport
    y: pybamm.Symbol
    psi: pybamm.Symbol
    thickness: pybamm.Symbol
    thickness_initial: Any
    #: Potential on the inner face [V]: that of the reaction which stays at
    #: equilibrium there, if there is one, and otherwise the unknown.
    phi_inner: Any = None
    #: The reaction that stays at equilibrium on the inner face, and where.
    at_rest: tuple | None = None
    ions_out: dict = field(default_factory=dict)
    current_out: dict = field(default_factory=dict)
    growth: list = field(default_factory=list)
    molar_volumes: dict = field(default_factory=dict)
    geometry: Shell | None = None
    #: Current density into the shell through its inner face [A.m-2].
    through_inner: Any = None

    def __post_init__(self):
        zero = pybamm.Scalar(0)
        self.ions_out = {"inner": zero, "outer": zero}
        self.current_out = {"inner": zero, "outer": zero}

    @property
    def y_inner(self):
        return pybamm.BoundaryValue(self.y, "left")

    @property
    def y_outer(self):
        return pybamm.BoundaryValue(self.y, "right")

    @property
    def phi(self):
        return self.psi - self.closure.diffusion_potential(self.y)

    @property
    def phi_outer(self):
        return pybamm.BoundaryValue(
            self.psi, "right"
        ) - self.closure.diffusion_potential(self.y_outer)

    def face(self, side: str):
        """The occupancy and the potential on a face."""
        if side == "inner":
            return self.y_inner, self.phi_inner
        return self.y_outer, self.phi_outer


def _moved_by(laws: ResolvedPhase, species, kind):
    """The law of the given kind that moves a species of a phase."""
    for law in laws.laws.transport:
        if isinstance(law, kind) and species in law.species:
            return law
    return None


def build_porous_stack(built) -> None:
    """Write the equations of ``built``, a :class:`~pybamm_net.Model` whose
    representation is a stack of porous layers.

    * In the particles of each layer, the balance of the species whose
      occupancy is the unknown is solved along the radius, at every point of
      the layer, with the reactions as its condition on the surface. Where
      the law of mixing of the particles has a gradient energy
      (CahnHilliard), the chemical potential of that species is an unknown
      along the radius too, the balance runs along its gradient, and the
      reactions take its value at the surface.
    * In each layer with particles, the balance of the charge of their phase
      is solved for its potential, with the reactions as its source.
    * In the pores, the balances of the species and of the charge are solved
      along the whole stack for the occupancy and the potential, with the
      reactions as their sources where there are particles.
    * In the shells on the particles of a layer, the balances of the species
      and of the charge are solved across the shell, at every point of the
      layer, with the reactions as their conditions on its two faces. A
      reaction that stays at equilibrium on the inner face gives the potential
      there. The thickness of the shell is solved for too.
    * The terminals close the balances of charge at the two ends of the stack.

    Volume. Each phase fills a fraction of each layer. That of a shell changes
    when a reaction on its outer face makes or uses a species that carries its
    volume, by the molar volume of the species for each mole; which species
    those are is said by the mixing law of the phase. Its reactions conserve
    volume, so the phase of the pores loses what the shell gains.
    """
    definition = built.definition
    stack = built.shape = built.representation.resolve(definition.geometry)
    parameters = Parameters()
    conservation = Conservation()
    T = parameters("Reference temperature [K]", "Temperature of the model")
    rule = _effective_rule(stack, parameters)

    # Who is where ---------------------------------------------------------------------
    pore = stack.pores
    check_scales(definition, stack.resolution)
    for phase, how in stack.resolution.items():
        law = definition.laws(phase).laws.mixing
        if isinstance(law, CahnHilliard) and phase not in stack.spheres:
            raise not_built(
                f"{law} of phase {phase.name!r} in {type(how).__name__}, which "
                "are not spheres,"
            )
    layers = [Domain(name, coordinate("x", name)) for name in stack.layers]
    cell = Domain.union("stack", "x", *layers)
    if definition.terminals is None:
        msg = (
            "A stack of layers needs terminals, such as terminals=(graphite[e], "
            "nmc[e]): the species through which the current enters and leaves"
        )
        raise ValueError(msg)
    built._default_name = " | ".join(
        str(stack.spheres_in(name) or name) for name in stack.layers
    )

    # The phase of the pores: an occupancy and a potential along the stack --------
    pore_laws = definition.laws(pore)
    (ion,) = pore_laws.unknowns.compositions
    transport = _moved_by(pore_laws, ion, TwoCarrierTransport)
    if transport is None or transport.first != ion or ion.charge != 1:
        raise not_built(
            f"The transport of {ion} in phase {pore.name!r}, which is not "
            f"TwoCarrierTransport with {ion} as its first carrier and a charge "
            "of +1,"
        )
    Pore = title(pore.name)
    mixing_e = mixing_function(pore_laws, parameters, T)
    c_e = site_concentration(pore, parameters)
    y_e = constitutive.occupancy(f"{pore.name} occupancy of {ion}", mixing_e, cell)
    phi_e = cell.variable(f"{pore.name} electrostatic potential [V]")
    closure = two_carrier_transport(pore_laws, transport, mixing_e, y_e, T, parameters)
    y_e_layers = dict(zip(stack.layers, y_e.children, strict=True))
    phi_e_layers = dict(zip(stack.layers, phi_e.children, strict=True))

    # The particles of each layer ---------------------------------------------------
    solids: dict[Phase, _Solid] = {}
    for index, (name, layer) in enumerate(zip(stack.layers, layers, strict=True)):
        phase = stack.spheres_in(name)
        if phase is None:
            continue
        particles = f"{phase.name} particle"
        laws = definition.laws(phase)
        (guest,) = laws.unknowns.compositions
        if _moved_by(laws, guest, LatticeDiffusion) is None:
            raise not_built(
                f"The transport of {guest} in phase {phase.name!r} in a sphere, "
                "which is not LatticeDiffusion,"
            )
        conductions = [
            law for law in laws.laws.transport if isinstance(law, Conduction)
        ]
        if len(conductions) != 1:
            raise not_built(
                f"Phase {phase.name!r} in spheres, without one species that it "
                "conducts,"
            )
        carrier = conductions[0].carrier
        mixing = mixing_function(laws, parameters, T)
        energy = gradient_energy(laws, mixing, parameters)
        particle = Domain.particle(particles, coordinate("r", particles), layer)
        Layer = title(name)
        volume_fraction = parameters(
            f"{Layer} active material volume fraction",
            f"Fraction of the volume of the {name} that {phase} fills",
        )
        radius = parameters(
            f"{title(particles)} radius [m]",
            f"Radius of the spheres as which {phase} is resolved",
        )
        solids[phase] = _Solid(
            phase=phase,
            laws=laws,
            layer=layer,
            particle=particle,
            index=index,
            guest=guest,
            carrier=carrier,
            mixing=mixing,
            site_concentration=site_concentration(phase, parameters),
            y=constitutive.occupancy(
                f"{title(phase.name)} occupancy of {guest}", mixing, particle
            ),
            phi=layer.variable(f"{title(phase.name)} electrostatic potential [V]"),
            volume_fraction=volume_fraction,
            radius=radius,
            specific_area=sphere_specific_area(volume_fraction, radius),
            energy=energy,
        )
        if energy is not None:
            solids[phase].mu = particle.variable(
                f"{title(phase.name)} dimensionless chemical potential of {guest} [-]"
            )
        built._geometry |= particle.geometry(0, radius)
        built._var_pts[particle.coordinate] = (
            POINTS_RADIUS if energy is None else POINTS_RADIUS_INTERFACE
        )

    # The shells on the particles ---------------------------------------------------
    shells: dict[Phase, _Shell] = {}
    for phase, on in stack.shells.items():
        solid = solids[on]
        if solid.energy is not None:
            raise not_built(
                f"Phase {on.name!r} with {solid.laws.laws.mixing} under the "
                f"shells of phase {phase.name!r}"
            )
        shells[phase] = solid.shell = _shell(
            definition.laws(phase), solid, parameters, T
        )

    # What a reaction may make and use: the species with a balance, those that
    # the balance of charge accounts for, those that a shell is made of and
    # the one that fills the pores
    roles = {pore[ion]: "balance", pore[pore_laws.laws.mixing.filler]: "filler"}
    for phase, solid in solids.items():
        roles |= {phase[solid.guest]: "balance", phase[solid.carrier]: "charge"}
    for phase, shell in shells.items():
        roles |= {phase[shell.ion]: "balance", phase[shell.partner]: "charge"}
        roles |= {phase[species]: "volume" for species in shell.lattice}

    def at(reaction: Reaction, solid: _Solid, side: str) -> dict:
        """What a reaction sees of each of its phases where it takes place:
        the laws and the mixing function of the phase, its occupancy and its
        potential there, and the species of the occupancy with its
        concentration."""
        name, seen = stack.layers[solid.index], {}
        for phase in reaction.phases:
            if phase == pore:
                seen[phase] = (pore_laws, mixing_e, y_e_layers[name])
                seen[phase] += (phi_e_layers[name], ion, c_e)
            elif phase == solid.phase:
                seen[phase] = (solid.laws, solid.mixing, solid.y_surface)
                seen[phase] += (solid.phi, solid.guest, solid.site_concentration)
            else:
                shell = solid.shell
                seen[phase] = (shell.laws, shell.mixing, *shell.face(side))
                seen[phase] += (shell.ion, shell.site_concentration)
        return seen

    def activities(reaction: Reaction, seen: dict) -> dict:
        # of a phase with a gradient energy a reaction takes the chemical
        # potential at the surface, which is not that of its occupancy there
        potentials = {phase: solid.mu_surface for phase, solid in solids.items()}
        return {
            constituent: log_activity(
                constituent,
                *seen[constituent.phase][:3],
                potential=potentials.get(constituent.phase),
            )
            for constituent in reaction.stoichiometry
        }

    # The reactions that stay at equilibrium: they give a potential ------------------
    where = {
        reaction: _where(reaction, solids, pore) for reaction in definition.reactions
    }
    built.placements = {
        reaction: _placement(solid, side, pore)
        for reaction, (solid, side) in where.items()
    }
    for reaction, (solid, side) in where.items():
        resolved = definition.laws(reaction)
        if not isinstance(resolved.laws.kinetics, AtEquilibrium):
            continue
        shell = solid.shell
        used = [roles.get(c) for c, nu in reaction.stoichiometry.items() if nu != 0]
        if side != "inner" or shell.at_rest is not None or set(used) != {"charge"}:
            raise not_built(
                f"Reaction {reaction.name!r} at equilibrium, which is not the one "
                "reaction that moves charge alone between the particles and their "
                "shell,"
            )
        rest = equilibrium(
            resolved, activities(reaction, at(reaction, solid, side)), T, parameters
        )
        across = -rest.potential if rest.sink == shell.phase else rest.potential
        shell.phi_inner = solid.phi + across
        shell.at_rest = (reaction, rest)
    for shell in shells.values():
        if shell.phi_inner is None:
            shell.phi_inner = pybamm.BoundaryValue(
                shell.psi, "left"
            ) - shell.closure.diffusion_potential(shell.y_inner)

    # The reactions with a rate, where their two phases meet -------------------------
    zero = pybamm.Scalar(0)
    out_of_particle = dict.fromkeys(solids, zero)  # of the guest [mol.m-2.s-1]
    out_of_solid = dict.fromkeys(solids, zero)  # current [A.m-2]
    ions_out_of_pore = dict.fromkeys(solids, zero)  # [mol.m-2.s-1]
    current_out_of_pore = dict.fromkeys(solids, zero)  # [A.m-2]
    for reaction, (solid, side) in where.items():
        resolved = definition.laws(reaction)
        if isinstance(resolved.laws.kinetics, AtEquilibrium):
            continue
        phase, shell = solid.phase, solid.shell
        seen = at(reaction, solid, side)
        at_face = interface(
            resolved,
            activities(reaction, seen),
            {of: state[3] for of, state in seen.items()},
            {of: (state[4], state[5] * state[2]) for of, state in seen.items()},
            T,
            parameters,
        )
        for constituent, nu in reaction.stoichiometry.items():
            role, made = roles.get(constituent), at_face.production(constituent)
            if nu == 0 or role in ("charge", "filler"):
                continue
            if role == "balance" and constituent.phase == pore:
                ions_out_of_pore[phase] -= made
            elif role == "balance" and constituent.phase == phase:
                out_of_particle[phase] -= made
            elif role == "balance":
                shell.ions_out[side] -= made
            elif role == "volume" and side == "outer":
                volume = shell.molar_volumes.setdefault(
                    constituent.species,
                    molar_volume(shell.phase, constituent.species, parameters),
                )
                shell.growth.append(volume * made)
            else:
                raise not_built(
                    f"Reaction {reaction.name!r}, which makes or uses {constituent}"
                    + (
                        " on the inner face of its shell,"
                        if role == "volume"
                        else ", which has no balance of its own,"
                    )
                )
        for of in reaction.phases:
            leaving = at_face.current_out_of(of)
            if of == pore:
                current_out_of_pore[phase] += leaving
            elif of == phase:
                out_of_solid[phase] += leaving
            else:
                shell.current_out[side] += leaving
        Name = title(reaction.name)
        built.variables |= {
            f"{Name} current density [A.m-2]": at_face.current_density,
            f"{Name} rate [mol.m-2.s-1]": at_face.rate,
            f"{Name} overpotential [V]": at_face.overpotential,
            f"{Name} equilibrium potential [V]": at_face.equilibrium_potential,
        }

    # The shells, once their reactions are known --------------------------------------
    # From each particle: the current that leaves its phase, per unit area of
    # the particle, and the area on which its layer meets the pores
    current_density = dict(out_of_solid)
    leaves_solid = {
        phase: Exchange(out_of_solid[phase], solid.specific_area)
        for phase, solid in solids.items()
    }
    pore_area = {phase: solid.specific_area for phase, solid in solids.items()}
    for shell in shells.values():
        solid, phase = shell.solid, shell.solid.phase
        geometry = shell.geometry = Shell(
            shell.domain,
            solid.radius,
            shell.thickness,
            thickness_rate=_sum(shell.growth),
            specific_area=solid.specific_area,
        )
        pore_area[phase] = geometry.outer_specific_area
        if shell.at_rest is None:
            shell.through_inner = -shell.current_out["inner"]
            continue
        # The shell stores no charge: what leaves its outer face entered
        # through its inner one, and the reaction at equilibrium there
        # carries what the others do not
        leaving = shell.current_out["outer"]
        shell.through_inner = geometry.outer_area_ratio * leaving
        leaves_solid[phase] = Exchange(leaving, geometry.outer_specific_area)
        current_density[phase] = shell.through_inner
        reaction, rest = shell.at_rest
        share = float(-reaction.charge_into(phase) / rest.charge)
        carried = (shell.through_inner - out_of_solid[phase]) / share
        Name = title(reaction.name)
        built.variables |= {
            f"{Name} current density [A.m-2]": carried,
            f"{Name} rate [mol.m-2.s-1]": carried / (rest.charge * F),
            f"{Name} equilibrium potential [V]": rest.potential,
        }

    # The circuit ----------------------------------------------------------------------
    current = parameters.of_time(
        "Current function [A]",
        "Current that leaves through the second terminal, a number or a "
        "function of time; an experiment sets it",
    )
    area = (
        parameters("Electrode width [m]", "Width of the stack")
        * parameters("Electrode height [m]", "Height of the stack")
        * parameters(
            "Number of electrodes connected in parallel to make a cell",
            "Number of stacks that share the current",
        )
    )
    applied = current / area  # [A.m-2]
    first, second = (
        _terminal(terminal, solids, len(layers)) for terminal in definition.terminals
    )
    if first[0] is second[0]:
        msg = "The two terminals are at the same end of the stack"
        raise ValueError(msg)

    # The balances ---------------------------------------------------------------------
    for phase, solid in solids.items():
        Layer = title(solid.layer.name)
        diffusion = lattice_diffusion(solid.laws, solid.mixing, solid.y, T, parameters)
        common = {
            "site_concentration": solid.site_concentration,
            "volume_fraction": solid.volume_fraction,
            "exchanges": [Exchange(out_of_particle[phase])],
        }
        if solid.energy is None:
            balance = Balance(
                phase.name,
                solid.particle,
                solid.y,
                diffusion.gradient_coefficient(solid.y),
                **common,
            )
        else:
            # the flux runs along the gradient of the chemical potential, which
            # is an unknown: along that of the occupancy it would run backwards
            # between the two phases
            balance = PotentialBalance(
                phase.name,
                solid.particle,
                solid.y,
                diffusion.mobility(solid.y),
                potential=solid.mu,
                potential_law=solid.energy.chemical_potential(solid.y),
                **common,
            )
        conservation.add(balance)
        conductivity = parameters(
            f"{title(phase.name)} conductivity [S.m-1]",
            f"Conductivity of {phase} for {solid.carrier}",
        ) * rule(solid.layer.name, phase)(solid.volume_fraction)
        ends = {}
        if solid is first[0]:
            ends["boundary_potentials"] = {first[1]: zero}
        if solid is second[0]:
            ends["boundary_currents"] = {second[1]: applied}
        balance = conservation.add_charge(
            ChargeBalance(
                phase.name,
                solid.layer,
                solid.phi,
                conductivity,
                exchanges=[leaves_solid[phase]],
                **ends,
            )
        )
        built.variables[f"{title(phase.name)} current density [A.m-2]"] = (
            balance.current
        )

    for phase, shell in shells.items():
        geometry, transport = shell.geometry, shell.closure
        inner = {}
        if shell.at_rest is None:
            inner["exchanges"] = [Exchange(shell.current_out["inner"], side="left")]
        else:
            inner["boundary_potentials"] = {
                "left": shell.phi_inner + transport.diffusion_potential(shell.y_inner)
            }
            inner["exchanges"] = []
        inner["exchanges"].append(Exchange(shell.current_out["outer"], side="right"))
        balance = conservation.add_charge(
            ChargeBalance(
                phase.name,
                geometry,
                shell.psi,
                transport.conductivity(shell.y),
                # the conductivity falls where the shell runs out of carriers
                resistive=True,
                **inner,
            )
        )
        conservation.add(
            Balance(
                phase.name,
                geometry,
                shell.y,
                transport.gradient_coefficient(shell.y),
                site_concentration=shell.site_concentration,
                exchanges=[
                    Exchange(shell.ions_out["inner"], side="left"),
                    Exchange(shell.ions_out["outer"], side="right"),
                ],
                # Migration carries most of the flux. The shell stores no
                # charge, so it has no divergence and enters through the faces
                # alone; its divergence taken numerically would be the residual
                # of the balance of charge, which swamps the diffusion.
                boundary_drifts={
                    "left": -transport.drift(shell.through_inner),
                    "right": transport.drift(shell.current_out["outer"]),
                },
            )
        )
        built.variables[f"{title(phase.name)} current density [A.m-2]"] = (
            balance.current
        )

    # Volume: the pores have what they had at first, less what the shells of
    # the layer have gained since
    porosities, porosity_rates = [], []
    for name in stack.layers:
        fraction = parameters(
            f"{title(name)} porosity",
            f"Fraction of the volume of the {name} that {pore} fills"
            + (
                f", with {stack.shell_on(stack.spheres_in(name))} at its initial "
                "thickness"
                if stack.spheres_in(name) in stack.shells.values()
                else ""
            ),
        )
        rate = 0
        for shell in shells.values():
            if stack.layers[shell.solid.index] == name:
                geometry = shell.geometry
                fraction = fraction - geometry.volume_fraction_gained(
                    shell.thickness_initial
                )
                rate = rate - geometry.volume_fraction_rate
        porosities.append(fraction)
        porosity_rates.append(rate)
    porosity = cell.piecewise(*porosities)
    grows = any(shell.geometry.grows for shell in shells.values())
    efficiency = cell.piecewise(
        *(
            rule(name, pore)(eps)
            for name, eps in zip(stack.layers, porosities, strict=True)
        )
    )

    def along_the_stack(values: dict):
        """A field on the stack from its values in the layers with particles,
        and zero in the others."""
        by_layer = {solid.index: values[phase] for phase, solid in solids.items()}
        return cell.piecewise(*(by_layer.get(index, 0) for index in range(len(layers))))

    specific_area = along_the_stack(pore_area)
    i_e = closure.current(y_e, phi_e, efficiency)
    conservation.add(
        Balance(
            pore.name,
            cell,
            y_e,
            closure.gradient_coefficient(y_e, efficiency),
            site_concentration=c_e,
            volume_fraction=porosity,
            # what the pores lose in volume, their species gain in concentration
            volume_fraction_rate=cell.piecewise(*porosity_rates) if grows else None,
            exchanges=[Exchange(along_the_stack(ions_out_of_pore), specific_area)],
            drift=closure.drift(i_e),
        )
    )
    conservation.add_charge(
        ChargeBalance(
            pore.name,
            cell,
            phi_e,
            closure.conductivity(y_e, efficiency),
            exchanges=[Exchange(along_the_stack(current_out_of_pore), specific_area)],
            drift=closure.diffusion_current(y_e, efficiency),
        )
    )

    # Initial conditions: every reaction at rest, from the reference ------------------
    y_e_initial = initial_occupancy(pore_laws, parameters)
    y_initial = {
        phase: initial_occupancy(of.laws, parameters)
        for phase, of in (solids | shells).items()
    }
    phi_initial = _potentials_at_rest(
        definition,
        {pore: (pore_laws, mixing_e, y_e_initial)}
        | {
            phase: (of.laws, of.mixing, y_initial[phase])
            for phase, of in (solids | shells).items()
        },
        first[0].phase,
        T,
        parameters,
    )

    Q = pybamm.Variable("Discharge capacity [A.h]")
    built.rhs = {**conservation.rhs, Q: current / 3600}
    built.algebraic = dict(conservation.algebraic)
    built.boundary_conditions = conservation.boundary_conditions
    built.initial_conditions = {
        y_e: y_e_initial,
        phi_e: phi_initial[pore],
        Q: zero,
        **{solid.y: y_initial[phase] for phase, solid in solids.items()},
        **{solid.phi: phi_initial[phase] for phase, solid in solids.items()},
        # a uniform particle has no gradients: the potential is the mixing function
        **{
            solid.mu: solid.mixing.f(y_initial[phase])
            for phase, solid in solids.items()
            if solid.mu is not None
        },
    }
    for phase, shell in shells.items():
        rate = shell.geometry.thickness_rate
        built.rhs[shell.thickness] = rate if shell.geometry.grows else zero
        built.initial_conditions |= {
            shell.thickness: shell.thickness_initial,
            shell.y: y_initial[phase],
            shell.psi: phi_initial[phase]
            + shell.closure.diffusion_potential(y_initial[phase]),
        }

    # Events ---------------------------------------------------------------------------
    voltage = pybamm.boundary_value(second[0].phi, second[1]) - pybamm.boundary_value(
        first[0].phi, first[1]
    )
    pore_occupancy = f"{Pore} occupancy of {ion}"
    built.events = [
        *constitutive.bound_events(pore_occupancy, y_e, mixing_e),
        pybamm.Event(
            "Minimum voltage [V]",
            voltage
            - parameters(
                "Lower voltage cut-off [V]", "Voltage below which a solve stops"
            ),
        ),
        pybamm.Event(
            "Maximum voltage [V]",
            parameters("Upper voltage cut-off [V]", "Voltage above which a solve stops")
            - voltage,
        ),
    ]

    # Variables ------------------------------------------------------------------------
    built.variables |= {
        "Time [s]": pybamm.t,
        "Time [h]": pybamm.t / 3600,
        **_circuit_variables(current, applied, voltage, parameters),
        "Discharge capacity [A.h]": Q,
        "x [m]": cell.spatial_variable,
        pore_occupancy: y_e,
        f"{Pore} concentration of {ion} [mol.m-3]": c_e * y_e,
        f"{Pore} electrostatic potential [V]": phi_e,
        f"{Pore} current density [A.m-2]": i_e,
        f"{Pore} volume fraction": porosity,
        "Interfacial current density [A.m-2]": along_the_stack(current_density),
        f"Total {ion} in {pore} [mol]": conservation.total(pore.name) * area,
    }
    for phase, solid in solids.items():
        Phase_ = title(phase.name)
        occupancy = f"{Phase_} occupancy of {solid.guest}"
        c_max = solid.site_concentration
        built.events += [
            *constitutive.bound_events(occupancy, solid.y, solid.mixing),
            *constitutive.bound_events(
                f"surface {occupancy}", solid.y_surface, solid.mixing
            ),
        ]
        built.variables |= {
            f"{solid.layer.coordinate} [m]": solid.layer.spatial_variable,
            f"{solid.particle.coordinate} [m]": solid.particle.spatial_variable,
            occupancy: solid.y,
            f"{Phase_} surface occupancy of {solid.guest}": solid.y_surface,
            f"{Phase_} concentration of {solid.guest} [mol.m-3]": c_max * solid.y,
            f"{Phase_} surface concentration of {solid.guest} [mol.m-3]": c_max
            * solid.y_surface,
            f"{Phase_} electrostatic potential [V]": solid.phi,
            f"Total {solid.guest} in {phase} [mol]": conservation[
                phase.name, solid.particle
            ].amount
            * area,
            f"{Phase_} volume fraction": pybamm.PrimaryBroadcast(
                solid.volume_fraction, solid.layer.name
            ),
        }
        if solid.mu is not None:
            potential = f"dimensionless chemical potential of {solid.guest} [-]"
            built.variables |= {
                f"{Phase_} {potential}": solid.mu,
                f"{Phase_} surface {potential}": solid.mu_surface,
            }
    for phase, shell in shells.items():
        geometry, layer = shell.geometry, shell.solid.layer
        Phase_ = title(phase.name)
        occupancy = f"occupancy of {shell.ion}"
        c_tot = shell.site_concentration
        built.events += [
            *constitutive.bound_events(f"{Phase_} {occupancy}", shell.y, shell.mixing),
            *constitutive.bound_events(
                f"{Phase_} inner-face {occupancy}", shell.y_inner, shell.mixing
            ),
            *constitutive.bound_events(
                f"{Phase_} outer-face {occupancy}", shell.y_outer, shell.mixing
            ),
        ]
        if geometry.grows:
            # the balance of the pores divides by their volume fraction
            built.events.append(
                constitutive.closure_event(
                    f"Minimum {pore.name} volume fraction in the {layer.name}",
                    porosities[shell.solid.index],
                )
            )
        built.variables |= {
            shell.domain.coordinate: geometry.xi,
            f"{Phase_} {occupancy}": shell.y,
            f"{Phase_} inner-face {occupancy}": shell.y_inner,
            f"{Phase_} outer-face {occupancy}": shell.y_outer,
            f"{Phase_} concentration of {shell.ion} [mol.m-3]": c_tot * shell.y,
            f"{Phase_} reduced potential [V]": shell.psi,
            f"{Phase_} electrostatic potential [V]": shell.phi,
            f"{Phase_} electrostatic potential at inner face [V]": shell.phi_inner,
            f"{Phase_} electrostatic potential at outer face [V]": shell.phi_outer,
            f"{Phase_} thickness [m]": shell.thickness,
            f"X-averaged {Phase_} thickness [m]": pybamm.x_average(shell.thickness),
            f"{Phase_} growth rate [m.s-1]": built.rhs[shell.thickness],
            f"{Phase_} outer-face specific area [m-1]": geometry.outer_specific_area,
            f"{Phase_} volume fraction": geometry.volume_fraction,
            f"Total {shell.ion} in {phase} [mol]": conservation[
                phase.name, shell.domain
            ].amount
            * area,
        }
        # what the shell is made of: its volume over the molar volume
        if len(shell.molar_volumes) == 1:
            ((species, volume),) = shell.molar_volumes.items()
            built.variables[f"Total {species} in {phase} [mol]"] = (
                pybamm.Integral(
                    geometry.volume_fraction / volume, layer.spatial_variable
                )
                * area
            )
        built._geometry |= geometry.geometry
        built._var_pts[shell.domain.coordinate] = POINTS_SHELL

    # Geometry -------------------------------------------------------------------------
    start = zero
    for name, layer in zip(stack.layers, layers, strict=True):
        thickness = parameters(
            f"{title(name)} thickness [m]", f"Thickness of the {name}"
        )
        built._geometry |= layer.geometry(start, start + thickness)
        with_particles = stack.spheres_in(name) is not None
        built._var_pts[layer.coordinate] = (
            POINTS_ELECTRODE if with_particles else POINTS_SEPARATOR
        )
        start = start + thickness
    built.parameter_descriptions = parameters.descriptions


def _effective_rule(stack, parameters: Parameters):
    """The rule of the stack as a function of a layer and a phase, that gives
    the rule of the constitutive layer for the volume fraction."""

    def rule(layer: str, phase: Phase):
        return constitutive.bruggeman(
            parameters(
                f"{title(layer)} Bruggeman coefficient ({phase})",
                f"Exponent b of the Bruggeman rule for {phase} in the {layer}: its "
                "transport properties are multiplied by its volume fraction to "
                "the power b",
            )
        )

    return rule


def _sum(terms: list):
    """The sum of the terms of a list, and 0.0 for an empty one."""
    total = 0.0
    for index, term in enumerate(terms):
        total = term if index == 0 else total + term
    return total


def _shell(laws: ResolvedPhase, solid: _Solid, parameters: Parameters, T) -> _Shell:
    """The unknowns of the phase of the shells on the particles of a layer."""
    phase = laws.phase
    (ion,) = laws.unknowns.compositions
    transport = _moved_by(laws, ion, TwoCarrierTransport)
    if (
        transport is None
        or transport.first != ion
        or ion.charge != 1
        or transport.medium is not None
    ):
        raise not_built(
            f"The transport of {ion} in phase {phase.name!r} in a shell, which is "
            f"not TwoCarrierTransport with {ion} as its first carrier, a charge of "
            "+1 and no medium,"
        )
    still = {law.fixed for law in laws.laws.transport if isinstance(law, Immobile)}
    lattice = tuple(s for s in laws.laws.mixing.carries_volume if s in still)
    if not lattice:
        raise not_built(
            f"Phase {phase.name!r} in a shell, without a species that carries its "
            "volume and does not move,"
        )
    Name, on = title(phase.name), solid.particle.name
    # PyBaMM takes a field of a layer onto the domains of its particles only,
    # which it knows by their names
    domain = Shell.coordinate_domain(
        f"{on} {phase.name}", coordinate("xi", phase.name), parent=solid.layer
    )
    mixing = mixing_function(laws, parameters, T)
    y = constitutive.occupancy(f"{Name} occupancy of {ion}", mixing, domain)
    thickness_initial = parameters(
        f"Initial {phase.name} thickness [m]",
        f"Thickness of the shells of {phase} on {solid.particle.name} at first",
    )
    return _Shell(
        phase=phase,
        laws=laws,
        solid=solid,
        domain=domain,
        ion=ion,
        partner=transport.second,
        lattice=lattice,
        mixing=mixing,
        site_concentration=site_concentration(phase, parameters),
        closure=two_carrier_transport(laws, transport, mixing, y, T, parameters),
        y=y,
        psi=domain.variable(f"{Name} reduced potential [V]"),
        # nanometres: without a scale the tolerances of the solver would not
        # see it
        thickness=solid.layer.variable(
            f"{title(phase.name)} thickness [m]", scale=thickness_initial
        ),
        thickness_initial=thickness_initial,
    )


def _where(reaction: Reaction, solids: dict, pore: Phase) -> tuple[_Solid, str]:
    """The particles at which a reaction takes place, and where on them: on
    their "surface", where they meet the pores, or on the "inner" or the
    "outer" face of their shell."""
    phases = set(reaction.phases)
    if len(phases) != 2:
        raise not_built(
            f"Reaction {reaction.name!r}, which is not between two phases: it is "
            f"among {', '.join(repr(phase.name) for phase in reaction.phases)},"
        )
    for solid in solids.values():
        shell = solid.shell
        if phases == {solid.phase, pore}:
            if shell is None:
                return solid, "surface"
            msg = (
                f"Reaction {reaction.name!r} is between {solid.phase.name!r} and "
                f"{pore.name!r}, which do not meet: {shell.phase.name!r} is "
                "between them"
            )
            raise ValueError(msg)
        if shell is not None and phases == {solid.phase, shell.phase}:
            return solid, "inner"
        if shell is not None and phases == {shell.phase, pore}:
            return solid, "outer"
    first, second = (phase.name for phase in reaction.phases)
    msg = (
        f"Reaction {reaction.name!r} is between {first!r} and {second!r}, which "
        "do not meet in the stack"
    )
    raise ValueError(msg)


def _placement(solid: _Solid, side: str, pore: Phase) -> str:
    """Where a reaction takes place, in words."""
    if side == "surface":
        return f"where {solid.phase} meets {pore}: the surface of its spheres"
    other = solid.phase if side == "inner" else pore
    return f"where {solid.shell.phase} meets {other}: the {side} face of its shells"


def _terminal(terminal, solids: dict, n_layers: int) -> tuple[_Solid, str]:
    """The particles that a terminal is connected to, and the end of the stack
    where it is."""
    solid = solids.get(terminal.phase)
    if solid is None or terminal.species != solid.carrier:
        msg = (
            f"Terminal {terminal} is not the species that the particles of a "
            "layer conduct"
        )
        raise ValueError(msg)
    if solid.index == 0:
        return solid, "left"
    if solid.index == n_layers - 1:
        return solid, "right"
    msg = f"Terminal {terminal} is in a layer that is not at an end of the stack"
    raise ValueError(msg)


def _potentials_at_rest(definition, phases: dict, reference: Phase, T, parameters):
    """The potential of each phase with every reaction at rest, for the
    occupancies given: zero in the reference, and from there across each
    reaction by its equilibrium potential."""
    potentials = {reference: pybamm.Scalar(0)}
    at_rest = []
    # A reaction that stays at equilibrium comes first: its potential holds
    # throughout. One that runs one way is at rest over a range of potentials,
    # and gives none.
    kinetics = {r: definition.laws(r).laws.kinetics for r in definition.reactions}
    ordered = [r for r in kinetics if isinstance(kinetics[r], AtEquilibrium)]
    ordered += [
        r for r in kinetics if not isinstance(kinetics[r], AtEquilibrium | ForwardOnly)
    ]
    for reaction in ordered:
        activities = {
            constituent: log_activity(
                constituent,
                phases[constituent.phase][0],
                phases[constituent.phase][1],
                phases[constituent.phase][2],
            )
            for constituent in reaction.stoichiometry
        }
        at_rest.append(
            equilibrium(definition.laws(reaction), activities, T, parameters)
        )
    found = True
    while found:
        found = False
        for rest in at_rest:
            if rest.source in potentials and rest.sink not in potentials:
                potentials[rest.sink] = potentials[rest.source] - rest.potential
                found = True
            elif rest.sink in potentials and rest.source not in potentials:
                potentials[rest.source] = potentials[rest.sink] + rest.potential
                found = True
    missing = [phase.name for phase in phases if phase not in potentials]
    if missing:
        msg = (
            f"No reaction connects the phases {missing} to {reference.name!r}, so "
            "their potentials at rest are not known"
        )
        raise ValueError(msg)
    return potentials


def _circuit_variables(current, applied, voltage, parameters: Parameters) -> dict:
    """The variables that PyBaMM's experiments read: their controls, their
    terminations and their summaries."""
    capacity = parameters(
        "Nominal cell capacity [A.h]", "Capacity that C-rates are taken from"
    )
    cells = parameters(
        "Number of cells connected in series to make a battery",
        "Number of cells in series",
    )
    return {
        "Current [A]": current,
        "Current variable [A]": current,
        "Current density [A.m-2]": applied,
        "C-rate": current / capacity,
        "Voltage [V]": voltage,
        "Voltage expression [V]": voltage,
        "Battery voltage [V]": voltage * cells,
        "Power [W]": voltage * current,
        "Resistance [Ohm]": voltage / current,
    }
