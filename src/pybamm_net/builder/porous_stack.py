"""The model of porous layers stacked between two current collectors: a cell."""

from dataclasses import dataclass
from typing import Any

import pybamm

from .. import constitutive
from ..definition import (
    Charge,
    Conduction,
    Definition,
    LatticeDiffusion,
    Phase,
    Reaction,
    ResolvedPhase,
    TwoCarrierTransport,
)
from ..geometry import Domain, Scale, sphere_specific_area
from ..species import Balance, ChargeBalance, Conservation, Exchange
from ..species.declarations import Phase as ReducedPhase
from .parameters import Parameters, title
from .physics import (
    equilibrium,
    initial_occupancy,
    interface,
    lattice_diffusion,
    log_activity,
    mixing_function,
    not_built,
    site_concentration,
)

#: Points along a layer with particles, along one without, and along the
#: radius of a particle, by default.
POINTS_ELECTRODE, POINTS_SEPARATOR, POINTS_RADIUS = 20, 10, 20


def coordinate(prefix: str, name: str) -> str:
    """Name of the coordinate of a layer or of a region: PyBaMM tells the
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
    specific_area: Any

    @property
    def y_surface(self):
        return pybamm.surf(self.y)


def _phase_in(definition: Definition, region, role: str) -> Phase:
    for phase in definition.phases:
        if phase.region == region:
            return phase
    msg = f"The model has no phase in region {region.name!r}, {role}"
    raise ValueError(msg)


def _moved_by(laws: ResolvedPhase, species, kind):
    """The law of the given kind that moves a species of a phase."""
    for law in laws.laws.transport:
        if isinstance(law, kind) and species in law.species:
            return law
    return None


def _reduced(laws: ResolvedPhase, species, **scales) -> ReducedPhase:
    """The phase as the balances of the layers below take it: with one mobile
    species and the scales on which it and the charge move."""
    balancing = ()
    if species.charge != 0:
        balancing = tuple(
            fixed for fixed, law in laws.unknowns.fixed if isinstance(law, Charge)
        )
    phase = laws.phase
    return ReducedPhase(
        phase.name, phase.species, mobile=species, neutralised_by=balancing, **scales
    )


def build_porous_stack(built) -> None:
    """Write the equations of ``built``, a :class:`~pybamm_net.Model` whose
    representation is a stack of porous layers.

    * In the particles of each layer, the balance of the species whose
      occupancy is the unknown is solved along the radius, at every point of
      the layer, with the reactions as its condition on the surface.
    * In each layer with particles, the balance of the charge of their phase
      is solved for its potential, with the reactions as its source.
    * In the pores, the balances of the species and of the charge are solved
      along the whole stack for the occupancy and the potential, with the
      reactions as their sources where there are particles.
    * The terminals close the balances of charge at the two ends of the stack.
    """
    definition, stack = built.definition, built.representation
    parameters = Parameters()
    conservation = Conservation()
    T = parameters("Reference temperature [K]", "Temperature of the model")
    rule = _effective_rule(stack, parameters)

    # Who is where ---------------------------------------------------------------------
    pore = _phase_in(definition, stack.pores, "the pores")
    layers = [Domain(name, coordinate("x", name)) for name in stack.layers]
    cell = Domain.union(stack.pores.name, "x", *layers)
    placed = {pore}
    for region in stack.spheres:
        placed.add(_phase_in(definition, region, "which are spheres"))
    others = [phase.name for phase in definition.phases if phase not in placed]
    if others:
        msg = f"PorousStack has no place for the phases {others}"
        raise ValueError(msg)
    if definition.terminals is None:
        msg = (
            "A PorousStack needs terminals, such as terminals=(graphite[e], "
            "nmc[e]): the species through which the current enters and leaves"
        )
        raise ValueError(msg)
    built._default_name = " | ".join(
        str(_phase_in(definition, region, "")) if region else name
        for name, region in ((name, stack.region_in(name)) for name in stack.layers)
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
    of_composition = {
        f"{Pore} concentration of {ion} [mol.m-3]": c_e * y_e,
        "Temperature [K]": T,
    }
    closure = constitutive.TwoCarrierTransport(
        mixing_e,
        c_e,
        D=parameters.function(
            f"{Pore} reference diffusivity [m2.s-1]",
            f"Chemical diffusivity D of {transport.first} and {transport.second} "
            f"in {pore}, without the thermodynamic factor",
            of_composition,
        ),
        lambda_=parameters.function(
            f"Charge mobility in {pore} [m2.V-1.s-1]",
            f"Charge mobility lambda of {pore}: its conductivity is F lambda "
            f"times the concentration of {transport.first}",
            of_composition,
        ),
        t_plus=parameters(
            f"Transference number of {transport.first} in {pore}",
            f"Fraction of the current in {pore} that {transport.first} carries, "
            "without gradients of composition",
        ),
        T=T,
    )
    y_e_layers = dict(zip(stack.layers, y_e.children, strict=True))
    phi_e_layers = dict(zip(stack.layers, phi_e.children, strict=True))

    # The particles of each layer ---------------------------------------------------
    solids: dict[Phase, _Solid] = {}
    for index, (name, layer) in enumerate(zip(stack.layers, layers, strict=True)):
        region = stack.region_in(name)
        if region is None:
            continue
        phase = _phase_in(definition, region, "which are spheres")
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
        if carrier not in stack.uniform_in_particle:
            raise not_built(
                f"A potential of {carrier} that varies within each particle of "
                f"{phase.name!r} (give {carrier} in uniform_in_particle for one "
                "that only varies along the stack)"
            )
        mixing = mixing_function(laws, parameters, T)
        particle = Domain.particle(region.name, coordinate("r", region.name), layer)
        Layer = title(name)
        volume_fraction = parameters(
            f"{Layer} active material volume fraction",
            f"Fraction of the volume of the {name} that {region} fill",
        )
        radius = parameters(
            f"{title(region.name)} radius [m]",
            f"Radius of the spheres that represent {region}",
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
            specific_area=sphere_specific_area(volume_fraction, radius),
        )
        built._geometry |= particle.geometry(0, radius)
        built._var_pts[particle.coordinate] = POINTS_RADIUS

    # The reactions, on the surface of the particles --------------------------------
    zero = pybamm.Scalar(0)
    out_of_particle = dict.fromkeys(solids, zero)  # of the guest [mol.m-2.s-1]
    out_of_solid = dict.fromkeys(solids, zero)  # current [A.m-2]
    ions_out_of_pore = dict.fromkeys(solids, zero)  # [mol.m-2.s-1]
    current_out_of_pore = dict.fromkeys(solids, zero)  # [A.m-2]
    current_density = dict.fromkeys(solids, zero)  # from the particles [A.m-2]
    for reaction in definition.reactions:
        solid = _solid_of(reaction, solids, pore)
        _check_species(reaction, solid, pore, ion)
        phase, name = solid.phase, stack.layers[solid.index]
        occupancies = {phase: solid.y_surface, pore: y_e_layers[name]}
        mixings = {phase: (solid.laws, solid.mixing), pore: (pore_laws, mixing_e)}
        activities = {
            constituent: log_activity(
                constituent, *mixings[constituent.phase], occupancies[constituent.phase]
            )
            for constituent in reaction.stoichiometry
        }
        potentials = {phase: solid.phi, pore: phi_e_layers[name]}
        concentrations = {
            phase: (solid.guest, solid.site_concentration * solid.y_surface),
            pore: (ion, c_e * y_e_layers[name]),
        }
        at_surface = interface(
            definition.laws(reaction),
            activities,
            potentials,
            concentrations,
            T,
            parameters,
        )
        out_of_particle[phase] -= at_surface.production(phase[solid.guest])
        out_of_solid[phase] += at_surface.current_out_of(phase)
        ions_out_of_pore[phase] -= at_surface.production(pore[ion])
        current_out_of_pore[phase] += at_surface.current_out_of(pore)
        current_density[phase] += at_surface.current_out_of(phase)
        Name = title(reaction.name)
        built.variables |= {
            f"{Name} current density [A.m-2]": at_surface.current_density,
            f"{Name} rate [mol.m-2.s-1]": at_surface.rate,
            f"{Name} overpotential [V]": at_surface.overpotential,
            f"{Name} equilibrium potential [V]": at_surface.equilibrium_potential,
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
        reduced = _reduced(
            solid.laws, solid.guest, scale=Scale.MICRO, charge_scale=Scale.MACRO
        )
        conservation.add(
            Balance(
                reduced,
                solid.particle,
                solid.y,
                diffusion.gradient_coefficient(solid.y),
                site_concentration=solid.site_concentration,
                volume_fraction=solid.volume_fraction,
                exchanges=[Exchange(out_of_particle[phase])],
            )
        )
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
                reduced,
                solid.layer,
                solid.phi,
                conductivity,
                exchanges=[Exchange(out_of_solid[phase], solid.specific_area)],
                **ends,
            )
        )
        built.variables[f"{title(phase.name)} current density [A.m-2]"] = (
            balance.current
        )

    porosities = [
        parameters(
            f"{title(name)} porosity",
            f"Fraction of the volume of the {name} that {pore} fills",
        )
        for name in stack.layers
    ]
    porosity = cell.piecewise(*porosities)
    efficiency = cell.piecewise(
        *(
            rule(name, pore)(eps)
            for name, eps in zip(stack.layers, porosities, strict=True)
        )
    )

    def along_the_stack(values: dict, attribute: str | None = None):
        """A field on the stack from its values in the layers with particles,
        and zero in the others."""
        by_layer = {
            solid.index: (solid, values[phase]) for phase, solid in solids.items()
        }
        pieces = []
        for index in range(len(layers)):
            if index not in by_layer:
                pieces.append(0)
            elif attribute is None:
                pieces.append(by_layer[index][1])
            else:
                pieces.append(getattr(by_layer[index][0], attribute))
        return cell.piecewise(*pieces)

    specific_area = along_the_stack(out_of_solid, "specific_area")
    i_e = closure.current(y_e, phi_e, efficiency)
    reduced_pore = _reduced(pore_laws, ion)
    conservation.add(
        Balance(
            reduced_pore,
            cell,
            y_e,
            closure.gradient_coefficient(y_e, efficiency),
            site_concentration=c_e,
            volume_fraction=porosity,
            exchanges=[Exchange(along_the_stack(ions_out_of_pore), specific_area)],
            drift=closure.drift(i_e),
        )
    )
    conservation.add_charge(
        ChargeBalance(
            reduced_pore,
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
        phase: initial_occupancy(solid.laws, parameters)
        for phase, solid in solids.items()
    }
    phi_initial = _potentials_at_rest(
        definition,
        {pore: (pore_laws, mixing_e, y_e_initial)}
        | {
            phase: (solid.laws, solid.mixing, y_initial[phase])
            for phase, solid in solids.items()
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
        f"Total {ion} in {pore} [mol]": conservation.total(reduced_pore) * area,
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
                _reduced(solid.laws, solid.guest, scale=Scale.MICRO), solid.particle
            ].amount
            * area,
        }

    # Geometry -------------------------------------------------------------------------
    start = zero
    for name, layer in zip(stack.layers, layers, strict=True):
        thickness = parameters(
            f"{title(name)} thickness [m]", f"Thickness of the {name}"
        )
        built._geometry |= layer.geometry(start, start + thickness)
        with_particles = stack.region_in(name) is not None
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


def _solid_of(reaction: Reaction, solids: dict, pore: Phase) -> _Solid:
    """The particles on whose surface a reaction takes place."""
    phases = set(reaction.phases)
    if len(phases) == 2 and pore in phases:
        (other,) = phases - {pore}
        if other in solids:
            return solids[other]
    raise not_built(
        f"Reaction {reaction.name!r}, which is not between the phase of some "
        f"spheres and {pore.name!r},"
    )


def _check_species(reaction: Reaction, solid: _Solid, pore: Phase, ion) -> None:
    """A reaction may make and use the species that have a balance, and the
    one that the circuit supplies."""
    balanced = {solid.phase[solid.guest], solid.phase[solid.carrier], pore[ion]}
    for constituent, nu in reaction.stoichiometry.items():
        if constituent not in balanced and nu != 0:
            raise not_built(
                f"Reaction {reaction.name!r}, which makes or uses {constituent}, a "
                "species without a balance of its own,"
            )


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
    for reaction in definition.reactions:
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
