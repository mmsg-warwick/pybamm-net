"""The equations of the laws that a definition declares, from the constitutive
and reaction layers, with their parameters named."""

from dataclasses import dataclass
from typing import Any

import pybamm

from .. import constitutive
from ..constitutive.thermodynamics import F, R
from ..definition import (
    ButlerVolmer,
    CahnHilliard,
    Conduction,
    Constituent,
    ForwardOnly,
    LatticeDiffusion,
    LatticeGas,
    MeasuredMixing,
    Phase,
    Reaction,
    RedlichKister,
    ResolvedPhase,
    ResolvedReaction,
    SolvationMixture,
    Species,
    TwoCarrierTransport,
    VolumeConserving,
)
from ..reactions import butler_volmer, cathodic_gate
from ..representation import EffectiveMedium, Shells, Spheres
from .parameters import Parameters, title


def not_built(what: str) -> NotImplementedError:
    return NotImplementedError(f"{what} cannot be built yet")


def moving(resolved: ResolvedPhase) -> dict[Species, Any]:
    """The species of a phase that a transport law moves, each with its law.
    The medium that carriers move through and an immobile species are not
    among them."""
    moved = {}
    for law in resolved.laws.transport:
        if isinstance(law, LatticeDiffusion):
            moved[law.guest] = law
        elif isinstance(law, Conduction):
            moved[law.carrier] = law
        elif isinstance(law, TwoCarrierTransport):
            moved[law.first] = moved[law.second] = law
    return moved


#: The scale on which each law is built for each way of resolving a phase.
BUILT_SCALES = {
    (Spheres, LatticeDiffusion): ("micro",),
    (Spheres, Conduction): ("macro",),
    (Shells, TwoCarrierTransport): ("micro",),
    (EffectiveMedium, TwoCarrierTransport): ("macro",),
}


def check_scales(definition, resolution: dict) -> None:
    """Check that the scale on which every species moves is stated, for no
    species that does not move, and that it is one for which there are
    equations. Nothing about the scales is assumed."""
    for phase, how in resolution.items():
        moved = moving(definition.laws(phase))
        for species in (*how.micro, *how.macro):
            if species not in moved:
                msg = (
                    f"{how} gives a scale to {species} of phase {phase.name!r}, "
                    "which no transport law moves"
                )
                raise ValueError(msg)
        unstated = [str(species) for species in moved if not how.scales(species)]
        if unstated:
            msg = (
                f"The scale on which {', '.join(unstated)} of phase "
                f"{phase.name!r} moves is not stated: micro, macro or both, in "
                f"{type(how).__name__}(micro=[...], macro=[...])"
            )
            raise ValueError(msg)
        for species, law in moved.items():
            stated = how.scales(species)
            built = BUILT_SCALES.get((type(how), type(law)))
            if stated != built:
                scales = " and ".join(f"{scale}scale" for scale in stated)
                only = f" (it is built on the {built[0]}scale)" if built else ""
                raise not_built(
                    f"{law} of phase {phase.name!r} on the {scales} of "
                    f"{type(how).__name__}{only}"
                )


def mixing_function(
    resolved: ResolvedPhase, parameters: Parameters, T
) -> constitutive.MixingFunction:
    """The mixing function of a phase at the temperature T, with its
    parameters."""
    law, phase = resolved.laws.mixing, resolved.phase
    if isinstance(law, MeasuredMixing):
        Name = title(phase.name)
        name, argument = f"{Name} open-circuit potential [V]", f"{Name} occupancy"
        parameters.record(
            name,
            f"Potential of {phase} against a fixed reference, as a function of the "
            f"occupancy of {law.guest}; it gives the free energy of mixing, and its "
            "value at an occupancy of 1/2 belongs in the Gibbs energies of the "
            f"reactions. A function of: {argument} of {law.guest}",
        )

        def potential(y):
            return pybamm.FunctionParameter(name, {f"{argument} of {law.guest}": y})

        return constitutive.from_ocp(potential, T)
    if isinstance(law, LatticeGas | CahnHilliard):
        return constitutive.LatticeGas(
            beta=parameters(
                f"{title(phase.name)} lattice-gas interaction parameter [-]",
                f"Interaction parameter beta of the lattice gas of {law.guest} on "
                f"{law.host} in {phase}; zero for an ideal lattice",
            )
        )
    if isinstance(law, SolvationMixture):
        return constitutive.SolvationMixture(
            kappa=parameters(
                f"{title(phase.name)} solvation number [-]",
                f"Number of molecules of {law.solvent} that each ion binds in {phase}",
            )
        )
    if isinstance(law, RedlichKister):
        Name = title(phase.name)
        return constitutive.RedlichKister(
            A=tuple(
                parameters(
                    f"{Name} Redlich-Kister coefficient {k} [-]",
                    f"Coefficient A{k} of the Redlich-Kister enthalpy of {law.guest} "
                    f"on {law.host} in {phase}",
                )
                for k in range(1, law.terms + 1)
            ),
            gamma=parameters(
                f"{Name} enthalpy parameter [-]",
                f"Factor gamma of the Redlich-Kister enthalpy of {phase}",
            ),
            omega=parameters(
                f"{Name} entropy parameter [-]",
                f"Entropy parameter omega of the lattice of {phase}; 1 for the "
                "ideal lattice",
            ),
        )
    raise not_built(f"{law} of phase {phase.name!r}")


def gradient_energy(
    resolved: ResolvedPhase, mixing: constitutive.MixingFunction, parameters: Parameters
) -> constitutive.GradientEnergy | None:
    """The gradient energy of a phase whose law of mixing has one, with its
    parameter, and None for a phase whose chemical potentials are functions
    of its composition alone."""
    law, phase = resolved.laws.mixing, resolved.phase
    if not isinstance(law, CahnHilliard):
        return None
    return constitutive.GradientEnergy(
        mixing,
        parameters(
            f"{title(phase.name)} gradient length [m]",
            f"Gradient length l of the free energy of {phase}, which has the "
            f"term l^2 / 2 |grad y|^2 in the occupancy y of {law.guest}; it sets "
            "the width of the interface between the two phases",
        ),
    )


def site_concentration(phase: Phase, parameters: Parameters):
    """The concentration that makes the occupancies of a phase: of the sites
    of a lattice, or of all the molecules of a mixture [mol.m-3]."""
    return parameters(
        f"Maximum concentration in {phase} [mol.m-3]",
        f"Concentration of sites in {phase}: its occupancies are concentrations "
        "divided by this",
    )


def lattice_diffusion(
    resolved: ResolvedPhase,
    mixing: constitutive.MixingFunction,
    y,
    T,
    parameters: Parameters,
) -> constitutive.LatticeDiffusion:
    """Diffusion of the guest of a lattice at the occupancy y: the flux is the
    mobility of a lattice gas times the gradient of the chemical potential."""
    phase = resolved.phase
    (guest,) = resolved.unknowns.compositions
    Name = title(phase.name)
    return constitutive.LatticeDiffusion(
        mixing,
        site_concentration(phase, parameters),
        parameters.function(
            f"{Name} reference diffusivity [m2.s-1]",
            f"Diffusivity D0 of {guest} in {phase}, that of one {guest} on an empty "
            "lattice: the flux is -c_max D0 y (1 - y) times the gradient of the "
            "chemical potential, and the chemical diffusivity is D0 (1 - y) times "
            "the thermodynamic factor",
            {f"{Name} occupancy of {guest}": y, "Temperature [K]": T},
        ),
    )


def two_carrier_transport(
    resolved: ResolvedPhase,
    law: TwoCarrierTransport,
    mixing: constitutive.MixingFunction,
    y,
    T,
    parameters: Parameters,
) -> constitutive.TwoCarrierTransport:
    """Coupled transport of the two carriers of a phase at the occupancy y of
    the first: a diffusivity and a charge mobility, which may depend on the
    composition, and a transference number, which is constant."""
    phase = resolved.phase
    Name = title(phase.name)
    c_tot = site_concentration(phase, parameters)
    of_composition = {
        f"{Name} concentration of {law.first} [mol.m-3]": c_tot * y,
        "Temperature [K]": T,
    }
    return constitutive.TwoCarrierTransport(
        mixing,
        c_tot,
        D=parameters.function(
            f"{Name} reference diffusivity [m2.s-1]",
            f"Chemical diffusivity D of {law.first} and {law.second} "
            f"in {phase}, without the thermodynamic factor",
            of_composition,
        ),
        lambda_=parameters.function(
            f"Charge mobility in {phase} [m2.V-1.s-1]",
            f"Charge mobility lambda of {phase}: its conductivity is F lambda "
            f"times the concentration of {law.first}",
            of_composition,
        ),
        t_plus=parameters(
            f"Transference number of {law.first} in {phase}",
            f"Fraction of the current in {phase} that {law.first} carries, "
            "without gradients of composition",
        ),
        T=T,
    )


def molar_volume(phase: Phase, species: Species, parameters: Parameters):
    """The volume that a mole of a species takes up in a phase [m3.mol-1]."""
    return parameters(
        f"Molar volume of {species} in {phase} [m3.mol-1]",
        f"Volume of {phase} per mole of {species}, which carries its volume: "
        f"{phase} grows by this for each mole that a reaction makes",
    )


def initial_occupancy(resolved: ResolvedPhase, parameters: Parameters):
    """The initial occupancy of the composition of a phase."""
    phase = resolved.phase
    (species,) = resolved.unknowns.compositions
    return parameters(
        f"Initial concentration in {phase} [mol.m-3]",
        f"Initial concentration of {species} in {phase}",
    ) / site_concentration(phase, parameters)


def log_activity(
    constituent: Constituent,
    resolved: ResolvedPhase,
    mixing: constitutive.MixingFunction,
    y,
    potential=None,
):
    """Logarithm of the activity of a species of a phase at the occupancy y.

    * The species whose occupancy is y has the mixing function f(y), or
      ``potential`` where its chemical potential, in units of R T, is not a
      function of y alone: that of a phase with a gradient energy.
    * So does a species that balances its charge: by electroneutrality the two
      have the same occupancy (the anion of an electrolyte).
    * A species that balances a charge that is fixed has a fixed occupancy
      itself, and no mixing term (the electrons of an active material).
    * The species that fills the rest has what the mixing function says of it
      (the free solvent of a solvation mixture), and otherwise none.
    """
    species, law = constituent.species, resolved.laws.mixing
    (unknown,) = resolved.unknowns.compositions
    of_unknown = mixing.f(y) if potential is None else potential
    if species == unknown:
        return of_unknown
    if species == law.filler:
        declared = mixing.species_log_activities(y)
        role = "solvent" if isinstance(law, SolvationMixture) else None
        return declared.get(role, 0.0)
    return of_unknown if unknown.charge * species.charge < 0 else 0.0


@dataclass(frozen=True)
class Interface:
    """A reaction that moves charge between two phases, with its potentials.

    For a reaction that puts the charge q > 0 into phase b each time it runs
    forwards, taking it from phase a,

        eta = (phi_a - phi_b) - U,    U = (R T / (q F)) (delta_g + sum nu ln a),

    with delta_g the Gibbs energy of the reaction as written, in units of R T,
    and the sum over its species. A positive eta drives it forwards.

    Attributes
    ----------
    reaction
        The reaction.
    source, sink
        The phases a and b.
    charge
        q.
    equilibrium_potential
        U [V].
    overpotential
        eta [V].
    current_density
        The current density from a to b [A.m-2], positive when the reaction
        runs forwards.
    """

    reaction: Reaction
    source: Phase
    sink: Phase
    charge: Any
    equilibrium_potential: Any
    overpotential: Any
    current_density: Any

    @property
    def rate(self):
        """Rate of the reaction per unit area of interface [mol.m-2.s-1],
        positive forwards."""
        return self.current_density / (self.charge * F)

    def production(self, constituent: Constituent):
        """Moles of a species made per unit area and time [mol.m-2.s-1]."""
        return self.reaction.coefficient(constituent) * self.rate

    def current_out_of(self, phase: Phase):
        """Current density that leaves a phase through the interface [A.m-2]:
        the charge that the reaction takes from it."""
        return -self.reaction.charge_into(phase) / self.charge * self.current_density


@dataclass(frozen=True)
class Equilibrium:
    """Where a reaction that moves charge between two phases is at rest:
    ``potential`` is U [V], the potential of ``source`` against ``sink`` at
    which it is, with ``charge`` the charge q > 0 that it puts into ``sink``
    each time it runs forwards."""

    source: Phase
    sink: Phase
    charge: Any
    potential: Any


def equilibrium(
    resolved: ResolvedReaction,
    log_activities: dict[Constituent, Any],
    T,
    parameters: Parameters,
) -> Equilibrium:
    """The equilibrium of a reaction, from the logarithms of the activities
    of its species."""
    reaction, laws = resolved.reaction, resolved.laws
    if not isinstance(laws.volume, VolumeConserving):
        raise not_built(f"{laws.volume} of reaction {reaction.name!r}")
    if len(reaction.phases) != 2 or reaction.charge_into(reaction.phases[0]) == 0:
        raise not_built(
            f"Reaction {reaction.name!r}, which does not move charge between two "
            "phases,"
        )
    first, second = reaction.phases
    forwards = reaction.charge_into(second) > 0
    source, sink = (first, second) if forwards else (second, first)
    charge = reaction.charge_into(sink)
    delta_g = parameters(
        f"{title(reaction.name)} dimensionless reaction Gibbs energy [-]",
        f"Gibbs energy of {reaction.equation}, as written, in units of R T; it "
        "changes sign if the equation is turned round",
    )
    mixing = sum(nu * log_activities[c] for c, nu in reaction.stoichiometry.items())
    U = R * T / (charge * F) * (delta_g + mixing)
    return Equilibrium(source, sink, charge, U)


def exchange_current_density(
    reaction: Reaction,
    concentrations: dict[Phase, tuple[Any, Any]],
    T,
    parameters: Parameters,
):
    """The exchange-current density of a reaction [A.m-2], which may depend
    on the concentrations at the interface: ``concentrations`` has, for each
    phase, the species whose occupancy is its composition and its
    concentration there [mol.m-3]."""
    return parameters.function(
        f"{title(reaction.name)} exchange-current density [A.m-2]",
        f"Exchange-current density of {reaction.equation}, as written; it does "
        "not depend on the direction",
        {
            f"Concentration of {concentrations[phase][0]} in {phase} [mol.m-3]": (
                concentrations[phase][1]
            )
            for phase in reaction.phases
        }
        | {"Temperature [K]": T},
    )


def charge_transfer_coefficient(reaction: Reaction, parameters: Parameters):
    """The charge-transfer coefficient of a reaction."""
    return parameters(
        f"{title(reaction.name)} charge-transfer coefficient [-]",
        f"Charge-transfer coefficient alpha of the backward direction of "
        f"{reaction.equation}, as written: the forward one has 1 - alpha, and the "
        "two swap if the equation is turned round",
    )


def interface(
    resolved: ResolvedReaction,
    log_activities: dict[Constituent, Any],
    potentials: dict[Phase, Any],
    concentrations: dict[Phase, tuple[Any, Any]],
    T,
    parameters: Parameters,
) -> Interface:
    """The potentials and the current density of a reaction, from the
    logarithms of the activities of its species and the potentials of its
    phases. ``concentrations`` has, for each phase, the species whose
    occupancy is its composition and its concentration at the interface
    [mol.m-3], which the exchange-current density may depend on."""
    reaction, laws = resolved.reaction, resolved.laws
    rest = equilibrium(resolved, log_activities, T, parameters)
    source, sink, charge, U = rest.source, rest.sink, rest.charge, rest.potential
    eta = potentials[source] - potentials[sink] - U

    kinetics, forward_only = laws.kinetics, False
    if isinstance(kinetics, ForwardOnly):
        kinetics, forward_only = kinetics.law, True
    if not isinstance(kinetics, ButlerVolmer):
        raise not_built(f"{laws.kinetics} of reaction {reaction.name!r}")
    j0 = exchange_current_density(reaction, concentrations, T, parameters)
    alpha = charge_transfer_coefficient(reaction, parameters)
    current_density = butler_volmer(j0, eta, T, alpha)
    if forward_only:
        # a smooth switch on the sign of the driving force: the rate is still
        # zero at equilibrium, and the reaction stops where it would reverse
        current_density = current_density * cathodic_gate(-eta, T)
    return Interface(
        reaction=reaction,
        source=source,
        sink=sink,
        charge=charge,
        equilibrium_potential=U,
        overpotential=eta,
        current_density=current_density,
    )
