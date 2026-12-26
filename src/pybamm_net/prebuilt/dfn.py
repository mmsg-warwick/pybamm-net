"""The Doyle-Fuller-Newman model that a cell without a layer amounts to.

A cell of two porous electrodes of spheres and a separator, with one
intercalation reaction in each electrode, has the equations of the DFN: the
two differ in how they are written and in what they take as given. The DFN
takes measured properties, which the laws of a model here determine:

* the open-circuit potential of an electrode is the equilibrium potential of
  its reaction in a reference electrolyte, from the Gibbs energy of the
  reaction and the free energies of mixing;
* the diffusivity of a particle is the mobility of its lattice times its
  thermodynamic factor;
* the conductivity of the electrolyte is its charge mobility times the
  concentration, its diffusivity has its thermodynamic factor, and that
  factor is the one of the DFN.

The potential of the electrolyte of the DFN is the one that a reference
electrode of lithium would measure, and not the electrostatic potential phi of
the models here: it is phi + (R T / F) (f(y) - f(y_ref)), with f the mixing
function of the electrolyte and y_ref its initial occupancy, which is the
reference electrolyte of the open-circuit potentials.
"""

import pybamm

from ..builder import Model, Parameters, title
from ..builder.physics import (
    charge_transfer_coefficient,
    equilibrium,
    exchange_current_density,
    initial_occupancy,
    lattice_diffusion,
    log_activity,
    mixing_function,
    site_concentration,
    two_carrier_transport,
)
from ..builder.porous_stack import _moved_by, _phase_in
from ..definition import ButlerVolmer, LatticeDiffusion, TwoCarrierTransport
from ..representation import PorousStack

SIDES = ("negative", "positive")


def _not_a_dfn(why: str) -> ValueError:
    return ValueError(f"The model is not a Doyle-Fuller-Newman model: {why}")


def dfn_parameter_values(
    model: Model, parameter_values: pybamm.ParameterValues | None = None
) -> pybamm.ParameterValues:
    """Parameter values with which ``pybamm.lithium_ion.DFN()`` is the model
    ``model`` with the values ``parameter_values``, or with its default ones.

    The result has the parameters of the model and, written with them, those
    of the DFN under PyBaMM's names. The properties that the DFN takes as
    functions are functions here: of the stoichiometry for an open-circuit
    potential, of the concentration for a property of the electrolyte.

    The two models are then the same equations. Their solutions differ by
    what their discretisations do: on the same finite volumes, by how the
    conductivity is averaged where the porosity jumps.

    Parameters
    ----------
    model
        A cell on a :class:`~pybamm_net.PorousStack` of a negative electrode,
        a separator and a positive electrode, without shells, with one
        Butler-Volmer reaction in each electrode whose charge-transfer
        coefficient is 1/2, such as :class:`~pybamm_net.FullCell`.
    parameter_values
        The values of its parameters.

    Raises
    ------
    ValueError
        If the model is not of that kind.
    """
    values = parameter_values or model.default_parameter_values
    definition, stack = model.definition, model.representation
    if not isinstance(stack, PorousStack) or stack.shells:
        raise _not_a_dfn("it is not a PorousStack without shells")
    with_particles = [stack.region_in(name) is not None for name in stack.layers]
    if with_particles != [True, False, True]:
        raise _not_a_dfn(
            "its layers are not an electrode, a separator and an electrode"
        )
    parameters = Parameters()
    T = parameters("Reference temperature [K]", "")

    # The electrolyte, at the concentration c
    pore = _phase_in(definition, stack.pores, "the pores")
    pore_laws = definition.laws(pore)
    (ion,) = pore_laws.unknowns.compositions
    law = _moved_by(pore_laws, ion, TwoCarrierTransport)
    if law is None:
        raise _not_a_dfn(f"{pore} does not have the transport of two carriers")
    mixing_e = mixing_function(pore_laws, parameters, T)
    c_tot = site_concentration(pore, parameters)
    y_ref = initial_occupancy(pore_laws, parameters)

    def transport(c, T):
        return two_carrier_transport(pore_laws, law, mixing_e, c / c_tot, T, parameters)

    dfn = {
        "Electrolyte conductivity [S.m-1]": (
            lambda c, T: transport(c, T).conductivity(c / c_tot)
        ),
        # with the thermodynamic factor
        "Electrolyte diffusivity [m2.s-1]": (
            lambda c, T: transport(c, T).gradient_coefficient(c / c_tot) / c_tot
        ),
        "Cation transference number": lambda c, T: transport(c, T).t_plus,
        "Thermodynamic factor": lambda c, T: mixing_e.Gamma(c / c_tot),
        "Initial concentration in electrolyte [mol.m-3]": values[
            f"Initial concentration in {pore} [mol.m-3]"
        ],
        "Separator Bruggeman coefficient (electrolyte)": values[
            f"Separator Bruggeman coefficient ({pore})"
        ],
    }

    # The electrodes
    for side, name in zip(SIDES, (stack.layers[0], stack.layers[-1]), strict=True):
        Side, Layer = title(side), title(name)
        phase = _phase_in(definition, stack.region_in(name), "which are spheres")
        laws = definition.laws(phase)
        Phase = title(phase.name)
        (guest,) = laws.unknowns.compositions
        if _moved_by(laws, guest, LatticeDiffusion) is None:
            raise _not_a_dfn(f"{guest} does not diffuse on a lattice in {phase}")
        mixing = mixing_function(laws, parameters, T)
        c_max = site_concentration(phase, parameters)

        reactions = [r for r in definition.reactions if phase in r.phases]
        if len(reactions) != 1 or set(reactions[0].phases) != {phase, pore}:
            raise _not_a_dfn(f"{phase} does not have one reaction, with {pore}")
        (reaction,) = reactions
        resolved = definition.laws(reaction)
        if not isinstance(resolved.laws.kinetics, ButlerVolmer):
            raise _not_a_dfn(f"reaction {reaction.name!r} is not Butler-Volmer")
        alpha = charge_transfer_coefficient(reaction, parameters)
        if values[alpha.name] != 0.5:
            raise _not_a_dfn(
                f"the charge-transfer coefficient of reaction {reaction.name!r} "
                "is not 1/2"
            )

        def ocp(sto, reaction=reaction, laws=laws, mixing=mixing, phase=phase):
            """The potential of the particle against the electrolyte at which
            the reaction is at rest in the reference electrolyte."""
            occupancies = {
                phase: (laws, mixing, sto),
                pore: (pore_laws, mixing_e, y_ref),
            }
            activities = {
                constituent: log_activity(constituent, *occupancies[constituent.phase])
                for constituent in reaction.stoichiometry
            }
            rest = equilibrium(definition.laws(reaction), activities, T, parameters)
            return rest.potential if rest.source == phase else -rest.potential

        def diffusivity(sto, T, laws=laws, mixing=mixing):
            return lattice_diffusion(laws, mixing, sto, T, parameters).diffusivity(sto)

        def j0(c_e, c_s_surf, c_s_max, T, reaction=reaction, phase=phase, guest=guest):
            concentrations = {phase: (guest, c_s_surf), pore: (ion, c_e)}
            return exchange_current_density(reaction, concentrations, T, parameters)

        dfn |= {
            f"{Side} electrode OCP [V]": ocp,
            f"{Side} electrode OCP entropic change [V.K-1]": 0.0,
            f"{Side} particle diffusivity [m2.s-1]": diffusivity,
            f"{Side} electrode exchange-current density [A.m-2]": j0,
            f"{Side} electrode charge transfer coefficient": 0.5,
            f"{Side} electrode conductivity [S.m-1]": values[
                f"{Phase} conductivity [S.m-1]"
            ],
            f"Maximum concentration in {side} electrode [mol.m-3]": values[c_max.name],
            f"Initial concentration in {side} electrode [mol.m-3]": values[
                f"Initial concentration in {phase} [mol.m-3]"
            ],
            f"{Side} electrode Bruggeman coefficient (electrolyte)": values[
                f"{Layer} Bruggeman coefficient ({pore})"
            ],
            f"{Side} electrode Bruggeman coefficient (electrode)": values[
                f"{Layer} Bruggeman coefficient ({phase})"
            ],
        }
        for quantity in (
            "electrode thickness [m]",
            "electrode porosity",
            "electrode active material volume fraction",
            "particle radius [m]",
        ):
            ours = quantity.replace("electrode", name).replace(
                "particle", stack.region_in(name).name
            )
            dfn[f"{Side} {quantity}"] = values[title(ours)]

    temperature = values["Reference temperature [K]"]
    dfn |= {
        "Separator thickness [m]": values[f"{title(stack.layers[1])} thickness [m]"],
        "Separator porosity": values[f"{title(stack.layers[1])} porosity"],
        "Ambient temperature [K]": temperature,
        "Initial temperature [K]": temperature,
        "Contact resistance [Ohm]": 0.0,
    }
    return pybamm.ParameterValues(dict(values) | dfn)
