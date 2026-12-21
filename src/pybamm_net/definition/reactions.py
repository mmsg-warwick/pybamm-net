"""Reactions, declared by their equation."""

from dataclasses import dataclass
from fractions import Fraction

from .declarations import Constituent, Equation, Phase, Region


@dataclass(frozen=True)
class Reaction:
    """A reaction between species in phases, written as an equation::

        Reaction("intercalation", graphite[Li] >> electrolyte[Li_ion] + graphite[e])

    with ``*`` for a stoichiometric coefficient, as in ``2 * sei[e]``.

    The equation holds all that a model needs from the reaction: the source it
    is in the balance of each species (:meth:`coefficient` times its rate), the
    charge it moves between phases (:meth:`charge_into`), its driving force
    (the sum of coefficient times chemical potential) and where it takes place
    (:attr:`phases`). Conservation of charge is checked here.

    **Direction.** ``>>`` says which direction is counted as positive, and
    nothing about whether the reaction can run backwards: that is for its
    kinetics, a constitutive law. A reaction may be written either way, and the
    model it gives is the same. What is defined for the direction as written,
    and so changes when the equation is turned round, is:

    * the sign of the rate, and of :meth:`coefficient` and :meth:`charge_into`;
    * the sign of the Gibbs energy of the reaction and of its driving force
      (its equilibrium constant becomes its inverse), and with them the signs
      of its overpotential and of its equilibrium potential, which are
      measured from the phase that loses positive charge to the one that
      gains it;
    * which part of its kinetics is "forward": the two transfer coefficients
      of a Butler-Volmer law swap, and so does the direction of a one-way law.

    An exchange-current density does not depend on the direction. Parameter
    values are therefore tied to the equation they were given for: turning a
    reaction round means changing the sign of its Gibbs energy with it.

    By the convention of this library a reaction is written in its anodic
    direction, in which positive charge passes towards the electrolyte, so that
    a positive rate is a positive current. This cannot be checked here, where
    nothing says which phase is on the side of the electrolyte.

    Parameters
    ----------
    name
        Name of the reaction.
    equation
        ``left >> right``.
    """

    name: str
    equation: Equation

    def __post_init__(self):
        if not isinstance(self.equation, Equation):
            msg = (
                f"Reaction {self.name!r} needs an equation with both of its sides, "
                f"left >> right, not {self.equation!r}"
            )
            raise TypeError(msg)
        left = dict(self.equation.left.terms)
        both = [str(c) for c in dict(self.equation.right.terms) if c in left]
        if both:
            msg = (
                f"Reaction {self.name!r} has {', '.join(both)} on both sides of "
                "its equation"
            )
            raise ValueError(msg)
        created = sum(nu * c.charge for c, nu in self.stoichiometry.items())
        if created != 0:
            sign = "+" if created > 0 else ""
            msg = (
                f"Reaction {self.name!r} does not conserve charge: its right-hand "
                f"side carries {sign}{created} more than its left"
            )
            raise ValueError(msg)

    @property
    def stoichiometry(self) -> dict[Constituent, int | Fraction]:
        """The coefficient nu of each species in a phase: negative for what the
        reaction uses (the left-hand side), positive for what it makes."""
        nu = {c: -n for c, n in self.equation.left.terms}
        nu.update(dict(self.equation.right.terms))
        return nu

    def coefficient(self, constituent: Constituent) -> int | Fraction:
        """The coefficient of a species in a phase, zero if the reaction does
        not involve it. Times the rate of the reaction, it is the source of
        that species."""
        return self.stoichiometry.get(constituent, 0)

    @property
    def phases(self) -> tuple[Phase, ...]:
        """The phases whose species take part, in the order of the equation."""
        return tuple(dict.fromkeys(c.phase for c in self.stoichiometry))

    @property
    def regions(self) -> tuple[Region, ...]:
        """The regions of those phases. A reaction between two regions takes
        place where they meet."""
        return tuple(dict.fromkeys(phase.region for phase in self.phases))

    def charge_into(self, phase: Phase) -> int | Fraction:
        """Net charge that goes into ``phase`` each time the reaction runs in
        its positive direction, in units of the elementary charge: the sum of
        coefficient times charge number over the species of that phase. Times
        the Faraday constant and the rate, it is the current into the phase.
        Over all the phases it adds up to zero."""
        if phase not in self.phases:
            msg = f"Reaction {self.name!r} has no species of phase {phase.name!r}"
            raise ValueError(msg)
        gained = sum(
            nu * c.charge for c, nu in self.stoichiometry.items() if c.phase == phase
        )
        return (
            int(gained)
            if isinstance(gained, Fraction) and gained == int(gained)
            else gained
        )

    def __str__(self) -> str:
        return f"{self.name}: {self.equation}"
