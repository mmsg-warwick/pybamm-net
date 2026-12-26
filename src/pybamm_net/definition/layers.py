"""The geometry of a model: layers, the phases in each, and where they meet."""

from dataclasses import dataclass

from .declarations import Phase


def _phases(owner: str, phases) -> tuple[Phase, ...]:
    if isinstance(phases, Phase):
        msg = f"{owner} takes its phases as a list, such as [{phases.name}]"
        raise TypeError(msg)
    phases = tuple(phases)
    for phase in phases:
        if not isinstance(phase, Phase):
            msg = f"{owner} is made of Phases, not {phase!r}"
            raise TypeError(msg)
    if not phases:
        msg = f"{owner} has no phase"
        raise ValueError(msg)
    if len(set(phases)) != len(phases):
        names = [phase.name for phase in phases]
        msg = f"{owner} has a phase twice: {names}"
        raise ValueError(msg)
    return phases


@dataclass(frozen=True)
class Interface:
    """The surface on which two phases meet, in a layer or between two
    layers. A reaction between the two takes place on it, and nothing crosses
    it without one. Each of the two phases has it as one of its faces: a face
    is known by what is on its other side."""

    first: Phase
    second: Phase
    where: str

    @property
    def phases(self) -> frozenset[Phase]:
        return frozenset((self.first, self.second))

    def __eq__(self, other) -> bool:
        if not isinstance(other, Interface):
            return NotImplemented
        return self.phases == other.phases and self.where == other.where

    def __hash__(self) -> int:
        return hash((self.phases, self.where))

    def __str__(self) -> str:
        return f"{self.first} | {self.second}, {self.where}"


@dataclass(frozen=True)
class PorousLayer:
    """A layer in which phases are mixed: each fills a fraction of it, runs
    through it, and meets the others on interfaces inside it. An electrode is
    one, of an active material and an electrolyte.

    It is symmetric in its phases. Nothing here says which of them is a solid,
    which is in particles or which fills the pores of the other: the first is
    a matter of the laws of a phase, and the others of how a multiscale model
    resolves it. The phases need not fill the layer: the rest is inert, such
    as a binder or the polymer of a separator.

    Parameters
    ----------
    name
        Its name, which its parameters carry.
    phases
        The phases mixed in it.
    interfaces
        The pairs of its phases that meet. Two phases meet, and need none
        given; with three or more the pairs are stated, such as
        ``[(graphite, sei), (sei, electrolyte)]`` for a layer of SEI between
        the other two.
    """

    name: str
    phases: tuple[Phase, ...]
    interfaces: tuple[tuple[Phase, Phase], ...] | None = None

    def __post_init__(self):
        if not isinstance(self.name, str):
            msg = f"The name of a layer is a string, not {self.name!r}"
            raise TypeError(msg)
        owner = f"Layer {self.name!r}"
        phases = _phases(owner, self.phases)
        object.__setattr__(self, "phases", phases)
        if self.interfaces is None:
            if len(phases) > 2:
                names = ", ".join(phase.name for phase in phases)
                msg = (
                    f"{owner} has more than two phases ({names}), so the pairs "
                    "that meet must be stated: interfaces=[(first, second), ...]"
                )
                raise ValueError(msg)
            pairs = (phases,) if len(phases) == 2 else ()
        else:
            pairs = tuple(
                pair if isinstance(pair, Phase) else tuple(pair)
                for pair in self.interfaces
            )
        seen = []
        for pair in pairs:
            if (
                isinstance(pair, Phase)
                or len(pair) != 2
                or not all(isinstance(phase, Phase) for phase in pair)
            ):
                msg = f"An interface of {owner} is a pair of its phases, not {pair!r}"
                raise TypeError(msg)
            for phase in pair:
                if phase not in phases:
                    msg = (
                        f"An interface of {owner} is with {phase.name!r}, which "
                        "is not one of its phases"
                    )
                    raise ValueError(msg)
            if pair[0] == pair[1] or set(pair) in seen:
                names = " and ".join(repr(phase.name) for phase in pair)
                msg = f"{owner} has the interface of {names} twice, or with itself"
                raise ValueError(msg)
            seen.append(set(pair))
        object.__setattr__(self, "interfaces", pairs)

    def __str__(self) -> str:
        return f"{self.name}: porous, of {', '.join(p.name for p in self.phases)}"


@dataclass(frozen=True)
class BulkLayer:
    """A layer that one phase fills, such as a foil of lithium or a separator
    of solid electrolyte. It meets every phase of the layers next to it, on
    the plane between them.

    Parameters
    ----------
    name
        Its name.
    phase
        The phase that fills it.
    """

    name: str
    phase: Phase

    def __post_init__(self):
        if not isinstance(self.name, str):
            msg = f"The name of a layer is a string, not {self.name!r}"
            raise TypeError(msg)
        if not isinstance(self.phase, Phase):
            msg = f"Layer {self.name!r} is filled by a Phase, not {self.phase!r}"
            raise TypeError(msg)

    @property
    def phases(self) -> tuple[Phase, ...]:
        return (self.phase,)

    @property
    def interfaces(self) -> tuple:
        return ()

    def __str__(self) -> str:
        return f"{self.name}: bulk, of {self.phase.name}"


class Stack:
    """The geometry of a model: its layers, in order. It says which phases
    are where and which of them meet, and nothing of shapes, sizes or scales.

    * The phases of a :class:`PorousLayer` meet on the interfaces of the layer.
    * A phase that is in two layers next to each other is one body, connected
      through the plane between them.
    * A :class:`BulkLayer` meets every other phase of the layers next to it.
      Two porous layers meet only through the phases they share.

    Parameters
    ----------
    layers
        The layers, in order.
    """

    def __init__(self, *layers: PorousLayer | BulkLayer):
        for layer in layers:
            if not isinstance(layer, PorousLayer | BulkLayer):
                msg = (
                    "A Stack is made of layers, such as PorousLayer(name, "
                    f"[phases]); got {layer!r}"
                )
                raise TypeError(msg)
        if not layers:
            msg = "A Stack needs at least one layer"
            raise ValueError(msg)
        names = [layer.name for layer in layers]
        if len(set(names)) != len(names):
            msg = f"The layers of a Stack need different names: {names}"
            raise ValueError(msg)
        phase_names = {}
        for layer in layers:
            for phase in layer.phases:
                if phase_names.setdefault(phase.name, phase) != phase:
                    msg = f"The geometry has more than one phase called {phase.name!r}"
                    raise ValueError(msg)
        self.layers = tuple(layers)

    @property
    def phases(self) -> tuple[Phase, ...]:
        """The phases, in the order in which the layers name them."""
        named = (phase for layer in self.layers for phase in layer.phases)
        return tuple(dict.fromkeys(named))

    @property
    def interfaces(self) -> tuple[Interface, ...]:
        """Every interface of the geometry: those inside the porous layers,
        and those of a bulk layer with the phases of the layers next to it."""
        found = []
        for layer in self.layers:
            found += [
                Interface(first, second, f"in the {layer.name}")
                for first, second in layer.interfaces
            ]
        for left, right in zip(self.layers, self.layers[1:], strict=False):
            if not isinstance(left, BulkLayer) and not isinstance(right, BulkLayer):
                continue
            where = f"between the {left.name} and the {right.name}"
            for first in left.phases:
                for second in right.phases:
                    if first != second:
                        found.append(Interface(first, second, where))
        return tuple(dict.fromkeys(found))

    def layers_of(self, phase: Phase) -> tuple[PorousLayer | BulkLayer, ...]:
        """The layers that a phase is in."""
        return tuple(layer for layer in self.layers if phase in layer.phases)

    def meet(self, first: Phase, second: Phase) -> tuple[Interface, ...]:
        """The interfaces on which two phases meet: none, if they do not."""
        pair = frozenset((first, second))
        return tuple(face for face in self.interfaces if face.phases == pair)

    def neighbours(self, phase: Phase) -> tuple[Phase, ...]:
        """The phases that a phase meets: what is on the other side of each
        of its faces."""
        others = (
            other
            for face in self.interfaces
            if phase in face.phases
            for other in (face.first, face.second)
            if other != phase
        )
        return tuple(dict.fromkeys(others))

    def __eq__(self, other) -> bool:
        if not isinstance(other, Stack):
            return NotImplemented
        return self.layers == other.layers

    def __hash__(self) -> int:
        return hash(self.layers)

    def __str__(self) -> str:
        return "\n".join(str(layer) for layer in self.layers)
