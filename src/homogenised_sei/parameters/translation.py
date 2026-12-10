"""Translation of parameter sets written for other codes into the names of this
library."""

from collections.abc import Mapping

#: Names of the paper code (``full_system_sei``) against the names used here,
#: for the parameters of the cell without the SEI. The rest of that set is
#: either under PyBaMM's names, which ``FullCell(properties="measured")`` reads
#: as they are, or belongs to the SEI.
FULL_SYSTEM_SEI_NAMES = {
    "Electrolyte total site concentration [mol.m-3]": (
        "Maximum electrolyte concentration [mol.m-3]"
    ),
    "Electrolyte solvation number": "Electrolyte solvation number [-]",
    "Negative particle|SEI intercalation exchange-current density [A.m-2]": (
        "Negative electrode exchange-current density [A.m-2]"
    ),
}

#: Reaction Gibbs energies of the paper code that have no entry here: with
#: measured properties this library takes the Gibbs energy of intercalation
#: from the open-circuit potential and the reference electrolyte.
FULL_SYSTEM_SEI_DERIVED = ("Intercalation reaction Gibbs energy [-]",)


def from_full_system_sei(values: Mapping) -> dict:
    """A parameter set of the paper code under the names of this library.

    The entries of :data:`FULL_SYSTEM_SEI_NAMES` are renamed and those of
    :data:`FULL_SYSTEM_SEI_DERIVED` are dropped. The parameters of the SEI are
    passed through under the names of the paper code: this library has no SEI
    yet, and so no names for them.

    The result is for ``FullCell(properties="measured")``. The cell it
    describes differs from the paper's in one way that no renaming removes: the
    porosity of the negative electrode there leaves room for the initial SEI.
    """
    return {
        FULL_SYSTEM_SEI_NAMES.get(name, name): value
        for name, value in values.items()
        if name not in FULL_SYSTEM_SEI_DERIVED
    }
