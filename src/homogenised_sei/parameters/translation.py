"""Translation of parameter sets written for other codes into the names of this
library."""

from collections.abc import Mapping

from ..constitutive.thermodynamics import F

#: Names of the paper code (``full_system_sei``) against the names used here.
#: The rest of that set is under PyBaMM's names, which
#: ``FullCell(properties="measured")`` reads as they are, or under names that
#: the two codes share.
FULL_SYSTEM_SEI_NAMES = {
    "Electrolyte total site concentration [mol.m-3]": (
        "Maximum electrolyte concentration [mol.m-3]"
    ),
    "Electrolyte solvation number": "Electrolyte solvation number [-]",
    "Negative particle|SEI intercalation exchange-current density [A.m-2]": (
        "Negative electrode exchange-current density [A.m-2]"
    ),
    "SEI total site concentration [mol.m-3]": "Maximum SEI concentration [mol.m-3]",
    "Initial SEI occupancy": "Initial SEI occupancy [-]",
    # the diffusivity without the thermodynamic factor, there as here
    "SEI chemical diffusivity [m2.s-1]": "SEI reference diffusivity [m2.s-1]",
    "SEI transference number": "SEI cation transference number",
    "Electron Gibbs energy step at particle|SEI [-]": (
        "SEI electron-transfer dimensionless reaction Gibbs energy [-]"
    ),
    "SEI ion-transfer reaction Gibbs energy [-]": (
        "SEI ion-transfer dimensionless reaction Gibbs energy [-]"
    ),
    "SEI formation reaction Gibbs energy [-]": (
        "SEI formation dimensionless reaction Gibbs energy [-]"
    ),
}

#: Entries of the paper code that become another quantity here: the name here
#: and the function of the value there.
FULL_SYSTEM_SEI_CONVERTED = {
    # Lambda = F lambda
    "SEI molar conductivity [S.m2.mol-1]": (
        "Charge mobility in the SEI [m2.V-1.s-1]",
        lambda molar_conductivity: molar_conductivity / F,
    ),
}

#: Entries of the paper code that have none here. The Gibbs energy of
#: intercalation at the inner face of the layer is that of the electrode, which
#: with measured properties comes from the open-circuit potential and the
#: reference electrolyte, minus that of ion transfer. The other three record
#: the reference state from which the Gibbs energies there were built.
FULL_SYSTEM_SEI_DERIVED = (
    "Intercalation reaction Gibbs energy [-]",
    "SEI reference occupancy",
    "Negative particle reference stoichiometry",
    "SEI formation affinity at reference state [V]",
)


def from_full_system_sei(values: Mapping) -> dict:
    """A parameter set of the paper code under the names of this library, for
    ``FullCellWithSEI`` and, the entries of the SEI ignored, for
    ``FullCell(properties="measured")``.

    The entries of :data:`FULL_SYSTEM_SEI_NAMES` are renamed, those of
    :data:`FULL_SYSTEM_SEI_CONVERTED` converted and those of
    :data:`FULL_SYSTEM_SEI_DERIVED` dropped. The molar volume of the SEI is per
    mole of lithium bound in both codes.

    Without the SEI, the cell it describes differs from the paper's in one way
    that no renaming removes: the porosity of the negative electrode there
    leaves room for the initial layer.
    """
    translated = {}
    for name, value in values.items():
        if name in FULL_SYSTEM_SEI_DERIVED:
            continue
        if name in FULL_SYSTEM_SEI_CONVERTED:
            new_name, convert = FULL_SYSTEM_SEI_CONVERTED[name]
            translated[new_name] = convert(value)
        else:
            translated[FULL_SYSTEM_SEI_NAMES.get(name, name)] = value
    return translated
