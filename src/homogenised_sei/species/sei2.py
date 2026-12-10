"""The species and phases of SEI 2, Table 1."""

from ..geometry import Scale
from .declarations import Phase, Species

LATTICE = Species("lattice")
INTERCALATED_LITHIUM = Species("Li")
ELECTRON = Species("e-", charge=-1)
LITHIUM_ION = Species("Li+", charge=+1)
ANION = Species("anion", charge=-1)
SOLVENT = Species("solvent")
SEI_PRODUCT = Species("SEI product")

#: Active material: the lattice charge is balanced by the electrons, and the
#: intercalated lithium is neutral. Lithium diffuses on the particle scale,
#: while the electrons are conducted across the electrode.
ACTIVE_MATERIAL = Phase(
    "active material",
    species=(LATTICE, ELECTRON, INTERCALATED_LITHIUM),
    mobile=INTERCALATED_LITHIUM,
    scale=Scale.MICRO,
    charge_scale=Scale.MACRO,
)

#: Electrolyte: y_Li+ = y_anion =: y_e.
ELECTROLYTE = Phase(
    "electrolyte",
    species=(SOLVENT, LITHIUM_ION, ANION),
    mobile=LITHIUM_ION,
    neutralised_by=(ANION,),
    scale=Scale.MACRO,
)

#: SEI, a mixed ion-electron conductor: y_Li+ = y_e- =: y_SEI. Declared for
#: the SEI extension; phase 1 has no balance for it.
SEI = Phase(
    "SEI",
    species=(SEI_PRODUCT, LITHIUM_ION, ELECTRON),
    mobile=LITHIUM_ION,
    neutralised_by=(ELECTRON,),
    scale=Scale.MICRO,
)
