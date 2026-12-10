"""The reactions of SEI 2."""

from ..species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE, SEI
from .reaction import Reaction

#: Intercalation without an SEI: Li+|e + e-|s <=> Li|s. It is the sum of the
#: reactions "int" and "ion" of Eq. (15), with the SEI between them removed, so
#: that delta phi = phi_s - phi_e and Theta = f_e(y_e) - f_s(y_s) (Table 2).
INTERCALATION = Reaction(
    "intercalation",
    reactants=(ELECTROLYTE,),
    products=(ACTIVE_MATERIAL,),
    potential_difference=(ACTIVE_MATERIAL, ELECTROLYTE),
)

#: Intercalation at the inner face of the SEI: Li+|SEI + e-|s <=> Li|s, with
#: delta phi = phi_s - phi_SEI and Theta = f_SEI(y_SEI) - f_s(y_s).
SEI_INTERCALATION = Reaction(
    "SEI intercalation",
    reactants=(SEI,),
    products=(ACTIVE_MATERIAL,),
    potential_difference=(ACTIVE_MATERIAL, SEI),
)

#: Ion transfer at the outer face of the SEI: Li+|e <=> Li+|SEI, with
#: delta phi = phi_SEI - phi_e and Theta = f_e(y_e) - f_SEI(y_SEI).
ION_TRANSFER = Reaction(
    "ion transfer",
    reactants=(ELECTROLYTE,),
    products=(SEI,),
    potential_difference=(SEI, ELECTROLYTE),
)

# Two reactions of the SEI cannot be declared yet, because a Reaction knows
# phases only through the mixing function of their mobile species:
#
# * electron transfer at the inner face, e-|s <=> e-|SEI, which is at
#   equilibrium: the active material takes part through its electrons, which
#   have no mixing term, so Theta = -f_SEI only;
# * formation at the outer face, Li+|e + solvent + e-|SEI -> product, whose
#   Theta = f_e + ln(1 - 2 y_e) + f_SEI has the activity of the free solvent,
#   a species that is not the mobile one of its phase.
