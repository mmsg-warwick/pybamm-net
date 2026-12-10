"""The reactions of SEI 2."""

from ..species.sei2 import ACTIVE_MATERIAL, ELECTROLYTE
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
