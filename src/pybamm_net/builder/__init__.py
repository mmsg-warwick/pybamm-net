"""Building a PyBaMM model from a definition and a representation.

This is where a definition meets PyBaMM: the laws that a definition declares
are given their equations and their parameters here, with the pieces of the
layers below.
"""

from .model import Model
from .parameters import Parameters, title

__all__ = ["Model", "Parameters", "title"]
