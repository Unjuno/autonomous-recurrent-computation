"""Numerical components of the ARC adaptive-self-organization comparison."""

from .model import (
    ANCHOR_WEIGHTS,
    BASIS_INDICES,
    KINDS,
    N_BASIS,
    RAW_CENTERS,
    READ,
    SPACING,
    SQRT2,
    basis,
    forward,
    loss_grad,
    phi0,
)

__all__ = [
    "READ", "SQRT2", "N_BASIS", "KINDS", "SPACING", "RAW_CENTERS",
    "BASIS_INDICES", "ANCHOR_WEIGHTS", "phi0", "basis", "forward", "loss_grad",
]
