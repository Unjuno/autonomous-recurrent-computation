"""Prototype-tied A2 adaptive activation wrapper for ARC-AOS Phase 2 pilot v1.

A model stores K prototype coefficient rows ``c_proto`` (K,8) and a fixed
integer assignment vector ``assign`` of length N (values in 0..K-1).  Neuron i
uses row ``c_proto[assign[i]]``; consequently the forward/loss are exactly the
frozen A2 K1 local-cubic kernel evaluated on the expanded (N,8) coefficient
matrix.  Gradients with respect to prototypes are the sums of the expanded
per-neuron coefficient gradients over assigned neurons.  W remains dense and
unmodified in structure; input/readout semantics are unchanged.

All arithmetic is delegated to the frozen ``src/model_kernel_v1.py`` so the
implementation adds only the coefficient tying constraint and its gradient
reduction.  Shapes are validated and inputs must be finite FP64.
"""
from __future__ import annotations

import numpy as np

from .model import N_BASIS, _real64
from .model_kernel_v1 import forward as kernel_forward
from .model_kernel_v1 import loss_grad as kernel_loss_grad


def _check_assign(assign, width):
    arr = np.asarray(assign)
    if arr.ndim != 1 or arr.shape[0] != width:
        raise ValueError("assign must have shape (width,)")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("assign must have integer dtype")
    arr = np.asarray(arr, dtype=np.int64)
    if np.any(arr < 0):
        raise ValueError("assign entries must be nonnegative")
    return arr


def _check_proto(c_proto, assign):
    p = _real64(c_proto, "c_proto")
    if p.ndim != 2 or p.shape[1] != N_BASIS or p.shape[0] < 1:
        raise ValueError("c_proto must have shape (K,8) with K>=1")
    if assign.size and int(np.max(assign)) >= p.shape[0]:
        raise ValueError("assign entry out of range for c_proto")
    return p


def expand(assign, c_proto, width):
    """Return expanded per-neuron coefficients [width,8] and validated arrays."""
    if isinstance(width, (bool, np.bool_)) or int(width) < 14:
        raise ValueError("width must be an integer >= 14")
    width = int(width)
    assign_arr = _check_assign(assign, width)
    proto = _check_proto(c_proto, assign_arr)
    return proto[assign_arr], proto, assign_arr


def forward(x, w, c_proto, assign, steps, kind="A2"):
    """One-shot dense recurrence with tied prototype corrections (A2 only)."""
    if kind != "A2":
        raise ValueError("prototype model supports only A2 tying")
    width = np.asarray(x).shape[1] if np.asarray(x).ndim == 2 else -1
    c, _, assign_arr = expand(assign, c_proto, width)
    return kernel_forward(x, w, c, steps, "A2")


def loss_grad(x, y, w, c_proto, assign, steps, times, invvar, kind="A2"):
    """Return (loss, grad_w, grad_proto) with exact prototype gradient sums."""
    if kind != "A2":
        raise ValueError("prototype model supports only A2 tying")
    x_arr = np.asarray(x)
    if x_arr.ndim != 2:
        raise ValueError("x must be two-dimensional")
    c, proto, assign_arr = expand(assign, c_proto, x_arr.shape[1])
    loss, grad_w, grad_per_neuron = kernel_loss_grad(
        x_arr, y, w, c, steps, times, invvar, "A2", compute_grad_c=True)
    grad_proto = np.zeros_like(proto)
    # np.add.at is required: every prototype normally receives several rows.
    np.add.at(grad_proto, assign_arr, grad_per_neuron)
    if not (np.all(np.isfinite(grad_proto)) and np.all(np.isfinite(grad_w))):
        raise FloatingPointError("non-finite prototype gradient")
    return loss, grad_w, grad_proto


__all__ = ["expand", "forward", "loss_grad", "N_BASIS"]
