"""Strides, contiguity, and when reshape is free.

Book 1, Chapter 5. Demonstrates how a multidimensional array maps logical
indices to flat memory through strides, and why some reshapes require a copy
while others do not.

    python strides_and_views.py
    pytest test_strides_and_views.py -q
"""
from __future__ import annotations

import math
from typing import Sequence


# region: strides
def compute_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Row-major (C-order) strides for a given shape.

    Each stride says how many elements to skip in flat memory when you
    advance one position along that axis.
    """
    ndim = len(shape)
    strides = [1] * ndim
    for i in range(ndim - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)
# endregion: strides


# region: offset
def flat_offset(indices: Sequence[int], strides: Sequence[int]) -> int:
    """Convert a multidimensional index to a position in flat storage."""
    return sum(i * s for i, s in zip(indices, strides))
# endregion: offset


# region: is-contiguous
def is_contiguous(shape: Sequence[int], strides: Sequence[int]) -> bool:
    """True when the strides match fresh row-major layout.

    A tensor is contiguous when walking it in memory order visits every
    element exactly once with no gaps. This is the condition under which
    .view() succeeds without a copy.
    """
    return strides == compute_strides(shape)
# endregion: is-contiguous


# region: transpose-strides
def transpose_strides(
    shape: Sequence[int], strides: Sequence[int], dim0: int, dim1: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Swap two axes by swapping their shape and stride entries.

    No data moves. The view into the same storage now reads a different
    logical order, but is no longer contiguous.
    """
    new_shape = list(shape)
    new_strides = list(strides)
    new_shape[dim0], new_shape[dim1] = new_shape[dim1], new_shape[dim0]
    new_strides[dim0], new_strides[dim1] = new_strides[dim1], new_strides[dim0]
    return tuple(new_shape), tuple(new_strides)
# endregion: transpose-strides


# region: can-reshape
def can_reshape_without_copy(
    old_shape: Sequence[int],
    old_strides: Sequence[int],
    new_shape: Sequence[int],
) -> bool:
    """True for an equal-size reshape of a contiguous layout.

    This conservative check does not model PyTorch's stride compatibility
    rules for non-contiguous layouts.
    """
    old_numel = math.prod(old_shape)
    new_numel = math.prod(new_shape)
    if old_numel != new_numel:
        return False
    return is_contiguous(old_shape, old_strides)
# endregion: can-reshape


# region: demo
def main() -> None:
    shape = (2, 3, 4)
    strides = compute_strides(shape)
    print(f"Shape:   {shape}")
    print(f"Strides: {strides}")
    print(f"Element [1,2,3] is at flat offset {flat_offset((1, 2, 3), strides)}")
    print(f"Contiguous: {is_contiguous(shape, strides)}")

    # Transpose axes 1 and 2: shape becomes (2,4,3), strides swap
    t_shape, t_strides = transpose_strides(shape, strides, 1, 2)
    print(f"\nAfter transpose(1,2):")
    print(f"Shape:   {t_shape}")
    print(f"Strides: {t_strides}")
    print(f"Contiguous: {is_contiguous(t_shape, t_strides)}")

    # Can we reshape the transposed tensor to (2, 12)?
    can_view = can_reshape_without_copy(t_shape, t_strides, (2, 12))
    print(f"\nCan reshape {t_shape} -> (2,12) without copy: {can_view}")

    # Can we reshape the original to (6, 4)?
    can_view_orig = can_reshape_without_copy(shape, strides, (6, 4))
    print(f"Can reshape {shape} -> (6,4) without copy: {can_view_orig}")
# endregion: demo


if __name__ == "__main__":
    main()
