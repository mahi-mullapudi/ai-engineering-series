"""Tests for strides_and_views.py."""
from strides_and_views import (
    can_reshape_without_copy,
    compute_strides,
    flat_offset,
    is_contiguous,
    transpose_strides,
)


def test_compute_strides_3d():
    assert compute_strides((2, 3, 4)) == (12, 4, 1)


def test_compute_strides_1d():
    assert compute_strides((10,)) == (1,)


def test_compute_strides_2d():
    assert compute_strides((4, 5)) == (5, 1)


def test_flat_offset():
    strides = compute_strides((2, 3, 4))
    assert flat_offset((0, 0, 0), strides) == 0
    assert flat_offset((1, 2, 3), strides) == 23  # 1*12 + 2*4 + 3


def test_is_contiguous_fresh():
    shape = (3, 4, 5)
    strides = compute_strides(shape)
    assert is_contiguous(shape, strides)


def test_transpose_breaks_contiguity():
    shape = (2, 3, 4)
    strides = compute_strides(shape)
    t_shape, t_strides = transpose_strides(shape, strides, 1, 2)
    assert t_shape == (2, 4, 3)
    assert t_strides == (12, 1, 4)
    assert not is_contiguous(t_shape, t_strides)


def test_reshape_contiguous_is_free():
    shape = (2, 3, 4)
    strides = compute_strides(shape)
    assert can_reshape_without_copy(shape, strides, (6, 4))
    assert can_reshape_without_copy(shape, strides, (24,))


def test_reshape_noncontiguous_requires_copy():
    shape = (2, 3, 4)
    strides = compute_strides(shape)
    t_shape, t_strides = transpose_strides(shape, strides, 1, 2)
    assert not can_reshape_without_copy(t_shape, t_strides, (2, 12))


def test_reshape_mismatched_numel():
    shape = (2, 3)
    strides = compute_strides(shape)
    assert not can_reshape_without_copy(shape, strides, (7,))
