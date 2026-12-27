import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  computeStrides,
  flatOffset,
  isContiguous,
  transposeStrides,
  canReshapeWithoutCopy,
} from "./strides-and-views.ts";

describe("strides and views", () => {
  it("computes strides for 3D shape", () => {
    assert.deepEqual(computeStrides([2, 3, 4]), [12, 4, 1]);
  });

  it("computes strides for 1D shape", () => {
    assert.deepEqual(computeStrides([10]), [1]);
  });

  it("calculates flat offset", () => {
    const strides = computeStrides([2, 3, 4]);
    assert.equal(flatOffset([1, 2, 3], strides), 23);
  });

  it("fresh tensor is contiguous", () => {
    const shape = [3, 4, 5];
    assert.equal(isContiguous(shape, computeStrides(shape)), true);
  });

  it("transpose breaks contiguity", () => {
    const shape = [2, 3, 4];
    const strides = computeStrides(shape);
    const t = transposeStrides(shape, strides, 1, 2);
    assert.deepEqual(t.shape, [2, 4, 3]);
    assert.deepEqual(t.strides, [12, 1, 4]);
    assert.equal(isContiguous(t.shape, t.strides), false);
  });

  it("reshape of contiguous tensor is free", () => {
    const shape = [2, 3, 4];
    const strides = computeStrides(shape);
    assert.equal(canReshapeWithoutCopy(shape, strides, [6, 4]), true);
    assert.equal(canReshapeWithoutCopy(shape, strides, [24]), true);
  });

  it("does not claim the transposed example can reshape without copying", () => {
    const shape = [2, 3, 4];
    const strides = computeStrides(shape);
    const t = transposeStrides(shape, strides, 1, 2);
    assert.equal(canReshapeWithoutCopy(t.shape, t.strides, [2, 12]), false);
  });

  it("reshape with mismatched numel returns false", () => {
    const shape = [2, 3];
    const strides = computeStrides(shape);
    assert.equal(canReshapeWithoutCopy(shape, strides, [7]), false);
  });
});
