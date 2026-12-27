/**
 * Strides, contiguity, and when reshape is free.
 *
 * Book 1, Chapter 5. TypeScript port of strides_and_views.py.
 *
 *     node strides-and-views.ts
 *     node --test strides-and-views.test.ts
 */

// region: strides
function computeStrides(shape: number[]): number[] {
  const ndim = shape.length;
  const strides = new Array(ndim).fill(1);
  for (let i = ndim - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}
// endregion: strides

// region: offset
function flatOffset(indices: number[], strides: number[]): number {
  return indices.reduce((sum, idx, i) => sum + idx * strides[i], 0);
}
// endregion: offset

// region: is-contiguous
function isContiguous(shape: number[], strides: number[]): boolean {
  const expected = computeStrides(shape);
  return strides.length === expected.length &&
    strides.every((s, i) => s === expected[i]);
}
// endregion: is-contiguous

// region: transpose-strides
function transposeStrides(
  shape: number[], strides: number[], dim0: number, dim1: number
): { shape: number[]; strides: number[] } {
  const newShape = [...shape];
  const newStrides = [...strides];
  [newShape[dim0], newShape[dim1]] = [newShape[dim1], newShape[dim0]];
  [newStrides[dim0], newStrides[dim1]] = [newStrides[dim1], newStrides[dim0]];
  return { shape: newShape, strides: newStrides };
}
// endregion: transpose-strides

// region: can-reshape
// Conservative check: non-contiguous layouts can sometimes reshape as views.
function canReshapeWithoutCopy(
  oldShape: number[], oldStrides: number[], newShape: number[]
): boolean {
  const oldNumel = oldShape.reduce((a, b) => a * b, 1);
  const newNumel = newShape.reduce((a, b) => a * b, 1);
  if (oldNumel !== newNumel) return false;
  return isContiguous(oldShape, oldStrides);
}
// endregion: can-reshape

// region: demo
function fmt(arr: number[]): string {
  return `(${arr.join(", ")})`;
}

function boolStr(v: boolean): string {
  return v ? "True" : "False";
}

function main(): void {
  const shape = [2, 3, 4];
  const strides = computeStrides(shape);
  console.log(`Shape:   ${fmt(shape)}`);
  console.log(`Strides: ${fmt(strides)}`);
  console.log(`Element [1,2,3] is at flat offset ${flatOffset([1, 2, 3], strides)}`);
  console.log(`Contiguous: ${boolStr(isContiguous(shape, strides))}`);

  const t = transposeStrides(shape, strides, 1, 2);
  console.log(`\nAfter transpose(1,2):`);
  console.log(`Shape:   ${fmt(t.shape)}`);
  console.log(`Strides: ${fmt(t.strides)}`);
  console.log(`Contiguous: ${boolStr(isContiguous(t.shape, t.strides))}`);

  const canView = canReshapeWithoutCopy(t.shape, t.strides, [2, 12]);
  console.log(`\nCan reshape ${fmt(t.shape)} -> (2,12) without copy: ${boolStr(canView)}`);

  const canViewOrig = canReshapeWithoutCopy(shape, strides, [6, 4]);
  console.log(`Can reshape ${fmt(shape)} -> (6,4) without copy: ${boolStr(canViewOrig)}`);
}
// endregion: demo

main();

export { computeStrides, flatOffset, isContiguous, transposeStrides, canReshapeWithoutCopy };
