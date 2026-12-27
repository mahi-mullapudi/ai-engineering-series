/// Strides, contiguity, and when reshape is free.
///
/// Book 1, Chapter 5. C# port of strides_and_views.py.
///
///     dotnet run StridesAndViews.cs
///     dotnet run StridesAndViews.cs -- test

// region: strides
static int[] ComputeStrides(int[] shape)
{
    int ndim = shape.Length;
    int[] strides = new int[ndim];
    strides[ndim - 1] = 1;
    for (int i = ndim - 2; i >= 0; i--)
        strides[i] = strides[i + 1] * shape[i + 1];
    return strides;
}
// endregion: strides

// region: offset
static int FlatOffset(int[] indices, int[] strides)
{
    int sum = 0;
    for (int i = 0; i < indices.Length; i++)
        sum += indices[i] * strides[i];
    return sum;
}
// endregion: offset

// region: is-contiguous
static bool IsContiguous(int[] shape, int[] strides)
{
    int[] expected = ComputeStrides(shape);
    if (strides.Length != expected.Length) return false;
    for (int i = 0; i < strides.Length; i++)
        if (strides[i] != expected[i]) return false;
    return true;
}
// endregion: is-contiguous

// region: transpose-strides
static (int[] shape, int[] strides) TransposeStrides(int[] shape, int[] strides, int dim0, int dim1)
{
    int[] newShape = (int[])shape.Clone();
    int[] newStrides = (int[])strides.Clone();
    (newShape[dim0], newShape[dim1]) = (newShape[dim1], newShape[dim0]);
    (newStrides[dim0], newStrides[dim1]) = (newStrides[dim1], newStrides[dim0]);
    return (newShape, newStrides);
}
// endregion: transpose-strides

// region: can-reshape
// Conservative check: non-contiguous layouts can sometimes reshape as views.
static bool CanReshapeWithoutCopy(int[] oldShape, int[] oldStrides, int[] newShape)
{
    int oldNumel = 1, newNumel = 1;
    foreach (int s in oldShape) oldNumel *= s;
    foreach (int s in newShape) newNumel *= s;
    if (oldNumel != newNumel) return false;
    return IsContiguous(oldShape, oldStrides);
}
// endregion: can-reshape

// region: demo
static void Main()
{
    int[] shape = [2, 3, 4];
    int[] strides = ComputeStrides(shape);
    Console.WriteLine($"Shape:   ({string.Join(", ", shape)})");
    Console.WriteLine($"Strides: ({string.Join(", ", strides)})");
    Console.WriteLine($"Element [1,2,3] is at flat offset {FlatOffset([1, 2, 3], strides)}");
    Console.WriteLine($"Contiguous: {IsContiguous(shape, strides)}");

    var (tShape, tStrides) = TransposeStrides(shape, strides, 1, 2);
    Console.WriteLine($"\nAfter transpose(1,2):");
    Console.WriteLine($"Shape:   ({string.Join(", ", tShape)})");
    Console.WriteLine($"Strides: ({string.Join(", ", tStrides)})");
    Console.WriteLine($"Contiguous: {IsContiguous(tShape, tStrides)}");

    bool canView = CanReshapeWithoutCopy(tShape, tStrides, [2, 12]);
    Console.WriteLine($"\nCan reshape ({string.Join(", ", tShape)}) -> (2,12) without copy: {canView}");

    bool canViewOrig = CanReshapeWithoutCopy(shape, strides, [6, 4]);
    Console.WriteLine($"Can reshape ({string.Join(", ", shape)}) -> (6,4) without copy: {canViewOrig}");
}
// endregion: demo

static void RunTests()
{
    // Test strides
    int[] s = ComputeStrides([2, 3, 4]);
    System.Diagnostics.Debug.Assert(s[0] == 12 && s[1] == 4 && s[2] == 1);

    // Test offset
    System.Diagnostics.Debug.Assert(FlatOffset([1, 2, 3], s) == 23);

    // Test contiguity
    System.Diagnostics.Debug.Assert(IsContiguous([2, 3, 4], s));

    // Test transpose
    var (ts, tst) = TransposeStrides([2, 3, 4], s, 1, 2);
    System.Diagnostics.Debug.Assert(!IsContiguous(ts, tst));

    // Test reshape
    System.Diagnostics.Debug.Assert(CanReshapeWithoutCopy([2, 3, 4], s, [6, 4]));
    System.Diagnostics.Debug.Assert(!CanReshapeWithoutCopy(ts, tst, [2, 12]));

    Console.WriteLine("All tests passed.");
}

if (args.Length > 0 && args[0] == "test")
    RunTests();
else
    Main();
