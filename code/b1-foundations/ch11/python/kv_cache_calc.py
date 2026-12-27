"""KV-cache size calculator and arithmetic intensity reporter.

Book 1, Chapter 11 — Modern Architecture Variants.
Dependency-free Python. Computes KV-cache size in bytes for MHA, MQA, and GQA
given a model config and traffic shape, and reports the arithmetic intensity of
attention to show why it is memory-bound.

    python kv_cache_calc.py
    pytest test_kv_cache_calc.py
"""
from __future__ import annotations

import math


# region: config
class ModelConfig:
    """Transformer model configuration for KV-cache calculations."""

    def __init__(
        self,
        name: str,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        n_layers: int,
        dtype_bytes: int = 2,
    ) -> None:
        self.name = name
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_layers = n_layers
        self.dtype_bytes = dtype_bytes
        self.d_head = d_model // n_heads
# endregion: config


# region: kv-cache-size
def kv_cache_bytes(
    config: ModelConfig,
    seq_len: int,
    batch_size: int = 1,
) -> int:
    """Total KV-cache memory in bytes.

    Each layer stores keys and values for every KV head. The shape per layer is:
        2 (K and V) * n_kv_heads * seq_len * d_head * dtype_bytes
    Multiply by n_layers and batch_size.
    """
    per_layer = 2 * config.n_kv_heads * seq_len * config.d_head * config.dtype_bytes
    return per_layer * config.n_layers * batch_size
# endregion: kv-cache-size


# region: compare
def compare_attention_schemes(
    d_model: int,
    n_heads: int,
    n_layers: int,
    seq_len: int,
    batch_size: int = 1,
    dtype_bytes: int = 2,
) -> dict[str, int]:
    """Compare MHA, MQA, and GQA (groups=n_heads//8) cache sizes in bytes."""
    gqa_groups = max(n_heads // 8, 1)
    configs = {
        "MHA": ModelConfig("mha", d_model, n_heads, n_heads, n_layers, dtype_bytes),
        "GQA": ModelConfig(
            "gqa", d_model, n_heads, gqa_groups, n_layers, dtype_bytes
        ),
        "MQA": ModelConfig("mqa", d_model, n_heads, 1, n_layers, dtype_bytes),
    }
    return {
        name: kv_cache_bytes(c, seq_len, batch_size) for name, c in configs.items()
    }
# endregion: compare


# region: arithmetic-intensity
def attention_arithmetic_intensity(
    seq_len: int,
    d_head: int,
    dtype_bytes: int = 2,
) -> float:
    """Arithmetic intensity of *naive* attention (FLOPs per byte of HBM traffic).

    Naive (non-fused) attention materialises the score matrix in HBM,
    reading Q, K, V, writing scores, reading scores for softmax, writing
    softmax output, reading it again for the V multiply, and writing O.

    Model:
      FLOPs  = 4 * T^2 * d_h  (QK^T + scores@V)
      Bytes  = (4*T*d_h + 2*T^2) * dtype_bytes
               (Q,K,V reads + O write = 4*T*d_h; score matrix written
                then read = 2*T^2; softmax intermediate omitted for clarity)

    On an A100 (312 TFLOPS, 2 TB/s), the ridge point is ~156 FLOPs/byte.
    Naive attention never crosses this ridge because the asymptote is
    2*d_h/b = 128 FLOPs/byte at d_h=128, FP16.
    """
    flops = 4 * seq_len * seq_len * d_head
    bytes_moved = (
        4 * seq_len * d_head * dtype_bytes  # Q, K, V reads + O write
        + 2 * seq_len * seq_len * dtype_bytes  # score matrix write + read
    )
    return flops / bytes_moved if bytes_moved > 0 else 0.0
# endregion: arithmetic-intensity


def _format_bytes(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.2f} MiB"
    return f"{n / (1 << 10):.2f} KiB"


# region: main
def main() -> None:
    print("=== KV-Cache Size Comparison ===")
    print()
    print("Model: Llama-3-70B-style (d=8192, 64 heads, 80 layers, FP16)")
    print("Sequence length: 4096, Batch size: 32")
    print()

    results = compare_attention_schemes(
        d_model=8192, n_heads=64, n_layers=80,
        seq_len=4096, batch_size=32, dtype_bytes=2,
    )
    for scheme, size in results.items():
        print(f"  {scheme:4s}: {_format_bytes(size)}")
    mha = results["MHA"]
    gqa = results["GQA"]
    mqa = results["MQA"]
    print()
    print(f"  GQA saves {(1 - gqa/mha)*100:.0f}% vs MHA")
    print(f"  MQA saves {(1 - mqa/mha)*100:.0f}% vs MHA")

    print()
    print("=== Arithmetic Intensity of Attention ===")
    print()
    print(f"  {'Seq len':<10} {'d_head':<8} {'FLOPs/byte':<12} {'Bound'}")
    ridge = 156.0  # A100 ridge point
    for sl in [128, 512, 2048, 8192]:
        ai = attention_arithmetic_intensity(sl, d_head=128, dtype_bytes=2)
        bound = "compute" if ai > ridge else "memory"
        print(f"  {sl:<10} {128:<8} {ai:<12.1f} {bound}")


if __name__ == "__main__":
    main()
# endregion: main
