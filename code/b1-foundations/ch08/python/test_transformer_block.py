"""Tests for the transformer block implementation — Book 1, Chapter 8."""
from __future__ import annotations

import math

from transformer_block import (
    ModelConfig,
    count_parameters,
    rmsnorm,
    layernorm,
    gelu,
    silu,
    ffn_forward,
    pre_ln_block,
)


def test_llama2_7b_parameter_count() -> None:
    """Reproduce the published ~6.74B parameter count for Llama 2 7B.

    The published "7B" figure includes all parameters. Our counter does not
    include positional embeddings (RoPE is computed, not stored) or biases
    (Llama has none). The expected count from the model card is approximately
    6.74B. We allow 1% tolerance for rounding differences in published figures.
    """
    cfg = ModelConfig(
        d_model=4096,
        n_layers=32,
        n_heads=32,
        d_ff=11008,
        vocab_size=32000,
        tied_embeddings=False,
        norm_type="rmsnorm",
        glu=True,
    )
    counts = count_parameters(cfg)
    total = counts["total"]
    # Expected: ~6.74B (the actual is 6,738,415,616 from model card)
    expected = 6_738_415_616
    tolerance = 0.01
    assert abs(total - expected) / expected < tolerance, (
        f"Llama 2 7B: got {total:,}, expected ~{expected:,}"
    )


def test_gpt2_small_parameter_count() -> None:
    """Reproduce roughly the published 124M for GPT-2 Small.

    GPT-2 published 124M. Our count excludes positional embeddings (1024*768 =
    786K) and per-layer biases.  With those excluded we expect ~123.6M;
    the difference is the position embeddings + biases which our simple
    counter omits.  We just check it's in the right order of magnitude.
    """
    cfg = ModelConfig(
        d_model=768,
        n_layers=12,
        n_heads=12,
        d_ff=3072,
        vocab_size=50257,
        tied_embeddings=True,
        norm_type="layernorm",
        glu=False,
    )
    counts = count_parameters(cfg)
    total = counts["total"]
    # Our simplified model (no positional embedding, no biases in attn/ffn)
    # should produce ~95-110M
    assert 80_000_000 < total < 130_000_000, f"GPT-2 Small: got {total:,}"


def test_rmsnorm_unit_weight() -> None:
    """With unit weights, RMSNorm just divides by the RMS."""
    x = [3.0, 4.0]
    w = [1.0, 1.0]
    result = rmsnorm(x, w)
    rms = math.sqrt((9.0 + 16.0) / 2)
    assert abs(result[0] - 3.0 / rms) < 1e-6
    assert abs(result[1] - 4.0 / rms) < 1e-6


def test_rmsnorm_preserves_dimension() -> None:
    x = [1.0, 2.0, 3.0, 4.0]
    w = [1.0, 1.0, 1.0, 1.0]
    assert len(rmsnorm(x, w)) == 4


def test_layernorm_zero_mean() -> None:
    """After LayerNorm with unit weight and zero bias, mean should be ~0."""
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    w = [1.0] * 5
    b = [0.0] * 5
    result = layernorm(x, w, b)
    mean = sum(result) / len(result)
    assert abs(mean) < 1e-6


def test_gelu_at_zero() -> None:
    """GELU(0) = 0."""
    assert abs(gelu(0.0)) < 1e-10


def test_silu_at_zero() -> None:
    """SiLU(0) = 0."""
    assert abs(silu(0.0)) < 1e-10


def test_pre_ln_block_residual() -> None:
    """The block output differs from input (it's not identity) but preserves dim."""
    d = 4
    x = [1.0, 0.5, -0.5, 0.2]
    norm_w = [1.0] * d
    d_ff = 8
    w_up = [[0.1 * (i + j) for i in range(d)] for j in range(d_ff)]
    w_down = [[0.1 * (i + j) for j in range(d_ff)] for i in range(d)]

    def dummy_attn(normed):
        return [v * 0.1 for v in normed]

    out = pre_ln_block(x, norm_w, norm_w, dummy_attn, w_up, w_down)
    assert len(out) == d
    # Output should differ from input due to the transformations
    assert any(abs(out[i] - x[i]) > 1e-6 for i in range(d))


def test_tied_vs_untied() -> None:
    """Tied embeddings should save vocab_size * d_model parameters."""
    cfg_tied = ModelConfig(d_model=512, n_layers=6, n_heads=8, d_ff=2048,
                           vocab_size=10000, tied_embeddings=True)
    cfg_untied = ModelConfig(d_model=512, n_layers=6, n_heads=8, d_ff=2048,
                              vocab_size=10000, tied_embeddings=False)
    diff = count_parameters(cfg_untied)["total"] - count_parameters(cfg_tied)["total"]
    assert diff == 10000 * 512


if __name__ == "__main__":
    import sys
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            sys.exit(1)
    print(f"\n{len(tests)} tests passed.")
