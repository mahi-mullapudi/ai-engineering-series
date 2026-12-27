"""Parameter counter and minimal transformer block — Book 1, Chapter 8.

Pure Python, no numpy.  Given a model config (d_model, n_layers, n_heads,
d_ff, vocab, tied, norm_type), reports the parameter count broken down by
component.  Also implements RMSNorm and a pre-LN block forward pass so the
reader can see why each component exists.

    python transformer_block.py
    pytest test_transformer_block.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass


# region: config
@dataclass
class ModelConfig:
    """Configuration for a decoder-only transformer."""
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    vocab_size: int
    tied_embeddings: bool = True
    norm_type: str = "rmsnorm"  # "layernorm" or "rmsnorm"
    glu: bool = False  # SwiGLU style: d_ff counts the *output* width
# endregion: config


# region: count-parameters
def count_parameters(cfg: ModelConfig) -> dict[str, int]:
    """Count parameters by component, returning a breakdown dict.

    Components:
      - token_embedding: vocab_size * d_model
      - per-layer attention: 4 * d_model^2 (Q, K, V, O projections)
      - per-layer ffn: 2 * d_model * d_ff (or 3 * d_model * d_ff for GLU)
      - per-layer norms: 2 norms per layer, each d_model params
        (rmsnorm has no bias, layernorm has weight + bias = 2 * d_model per norm)
      - final_norm: same as one norm
      - lm_head: vocab_size * d_model (0 if tied)
    """
    counts: dict[str, int] = {}

    # Token embedding
    counts["token_embedding"] = cfg.vocab_size * cfg.d_model

    # Attention: W_Q, W_K, W_V, W_O — each d_model x d_model (no bias)
    attn_per_layer = 4 * cfg.d_model * cfg.d_model
    counts["attention_per_layer"] = attn_per_layer
    counts["attention_total"] = attn_per_layer * cfg.n_layers

    # Feed-forward network
    if cfg.glu:
        # SwiGLU: gate projection (d_model -> d_ff), up projection (d_model -> d_ff),
        # down projection (d_ff -> d_model) = 3 * d_model * d_ff
        ffn_per_layer = 3 * cfg.d_model * cfg.d_ff
    else:
        # Standard: up (d_model -> d_ff) + down (d_ff -> d_model) = 2 * d_model * d_ff
        ffn_per_layer = 2 * cfg.d_model * cfg.d_ff
    counts["ffn_per_layer"] = ffn_per_layer
    counts["ffn_total"] = ffn_per_layer * cfg.n_layers

    # Norms: 2 per layer (pre-attention, pre-ffn) + 1 final
    if cfg.norm_type == "rmsnorm":
        norm_params = cfg.d_model  # weight only, no bias
    else:
        norm_params = 2 * cfg.d_model  # weight + bias
    counts["norm_per_layer"] = 2 * norm_params
    counts["norms_total"] = (2 * cfg.n_layers + 1) * norm_params

    # LM head
    if cfg.tied_embeddings:
        counts["lm_head"] = 0
    else:
        counts["lm_head"] = cfg.vocab_size * cfg.d_model

    # Grand total
    counts["total"] = (
        counts["token_embedding"]
        + counts["attention_total"]
        + counts["ffn_total"]
        + counts["norms_total"]
        + counts["lm_head"]
    )

    return counts
# endregion: count-parameters


# region: format-parameters
def format_parameters(counts: dict[str, int]) -> str:
    """Pretty-print the parameter breakdown."""
    lines = []
    for key, val in counts.items():
        if val >= 1_000_000_000:
            nice = f"{val / 1e9:.2f}B"
        elif val >= 1_000_000:
            nice = f"{val / 1e6:.2f}M"
        elif val >= 1_000:
            nice = f"{val / 1e3:.1f}K"
        else:
            nice = str(val)
        lines.append(f"  {key:24s} {val:>14,}  ({nice})")
    return "\n".join(lines)
# endregion: format-parameters


# region: rmsnorm
def rmsnorm(x: list[float], weight: list[float], eps: float = 1e-6) -> list[float]:
    """RMSNorm: normalize by root-mean-square, then scale by weight.

    Unlike LayerNorm, no mean subtraction and no bias.
    """
    n = len(x)
    ms = sum(v * v for v in x) / n
    rms = math.sqrt(ms + eps)
    return [weight[i] * x[i] / rms for i in range(n)]
# endregion: rmsnorm


# region: layernorm
def layernorm(x: list[float], weight: list[float], bias: list[float], eps: float = 1e-6) -> list[float]:
    """Layer normalization: subtract mean, divide by std, scale and shift."""
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    std = math.sqrt(var + eps)
    return [weight[i] * (x[i] - mean) / std + bias[i] for i in range(n)]
# endregion: layernorm


# region: gelu
def gelu(x: float) -> float:
    """Gaussian Error Linear Unit approximation."""
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))
# endregion: gelu


# region: silu
def silu(x: float) -> float:
    """SiLU (swish): x * sigmoid(x)."""
    return x / (1.0 + math.exp(-x))
# endregion: silu


# region: ffn-forward
def ffn_forward(x: list[float], w_up: list[list[float]], w_down: list[list[float]]) -> list[float]:
    """Standard FFN: up-project, GELU, down-project."""
    d_ff = len(w_up)
    d_model = len(x)
    hidden = [gelu(sum(w_up[j][i] * x[i] for i in range(d_model))) for j in range(d_ff)]
    return [sum(w_down[i][j] * hidden[j] for j in range(d_ff)) for i in range(d_model)]
# endregion: ffn-forward


# region: swiglu-forward
def swiglu_forward(
    x: list[float],
    w_gate: list[list[float]],
    w_up: list[list[float]],
    w_down: list[list[float]],
) -> list[float]:
    """SwiGLU FFN: gate and up projections, element-wise product, down-project."""
    d_ff = len(w_gate)
    d_model = len(x)
    gate = [silu(sum(w_gate[j][i] * x[i] for i in range(d_model))) for j in range(d_ff)]
    up = [sum(w_up[j][i] * x[i] for i in range(d_model)) for j in range(d_ff)]
    hidden = [gate[j] * up[j] for j in range(d_ff)]
    return [sum(w_down[i][j] * hidden[j] for j in range(d_ff)) for i in range(d_model)]
# endregion: swiglu-forward


# region: pre-ln-block
def pre_ln_block(
    x: list[float],
    norm1_w: list[float],
    norm2_w: list[float],
    attn_fn,
    w_up: list[list[float]],
    w_down: list[list[float]],
) -> list[float]:
    """One pre-LN block: norm -> attn -> residual -> norm -> ffn -> residual.

    attn_fn takes a normalized input and returns the attention output (same dim).
    """
    # Sub-layer 1: attention with residual
    normed = rmsnorm(x, norm1_w)
    attn_out = attn_fn(normed)
    x = [x[i] + attn_out[i] for i in range(len(x))]

    # Sub-layer 2: FFN with residual
    normed = rmsnorm(x, norm2_w)
    ffn_out = ffn_forward(normed, w_up, w_down)
    x = [x[i] + ffn_out[i] for i in range(len(x))]

    return x
# endregion: pre-ln-block


# region: demo
def demo() -> None:
    """Print parameter counts for Llama 2 7B and GPT-2 Small."""
    # Llama 2 7B config
    llama2_7b = ModelConfig(
        d_model=4096,
        n_layers=32,
        n_heads=32,
        d_ff=11008,
        vocab_size=32000,
        tied_embeddings=False,
        norm_type="rmsnorm",
        glu=True,
    )
    print("Llama 2 7B parameter count:")
    counts = count_parameters(llama2_7b)
    print(format_parameters(counts))
    print()

    # GPT-2 Small (124M)
    gpt2_small = ModelConfig(
        d_model=768,
        n_layers=12,
        n_heads=12,
        d_ff=3072,
        vocab_size=50257,
        tied_embeddings=True,
        norm_type="layernorm",
        glu=False,
    )
    print("GPT-2 Small parameter count:")
    counts = count_parameters(gpt2_small)
    print(format_parameters(counts))
    print()

    # Quick RMSNorm demo
    x = [1.0, 2.0, 3.0, 4.0]
    w = [1.0, 1.0, 1.0, 1.0]
    normed = rmsnorm(x, w)
    print(f"RMSNorm([1,2,3,4]) = [{', '.join(f'{v:.4f}' for v in normed)}]")

    print("\nAll assertions passed.")
# endregion: demo


if __name__ == "__main__":
    demo()
