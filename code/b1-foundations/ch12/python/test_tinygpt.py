"""Fast tests for TinyGPT — shape checks and convergence on a fixed seed.

These run in seconds, not minutes. They do not train to completion; they
assert that shapes are correct, that the loss decreases over a handful of
steps, and that generation produces the configured number of tokens.

    pytest test_tinygpt.py -q
"""
import torch
from tinygpt import TinyGPTConfig, TinyGPT, encode, decode, generate, get_batch, train


def test_model_output_shape():
    cfg = TinyGPTConfig(vocab_size=256, block_size=16, n_layers=2, n_heads=2, d_model=32)
    model = TinyGPT(cfg)
    x = torch.randint(0, 256, (2, 16))
    logits, loss = model(x)
    assert logits.shape == (2, 16, 256)
    assert loss is None


def test_model_loss_shape():
    cfg = TinyGPTConfig(vocab_size=256, block_size=16, n_layers=2, n_heads=2, d_model=32)
    model = TinyGPT(cfg)
    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))
    logits, loss = model(x, y)
    assert logits.shape == (2, 16, 256)
    assert loss is not None
    assert loss.ndim == 0  # scalar


def test_loss_decreases():
    """On a fixed seed, loss must decrease over 50 steps."""
    torch.manual_seed(42)
    cfg = TinyGPTConfig(
        vocab_size=256, block_size=16, n_layers=2, n_heads=2,
        d_model=64, batch_size=8, max_steps=50, eval_interval=10,
        dropout=0.0, lr=1e-3,
    )
    _, losses = train(cfg)
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"


def test_generate_token_count():
    cfg = TinyGPTConfig(vocab_size=256, block_size=16, n_layers=2, n_heads=2, d_model=32)
    model = TinyGPT(cfg)
    prompt = encode("Hello")
    n = 20
    tokens = generate(model, prompt, max_new_tokens=n, temperature=1.0)
    assert len(tokens) == n


def test_encode_decode_roundtrip():
    text = "Hello, world!"
    assert decode(encode(text)) == text
