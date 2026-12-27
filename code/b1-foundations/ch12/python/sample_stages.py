"""Reproduce the sampled text printed in Chapters 10 and 12.

Trains TinyGPT with the default config (seed 42), exactly as tinygpt.py does,
and samples it at steps 0, 100, 500 and 2000 (Chapter 12). Then it samples the
finished model at three temperatures (Chapter 10). Sampling saves and restores
the random state, so the training run is unchanged.

    python sample_stages.py

Expect the same text on the same machine and PyTorch version. Another platform
can round differently and drift.
"""
from __future__ import annotations

import torch

from tinygpt import CORPUS, TinyGPT, TinyGPTConfig, encode, generate, get_batch

CHECKPOINTS = (0, 100, 500)
TEMPERATURES = (0.2, 0.8, 1.5)
SAMPLE_SEED = 42


def printable(tokens: list[int]) -> str:
    """Keep printable ASCII and newlines; show other bytes as \\x escapes."""
    return "".join(
        chr(b) if 32 <= b < 127 or b == 10 else f"\\x{b:02x}" for b in tokens
    )


def sample(model: TinyGPT, prompt: str, length: int, temperature: float) -> str:
    """Sample without disturbing the random state or the train/eval mode."""
    state = torch.get_rng_state()
    was_training = model.training
    torch.manual_seed(SAMPLE_SEED)
    tokens = generate(model, encode(prompt), length, temperature)
    torch.set_rng_state(state)
    model.train(was_training)
    return printable(tokens)


def train_with_samples(
    cfg: TinyGPTConfig,
) -> tuple[TinyGPT, float, dict[int, str]]:
    """The tinygpt.train loop, plus a sample at each checkpoint step."""
    torch.manual_seed(cfg.seed)
    data = torch.tensor(encode(CORPUS), dtype=torch.long)
    train_data = data[: int(0.9 * len(data))]
    model = TinyGPT(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    samples: dict[int, str] = {}
    model.train()
    for step in range(cfg.max_steps):
        if step in CHECKPOINTS:
            samples[step] = sample(model, "\n", 100, 0.8)
        x, y = get_batch(train_data, cfg)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    samples[cfg.max_steps] = sample(model, "\n", 100, 0.8)
    return model, loss.item(), samples


def main() -> None:
    model, final_loss, samples = train_with_samples(TinyGPTConfig())
    print(f"Final training loss: {final_loss:.4f}")
    for step, text in samples.items():
        print(f"\n--- Step {step}, temperature 0.8 ---\n{text}")
    for temperature in TEMPERATURES:
        print(f"\n--- Finished model, temperature {temperature} ---")
        print(sample(model, "First Citizen:\n", 180, temperature))


if __name__ == "__main__":
    main()
