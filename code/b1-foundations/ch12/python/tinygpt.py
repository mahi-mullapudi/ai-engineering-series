"""TinyGPT: a minimal decoder-only transformer, trainable on CPU.

Book 1, Chapter 12 — Capstone: Build TinyGPT.
A single readable PyTorch file: model, training loop, and sampling.
Trains on a small built-in corpus (Shakespeare excerpt) in minutes on CPU.

    python tinygpt.py              # train and sample
    pytest test_tinygpt.py -q      # fast shape and convergence checks
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


# region: config
@dataclass
class TinyGPTConfig:
    """All hyperparameters in one place."""
    vocab_size: int = 256         # byte-level, no tokeniser dependency
    block_size: int = 64          # context window
    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 128
    dropout: float = 0.1
    lr: float = 3e-4
    max_steps: int = 2000
    batch_size: int = 4
    eval_interval: int = 200
    device: str = "cpu"
    seed: int = 42                # set for reproducible loss curves
# endregion: config


# Built-in corpus: 1,000 characters of Coriolanus (public domain), repeated ten
# times below. Enough to overfit and prove the model works.
CORPUS = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die "
    "than to famish?\n\nAll:\nResolved. resolved.\n\nFirst Citizen:\nFirst, you "
    "know Caius Marcius is chief enemy to the people.\n\nAll:\nWe know't, we "
    "know't.\n\nFirst Citizen:\nLet us kill him, and we'll have corn at our own "
    "price. Is't a verdict?\n\nAll:\nNo more talking on't; let it be done: away, "
    "away!\n\nSecond Citizen:\nOne word, good citizens.\n\nFirst Citizen:\nWe are "
    "accounted poor citizens, the patricians good. What authority surfeits on "
    "would relieve us: if they would yield us but the superfluity, while it were "
    "wholesome, we might guess they relieved us humanely; but they think we are "
    "too dear: the leanness that afflicts us, the object of our misery, is as an "
    "inventory to particularise their abundance; our sufferance is a gain to them. "
    "Let us revenge this with our pikes, ere we become rakes: for the gods know I "
    "speak this in hunger for bread, not in thirst for revenge.\n"
) * 10  # 10,000 bytes, only 1,000 of them unique


# region: tokenise
def encode(text: str) -> list[int]:
    """Byte-level encoding. No tokeniser dependency."""
    return list(text.encode("utf-8"))


def decode(tokens: list[int]) -> str:
    """Byte-level decoding."""
    return bytes(tokens).decode("utf-8", errors="replace")
# endregion: tokenise


# region: data
def get_batch(
    data: torch.Tensor, cfg: TinyGPTConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random batch of (input, target) pairs from encoded data."""
    ix = torch.randint(len(data) - cfg.block_size, (cfg.batch_size,))
    x = torch.stack([data[i : i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x.to(cfg.device), y.to(cfg.device)
# endregion: data


# region: rmsnorm
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight
# endregion: rmsnorm


# region: attention
class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: TinyGPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        scale = 1.0 / math.sqrt(self.d_head)
        att = (q @ k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)

        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)
# endregion: attention


# region: block
class TransformerBlock(nn.Module):
    def __init__(self, cfg: TinyGPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
# endregion: block


# region: model
class TinyGPT(nn.Module):
    def __init__(self, cfg: TinyGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.tok_emb.weight = self.head.weight  # weight tying
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1)
            )
        return logits, loss

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
# endregion: model


# region: generate
@torch.no_grad()
def generate(
    model: TinyGPT,
    prompt: list[int],
    max_new_tokens: int = 100,
    temperature: float = 0.8,
) -> list[int]:
    """Autoregressive sampling with temperature."""
    model.eval()
    ctx = torch.tensor([prompt], dtype=torch.long, device=model.cfg.device)
    for _ in range(max_new_tokens):
        crop = ctx[:, -model.cfg.block_size:]
        logits, _ = model(crop)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        ctx = torch.cat([ctx, nxt], dim=1)
    return ctx[0].tolist()[len(prompt):]
# endregion: generate


# region: train
def train(cfg: TinyGPTConfig | None = None) -> tuple[TinyGPT, list[float]]:
    """Train TinyGPT on the built-in corpus. Returns model and loss history."""
    if cfg is None:
        cfg = TinyGPTConfig()

    torch.manual_seed(cfg.seed)

    data = torch.tensor(encode(CORPUS), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]

    model = TinyGPT(cfg).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    losses: list[float] = []
    model.train()
    for step in range(cfg.max_steps):
        x, y = get_batch(train_data, cfg)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % cfg.eval_interval == 0 or step == cfg.max_steps - 1:
            losses.append(loss.item())
            print(f"  step {step:4d} | loss {loss.item():.4f}")

    return model, losses
# endregion: train


# region: main
def main() -> None:
    cfg = TinyGPTConfig()
    print(f"TinyGPT: {cfg.n_layers} layers, {cfg.d_model} dim, {cfg.n_heads} heads")
    model, losses = train(cfg)
    print(f"\nParameters: {model.param_count():,}")
    print(f"Final loss: {losses[-1]:.4f}")
    print(f"\n--- Sample (temperature=0.8) ---")
    prompt = encode("First Citizen:\n")
    tokens = generate(model, prompt, max_new_tokens=200)
    print(decode(tokens))


if __name__ == "__main__":
    main()
# endregion: main
