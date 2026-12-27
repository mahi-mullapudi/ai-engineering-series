"""SGD, SGD+momentum, Adam, and AdamW on a shared deterministic objective.

Book 1, Chapter 4 — demonstrates how four optimizers produce different
trajectories on the same problem. Includes cosine schedule with linear
warmup and global-norm gradient clipping.

    python optimizers.py
    pytest test_optimizers.py -q
"""
from __future__ import annotations

import math

# region: optimizers
class Param:
    """A single learnable parameter with its gradient."""

    __slots__ = ("data", "grad")

    def __init__(self, data: float):
        self.data = data
        self.grad = 0.0


class SGD:
    """Vanilla stochastic gradient descent."""

    def __init__(self, params: list[Param], lr: float = 0.01):
        self.params = params
        self.lr = lr

    def step(self) -> None:
        for p in self.params:
            p.data -= self.lr * p.grad

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = 0.0


class SGDMomentum:
    """SGD with classical momentum (Polyak, 1964)."""

    def __init__(
        self, params: list[Param], lr: float = 0.01, momentum: float = 0.9
    ):
        self.params = params
        self.lr = lr
        self.momentum = momentum
        self.velocities = [0.0] * len(params)

    def step(self) -> None:
        for i, p in enumerate(self.params):
            self.velocities[i] = self.momentum * self.velocities[i] + p.grad
            p.data -= self.lr * self.velocities[i]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = 0.0


class Adam:
    """Adam optimizer (Kingma & Ba, 2014). Weight decay is L2, coupled."""

    def __init__(
        self,
        params: list[Param],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [0.0] * len(params)
        self.v = [0.0] * len(params)
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            if self.weight_decay != 0.0:
                g = g + self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = 0.0


class AdamW:
    """AdamW: decoupled weight decay (Loshchilov & Hutter, 2017)."""

    def __init__(
        self,
        params: list[Param],
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [0.0] * len(params)
        self.v = [0.0] * len(params)
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * g * g
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            # Decay and the adaptive step both apply to the same theta_t: the
            # decay term must not see the theta already moved by the adaptive
            # step, or it decays the new point instead of the old one.
            p.data = (
                (1 - self.lr * self.weight_decay) * p.data
                - self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
            )

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = 0.0
# endregion: optimizers


# region: schedule
def cosine_with_warmup(step: int, total_steps: int, warmup_steps: int) -> float:
    """Returns a learning-rate multiplier in [0, 1]."""
    if step < warmup_steps:
        return step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))
# endregion: schedule


# region: clip
def clip_grad_global_norm(params: list[Param], max_norm: float) -> float:
    """Clip gradients by global norm. Returns the original norm."""
    total_norm = math.sqrt(sum(p.grad ** 2 for p in params))
    if total_norm > max_norm:
        scale = max_norm / total_norm
        for p in params:
            p.grad *= scale
    return total_norm
# endregion: clip


# region: objective
def quadratic_with_noise(params: list[Param], seed_offset: int) -> float:
    """f(x, y) = 10*x^2 + y^2, plus a deterministic wiggle on the returned loss.

    The gradients are exact. The 10:1 curvature ratio makes SGD crawl along y.
    """
    x, y = params[0].data, params[1].data
    # Deterministic noise from seed so runs reproduce
    noise = math.sin(seed_offset * 0.1) * 0.01
    loss = 10.0 * x * x + y * y + noise
    params[0].grad = 20.0 * x
    params[1].grad = 2.0 * y
    return loss
# endregion: objective


# region: train
def run_optimizer(name: str, opt_class: type, kwargs: dict, steps: int = 100) -> list[float]:
    """Train on the quadratic objective and return the loss trajectory."""
    params = [Param(5.0), Param(5.0)]
    opt = opt_class(params, **kwargs)
    losses: list[float] = []
    for step in range(steps):
        opt.zero_grad()
        loss = quadratic_with_noise(params, step)
        losses.append(loss)
        opt.step()
    return losses


def main() -> None:
    configs = [
        ("SGD", SGD, {"lr": 0.01}),
        ("SGD+momentum", SGDMomentum, {"lr": 0.01, "momentum": 0.9}),
        ("Adam", Adam, {"lr": 0.1}),
        ("AdamW", AdamW, {"lr": 0.1, "weight_decay": 0.01}),
    ]

    for name, cls, kwargs in configs:
        losses = run_optimizer(name, cls, kwargs)
        print(f"{name:14s} | start={losses[0]:8.4f} | end={losses[-1]:8.4f}")
# endregion: train


if __name__ == "__main__":
    main()
