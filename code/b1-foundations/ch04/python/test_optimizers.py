"""Tests for optimizer implementations.

    pytest test_optimizers.py -q
"""
from __future__ import annotations

import math

from optimizers import (
    Adam,
    AdamW,
    Param,
    SGD,
    SGDMomentum,
    clip_grad_global_norm,
    cosine_with_warmup,
    quadratic_with_noise,
)


def test_sgd_decreases_loss() -> None:
    params = [Param(5.0), Param(5.0)]
    opt = SGD(params, lr=0.01)
    first_loss = quadratic_with_noise(params, 0)
    opt.step()
    opt.zero_grad()
    second_loss = quadratic_with_noise(params, 1)
    assert second_loss < first_loss


def test_momentum_faster_than_sgd() -> None:
    params_sgd = [Param(5.0), Param(5.0)]
    params_mom = [Param(5.0), Param(5.0)]
    opt_sgd = SGD(params_sgd, lr=0.01)
    opt_mom = SGDMomentum(params_mom, lr=0.01, momentum=0.9)

    for step in range(50):
        opt_sgd.zero_grad()
        quadratic_with_noise(params_sgd, step)
        opt_sgd.step()
        opt_mom.zero_grad()
        quadratic_with_noise(params_mom, step)
        opt_mom.step()

    loss_sgd = 10 * params_sgd[0].data ** 2 + params_sgd[1].data ** 2
    loss_mom = 10 * params_mom[0].data ** 2 + params_mom[1].data ** 2
    assert loss_mom < loss_sgd


def test_adam_differs_from_adamw_with_weight_decay() -> None:
    """The test that proves decoupled weight decay matters."""
    wd = 0.1
    params_adam = [Param(5.0), Param(5.0)]
    params_adamw = [Param(5.0), Param(5.0)]
    opt_adam = Adam(params_adam, lr=0.1, weight_decay=wd)
    opt_adamw = AdamW(params_adamw, lr=0.1, weight_decay=wd)

    for step in range(30):
        opt_adam.zero_grad()
        quadratic_with_noise(params_adam, step)
        opt_adam.step()
        opt_adamw.zero_grad()
        quadratic_with_noise(params_adamw, step)
        opt_adamw.step()

    # With weight decay set, Adam and AdamW must produce different parameters
    assert abs(params_adam[0].data - params_adamw[0].data) > 1e-4, (
        "Adam and AdamW produced the same parameters — decoupling is broken"
    )


def test_adamw_decays_from_old_theta_not_updated_theta() -> None:
    """Regression for a bug where decay compounded onto the adaptive step.

    The correct update is theta_{t+1} = (1 - lr*wd)*theta_t - lr*u_t, with
    both terms computed from the same theta_t. A sequential implementation
    that applies decay to the already-updated theta instead computes
    (theta_t - lr*u_t) * (1 - lr*wd), which is a different number whenever
    lr*wd is non-negligible.
    """
    lr, wd, beta1, beta2, eps = 0.1, 0.1, 0.9, 0.999, 1e-8
    theta0 = 5.0

    params = [Param(theta0)]
    opt = AdamW(params, lr=lr, beta1=beta1, beta2=beta2, eps=eps, weight_decay=wd)
    opt.zero_grad()
    quadratic_with_noise([params[0], Param(0.0)], 0)
    opt.step()

    g = 20.0 * theta0
    m_hat = ((1 - beta1) * g) / (1 - beta1)
    v_hat = ((1 - beta2) * g * g) / (1 - beta2)
    u = m_hat / (math.sqrt(v_hat) + eps)

    correct = (1 - lr * wd) * theta0 - lr * u
    buggy_sequential = (theta0 - lr * u) * (1 - lr * wd)

    assert abs(params[0].data - correct) < 1e-9, (
        f"expected decoupled decay from theta_t ({correct}), got {params[0].data}"
    )
    assert abs(params[0].data - buggy_sequential) > 1e-4, (
        "AdamW matches the sequential (theta - lr*u)*(1 - lr*wd) form, "
        "which decays the post-update theta instead of theta_t"
    )


def test_cosine_schedule() -> None:
    total, warmup = 100, 10
    assert cosine_with_warmup(0, total, warmup) == 0.0
    assert abs(cosine_with_warmup(warmup, total, warmup) - 1.0) < 1e-7
    assert abs(cosine_with_warmup(total, total, warmup) - 0.0) < 0.01


def test_gradient_clipping() -> None:
    params = [Param(0.0), Param(0.0)]
    params[0].grad = 3.0
    params[1].grad = 4.0
    norm = clip_grad_global_norm(params, max_norm=2.5)
    assert abs(norm - 5.0) < 1e-7
    clipped_norm = math.sqrt(params[0].grad ** 2 + params[1].grad ** 2)
    assert abs(clipped_norm - 2.5) < 1e-6


if __name__ == "__main__":
    test_sgd_decreases_loss()
    test_momentum_faster_than_sgd()
    test_adam_differs_from_adamw_with_weight_decay()
    test_adamw_decays_from_old_theta_not_updated_theta()
    test_cosine_schedule()
    test_gradient_clipping()
    print("All tests passed.")
