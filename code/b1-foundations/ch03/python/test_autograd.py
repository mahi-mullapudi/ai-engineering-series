"""Tests for the scalar autograd engine and MLP.

    pytest test_autograd.py -q
"""
from __future__ import annotations

from autograd import MLP, Value


def test_add_backward() -> None:
    a = Value(2.0)
    b = Value(3.0)
    c = a + b
    c.backward()
    assert a.grad == 1.0
    assert b.grad == 1.0


def test_mul_backward() -> None:
    a = Value(2.0)
    b = Value(-3.0)
    c = a * b
    c.backward()
    assert a.grad == -3.0
    assert b.grad == 2.0


def test_tanh_backward() -> None:
    import math

    x = Value(0.0)
    y = x.tanh()
    y.backward()
    assert abs(x.grad - 1.0) < 1e-7  # tanh'(0) = 1


def test_chain_rule() -> None:
    a = Value(2.0)
    b = Value(3.0)
    c = a * b
    d = c + a
    d.backward()
    # d = a*b + a, dd/da = b + 1 = 4, dd/db = a = 2
    assert abs(a.grad - 4.0) < 1e-7
    assert abs(b.grad - 2.0) < 1e-7


def test_mlp_trains() -> None:
    xs = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]]
    ys = [1.0, 1.0, -1.0, -1.0]

    model = MLP(2, [4, 1], seed=42)

    for _ in range(200):
        preds = [model(x)[0] for x in xs]
        loss = sum((p - Value(y)) ** 2 for p, y in zip(preds, ys))
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= 0.1 * p.grad

    assert loss.data < 1.0, f"loss did not converge: {loss.data}"


if __name__ == "__main__":
    test_add_backward()
    test_mul_backward()
    test_tanh_backward()
    test_chain_rule()
    test_mlp_trains()
    print("All tests passed.")
