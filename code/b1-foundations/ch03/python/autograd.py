"""A dependency-free scalar reverse-mode autograd engine and two-layer MLP.

Book 1, Chapter 3 — Project P1: Mini Neural Network Library. The reader builds
this, keeps it, and understands every line. No NumPy, no PyTorch, no magic.

    python autograd.py
    pytest test_autograd.py -q
"""
from __future__ import annotations

import math

# region: value
class Value:
    """A scalar that tracks its computation graph for reverse-mode autodiff."""

    __slots__ = ("data", "grad", "_backward", "_prev", "label")

    def __init__(
        self, data: float, _children: tuple[Value, ...] = (), label: str = ""
    ):
        self.data = data
        self.grad = 0.0
        self._backward: callable = lambda: None
        self._prev = set(_children)
        self.label = label

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other))

        def _backward() -> None:
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: float) -> Value:
        return self + other

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other))

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __rsub__(self, other: float) -> Value:
        return Value(other) + (-self)

    def __pow__(self, n: int | float) -> Value:
        out = Value(self.data ** n, (self,))

        def _backward() -> None:
            self.grad += n * (self.data ** (n - 1)) * out.grad

        out._backward = _backward
        return out

    def __truediv__(self, other: Value | float) -> Value:
        return self * (other ** -1)

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,))

        def _backward() -> None:
            self.grad += (1 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(max(0.0, self.data), (self,))

        def _backward() -> None:
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        topo: list[Value] = []
        visited: set[int] = set()

        def build(v: Value) -> None:
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
# endregion: value


# region: neuron
def _seeded_random(seed: int) -> callable:
    """Portable LCG that produces identical sequences across Python, TS, and C#."""
    state = [seed & 0xFFFFFFFF]

    def next_val() -> float:
        state[0] = (state[0] * 1664525 + 1013904223) & 0xFFFFFFFF
        return (state[0] / 0xFFFFFFFF) * 2 - 1

    return next_val


class Neuron:
    """A single neuron with learnable weights and bias."""

    def __init__(self, n_in: int, rng: callable):
        self.w = [Value(rng()) for _ in range(n_in)]
        self.b = Value(0.0)

    def __call__(self, x: list[Value]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()

    def parameters(self) -> list[Value]:
        return self.w + [self.b]
# endregion: neuron


# region: mlp
class Layer:
    """A layer of neurons."""

    def __init__(self, n_in: int, n_out: int, rng: callable):
        self.neurons = [Neuron(n_in, rng) for _ in range(n_out)]

    def __call__(self, x: list[Value]) -> list[Value]:
        return [n(x) for n in self.neurons]

    def parameters(self) -> list[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    """Multi-layer perceptron: input -> hidden layers -> output."""

    def __init__(self, n_in: int, layer_sizes: list[int], seed: int = 42):
        rng = _seeded_random(seed)
        sizes = [n_in] + layer_sizes
        self.layers = [Layer(sizes[i], sizes[i + 1], rng) for i in range(len(layer_sizes))]

    def __call__(self, x: list[float]) -> list[Value]:
        xv = [Value(xi) for xi in x]
        for layer in self.layers:
            xv = layer(xv)
        return xv

    def parameters(self) -> list[Value]:
        return [p for layer in self.layers for p in layer.parameters()]
# endregion: mlp


# region: train
def main() -> None:
    """Train a two-layer MLP on a 2-D toy classification problem."""

    # XOR-like dataset: four quadrants, labels +1 or -1
    xs = [[2.0, 3.0], [-1.0, -2.0], [3.0, -1.0], [-2.0, 1.5]]
    ys = [1.0, 1.0, -1.0, -1.0]

    model = MLP(2, [4, 1], seed=42)

    lr = 0.1
    for step in range(200):
        # Forward pass
        preds = [model(x)[0] for x in xs]
        loss = sum((p - Value(y)) ** 2 for p, y in zip(preds, ys))

        # Backward pass
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()

        # Update
        for p in model.parameters():
            p.data -= lr * p.grad

        if step % 40 == 0:
            print(f"step {step:3d} | loss = {loss.data:.6f}")

    print(f"step 199 | loss = {loss.data:.6f}")
# endregion: train


if __name__ == "__main__":
    main()
