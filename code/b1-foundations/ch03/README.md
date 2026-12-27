# Chapter 3: Neural Networks from Scratch

Companion code for Book 1, Chapter 3. A dependency-free scalar reverse-mode
autograd engine and a two-layer MLP trained on a 2-D classification problem.

## Running

```bash
python python/autograd.py
node typescript/autograd.ts
dotnet run csharp/Autograd.cs
```

## Testing

```bash
pytest python/test_autograd.py -q
node --test typescript/autograd.test.ts
dotnet run csharp/Autograd.cs -- test
```

## What this builds

A `Value` class that supports `+`, `*`, `**`, `tanh`, `relu`, and `.backward()`.
On top of that, a `Neuron`, `Layer`, and `MLP` class that together form a
trainable network. The training loop demonstrates gradient descent on a toy
dataset.

All three ports use the same seeded RNG and produce identical output.
