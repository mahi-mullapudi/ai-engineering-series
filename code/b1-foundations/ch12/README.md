# Chapter 12 — Capstone: Build TinyGPT

A single readable PyTorch file containing the complete TinyGPT model, training
loop, and sampling function. Trains on CPU in minutes on a small built-in
corpus (Shakespeare excerpt, byte-level encoding).

## Why Python only

TinyGPT requires PyTorch for tensor operations, autograd, and GPU support.
There is no meaningful way to port a training loop to TypeScript or C# without
reimplementing an autograd engine, which would obscure the pedagogy rather than
illuminate it. The manifest declares `"parity": "none"` for this reason.

## Running

```bash
python python/tinygpt.py           # train and sample
python python/sample_stages.py     # the samples printed in Chapters 10 and 12
pytest python/test_tinygpt.py -q   # fast shape/convergence checks (~5s)
```

## Hardware

- **CPU (any modern laptop):** ~3 minutes for 2000 steps with default config
- **GPU (any CUDA device):** ~20 seconds. Set `device="cuda"` in config
