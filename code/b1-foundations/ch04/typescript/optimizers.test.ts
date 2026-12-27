import { describe, it } from "node:test";
import assert from "node:assert/strict";

class Param {
  data: number; grad: number;
  constructor(data: number) { this.data = data; this.grad = 0.0; }
}

function quadraticWithNoise(params: Param[], seedOffset: number): number {
  const x = params[0].data, y = params[1].data;
  params[0].grad = 20.0 * x;
  params[1].grad = 2.0 * y;
  return 10.0 * x * x + y * y + Math.sin(seedOffset * 0.1) * 0.01;
}

class Adam {
  m: number[];
  v: number[];
  t: number = 0;
  params: Param[];
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  wd: number;

  constructor(params: Param[], lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = 0.0) {
    this.params = params; this.lr = lr; this.beta1 = beta1; this.beta2 = beta2; this.eps = eps; this.wd = wd;
    this.m = new Array(params.length).fill(0); this.v = new Array(params.length).fill(0);
  }
  step(): void {
    this.t++;
    for (let i = 0; i < this.params.length; i++) {
      let g = this.params[i].grad;
      if (this.wd !== 0) g += this.wd * this.params[i].data;
      this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * g;
      this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * g * g;
      const mH = this.m[i] / (1 - this.beta1 ** this.t);
      const vH = this.v[i] / (1 - this.beta2 ** this.t);
      this.params[i].data -= this.lr * mH / (Math.sqrt(vH) + this.eps);
    }
  }
  zeroGrad(): void { for (const p of this.params) p.grad = 0.0; }
}

class AdamW {
  m: number[];
  v: number[];
  t: number = 0;
  params: Param[];
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  wd: number;

  constructor(params: Param[], lr = 0.001, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = 0.01) {
    this.params = params; this.lr = lr; this.beta1 = beta1; this.beta2 = beta2; this.eps = eps; this.wd = wd;
    this.m = new Array(params.length).fill(0); this.v = new Array(params.length).fill(0);
  }
  step(): void {
    this.t++;
    for (let i = 0; i < this.params.length; i++) {
      const g = this.params[i].grad;
      this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * g;
      this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * g * g;
      const mH = this.m[i] / (1 - this.beta1 ** this.t);
      const vH = this.v[i] / (1 - this.beta2 ** this.t);
      // Decay and the adaptive step both apply to the same theta_t: the
      // decay term must not see the theta already moved by the adaptive
      // step, or it decays the new point instead of the old one.
      this.params[i].data =
        (1 - this.lr * this.wd) * this.params[i].data -
        (this.lr * mH) / (Math.sqrt(vH) + this.eps);
    }
  }
  zeroGrad(): void { for (const p of this.params) p.grad = 0.0; }
}

describe("Optimizers", () => {
  it("Adam and AdamW differ with weight decay", () => {
    const wd = 0.1;
    const pAdam = [new Param(5.0), new Param(5.0)];
    const pAdamW = [new Param(5.0), new Param(5.0)];
    const adam = new Adam(pAdam, 0.1, 0.9, 0.999, 1e-8, wd);
    const adamw = new AdamW(pAdamW, 0.1, 0.9, 0.999, 1e-8, wd);

    for (let s = 0; s < 30; s++) {
      adam.zeroGrad(); quadraticWithNoise(pAdam, s); adam.step();
      adamw.zeroGrad(); quadraticWithNoise(pAdamW, s); adamw.step();
    }
    assert(Math.abs(pAdam[0].data - pAdamW[0].data) > 1e-4,
      "Adam and AdamW must produce different parameters with weight decay");
  });

  it("gradient clipping", () => {
    const params = [new Param(0), new Param(0)];
    params[0].grad = 3.0; params[1].grad = 4.0;
    const norm = Math.sqrt(9 + 16);
    const maxNorm = 2.5;
    if (norm > maxNorm) { const s = maxNorm / norm; for (const p of params) p.grad *= s; }
    const clipped = Math.sqrt(params[0].grad ** 2 + params[1].grad ** 2);
    assert(Math.abs(clipped - 2.5) < 1e-6);
  });
});
