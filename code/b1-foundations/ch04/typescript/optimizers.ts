/**
 * SGD, SGD+momentum, Adam, and AdamW on a shared deterministic objective.
 * Book 1, Chapter 4 — TypeScript port. Exact parity with the Python version.
 *
 *     node optimizers.ts
 *     node --test optimizers.test.ts
 */

// region: optimizers
class Param {
  data: number;
  grad: number;
  constructor(data: number) { this.data = data; this.grad = 0.0; }
}

class SGD {
  params: Param[];
  lr: number;
  constructor(params: Param[], lr: number = 0.01) { this.params = params; this.lr = lr; }
  step(): void { for (const p of this.params) p.data -= this.lr * p.grad; }
  zeroGrad(): void { for (const p of this.params) p.grad = 0.0; }
}

class SGDMomentum {
  params: Param[];
  lr: number;
  momentum: number;
  velocities: number[];
  constructor(params: Param[], lr: number = 0.01, momentum: number = 0.9) {
    this.params = params; this.lr = lr; this.momentum = momentum;
    this.velocities = new Array(params.length).fill(0);
  }
  step(): void {
    for (let i = 0; i < this.params.length; i++) {
      this.velocities[i] = this.momentum * this.velocities[i] + this.params[i].grad;
      this.params[i].data -= this.lr * this.velocities[i];
    }
  }
  zeroGrad(): void { for (const p of this.params) p.grad = 0.0; }
}

class Adam {
  params: Param[];
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  weightDecay: number;
  m: number[];
  v: number[];
  t: number = 0;
  constructor(params: Param[], lr: number = 0.001, beta1: number = 0.9, beta2: number = 0.999, eps: number = 1e-8, weightDecay: number = 0.0) {
    this.params = params; this.lr = lr; this.beta1 = beta1; this.beta2 = beta2; this.eps = eps; this.weightDecay = weightDecay;
    this.m = new Array(params.length).fill(0);
    this.v = new Array(params.length).fill(0);
  }
  step(): void {
    this.t++;
    for (let i = 0; i < this.params.length; i++) {
      let g = this.params[i].grad;
      if (this.weightDecay !== 0) g += this.weightDecay * this.params[i].data;
      this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * g;
      this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * g * g;
      const mHat = this.m[i] / (1 - this.beta1 ** this.t);
      const vHat = this.v[i] / (1 - this.beta2 ** this.t);
      this.params[i].data -= this.lr * mHat / (Math.sqrt(vHat) + this.eps);
    }
  }
  zeroGrad(): void { for (const p of this.params) p.grad = 0.0; }
}

class AdamW {
  params: Param[];
  lr: number;
  beta1: number;
  beta2: number;
  eps: number;
  weightDecay: number;
  m: number[];
  v: number[];
  t: number = 0;
  constructor(params: Param[], lr: number = 0.001, beta1: number = 0.9, beta2: number = 0.999, eps: number = 1e-8, weightDecay: number = 0.01) {
    this.params = params; this.lr = lr; this.beta1 = beta1; this.beta2 = beta2; this.eps = eps; this.weightDecay = weightDecay;
    this.m = new Array(params.length).fill(0);
    this.v = new Array(params.length).fill(0);
  }
  step(): void {
    this.t++;
    for (let i = 0; i < this.params.length; i++) {
      const g = this.params[i].grad;
      this.m[i] = this.beta1 * this.m[i] + (1 - this.beta1) * g;
      this.v[i] = this.beta2 * this.v[i] + (1 - this.beta2) * g * g;
      const mHat = this.m[i] / (1 - this.beta1 ** this.t);
      const vHat = this.v[i] / (1 - this.beta2 ** this.t);
      // Decay and the adaptive step both apply to the same theta_t: the
      // decay term must not see the theta already moved by the adaptive
      // step, or it decays the new point instead of the old one.
      this.params[i].data =
        (1 - this.lr * this.weightDecay) * this.params[i].data -
        (this.lr * mHat) / (Math.sqrt(vHat) + this.eps);
    }
  }
  zeroGrad(): void { for (const p of this.params) p.grad = 0.0; }
}
// endregion: optimizers

// region: schedule
function cosineWithWarmup(step: number, totalSteps: number, warmupSteps: number): number {
  if (step < warmupSteps) return step / warmupSteps;
  const progress = (step - warmupSteps) / Math.max(1, totalSteps - warmupSteps);
  return 0.5 * (1.0 + Math.cos(Math.PI * progress));
}
// endregion: schedule

// region: clip
function clipGradGlobalNorm(params: Param[], maxNorm: number): number {
  const totalNorm = Math.sqrt(params.reduce((s, p) => s + p.grad ** 2, 0));
  if (totalNorm > maxNorm) {
    const scale = maxNorm / totalNorm;
    for (const p of params) p.grad *= scale;
  }
  return totalNorm;
}
// endregion: clip

// region: objective
function quadraticWithNoise(params: Param[], seedOffset: number): number {
  const x = params[0].data, y = params[1].data;
  const noise = Math.sin(seedOffset * 0.1) * 0.01;
  const loss = 10.0 * x * x + y * y + noise;
  params[0].grad = 20.0 * x;
  params[1].grad = 2.0 * y;
  return loss;
}
// endregion: objective

// region: train
function runOptimizer(name: string, makeFn: (p: Param[]) => { step: () => void; zeroGrad: () => void }, steps: number = 100): number[] {
  const params = [new Param(5.0), new Param(5.0)];
  const opt = makeFn(params);
  const losses: number[] = [];
  for (let step = 0; step < steps; step++) {
    opt.zeroGrad();
    losses.push(quadraticWithNoise(params, step));
    opt.step();
  }
  return losses;
}

const configs: [string, (p: Param[]) => { step: () => void; zeroGrad: () => void }][] = [
  ["SGD", (p) => new SGD(p, 0.01)],
  ["SGD+momentum", (p) => new SGDMomentum(p, 0.01, 0.9)],
  ["Adam", (p) => new Adam(p, 0.1)],
  ["AdamW", (p) => new AdamW(p, 0.1, 0.9, 0.999, 1e-8, 0.01)],
];

for (const [name, makeFn] of configs) {
  const losses = runOptimizer(name, makeFn);
  console.log(`${name.padEnd(14)} | start=${losses[0].toFixed(4).padStart(8)} | end=${losses[losses.length - 1].toFixed(4).padStart(8)}`);
}
// endregion: train
